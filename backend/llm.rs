use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub endpoint: String,
    pub model: String,
    pub fallback_model: Option<String>,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionTool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(content: String, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: "assistant".into(),
            content: (!content.is_empty()).then_some(content),
            tool_calls,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool(call_id: String, _name: String, content: String) -> Self {
        Self {
            role: "tool".into(),
            content: Some(content),
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id),
            name: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResult {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Clone)]
pub struct ModelClient {
    client: reqwest::Client,
}

impl ModelClient {
    pub fn new() -> Result<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(180))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent("Forge-Agent/0.2")
            .build()?;
        Ok(Self { client })
    }

    pub async fn complete(
        &self,
        config: &ModelConfig,
        messages: &[ChatMessage],
        tools: &[FunctionTool],
        cancellation: &CancellationToken,
    ) -> Result<CompletionResult> {
        match self
            .complete_once(config, &config.model, messages, tools, cancellation)
            .await
        {
            Ok(result) => Ok(result),
            Err(primary_error) if !cancellation.is_cancelled() => {
                let Some(fallback) = distinct_fallback(config) else {
                    return Err(primary_error);
                };
                self.complete_once(config, fallback, messages, tools, cancellation)
                    .await
                    .map_err(|fallback_error| {
                        anyhow!(
                            "Primary model '{}' failed: {primary_error}. Fallback model '{fallback}' failed: {fallback_error}",
                            config.model
                        )
                    })
            }
            Err(error) => Err(error),
        }
    }

    async fn complete_once(
        &self,
        config: &ModelConfig,
        model: &str,
        messages: &[ChatMessage],
        tools: &[FunctionTool],
        cancellation: &CancellationToken,
    ) -> Result<CompletionResult> {
        let request = self.request(config, model, messages, tools, false);
        let response = tokio::select! {
            _ = cancellation.cancelled() => bail!("Run cancelled"),
            response = request.send() => response?,
        };
        let response = ensure_success(response, cancellation).await?;
        let bytes = read_limited_body(response, 4_000_000, cancellation).await?;
        let payload: Value =
            serde_json::from_slice(&bytes).context("Invalid model JSON response")?;
        parse_complete_response(&payload)
    }

    pub async fn stream(
        &self,
        config: &ModelConfig,
        messages: &[ChatMessage],
        tools: &[FunctionTool],
        cancellation: &CancellationToken,
        on_delta: Option<mpsc::Sender<String>>,
    ) -> Result<CompletionResult> {
        match self
            .stream_once(
                config,
                &config.model,
                messages,
                tools,
                cancellation,
                on_delta.clone(),
            )
            .await
        {
            Ok(result) => Ok(result),
            Err(primary_error) if !cancellation.is_cancelled() => {
                let Some(fallback) = distinct_fallback(config) else {
                    return Err(primary_error);
                };
                self.stream_once(
                    config,
                    fallback,
                    messages,
                    tools,
                    cancellation,
                    on_delta,
                )
                .await
                .map_err(|fallback_error| {
                    anyhow!(
                        "Primary model '{}' failed: {primary_error}. Fallback model '{fallback}' failed: {fallback_error}",
                        config.model
                    )
                })
            }
            Err(error) => Err(error),
        }
    }

    async fn stream_once(
        &self,
        config: &ModelConfig,
        model: &str,
        messages: &[ChatMessage],
        tools: &[FunctionTool],
        cancellation: &CancellationToken,
        on_delta: Option<mpsc::Sender<String>>,
    ) -> Result<CompletionResult> {
        let request = self.request(config, model, messages, tools, true);
        let response = tokio::select! {
            _ = cancellation.cancelled() => bail!("Run cancelled"),
            response = request.send() => response?,
        };
        let response = ensure_success(response, cancellation).await?;
        let mut stream = response.bytes_stream();
        let mut buffer = Vec::<u8>::new();
        let mut content = String::new();
        let mut tool_calls = BTreeMap::<usize, ToolCall>::new();
        let mut markers = StreamMarkers::default();
        let mut received = 0usize;

        loop {
            let next = tokio::select! {
                _ = cancellation.cancelled() => bail!("Run cancelled"),
                next = stream.next() => next,
            };
            let Some(chunk) = next else { break };
            let chunk = chunk?;
            received += chunk.len();
            if received > 4_000_000 {
                bail!("Model stream exceeded the 4 MB response limit");
            }
            buffer.extend_from_slice(&chunk);

            while let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
                let line = buffer.drain(..=position).collect::<Vec<_>>();
                consume_sse_line(
                    &line,
                    &mut content,
                    &mut tool_calls,
                    &mut markers,
                    on_delta.as_ref(),
                )?;
            }
        }

        if !buffer.is_empty() {
            consume_sse_line(
                &buffer,
                &mut content,
                &mut tool_calls,
                &mut markers,
                on_delta.as_ref(),
            )?;
        }

        if !markers.saw_choice {
            bail!("The model stream contained no completion choice");
        }
        if !markers.finished {
            bail!("The model stream ended before a terminal marker");
        }
        if content.is_empty() && tool_calls.is_empty() {
            bail!("The model returned an empty completion");
        }

        Ok(CompletionResult {
            content,
            tool_calls: tool_calls.into_values().collect(),
        })
    }

    fn request(
        &self,
        config: &ModelConfig,
        model: &str,
        messages: &[ChatMessage],
        tools: &[FunctionTool],
        stream: bool,
    ) -> reqwest::RequestBuilder {
        let url = format!("{}/chat/completions", config.endpoint.trim_end_matches('/'));
        let mut body = json!({
            "model": model,
            "messages": messages,
            "stream": stream,
        });
        if !tools.is_empty() {
            body["tools"] = serde_json::to_value(tools).unwrap_or(Value::Array(Vec::new()));
            body["tool_choice"] = Value::String("auto".into());
            body["parallel_tool_calls"] = Value::Bool(false);
        }

        let mut request = self
            .client
            .post(url)
            .header(CONTENT_TYPE, "application/json")
            .json(&body);
        if let Some(key) = &config.api_key {
            request = request.header(AUTHORIZATION, format!("Bearer {key}"));
        }
        request
    }
}

fn distinct_fallback(config: &ModelConfig) -> Option<&str> {
    config
        .fallback_model
        .as_deref()
        .map(str::trim)
        .filter(|model| !model.is_empty() && *model != config.model)
}

async fn ensure_success(
    response: reqwest::Response,
    cancellation: &CancellationToken,
) -> Result<reqwest::Response> {
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status();
    let raw = String::from_utf8_lossy(
        &read_limited_body(response, 256_000, cancellation)
            .await
            .unwrap_or_default(),
    )
    .into_owned();
    let message = serde_json::from_str::<Value>(&raw)
        .ok()
        .and_then(|value| {
            value
                .pointer("/error/message")
                .or_else(|| value.get("message"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or(raw);
    Err(anyhow!("Model request failed ({status}): {message}"))
}

async fn read_limited_body(
    response: reqwest::Response,
    limit: usize,
    cancellation: &CancellationToken,
) -> Result<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > limit as u64)
    {
        bail!("HTTP response exceeded the {limit}-byte limit");
    }
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    loop {
        let next = tokio::select! {
            _ = cancellation.cancelled() => bail!("Run cancelled"),
            next = stream.next() => next,
        };
        let Some(chunk) = next else { break };
        let chunk = chunk?;
        if bytes.len() + chunk.len() > limit {
            bail!("HTTP response exceeded the {limit}-byte limit");
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn parse_complete_response(payload: &Value) -> Result<CompletionResult> {
    if let Some(error) = payload.get("error") {
        bail!("Model returned an error: {error}");
    }
    if let Some(reason) = payload
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
    {
        if !matches!(reason, "stop" | "tool_calls" | "function_call") {
            bail!("Model completion stopped with finish reason '{reason}'");
        }
    }
    let message = payload
        .pointer("/choices/0/message")
        .context("The model returned no message")?;
    if let Some(refusal) = message.get("refusal").and_then(Value::as_str) {
        bail!("Model refused the request: {refusal}");
    }
    let content = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let tool_calls: Vec<ToolCall> = message
        .get("tool_calls")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    if content.is_empty() && tool_calls.is_empty() {
        bail!("The model returned an empty completion");
    }
    Ok(CompletionResult {
        content,
        tool_calls,
    })
}

#[derive(Default)]
struct StreamMarkers {
    saw_choice: bool,
    finished: bool,
}

fn consume_sse_line(
    raw_line: &[u8],
    content: &mut String,
    tool_calls: &mut BTreeMap<usize, ToolCall>,
    markers: &mut StreamMarkers,
    on_delta: Option<&mpsc::Sender<String>>,
) -> Result<()> {
    let line = String::from_utf8_lossy(raw_line);
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        markers.finished = true;
        return Ok(());
    }

    let payload: Value = serde_json::from_str(data).context("Invalid model SSE data")?;
    if let Some(error) = payload.get("error") {
        bail!("Model stream returned an error: {error}");
    }
    let Some(choice) = payload.pointer("/choices/0") else {
        return Ok(());
    };
    markers.saw_choice = true;
    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
        if matches!(reason, "stop" | "tool_calls" | "function_call") {
            markers.finished = true;
        } else {
            bail!("Model stream stopped with finish reason '{reason}'");
        }
    }
    let Some(delta) = choice.get("delta") else {
        return Ok(());
    };
    if let Some(refusal) = delta.get("refusal").and_then(Value::as_str) {
        bail!("Model refused the request: {refusal}");
    }
    if let Some(text) = delta.get("content").and_then(Value::as_str) {
        content.push_str(text);
        if let Some(sender) = on_delta {
            let _ = sender.try_send(text.to_string());
        }
    }

    if let Some(fragments) = delta.get("tool_calls").and_then(Value::as_array) {
        for fragment in fragments {
            let index = fragment.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let call = tool_calls.entry(index).or_insert_with(|| ToolCall {
                id: format!("tool-{index}"),
                call_type: "function".into(),
                function: ToolCallFunction {
                    name: String::new(),
                    arguments: String::new(),
                },
            });
            if let Some(id) = fragment.get("id").and_then(Value::as_str) {
                call.id = id.to_string();
            }
            if let Some(name) = fragment.pointer("/function/name").and_then(Value::as_str) {
                call.function.name.push_str(name);
            }
            if let Some(arguments) = fragment
                .pointer("/function/arguments")
                .and_then(Value::as_str)
            {
                if call.function.arguments.len() + arguments.len() > 2_000_000 {
                    bail!("Tool arguments exceeded the 2 MB limit");
                }
                call.function.arguments.push_str(arguments);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        http::{header::CONTENT_TYPE, StatusCode},
        response::{IntoResponse, Response},
        routing::post,
        Json, Router,
    };

    #[test]
    fn assembles_fragmented_tool_calls() {
        let mut content = String::new();
        let mut calls = BTreeMap::new();
        let mut markers = StreamMarkers::default();
        consume_sse_line(
            br#"data: {"choices":[{"delta":{"content":"Hi ","tool_calls":[{"index":0,"id":"one","function":{"name":"write_","arguments":"{\"path\":"}}]}}]}"#,
            &mut content,
            &mut calls,
            &mut markers,
            None,
        )
        .unwrap();
        consume_sse_line(
            br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"\"a.txt\"}"}}]}}]}"#,
            &mut content,
            &mut calls,
            &mut markers,
            None,
        )
        .unwrap();
        assert_eq!(content, "Hi ");
        assert_eq!(calls[&0].function.name, "write_file");
        assert_eq!(calls[&0].function.arguments, "{\"path\":\"a.txt\"}");
    }

    async fn fallback_model(Json(body): Json<Value>) -> Response {
        if body.get("model").and_then(Value::as_str) == Some("broken-primary") {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error":{"message":"unknown model"}})),
            )
                .into_response();
        }
        if body.get("stream").and_then(Value::as_bool) == Some(true) {
            return (
                [(CONTENT_TYPE, "text/event-stream")],
                "data: {\"choices\":[{\"delta\":{\"content\":\"fallback stream\"}}]}\n\ndata: [DONE]\n\n",
            )
                .into_response();
        }
        Json(json!({"choices":[{"message":{"content":"fallback complete"}}]})).into_response()
    }

    #[tokio::test]
    async fn retries_primary_failures_with_the_configured_fallback() {
        let app = Router::new().route("/v1/chat/completions", post(fallback_model));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = ModelConfig {
            endpoint: format!("http://{address}/v1"),
            model: "broken-primary".into(),
            fallback_model: Some("working-fallback".into()),
            api_key: None,
        };
        let client = ModelClient::new().unwrap();
        let cancellation = CancellationToken::new();
        let messages = [ChatMessage::new("user", "test")];

        let complete = client
            .complete(&config, &messages, &[], &cancellation)
            .await
            .unwrap();
        assert_eq!(complete.content, "fallback complete");
        let streamed = client
            .stream(&config, &messages, &[], &cancellation, None)
            .await
            .unwrap();
        assert_eq!(streamed.content, "fallback stream");
        server.abort();
    }
}
