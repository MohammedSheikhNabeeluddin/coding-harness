use std::{collections::HashMap, convert::Infallible, path::PathBuf, sync::Arc, time::Duration};

use async_stream::stream;
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{header, HeaderMap, Request, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures_util::FutureExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tower_http::{
    services::{ServeDir, ServeFile},
    trace::TraceLayer,
};
use url::Url;

use crate::{
    agent::{CodingAgent, RunOptions},
    domain::HARD_MAX_AGENTS,
    llm::ModelConfig,
    store::SessionStore,
};

const MAX_ACTIVE_RUNS: usize = 8;

#[derive(Clone)]
pub struct ServerConfig {
    pub workspace: PathBuf,
    pub default_endpoint: String,
    pub default_model: String,
    pub default_fallback_model: Option<String>,
    pub server_api_key: Option<String>,
    pub default_max_agents: usize,
    pub strix_available: bool,
}

#[derive(Clone)]
pub struct AppState {
    pub store: SessionStore,
    pub agent: CodingAgent,
    pub config: Arc<ServerConfig>,
    pub active_runs: Arc<Mutex<HashMap<String, CancellationToken>>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateSessionInput {
    prompt: String,
    endpoint: Option<String>,
    model: Option<String>,
    fallback_model: Option<String>,
    api_key: Option<String>,
    max_agents: Option<usize>,
    source_session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ContinueSessionInput {
    prompt: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PublicConfig {
    default_endpoint: String,
    default_model: String,
    default_fallback_model: Option<String>,
    has_server_api_key: bool,
    workspace: String,
    workspace_name: String,
    max_agents: usize,
    backend: &'static str,
    research_engine: &'static str,
    strix_available: bool,
    strix_version: &'static str,
}

#[derive(Debug, Deserialize)]
struct EventQuery {
    after: Option<u64>,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn not_found() -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: "Session not found.".into(),
        }
    }

    fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            message: message.into(),
        }
    }
}

impl<E: std::fmt::Display> From<E> for ApiError {
    fn from(error: E) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: error.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

pub fn router(state: AppState, client_directory: PathBuf) -> Router {
    let fallback = ServeDir::new(&client_directory)
        .not_found_service(ServeFile::new(client_directory.join("index.html")));
    Router::new()
        .route("/api/config", get(get_config))
        .route("/api/sessions", get(list_sessions).post(create_session))
        .route("/api/sessions/{id}", get(get_session))
        .route("/api/sessions/{id}/cancel", post(cancel_session))
        .route("/api/sessions/{id}/continue", post(continue_session))
        .route("/api/sessions/{id}/events", get(session_events))
        .layer(DefaultBodyLimit::max(1_048_576))
        .layer(TraceLayer::new_for_http())
        .fallback_service(fallback)
        .with_state(state)
}

async fn get_config(State(state): State<AppState>) -> Json<PublicConfig> {
    let workspace_name = state
        .config
        .workspace
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("workspace")
        .to_string();
    Json(PublicConfig {
        default_endpoint: state.config.default_endpoint.clone(),
        default_model: state.config.default_model.clone(),
        default_fallback_model: state.config.default_fallback_model.clone(),
        has_server_api_key: state.config.server_api_key.is_some(),
        workspace: state.config.workspace.to_string_lossy().to_string(),
        workspace_name,
        max_agents: state.config.default_max_agents,
        backend: "rust",
        research_engine: "duckduckgo",
        strix_available: state.config.strix_available,
        strix_version: crate::strix::STRIX_VERSION,
    })
}

async fn list_sessions(State(state): State<AppState>) -> Json<impl Serialize> {
    Json(state.store.list().await)
}

async fn get_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<impl Serialize>, ApiError> {
    state
        .store
        .get(&id)
        .await
        .map(Json)
        .ok_or_else(ApiError::not_found)
}

async fn create_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(input): Json<CreateSessionInput>,
) -> Result<impl IntoResponse, ApiError> {
    enforce_local_origin(&headers)?;
    let prompt = input.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 50_000 {
        return Err(ApiError::bad_request(
            "Prompt must contain between 1 and 50,000 characters.",
        ));
    }
    let endpoint = normalize_endpoint(
        input
            .endpoint
            .as_deref()
            .unwrap_or(&state.config.default_endpoint),
    )?;
    let model = input
        .model
        .as_deref()
        .unwrap_or(&state.config.default_model)
        .trim();
    if model.is_empty() || model.chars().count() > 200 {
        return Err(ApiError::bad_request("Model ID is invalid."));
    }
    let fallback_model = input
        .fallback_model
        .or_else(|| state.config.default_fallback_model.clone())
        .map(|fallback| fallback.trim().to_string())
        .filter(|fallback| !fallback.is_empty() && fallback != model);
    if fallback_model
        .as_ref()
        .is_some_and(|fallback| fallback.chars().count() > 200)
    {
        return Err(ApiError::bad_request("Fallback model ID is invalid."));
    }
    let endpoint_url =
        Url::parse(&endpoint).map_err(|error| ApiError::bad_request(error.to_string()))?;
    let default_url = Url::parse(&state.config.default_endpoint)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    let same_provider = origin(&endpoint_url) == origin(&default_url);
    let local = is_local_host(&endpoint_url);
    let api_key = input
        .api_key
        .filter(|key| !key.trim().is_empty())
        .or_else(|| {
            same_provider
                .then(|| state.config.server_api_key.clone())
                .flatten()
        });
    if api_key.is_none() && !local {
        return Err(ApiError::bad_request(
            "Add an API key in Settings. The server key is only used for its configured provider origin.",
        ));
    }
    let mut max_agents = input
        .max_agents
        .unwrap_or(state.config.default_max_agents)
        .clamp(1, HARD_MAX_AGENTS);
    let normalized_prompt = prompt.to_ascii_lowercase();
    if normalized_prompt == "/coding" || normalized_prompt.starts_with("/coding ") {
        max_agents = HARD_MAX_AGENTS;
    }
    if state.active_runs.lock().await.len() >= MAX_ACTIVE_RUNS {
        return Err(ApiError {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: format!("At most {MAX_ACTIVE_RUNS} runs may be queued or active."),
        });
    }
    if let Some(source_id) = input.source_session_id.as_deref() {
        if state.store.get(source_id).await.is_none() {
            return Err(ApiError::bad_request("Fork source session does not exist."));
        }
    }
    let source_session_id = input.source_session_id.clone();
    let session = state
        .store
        .create(
            prompt.to_string(),
            model.to_string(),
            fallback_model.clone(),
            endpoint.clone(),
            max_agents,
            source_session_id.clone(),
        )
        .await?;
    let cancellation = CancellationToken::new();
    state
        .active_runs
        .lock()
        .await
        .insert(session.id.clone(), cancellation.clone());
    let agent = state.agent.clone();
    let panic_store = state.store.clone();
    let runs = state.active_runs.clone();
    let session_id = session.id.clone();
    let run_id = session_id.clone();
    let run_prompt = session.prompt.clone();
    let run_model = session.model.clone();
    tokio::spawn(async move {
        let run = agent.run(RunOptions {
            session_id: run_id.clone(),
            prompt: run_prompt,
            source_session_id,
            model: ModelConfig {
                endpoint,
                model: run_model,
                fallback_model,
                api_key,
            },
            max_agents,
            cancellation,
        });
        if std::panic::AssertUnwindSafe(run)
            .catch_unwind()
            .await
            .is_err()
        {
            let _ = panic_store
                .fail(&run_id, "Agent task panicked unexpectedly.".into(), None)
                .await;
        }
        runs.lock().await.remove(&run_id);
    });
    Ok((StatusCode::ACCEPTED, Json(session)))
}

async fn cancel_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    enforce_local_origin(&headers)?;
    let session = state.store.get(&id).await.ok_or_else(ApiError::not_found)?;
    if session.status.is_terminal() {
        return Err(ApiError::conflict("Session is not running."));
    }
    let runs = state.active_runs.lock().await;
    let cancellation = runs
        .get(&id)
        .cloned()
        .ok_or_else(|| ApiError::conflict("Session is not running."))?;
    drop(runs);
    cancellation.cancel();
    state.store.cancel(&id).await?;
    Ok((StatusCode::ACCEPTED, Json(json!({ "ok": true }))))
}

async fn continue_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(input): Json<ContinueSessionInput>,
) -> Result<impl IntoResponse, ApiError> {
    enforce_local_origin(&headers)?;
    let prompt = input.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 50_000 {
        return Err(ApiError::bad_request(
            "Prompt must contain between 1 and 50,000 characters.",
        ));
    }
    let session = state.store.get(&id).await.ok_or_else(ApiError::not_found)?;
    if !session.status.is_terminal() {
        return Err(ApiError::conflict("Session is still running."));
    }
    // Append the new prompt to the session and re-run
    state.store.append_prompt(&id, prompt.to_string()).await?;
    let cancellation = CancellationToken::new();
    state
        .active_runs
        .lock()
        .await
        .insert(id.clone(), CancellationToken::new());
    let agent = state.agent.clone();
    let store = state.store.clone();
    let runs = state.active_runs.clone();
    let run_id = id.clone();
    let run_prompt = format!("{}\n\n---\n\nCONTINUATION: {}", session.prompt, prompt);
    tokio::spawn(async move {
        let run = agent.run(RunOptions {
            session_id: run_id.clone(),
            prompt: run_prompt,
            source_session_id: None,
            model: ModelConfig {
                endpoint: session.endpoint.clone(),
                model: session.model.clone(),
                fallback_model: session.fallback_model.clone(),
                api_key: None,
            },
            max_agents: session.max_agents,
            cancellation: CancellationToken::new(),
        });
        if std::panic::AssertUnwindSafe(run)
            .catch_unwind()
            .await
            .is_err()
        {
            let _ = store.fail(&run_id, "Agent task panicked unexpectedly.".into(), None).await;
        }
        runs.lock().await.remove(&run_id);
    });
    Ok((StatusCode::ACCEPTED, Json(json!({ "ok": true }))))
}

async fn session_events(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<EventQuery>,
    headers: HeaderMap,
) -> Result<Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>>, ApiError> {
    let session = state.store.get(&id).await.ok_or_else(ApiError::not_found)?;
    let mut receiver = state
        .store
        .subscribe(&id)
        .await
        .ok_or_else(ApiError::not_found)?;
    let header_after = headers
        .get("last-event-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(0);
    let mut seen = query.after.unwrap_or(0).max(header_after);
    let replay = state.store.replay(&id, seen).await;
    let terminal = session.status.is_terminal();
    let store = state.store.clone();
    let session_id = id.clone();

    let events = stream! {
        for event in replay {
            if event.id <= seen { continue; }
            seen = event.id;
            let terminal_event = event.event_type == "done" || event.event_type == "error";
            yield Ok(Event::default().id(event.id.to_string()).data(serde_json::to_string(&event).unwrap_or_default()));
            if terminal_event { return; }
        }
        if terminal { return; }
        loop {
            match receiver.recv().await {
                Ok(event) => {
                    if event.id <= seen { continue; }
                    seen = event.id;
                    let terminal_event = event.event_type == "done" || event.event_type == "error";
                    yield Ok(Event::default().id(event.id.to_string()).data(serde_json::to_string(&event).unwrap_or_default()));
                    if terminal_event { break; }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    for event in store.replay(&session_id, seen).await {
                        if event.id <= seen { continue; }
                        seen = event.id;
                        let terminal_event = event.event_type == "done" || event.event_type == "error";
                        yield Ok(Event::default().id(event.id.to_string()).data(serde_json::to_string(&event).unwrap_or_default()));
                        if terminal_event { return; }
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    };
    Ok(Sse::new(events).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("heartbeat"),
    ))
}

fn normalize_endpoint(raw: &str) -> Result<String, ApiError> {
    let mut url =
        Url::parse(raw.trim()).map_err(|error| ApiError::bad_request(error.to_string()))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(ApiError::bad_request(
            "Credentials must not be embedded in the endpoint URL.",
        ));
    }
    if url.scheme() != "https" && !(url.scheme() == "http" && is_local_host(&url)) {
        return Err(ApiError::bad_request(
            "The model endpoint must use HTTPS, except for localhost model servers.",
        ));
    }
    url.set_query(None);
    url.set_fragment(None);
    Ok(url.as_str().trim_end_matches('/').to_string())
}

fn is_local_host(url: &Url) -> bool {
    matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "::1"))
}

fn origin(url: &Url) -> (String, Option<String>, Option<u16>) {
    (
        url.scheme().into(),
        url.host_str().map(str::to_ascii_lowercase),
        url.port_or_known_default(),
    )
}

fn enforce_local_origin(headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(origin) = headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
    else {
        return Ok(());
    };
    let url = Url::parse(origin).map_err(|_| ApiError::bad_request("Invalid Origin header."))?;
    if is_local_host(&url) {
        Ok(())
    } else {
        Err(ApiError {
            status: StatusCode::FORBIDDEN,
            message: "Cross-origin mutation is blocked.".into(),
        })
    }
}

#[allow(dead_code)]
async fn no_cache(mut request: Request<Body>, next: axum::middleware::Next) -> Response {
    request
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_policy_allows_secure_and_local_providers() {
        assert_eq!(
            normalize_endpoint("https://api.example.com/v1/").unwrap(),
            "https://api.example.com/v1"
        );
        assert_eq!(
            normalize_endpoint("http://localhost:11434/v1").unwrap(),
            "http://localhost:11434/v1"
        );
        assert!(normalize_endpoint("http://api.example.com/v1").is_err());
        assert!(normalize_endpoint("https://key:secret@api.example.com/v1").is_err());
    }
}
