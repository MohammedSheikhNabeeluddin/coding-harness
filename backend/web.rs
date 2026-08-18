use std::{
    net::{IpAddr, SocketAddr},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use reqwest::{header::LOCATION, redirect::Policy, StatusCode};
use scraper::{Html, Selector};
use serde::{Deserialize, Serialize};
use tokio::{
    net::lookup_host,
    sync::{Mutex, Semaphore},
};
use tokio_util::sync::CancellationToken;
use url::Url;

const MAX_PAGE_BYTES: usize = 2_000_000;
const MAX_REDIRECTS: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchedPage {
    pub title: String,
    pub url: String,
    pub text: String,
}

#[derive(Clone)]
pub struct WebResearch {
    search_client: reqwest::Client,
    search_endpoint: Arc<String>,
    search_slots: Arc<Semaphore>,
    last_search: Arc<Mutex<Instant>>,
}

impl WebResearch {
    pub fn new() -> Result<Self> {
        Self::with_search_endpoint("https://html.duckduckgo.com/html/")
    }

    pub(crate) fn with_search_endpoint(endpoint: &str) -> Result<Self> {
        let search_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(20))
            .redirect(Policy::limited(2))
            .user_agent("Mozilla/5.0 (compatible; ForgeResearch/0.2; +http://localhost)")
            .build()?;
        Ok(Self {
            search_client,
            search_endpoint: Arc::new(endpoint.to_string()),
            search_slots: Arc::new(Semaphore::new(4)),
            last_search: Arc::new(Mutex::new(Instant::now() - Duration::from_secs(1))),
        })
    }

    pub async fn search(
        &self,
        query: &str,
        limit: usize,
        cancellation: &CancellationToken,
    ) -> Result<Vec<SearchResult>> {
        let _permit = tokio::select! {
            _ = cancellation.cancelled() => bail!("Run cancelled"),
            permit = self.search_slots.acquire() => permit?,
        };
        {
            let mut previous = self.last_search.lock().await;
            let elapsed = previous.elapsed();
            if elapsed < Duration::from_millis(350) {
                tokio::select! {
                    _ = cancellation.cancelled() => bail!("Run cancelled"),
                    _ = tokio::time::sleep(Duration::from_millis(350) - elapsed) => {},
                }
            }
            *previous = Instant::now();
        }

        let url = format!(
            "{}?q={}",
            self.search_endpoint.trim_end_matches('?'),
            urlencoding::encode(query)
        );
        let response = tokio::select! {
            _ = cancellation.cancelled() => bail!("Run cancelled"),
            response = self.search_client.get(url).send() => response?,
        };
        if !response.status().is_success() {
            bail!("DuckDuckGo returned HTTP {}", response.status());
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_PAGE_BYTES as u64)
        {
            bail!("DuckDuckGo response exceeded the 2 MB limit");
        }
        let mut bytes = Vec::new();
        let mut stream = response.bytes_stream();
        loop {
            let next = tokio::select! {
                _ = cancellation.cancelled() => bail!("Run cancelled"),
                next = stream.next() => next,
            };
            let Some(chunk) = next else { break };
            let chunk = chunk?;
            if bytes.len() + chunk.len() > MAX_PAGE_BYTES {
                bail!("DuckDuckGo response exceeded the 2 MB limit");
            }
            bytes.extend_from_slice(&chunk);
        }
        let html = String::from_utf8_lossy(&bytes);
        Ok(parse_duckduckgo(&html, limit.clamp(1, 10)))
    }

    pub async fn fetch(
        &self,
        raw_url: &str,
        cancellation: &CancellationToken,
    ) -> Result<FetchedPage> {
        let mut url = Url::parse(raw_url).context("Invalid URL")?;

        for _ in 0..=MAX_REDIRECTS {
            let (host, address) = validate_public_url(&url).await?;
            let client = reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(25))
                .redirect(Policy::none())
                .no_proxy()
                .resolve(&host, address)
                .user_agent("ForgeResearch/0.2")
                .build()?;
            let response = tokio::select! {
                _ = cancellation.cancelled() => bail!("Run cancelled"),
                response = client.get(url.clone()).send() => response?,
            };

            if response.status().is_redirection() {
                let location = response
                    .headers()
                    .get(LOCATION)
                    .context("Redirect has no Location header")?
                    .to_str()?;
                url = url.join(location)?;
                continue;
            }

            if response.status() != StatusCode::OK {
                bail!("Page returned HTTP {}", response.status());
            }
            if let Some(content_type) = response.headers().get(reqwest::header::CONTENT_TYPE) {
                let content_type = content_type
                    .to_str()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if !content_type.starts_with("text/")
                    && !content_type.starts_with("application/json")
                    && !content_type.starts_with("application/xhtml+xml")
                {
                    bail!("Unsupported page content type: {content_type}");
                }
            }

            let mut bytes = Vec::new();
            let mut stream = response.bytes_stream();
            loop {
                let next = tokio::select! {
                    _ = cancellation.cancelled() => bail!("Run cancelled"),
                    next = stream.next() => next,
                };
                let Some(chunk) = next else { break };
                let chunk = chunk?;
                if bytes.len() + chunk.len() > MAX_PAGE_BYTES {
                    bail!("Page exceeded the 2 MB download limit");
                }
                bytes.extend_from_slice(&chunk);
            }
            let body = String::from_utf8_lossy(&bytes);
            let (title, text) = extract_page_text(&body);
            return Ok(FetchedPage {
                title,
                url: url.to_string(),
                text: text.chars().take(60_000).collect(),
            });
        }

        bail!("Page exceeded the {MAX_REDIRECTS}-redirect limit")
    }
}

fn parse_duckduckgo(html: &str, limit: usize) -> Vec<SearchResult> {
    let document = Html::parse_document(html);
    let result_selector = Selector::parse(".result").expect("valid selector");
    let title_selector = Selector::parse("a.result__a").expect("valid selector");
    let snippet_selector = Selector::parse(".result__snippet").expect("valid selector");
    let mut results = Vec::new();

    for result in document.select(&result_selector) {
        let Some(link) = result.select(&title_selector).next() else {
            continue;
        };
        let Some(raw_href) = link.value().attr("href") else {
            continue;
        };
        let url = unwrap_duckduckgo_url(raw_href);
        if !url.starts_with("https://") && !url.starts_with("http://") {
            continue;
        }
        let title = normalize_text(&link.text().collect::<Vec<_>>().join(" "));
        let snippet = result
            .select(&snippet_selector)
            .next()
            .map(|node| normalize_text(&node.text().collect::<Vec<_>>().join(" ")))
            .unwrap_or_default();
        if !title.is_empty() {
            results.push(SearchResult {
                title,
                url,
                snippet,
            });
        }
        if results.len() >= limit {
            break;
        }
    }
    results
}

fn unwrap_duckduckgo_url(raw: &str) -> String {
    let absolute = if raw.starts_with("//") {
        format!("https:{raw}")
    } else if raw.starts_with('/') {
        format!("https://duckduckgo.com{raw}")
    } else {
        raw.to_string()
    };
    if let Ok(url) = Url::parse(&absolute) {
        if let Some((_, target)) = url.query_pairs().find(|(name, _)| name == "uddg") {
            return target.into_owned();
        }
    }
    absolute
}

fn extract_page_text(html: &str) -> (String, String) {
    let document = Html::parse_document(html);
    let title_selector = Selector::parse("title").expect("valid selector");
    let content_selector = Selector::parse("h1, h2, h3, h4, p, li, pre, code, td, th, blockquote")
        .expect("valid selector");
    let title = document
        .select(&title_selector)
        .next()
        .map(|node| normalize_text(&node.text().collect::<Vec<_>>().join(" ")))
        .unwrap_or_default();
    let mut sections = Vec::new();
    for node in document.select(&content_selector).take(2_000) {
        let text = normalize_text(&node.text().collect::<Vec<_>>().join(" "));
        if !text.is_empty() && sections.last() != Some(&text) {
            sections.push(text);
        }
    }
    if sections.is_empty() {
        let body_selector = Selector::parse("body").expect("valid selector");
        if let Some(body) = document.select(&body_selector).next() {
            sections.push(normalize_text(&body.text().collect::<Vec<_>>().join(" ")));
        }
    }
    (title, sections.join("\n"))
}

async fn validate_public_url(url: &Url) -> Result<(String, SocketAddr)> {
    if !matches!(url.scheme(), "http" | "https") {
        bail!("Only HTTP and HTTPS URLs are allowed");
    }
    if !url.username().is_empty() || url.password().is_some() {
        bail!("URL credentials are not allowed");
    }
    let host = url.host_str().context("URL has no host")?.to_string();
    if host.eq_ignore_ascii_case("localhost") || host.ends_with(".localhost") {
        bail!("Local addresses are not allowed");
    }
    let port = url
        .port_or_known_default()
        .context("URL has no known port")?;
    if port != 80 && port != 443 {
        bail!("Only standard HTTP and HTTPS ports are allowed");
    }
    let addresses =
        tokio::time::timeout(Duration::from_secs(5), lookup_host((host.as_str(), port)))
            .await
            .context("DNS lookup timed out")??
            .collect::<Vec<_>>();
    if addresses.is_empty() {
        bail!("Host did not resolve");
    }
    if addresses.iter().any(|address| !is_public_ip(address.ip())) {
        bail!("Host resolves to a non-public address");
    }
    Ok((host, addresses[0]))
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            let octets = ip.octets();
            !ip.is_private()
                && !ip.is_loopback()
                && !ip.is_link_local()
                && !ip.is_broadcast()
                && !ip.is_documentation()
                && !ip.is_unspecified()
                && !ip.is_multicast()
                && octets[0] != 0
                && octets[0] < 224
                && !(octets[0] == 100 && (64..=127).contains(&octets[1]))
                && !(octets[0] == 198 && (octets[1] == 18 || octets[1] == 19))
        }
        IpAddr::V6(ip) => {
            let segments = ip.segments();
            !ip.is_loopback()
                && !ip.is_unspecified()
                && !ip.is_multicast()
                && (segments[0] & 0xfe00) != 0xfc00
                && (segments[0] & 0xffc0) != 0xfe80
                && (segments[0] & 0xffc0) != 0xfec0
                && !(segments[0] == 0x2001 && matches!(segments[1], 0x0000 | 0x0db8))
                && segments[0] != 0x2002
                && !(segments[..5] == [0, 0, 0, 0, 0] && segments[5] != 0xffff)
                && ip.to_ipv4_mapped().map(is_public_v4).unwrap_or(true)
        }
    }
}

fn is_public_v4(ip: std::net::Ipv4Addr) -> bool {
    is_public_ip(IpAddr::V4(ip))
}

fn normalize_text(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn format_search_results(results: &[SearchResult]) -> String {
    if results.is_empty() {
        return "DuckDuckGo returned no results.".into();
    }
    results
        .iter()
        .enumerate()
        .map(|(index, result)| {
            format!(
                "{}. {}\nURL: {}\n{}",
                index + 1,
                result.title,
                result.url,
                result.snippet
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_unwraps_duckduckgo_results() {
        let html = r#"
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example docs</a>
          <a class="result__snippet">Useful implementation guidance.</a>
        </div>"#;
        let results = parse_duckduckgo(html, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].url, "https://example.com/docs");
        assert_eq!(results[0].snippet, "Useful implementation guidance.");
    }

    #[test]
    fn rejects_private_addresses() {
        assert!(!is_public_ip("127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("10.1.2.3".parse().unwrap()));
        assert!(!is_public_ip("::1".parse().unwrap()));
        assert!(is_public_ip("1.1.1.1".parse().unwrap()));
    }

    #[test]
    fn extracts_readable_page_text() {
        let (title, text) = extract_page_text(
            "<html><head><title>Docs</title><script>bad()</script></head><body><h1>Guide</h1><p>Do this safely.</p></body></html>",
        );
        assert_eq!(title, "Docs");
        assert_eq!(text, "Guide\nDo this safely.");
    }
}
