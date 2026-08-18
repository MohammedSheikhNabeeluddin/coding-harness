mod agent;
mod api;
mod domain;
mod llm;
mod store;
mod strix;
mod tools;
mod web;

use std::{
    collections::HashMap,
    env,
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};

use anyhow::{Context, Result};
use tokio::sync::{Mutex, Semaphore};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use crate::{
    agent::CodingAgent,
    api::{AppState, ServerConfig},
    domain::HARD_MAX_AGENTS,
    llm::ModelClient,
    store::SessionStore,
    tools::ToolRuntime,
    web::WebResearch,
};

#[tokio::main]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "forge_agent=info,tower_http=info".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    let root = env::current_dir()?;
    strix::cleanup_stale_configs(&root).await?;
    let workspace = absolute_from(
        &root,
        env::var("AGENT_WORKSPACE").unwrap_or_else(|_| "workspace".into()),
    );
    let data_directory = absolute_from(
        &root,
        env::var("FORGE_DATA_DIR").unwrap_or_else(|_| ".forge/sessions".into()),
    );
    let client_directory = root.join("dist/client");
    tokio::fs::create_dir_all(&workspace).await?;
    let default_endpoint =
        env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".into());
    let default_model = env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4.1".into());
    let default_fallback_model = env::var("FALLBACK_MODEL")
        .ok()
        .map(|model| model.trim().to_string())
        .filter(|model| !model.is_empty() && model != &default_model);
    let provider_host = url::Url::parse(&default_endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase));
    let server_api_key = env::var("LLM_API_KEY")
        .ok()
        .or_else(|| match provider_host.as_deref() {
            Some("api.openai.com") => env::var("OPENAI_API_KEY").ok(),
            Some("openrouter.ai") => env::var("OPENROUTER_API_KEY").ok(),
            _ => None,
        });
    let default_max_agents = env::var("MAX_AGENTS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(HARD_MAX_AGENTS)
        .clamp(1, HARD_MAX_AGENTS);

    let store = SessionStore::initialize(data_directory).await?;
    let web = WebResearch::new()?;
    let tools = ToolRuntime::new(workspace.clone(), web).await?;
    let model = ModelClient::new()?;
    let specialist_pool = Arc::new(Semaphore::new(HARD_MAX_AGENTS));
    let workspace_run_lock = Arc::new(Mutex::new(()));
    let agent = CodingAgent::new(
        store.clone(),
        model,
        tools,
        specialist_pool,
        workspace_run_lock,
    );
    let state = AppState {
        store,
        agent,
        config: Arc::new(ServerConfig {
            workspace: workspace.clone(),
            default_endpoint,
            default_model,
            default_fallback_model,
            server_api_key,
            default_max_agents,
            strix_available: strix::is_available(&root),
        }),
        active_runs: Arc::new(Mutex::new(HashMap::new())),
    };
    let app = api::router(state, client_directory);
    let host = env::var("HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let port = env::var("PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(4096);
    let host_ip: IpAddr = host.parse().context("HOST must be a loopback IP address")?;
    if !host_ip.is_loopback() {
        anyhow::bail!("Forge only binds to loopback addresses; remote execution is disabled");
    }
    let address = SocketAddr::new(host_ip, port);
    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!("Forge Rust server listening on http://{address}");
    tracing::info!("Agent workspace: {}", workspace.display());
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

fn absolute_from(root: &std::path::Path, value: String) -> PathBuf {
    let path = PathBuf::from(value);
    if path.is_absolute() {
        path
    } else {
        root.join(path)
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };
    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = terminate => {} }
}
