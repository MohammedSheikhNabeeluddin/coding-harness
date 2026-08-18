use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use anyhow::{bail, Context, Result};
use serde_json::Value;
use tokio::{
    fs,
    io::{AsyncRead, AsyncReadExt},
    process::Command,
    sync::mpsc,
};
use tokio_util::sync::CancellationToken;
use walkdir::{DirEntry, WalkDir};

use crate::{llm::ModelConfig, tools::CommandOutput};

pub const STRIX_VERSION: &str = "1.5.3";
const STRIX_IMAGE: &str = "ghcr.io/usestrix/strix-sandbox@sha256:f6906c3114e504fd1a218fcf028d7a0e46851118403a438b63956de6ea7c4331";
const MAX_SNAPSHOT_BYTES: u64 = 250 * 1024 * 1024;
const MAX_FILE_BYTES: u64 = 20 * 1024 * 1024;
const MAX_PROCESS_OUTPUT: usize = 200_000;
const MAX_REPORT_CHARS: usize = 100_000;

#[derive(Debug, Clone)]
pub struct StrixScanResult {
    pub completed: bool,
    pub finding_count: usize,
    pub status: String,
    pub report_dir: PathBuf,
    pub evidence: String,
    pub exit_code: Option<i32>,
}

pub fn is_available(project_root: &Path) -> bool {
    resolve_executable(project_root).is_ok()
}

pub async fn cleanup_stale_configs(project_root: &Path) -> Result<()> {
    let root = project_root.join(".forge").join("strix");
    if !fs::try_exists(&root).await? {
        return Ok(());
    }
    let mut sessions = fs::read_dir(root).await?;
    while let Some(session) = sessions.next_entry().await? {
        let config = session.path().join("strix-config.json");
        if fs::try_exists(&config).await? {
            let _ = fs::remove_file(config).await;
        }
    }
    Ok(())
}

impl StrixScanResult {
    pub fn summary(&self) -> String {
        format!(
            "Strix {} with {} confirmed finding(s); exit code {}; artifacts: {}",
            self.status,
            self.finding_count,
            self.exit_code
                .map(|code| code.to_string())
                .unwrap_or_else(|| "unknown".into()),
            self.report_dir.display()
        )
    }
}

pub async fn run_strix_scan(
    project_root: &Path,
    workspace: &Path,
    session_id: &str,
    instruction: &str,
    model: &ModelConfig,
    cancellation: &CancellationToken,
    output: mpsc::Sender<CommandOutput>,
) -> Result<StrixScanResult> {
    let executable = resolve_executable(project_root)?;
    let run_root = project_root.join(".forge").join("strix").join(session_id);
    if fs::try_exists(&run_root).await? {
        fs::remove_dir_all(&run_root).await?;
    }
    fs::create_dir_all(&run_root).await?;
    let snapshot = run_root.join("target");
    create_snapshot(workspace, &snapshot).await?;
    let config_path = run_root.join("strix-config.json");
    fs::write(&config_path, b"{\"env\":{}}\n").await?;

    let scan_mode = std::env::var("STRIX_SCAN_MODE").unwrap_or_else(|_| "standard".into());
    if !matches!(scan_mode.as_str(), "quick" | "standard" | "deep") {
        bail!("STRIX_SCAN_MODE must be quick, standard, or deep");
    }
    let max_turns = std::env::var("STRIX_MAX_TURNS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(80)
        .clamp(1, 500);
    let timeout_seconds = std::env::var("STRIX_SCAN_TIMEOUT_SECONDS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(1_800)
        .clamp(60, 7_200);
    let api_key = model
        .api_key
        .as_deref()
        .context("Strix requires the configured model API key")?;
    let strix_model = strix_model_name(&model.model);
    let safe_instruction = format!(
        "Authorized security assessment of this isolated local source snapshot only. Do not target external hosts or services. Do not modify source files. Validate findings and provide reproducible evidence. User focus: {}",
        instruction.chars().take(2_000).collect::<String>()
    );

    let mut command = Command::new(&executable);
    command
        .arg("-n")
        .arg("-t")
        .arg(&snapshot)
        .arg("--scan-mode")
        .arg(&scan_mode)
        .arg("--scope-mode")
        .arg("full")
        .arg("--max-turns")
        .arg(max_turns.to_string())
        .arg("--instruction")
        .arg(safe_instruction)
        .arg("--config")
        .arg(&config_path)
        .current_dir(&run_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear();
    copy_required_environment(&mut command);
    command
        .env("STRIX_LLM", strix_model)
        .env("LLM_API_KEY", api_key)
        .env("LLM_API_BASE", &model.endpoint)
        .env("OPENAI_BASE_URL", &model.endpoint)
        .env("STRIX_TELEMETRY", "0")
        .env("STRIX_NO_UPDATE_CHECK", "1")
        .env("STRIX_IMAGE", STRIX_IMAGE)
        .env("STRIX_RUN_ID", session_id)
        .env("STRIX_RUN_TYPE", "forge-test")
        .env(
            "STRIX_SANDBOX_MEM_LIMIT",
            env_or("STRIX_SANDBOX_MEM_LIMIT", "4g"),
        )
        .env("STRIX_SANDBOX_CPUS", env_or("STRIX_SANDBOX_CPUS", "2"))
        .env(
            "STRIX_SANDBOX_PIDS_LIMIT",
            env_or("STRIX_SANDBOX_PIDS_LIMIT", "512"),
        )
        .env(
            "STRIX_REASONING_EFFORT",
            env_or("STRIX_REASONING_EFFORT", "medium"),
        )
        .env("NO_COLOR", "1");

    if let Ok(budget) = std::env::var("STRIX_MAX_BUDGET_USD") {
        if budget.parse::<f64>().is_ok_and(|value| value > 0.0) {
            command.arg("--max-budget").arg(budget);
        }
    }

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&config_path).await;
            return Err(error).with_context(|| {
                format!(
                    "Failed to start Strix {STRIX_VERSION} at {}",
                    executable.display()
                )
            });
        }
    };
    let stdout = child
        .stdout
        .take()
        .context("Strix stdout was unavailable")?;
    let stderr = child
        .stderr
        .take()
        .context("Strix stderr was unavailable")?;
    let stdout_task = tokio::spawn(drain_output(
        stdout,
        "stdout",
        output.clone(),
        MAX_PROCESS_OUTPUT,
    ));
    let stderr_task = tokio::spawn(drain_output(stderr, "stderr", output, MAX_PROCESS_OUTPUT));

    let status_result: Result<std::process::ExitStatus> = tokio::select! {
        _ = cancellation.cancelled() => {
            terminate_process_tree(&mut child).await;
            Err(anyhow::anyhow!("Run cancelled"))
        }
        result = tokio::time::timeout(Duration::from_secs(timeout_seconds), child.wait()) => {
            match result {
                Ok(status) => status.map_err(Into::into),
                Err(_) => {
                    terminate_process_tree(&mut child).await;
                    Err(anyhow::anyhow!("Strix scan timed out after {timeout_seconds} seconds"))
                }
            }
        }
    };
    let stdout_result = stdout_task.await;
    let stderr_result = stderr_task.await;
    let _ = fs::remove_file(&config_path).await;
    let stdout = stdout_result??;
    let stderr = stderr_result??;
    let status = status_result?;
    let exit_code = status.code();
    let process_output = format!("{stdout}\n{stderr}");

    let report_dir = latest_report_dir(&run_root).await?.with_context(|| {
        format!(
            "Strix produced no run artifacts. Output: {}",
            tail(&process_output, 8_000)
        )
    })?;
    let run_record = read_json(report_dir.join("run.json"))
        .await
        .unwrap_or(Value::Null);
    let run_status = run_record
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let vulnerabilities = read_json(report_dir.join("vulnerabilities.json"))
        .await
        .unwrap_or(Value::Array(Vec::new()));
    let finding_count = vulnerabilities.as_array().map_or(0, Vec::len);
    let sarif = read_text(report_dir.join("findings.sarif"), 50_000)
        .await
        .unwrap_or_default();
    let markdown = read_text(report_dir.join("penetration_test_report.md"), 50_000)
        .await
        .unwrap_or_default();
    let mut evidence_parts = vec![
        format!("Run status: {run_status}\nFinding count: {finding_count}"),
        format!("Vulnerabilities JSON:\n{}", vulnerabilities),
    ];
    if !markdown.is_empty() {
        evidence_parts.push(format!("Executive report:\n{markdown}"));
    }
    if !sarif.is_empty() {
        evidence_parts.push(format!("SARIF excerpt:\n{sarif}"));
    }
    let evidence = evidence_parts.join("\n\n");
    let completed = run_status == "completed" && matches!(exit_code, Some(0 | 2));

    Ok(StrixScanResult {
        completed,
        finding_count,
        status: run_status,
        report_dir,
        evidence: evidence.chars().take(MAX_REPORT_CHARS).collect(),
        exit_code,
    })
}

fn resolve_executable(project_root: &Path) -> Result<PathBuf> {
    if let Ok(configured) = std::env::var("STRIX_BIN") {
        let path = PathBuf::from(configured);
        if path.is_file() {
            return Ok(path);
        }
        bail!("STRIX_BIN does not point to a file: {}", path.display());
    }
    let bundled = project_root
        .join(".forge")
        .join("bin")
        .join("strix-1.5.3")
        .join("strix-1.5.3-windows-x86_64.exe");
    if bundled.is_file() {
        return Ok(bundled);
    }
    if executable_in_path("strix") {
        return Ok(PathBuf::from("strix"));
    }
    bail!("Strix {STRIX_VERSION} is not installed. Set STRIX_BIN or install the pinned Strix CLI.")
}

fn executable_in_path(name: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|directory| {
            directory.join(name).is_file() || directory.join(format!("{name}.exe")).is_file()
        })
    })
}

fn strix_model_name(model: &str) -> String {
    let trimmed = model.trim();
    if trimmed.starts_with("openai/")
        || trimmed.starts_with("anthropic/")
        || trimmed.starts_with("openrouter/")
        || trimmed.starts_with("litellm/")
        || trimmed.starts_with("ollama/")
    {
        trimmed.to_string()
    } else {
        format!("openai/{trimmed}")
    }
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn copy_required_environment(command: &mut Command) {
    for name in [
        "PATH",
        "PATHEXT",
        "SystemRoot",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOME",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "DOCKER_HOST",
        "DOCKER_CONFIG",
    ] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
}

async fn create_snapshot(source: &Path, destination: &Path) -> Result<()> {
    let source = fs::canonicalize(source).await?;
    let destination = destination.to_path_buf();
    tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(&destination)?;
        let mut total = 0u64;
        for entry in WalkDir::new(&source)
            .follow_links(false)
            .into_iter()
            .filter_entry(snapshot_entry_allowed)
            .filter_map(Result::ok)
        {
            if entry.path() == source || entry.file_type().is_symlink() {
                continue;
            }
            let relative = entry.path().strip_prefix(&source)?;
            let target = destination.join(relative);
            if entry.file_type().is_dir() {
                std::fs::create_dir_all(&target)?;
                continue;
            }
            if !entry.file_type().is_file() {
                continue;
            }
            let size = entry.metadata()?.len();
            if size > MAX_FILE_BYTES {
                continue;
            }
            total = total.saturating_add(size);
            if total > MAX_SNAPSHOT_BYTES {
                bail!("Workspace snapshot exceeded the 250 MB limit");
            }
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(entry.path(), target)?;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await?
}

fn snapshot_entry_allowed(entry: &DirEntry) -> bool {
    if !entry.file_type().is_dir() {
        return true;
    }
    !matches!(
        entry.file_name().to_string_lossy().as_ref(),
        ".git"
            | ".forge"
            | ".idea"
            | ".next"
            | ".nuxt"
            | ".turbo"
            | ".venv"
            | ".vscode"
            | "coverage"
            | "dist"
            | "node_modules"
            | "strix_runs"
            | "target"
            | "vendor"
    )
}

async fn drain_output<R: AsyncRead + Unpin>(
    mut reader: R,
    stream: &'static str,
    output: mpsc::Sender<CommandOutput>,
    limit: usize,
) -> Result<String> {
    let mut retained = Vec::with_capacity(limit.min(16_384));
    let mut buffer = [0u8; 8_192];
    loop {
        let read = reader.read(&mut buffer).await?;
        if read == 0 {
            break;
        }
        if retained.len() < limit {
            let remaining = limit - retained.len();
            retained.extend_from_slice(&buffer[..read.min(remaining)]);
        }
        let _ = output.try_send(CommandOutput {
            stream,
            text: String::from_utf8_lossy(&buffer[..read]).into_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&retained).into_owned())
}

async fn terminate_process_tree(process: &mut tokio::process::Child) {
    #[cfg(windows)]
    if let Some(id) = process.id() {
        let id = id.to_string();
        let _ = Command::new("taskkill")
            .args(["/PID", id.as_str(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    let _ = process.kill().await;
    let _ = process.wait().await;
}

async fn latest_report_dir(run_root: &Path) -> Result<Option<PathBuf>> {
    let runs = run_root.join("strix_runs");
    if !fs::try_exists(&runs).await? {
        return Ok(None);
    }
    let mut entries = fs::read_dir(runs).await?;
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    while let Some(entry) = entries.next_entry().await? {
        let run_record = entry.path().join("run.json");
        let Ok(metadata) = fs::metadata(&run_record).await else {
            continue;
        };
        let modified = metadata
            .modified()
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        if newest
            .as_ref()
            .is_none_or(|(current, _)| modified > *current)
        {
            newest = Some((modified, entry.path()));
        }
    }
    Ok(newest.map(|(_, path)| path))
}

async fn read_json(path: PathBuf) -> Result<Value> {
    let raw = fs::read(&path).await?;
    if raw.len() > 10_000_000 {
        bail!(
            "Strix JSON artifact is larger than 10 MB: {}",
            path.display()
        );
    }
    Ok(serde_json::from_slice(&raw)?)
}

async fn read_text(path: PathBuf, max_chars: usize) -> Result<String> {
    let raw = fs::read(path).await?;
    Ok(String::from_utf8_lossy(&raw)
        .chars()
        .take(max_chars)
        .collect())
}

fn tail(value: &str, max_chars: usize) -> String {
    let count = value.chars().count();
    value
        .chars()
        .skip(count.saturating_sub(max_chars))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn maps_openai_compatible_models_for_strix() {
        assert_eq!(strix_model_name("z-ai/glm-5.2"), "openai/z-ai/glm-5.2");
        assert_eq!(strix_model_name("openai/gpt-5"), "openai/gpt-5");
    }

    #[tokio::test]
    async fn snapshot_excludes_generated_and_secret_directories() {
        let source = tempdir().unwrap();
        let destination = tempdir().unwrap();
        std::fs::write(source.path().join("app.rs"), "fn main() {}\n").unwrap();
        std::fs::create_dir(source.path().join(".forge")).unwrap();
        std::fs::write(source.path().join(".forge").join("secret"), "hidden").unwrap();
        std::fs::create_dir(source.path().join("node_modules")).unwrap();
        std::fs::write(source.path().join("node_modules").join("dep.js"), "hidden").unwrap();
        let target = destination.path().join("target-copy");
        create_snapshot(source.path(), &target).await.unwrap();
        assert!(target.join("app.rs").is_file());
        assert!(!target.join(".forge").exists());
        assert!(!target.join("node_modules").exists());
    }
}
