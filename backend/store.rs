use std::{collections::HashMap, path::PathBuf, sync::Arc};

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tokio::{
    fs,
    sync::{broadcast, RwLock},
};
use uuid::Uuid;

use crate::domain::{
    now, AgentEvent, AgentPhase, PlanItem, SessionRecord, SessionStatus, SessionSummary,
    SpecialistState, SpecialistStatus,
};

#[derive(Clone)]
pub struct SessionStore {
    directory: PathBuf,
    sessions: Arc<RwLock<HashMap<String, SessionRecord>>>,
    channels: Arc<RwLock<HashMap<String, broadcast::Sender<AgentEvent>>>>,
    emit_lock: Arc<tokio::sync::Mutex<()>>,
}

impl SessionStore {
    pub async fn initialize(directory: PathBuf) -> Result<Self> {
        fs::create_dir_all(&directory).await?;
        let store = Self {
            directory,
            sessions: Arc::new(RwLock::new(HashMap::new())),
            channels: Arc::new(RwLock::new(HashMap::new())),
            emit_lock: Arc::new(tokio::sync::Mutex::new(())),
        };
        store.load().await?;
        Ok(store)
    }

    async fn load(&self) -> Result<()> {
        let mut entries = fs::read_dir(&self.directory).await?;
        while let Some(entry) = entries.next_entry().await? {
            if entry.path().extension().and_then(|value| value.to_str()) != Some("json") {
                continue;
            }
            let Ok(raw) = fs::read_to_string(entry.path()).await else {
                continue;
            };
            let Ok(mut session) = serde_json::from_str::<SessionRecord>(&raw) else {
                continue;
            };
            let interrupted = matches!(
                session.status,
                SessionStatus::Queued | SessionStatus::Running
            );
            if interrupted {
                session.status = SessionStatus::Failed;
                session.phase = AgentPhase::Idle;
                session.error = Some("The server stopped before this run completed.".into());
                for agent in &mut session.agents {
                    if matches!(
                        agent.status,
                        SpecialistStatus::Queued | SpecialistStatus::Running
                    ) {
                        agent.status = SpecialistStatus::Failed;
                        agent.summary = Some("Interrupted by server restart.".into());
                    }
                }
                session.updated_at = now();
                session.events.push(AgentEvent {
                    id: session.events.last().map_or(1, |event| event.id + 1),
                    event_type: "error".into(),
                    at: session.updated_at.clone(),
                    data: json!({
                        "status": SessionStatus::Failed,
                        "error": "The server stopped before this run completed."
                    }),
                });
            }
            self.ensure_channel(&session.id).await;
            self.sessions
                .write()
                .await
                .insert(session.id.clone(), session.clone());
            if interrupted {
                self.persist(&session).await?;
            }
        }
        Ok(())
    }

    pub async fn create(
        &self,
        prompt: String,
        model: String,
        fallback_model: Option<String>,
        endpoint: String,
        max_agents: usize,
        source_session_id: Option<String>,
    ) -> Result<SessionRecord> {
        let timestamp = now();
        let compact = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
        let title = if compact.chars().count() > 54 {
            format!("{}...", compact.chars().take(51).collect::<String>())
        } else {
            compact
        };
        let session = SessionRecord {
            id: Uuid::new_v4().to_string(),
            title,
            prompt,
            model,
            fallback_model,
            endpoint,
            source_session_id,
            max_agents,
            status: SessionStatus::Queued,
            phase: AgentPhase::Idle,
            plan: Vec::new(),
            agents: Vec::new(),
            summary: None,
            error: None,
            created_at: timestamp.clone(),
            updated_at: timestamp,
            events: Vec::new(),
        };
        self.ensure_channel(&session.id).await;
        self.persist(&session).await?;
        self.sessions
            .write()
            .await
            .insert(session.id.clone(), session.clone());
        Ok(session)
    }

    pub async fn get(&self, id: &str) -> Option<SessionRecord> {
        self.sessions.read().await.get(id).cloned()
    }

    pub async fn list(&self) -> Vec<SessionSummary> {
        let mut sessions = self
            .sessions
            .read()
            .await
            .values()
            .map(SessionSummary::from)
            .collect::<Vec<_>>();
        sessions.sort_by(|left, right| right.updated_at.cmp(&left.updated_at));
        sessions
    }

    pub async fn subscribe(&self, id: &str) -> Option<broadcast::Receiver<AgentEvent>> {
        self.channels
            .read()
            .await
            .get(id)
            .map(|channel| channel.subscribe())
    }

    pub async fn replay(&self, id: &str, after: u64) -> Vec<AgentEvent> {
        self.sessions
            .read()
            .await
            .get(id)
            .map(|session| {
                session
                    .events
                    .iter()
                    .filter(|event| event.id > after)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub async fn set_phase(&self, id: &str, phase: AgentPhase, label: &str) -> Result<()> {
        let event_phase = phase.clone();
        self.commit_event(
            id,
            "phase",
            json!({ "phase": event_phase, "status": SessionStatus::Running, "label": label }),
            true,
            false,
            move |session| {
                session.phase = phase;
                session.status = SessionStatus::Running;
            },
        )
        .await?;
        Ok(())
    }

    pub async fn set_plan(&self, id: &str, plan: Vec<PlanItem>) -> Result<()> {
        let event_plan = plan.clone();
        self.commit_event(
            id,
            "plan",
            json!({ "plan": event_plan }),
            true,
            false,
            move |session| session.plan = plan,
        )
        .await?;
        Ok(())
    }

    pub async fn set_agents(&self, id: &str, agents: Vec<SpecialistState>) -> Result<()> {
        let event_agents = agents.clone();
        self.commit_event(
            id,
            "swarm",
            json!({ "agents": event_agents }),
            true,
            false,
            move |session| session.agents = agents,
        )
        .await?;
        Ok(())
    }

    pub async fn update_agent(
        &self,
        session_id: &str,
        agent_id: &str,
        status: SpecialistStatus,
        summary: Option<String>,
    ) -> Result<()> {
        let agent = {
            let mut sessions = self.sessions.write().await;
            let session = sessions.get_mut(session_id).context("Unknown session")?;
            if session.status.is_terminal() {
                return Ok(());
            }
            let agent = session
                .agents
                .iter_mut()
                .find(|agent| agent.id == agent_id)
                .context("Unknown specialist")?;
            agent.status = status;
            if summary.is_some() {
                agent.summary = summary;
            }
            agent.clone()
        };
        self.emit(session_id, "agent_status", json!({ "agent": agent }), true)
            .await?;
        Ok(())
    }

    pub async fn emit(
        &self,
        id: &str,
        event_type: &str,
        data: Value,
        persist: bool,
    ) -> Result<AgentEvent> {
        self.commit_event(id, event_type, data, persist, false, |_| {})
            .await?
            .context("Session is already terminal")
    }

    pub async fn complete(&self, id: &str, summary: String) -> Result<()> {
        let event_summary = summary.clone();
        self.commit_event(
            id,
            "done",
            json!({ "status": SessionStatus::Completed, "summary": event_summary }),
            true,
            true,
            move |session| {
                session.status = SessionStatus::Completed;
                session.phase = AgentPhase::Idle;
                session.summary = Some(summary);
                session.error = None;
            },
        )
        .await?;
        Ok(())
    }

    pub async fn fail(&self, id: &str, error: String, summary: Option<String>) -> Result<()> {
        let event_error = error.clone();
        let event_summary = summary.clone();
        self.commit_event(
            id,
            "error",
            json!({ "status": SessionStatus::Failed, "error": event_error, "summary": event_summary }),
            true,
            true,
            move |session| {
                session.status = SessionStatus::Failed;
                session.phase = AgentPhase::Idle;
                session.error = Some(error);
                session.summary = summary;
            },
        )
        .await?;
        Ok(())
    }

    pub async fn cancel(&self, id: &str) -> Result<()> {
        self.commit_event(
            id,
            "done",
            json!({ "status": SessionStatus::Cancelled, "summary": "Run cancelled." }),
            true,
            true,
            |session| {
                session.status = SessionStatus::Cancelled;
                session.phase = AgentPhase::Idle;
                for agent in &mut session.agents {
                    if matches!(
                        agent.status,
                        SpecialistStatus::Queued | SpecialistStatus::Running
                    ) {
                        agent.status = SpecialistStatus::Cancelled;
                        agent.summary = Some("Cancelled by user.".into());
                    }
                }
            },
        )
        .await?;
        Ok(())
    }

    pub async fn append_prompt(&self, id: &str, prompt: String) -> Result<()> {
        self.commit_event(
            id,
            "user_prompt",
            json!({ "text": prompt }),
            true,
            true,
            move |session| {
                session.prompt = format!("{}\n\n---\n\nCONTINUATION: {}", session.prompt, prompt);
                session.status = SessionStatus::Queued;
                session.phase = AgentPhase::Idle;
                session.summary = None;
                session.error = None;
                session.updated_at = now();
            },
        )
        .await?;
        Ok(())
    }

    async fn commit_event<F>(
        &self,
        id: &str,
        event_type: &str,
        data: Value,
        persist: bool,
        terminal_transition: bool,
        mutate: F,
    ) -> Result<Option<AgentEvent>>
    where
        F: FnOnce(&mut SessionRecord),
    {
        let _emit_guard = self.emit_lock.lock().await;
        let (event, snapshot) = {
            let mut sessions = self.sessions.write().await;
            let session = sessions.get_mut(id).context("Unknown session")?;
            if session.status.is_terminal() {
                return Ok(None);
            }
            mutate(session);
            let event = AgentEvent {
                id: session.events.last().map_or(1, |event| event.id + 1),
                event_type: event_type.to_string(),
                at: now(),
                data,
            };
            session.updated_at = event.at.clone();
            session.events.push(event.clone());
            if session.events.len() > 5_000 {
                let excess = session.events.len() - 5_000;
                session.events.drain(..excess);
            }
            let should_persist = persist || terminal_transition;
            (event, should_persist.then(|| session.clone()))
        };

        if let Some(snapshot) = snapshot {
            self.persist(&snapshot).await?;
        }
        if let Some(channel) = self.channels.read().await.get(id) {
            let _ = channel.send(event.clone());
        }
        Ok(Some(event))
    }

    async fn ensure_channel(&self, id: &str) {
        let mut channels = self.channels.write().await;
        channels
            .entry(id.to_string())
            .or_insert_with(|| broadcast::channel(2048).0);
    }

    async fn persist(&self, session: &SessionRecord) -> Result<()> {
        let mut persisted = session.clone();
        for event in &mut persisted.events {
            sanitize_persisted_event(event);
        }
        let path = self.directory.join(format!("{}.json", session.id));
        let temporary = self.directory.join(format!("{}.tmp", session.id));
        let serialized = serde_json::to_vec_pretty(&persisted)?;
        fs::write(&temporary, serialized).await?;
        if fs::rename(&temporary, &path).await.is_err() {
            let _ = fs::remove_file(&path).await;
            fs::rename(&temporary, &path).await?;
        }
        Ok(())
    }
}

fn sanitize_persisted_event(event: &mut AgentEvent) {
    if event.event_type == "tool_start" {
        if let Some(arguments) = event
            .data
            .get_mut("arguments")
            .and_then(Value::as_object_mut)
        {
            for field in ["content", "oldText", "newText"] {
                if let Some(value) = arguments.get_mut(field) {
                    let length = value.as_str().map(str::len).unwrap_or(0);
                    *value = Value::String(format!("[omitted from history: {length} bytes]"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn events_are_monotonic_and_persisted() {
        let directory = tempdir().unwrap();
        let store = SessionStore::initialize(directory.path().to_path_buf())
            .await
            .unwrap();
        let session = store
            .create(
                "Build it".into(),
                "model".into(),
                None,
                "https://example.test/v1".into(),
                60,
                None,
            )
            .await
            .unwrap();
        let first = store
            .emit(&session.id, "notice", json!({"message":"one"}), true)
            .await
            .unwrap();
        let second = store
            .emit(&session.id, "notice", json!({"message":"two"}), true)
            .await
            .unwrap();
        assert_eq!(first.id + 1, second.id);

        let reloaded = SessionStore::initialize(directory.path().to_path_buf())
            .await
            .unwrap();
        let interrupted = reloaded.get(&session.id).await.unwrap();
        assert_eq!(interrupted.events.len(), 3);
        assert_eq!(interrupted.status, SessionStatus::Failed);
        assert_eq!(interrupted.events.last().unwrap().event_type, "error");
    }

    #[tokio::test]
    async fn cancellation_is_terminal_and_redacts_tool_history() {
        let directory = tempdir().unwrap();
        let store = SessionStore::initialize(directory.path().to_path_buf())
            .await
            .unwrap();
        let session = store
            .create(
                "Build it".into(),
                "model".into(),
                None,
                "https://example.test/v1".into(),
                60,
                None,
            )
            .await
            .unwrap();
        store
            .emit(
                &session.id,
                "tool_start",
                json!({"name":"write_file","arguments":{"path":"secret.txt","content":"do-not-persist"}}),
                true,
            )
            .await
            .unwrap();
        store.cancel(&session.id).await.unwrap();
        store
            .complete(&session.id, "must not overwrite cancellation".into())
            .await
            .unwrap();
        assert_eq!(
            store.get(&session.id).await.unwrap().status,
            SessionStatus::Cancelled
        );
        let persisted = fs::read_to_string(directory.path().join(format!("{}.json", session.id)))
            .await
            .unwrap();
        assert!(!persisted.contains("do-not-persist"));
        assert!(persisted.contains("omitted from history"));
    }

    #[tokio::test]
    async fn fork_source_is_persisted() {
        let directory = tempdir().unwrap();
        let store = SessionStore::initialize(directory.path().to_path_buf())
            .await
            .unwrap();
        let source = store
            .create(
                "Original prompt".into(),
                "model".into(),
                None,
                "https://example.test/v1".into(),
                60,
                None,
            )
            .await
            .unwrap();
        let fork = store
            .create(
                "Forked prompt".into(),
                "model".into(),
                None,
                "https://example.test/v1".into(),
                60,
                Some(source.id.clone()),
            )
            .await
            .unwrap();
        assert_eq!(fork.source_session_id.as_deref(), Some(source.id.as_str()));

        let reloaded = SessionStore::initialize(directory.path().to_path_buf())
            .await
            .unwrap();
        assert_eq!(
            reloaded
                .get(&fork.id)
                .await
                .unwrap()
                .source_session_id
                .as_deref(),
            Some(source.id.as_str())
        );
    }
}
