use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const HARD_MAX_AGENTS: usize = 60;

fn default_max_agents() -> usize {
    HARD_MAX_AGENTS
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SessionStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl SessionStatus {
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentPhase {
    Idle,
    Planning,
    Researching,
    SecurityScanning,
    SecurityFixing,
    QualityFixing,
    Executing,
    Verifying,
    Summarizing,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanItemStatus {
    Pending,
    InProgress,
    Completed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanItem {
    pub id: String,
    pub content: String,
    pub status: PlanItemStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SpecialistStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecialistState {
    pub id: String,
    pub name: String,
    pub role: String,
    pub mission: String,
    pub status: SpecialistStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentEvent {
    pub id: u64,
    #[serde(rename = "type")]
    pub event_type: String,
    pub at: String,
    pub data: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionRecord {
    pub id: String,
    pub title: String,
    pub prompt: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_model: Option<String>,
    pub endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_session_id: Option<String>,
    #[serde(default = "default_max_agents")]
    pub max_agents: usize,
    pub status: SessionStatus,
    pub phase: AgentPhase,
    pub plan: Vec<PlanItem>,
    #[serde(default)]
    pub agents: Vec<SpecialistState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub events: Vec<AgentEvent>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub prompt_preview: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_model: Option<String>,
    pub endpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_session_id: Option<String>,
    pub max_agents: usize,
    pub status: SessionStatus,
    pub phase: AgentPhase,
    pub plan: Vec<PlanItem>,
    pub agents: Vec<SpecialistState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

impl From<&SessionRecord> for SessionSummary {
    fn from(session: &SessionRecord) -> Self {
        Self {
            id: session.id.clone(),
            title: session.title.clone(),
            prompt_preview: session.prompt.chars().take(160).collect(),
            model: session.model.clone(),
            fallback_model: session.fallback_model.clone(),
            endpoint: session.endpoint.clone(),
            source_session_id: session.source_session_id.clone(),
            max_agents: session.max_agents,
            status: session.status.clone(),
            phase: session.phase.clone(),
            plan: session.plan.clone(),
            agents: session.agents.clone(),
            summary: session.summary.clone(),
            error: session.error.clone(),
            created_at: session.created_at.clone(),
            updated_at: session.updated_at.clone(),
        }
    }
}

pub fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

pub fn plan_items(steps: &[String], activate_first: bool) -> Vec<PlanItem> {
    steps
        .iter()
        .enumerate()
        .map(|(index, content)| PlanItem {
            id: format!("step-{}", index + 1),
            content: content.clone(),
            status: if activate_first && index == 0 {
                PlanItemStatus::InProgress
            } else {
                PlanItemStatus::Pending
            },
        })
        .collect()
}
