export type SessionStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export type AgentPhase =
  | "idle"
  | "planning"
  | "researching"
  | "security_scanning"
  | "security_fixing"
  | "quality_fixing"
  | "executing"
  | "verifying"
  | "summarizing";

export type PlanItemStatus = "pending" | "in_progress" | "completed";

export interface PlanItem {
  id: string;
  content: string;
  status: PlanItemStatus;
}

export type SpecialistStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface SpecialistState {
  id: string;
  name: string;
  role: string;
  mission: string;
  status: SpecialistStatus;
  summary?: string;
}

export type AgentEventType =
  | "phase"
  | "plan"
  | "assistant_delta"
  | "assistant"
  | "tool_start"
  | "tool_output"
  | "tool_result"
  | "notice"
  | "swarm"
  | "agent_status"
  | "agent_activity"
  | "done"
  | "error";

export interface AgentEvent {
  id: number;
  type: AgentEventType;
  at: string;
  data: Record<string, unknown>;
}

export interface SessionRecord {
  id: string;
  title: string;
  prompt: string;
  model: string;
  fallbackModel?: string;
  endpoint: string;
  sourceSessionId?: string;
  maxAgents: number;
  status: SessionStatus;
  phase: AgentPhase;
  plan: PlanItem[];
  agents: SpecialistState[];
  summary?: string;
  error?: string;
  createdAt: string;
  updatedAt: string;
  events: AgentEvent[];
}

export type SessionSummary = Omit<SessionRecord, "events" | "prompt"> & {
  promptPreview: string;
};

export interface PublicConfig {
  defaultEndpoint: string;
  defaultModel: string;
  defaultFallbackModel?: string;
  hasServerApiKey: boolean;
  workspace: string;
  workspaceName: string;
  maxAgents: number;
  backend: string;
  researchEngine: string;
  strixAvailable: boolean;
  strixVersion: string;
}

export interface CreateSessionInput {
  prompt: string;
  endpoint?: string;
  model?: string;
  fallbackModel?: string;
  apiKey?: string;
  maxAgents?: number;
  sourceSessionId?: string;
}
