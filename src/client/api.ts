import type {
  AgentEvent,
  CreateSessionInput,
  PublicConfig,
  SessionRecord,
  SessionSummary,
} from "../shared/types";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { error?: string };
      if (payload.error) message = payload.error;
    } catch {
      // Keep the HTTP status when the server does not return JSON.
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export const api = {
  config: () => request<PublicConfig>("/api/config"),
  sessions: () => request<SessionSummary[]>("/api/sessions"),
  session: (id: string) => request<SessionRecord>(`/api/sessions/${id}`),
  createSession: (input: CreateSessionInput) =>
    request<SessionRecord>("/api/sessions", {
      method: "POST",
      body: JSON.stringify(input),
    }),
  cancel: (id: string) =>
    request<{ ok: true }>(`/api/sessions/${id}/cancel`, { method: "POST" }),
  continue: (id: string, prompt: string) =>
    request<{ ok: true }>(`/api/sessions/${id}/continue`, {
      method: "POST",
      body: JSON.stringify({ prompt }),
    }),
};

export function sessionEvents(
  id: string,
  after: number,
  onEvent: (event: AgentEvent) => void,
  onConnectionError: () => void,
  onOpen?: () => void,
): EventSource {
  const source = new EventSource(`/api/sessions/${id}/events?after=${after}`);
  source.onmessage = (message) => {
    try {
      onEvent(JSON.parse(message.data) as AgentEvent);
    } catch {
      onConnectionError();
    }
  };
  source.onerror = onConnectionError;
  source.onopen = () => onOpen?.();
  return source;
}
