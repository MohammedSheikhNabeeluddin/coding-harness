import {
  ArrowUp,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  Circle,
  CircleDashed,
  Code2,
  Copy,
  Cpu,
  Eye,
  EyeOff,
  FileCode2,
  FileSearch,
  FolderOpen,
  GitFork,
  Globe2,
  KeyRound,
  LoaderCircle,
  Menu,
  PanelLeftClose,
  Plus,
  Settings as SettingsIcon,
  Square,
  TerminalSquare,
  Users,
  Wrench,
  X,
  XCircle,
} from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type {
  AgentEvent,
  AgentPhase,
  PlanItem,
  PublicConfig,
  SessionRecord,
  SessionStatus,
  SessionSummary,
  SpecialistState,
} from "../shared/types";
import { api, sessionEvents } from "./api";

interface AgentSettings {
  endpoint: string;
  model: string;
  fallbackModel: string;
  apiKey: string;
  maxAgents: number;
}

interface ForkSource {
  id: string;
  title: string;
}

const TERMINAL_STATUSES = new Set<SessionStatus>(["completed", "failed", "cancelled"]);

const slashCommands = [
  { command: "/research", description: "Online research only" },
  { command: "/plan", description: "Create a plan without editing" },
  { command: "/test", description: "Strix pentest, security repair, quality repair" },
  { command: "/coding", description: "Launch exactly 60 specialists" },
  { command: "/compact", description: "Compact the active conversation" },
  { command: "/compact codespace", description: "Explain and compact the codebase" },
];

const suggestions = [
  {
    label: "Build a feature",
    prompt: "Inspect this project and implement the highest-priority missing feature. Add tests and verify the build.",
  },
  {
    label: "Fix failing tests",
    prompt: "Run the test suite, diagnose the failures, fix their root causes, and rerun the relevant checks.",
  },
  {
    label: "Review and improve",
    prompt: "Review the codebase for one high-impact reliability issue, implement the fix, and add regression coverage.",
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function statusLabel(status: SessionStatus): string {
  switch (status) {
    case "queued":
      return "queued";
    case "running":
      return "working";
    case "completed":
      return "complete";
    case "failed":
      return "failed";
    case "cancelled":
      return "cancelled";
  }
}

function relativeTime(timestamp: string): string {
  const elapsed = Date.now() - new Date(timestamp).getTime();
  const minutes = Math.floor(elapsed / 60_000);
  if (minutes < 1) return "now";
  if (minutes < 60) return `${minutes}m`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h`;
  return `${Math.floor(hours / 24)}d`;
}

function phaseLabel(phase: AgentPhase): string {
  switch (phase) {
    case "planning":
      return "planning";
    case "researching":
      return "researching";
    case "security_scanning":
      return "security scanning";
    case "security_fixing":
      return "fixing security findings";
    case "quality_fixing":
      return "fixing bugs and warnings";
    case "executing":
      return "building";
    case "verifying":
      return "verifying";
    case "summarizing":
      return "wrapping up";
    default:
      return "idle";
  }
}

function mergeEvent(session: SessionRecord, event: AgentEvent): SessionRecord {
  if (session.events.some((candidate) => candidate.id === event.id)) return session;
  const next: SessionRecord = {
    ...session,
    events: [...session.events, event].sort((left, right) => left.id - right.id),
    updatedAt: event.at,
  };

  if (event.type === "phase") {
    next.phase = event.data.phase as AgentPhase;
    next.status = event.data.status as SessionStatus;
  } else if (event.type === "plan") {
    next.plan = event.data.plan as PlanItem[];
  } else if (event.type === "swarm" && Array.isArray(event.data.agents)) {
    next.agents = event.data.agents as SpecialistState[];
  } else if (event.type === "agent_status" && isRecord(event.data.agent)) {
    const agent = event.data.agent as unknown as SpecialistState;
    next.agents = (next.agents || []).map((current) =>
      current.id === agent.id ? agent : current,
    );
  } else if (event.type === "done") {
    next.status = event.data.status as SessionStatus;
    next.phase = "idle";
    next.summary = String(event.data.summary || "");
  } else if (event.type === "error") {
    next.status = "failed";
    next.phase = "idle";
    next.error = String(event.data.error || "Run failed.");
    if (event.data.summary) next.summary = String(event.data.summary);
  }

  return next;
}

export function App() {
  const [config, setConfig] = useState<PublicConfig | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [activeSession, setActiveSession] = useState<SessionRecord | null>(null);
  const [prompt, setPrompt] = useState("");
  const [forkSource, setForkSource] = useState<ForkSource | null>(null);
  const [liveText, setLiveText] = useState("");
  const [loadingSession, setLoadingSession] = useState(false);
  const [sending, setSending] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [connectionLost, setConnectionLost] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [settings, setSettings] = useState<AgentSettings>(() => ({
    endpoint: localStorage.getItem("forge.endpoint") || "",
    model: localStorage.getItem("forge.model") || "",
    fallbackModel: localStorage.getItem("forge.fallbackModel") || "",
    apiKey: sessionStorage.getItem("forge.apiKey") || "",
    maxAgents: (() => {
      const saved = localStorage.getItem("forge.maxAgents");
      return saved ? Math.min(60, Math.max(1, Number.parseInt(saved, 10) || 60)) : 0;
    })(),
  }));

  useEffect(() => {
    let mounted = true;
    void Promise.all([api.config(), api.sessions()])
      .then(([nextConfig, nextSessions]) => {
        if (!mounted) return;
        setConfig(nextConfig);
        setSessions(nextSessions);
        setSettings((current) => ({
          ...current,
          endpoint: current.endpoint || nextConfig.defaultEndpoint,
          model: current.model || nextConfig.defaultModel,
          fallbackModel: current.fallbackModel || nextConfig.defaultFallbackModel || "",
          maxAgents: current.maxAgents > 0 ? current.maxAgents : nextConfig.maxAgents || 60,
        }));
      })
      .catch((cause: unknown) => {
        if (mounted) setError(cause instanceof Error ? cause.message : String(cause));
      });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!activeId) {
      setActiveSession(null);
      setLiveText("");
      return;
    }

    let disposed = false;
    let source: EventSource | null = null;
    setActiveSession(null);
    setLoadingSession(true);
    setConnectionLost(false);

    void api
      .session(activeId)
      .then((session) => {
        if (disposed) return;
        setActiveSession(session);
        const partialText = session.events.reduce((current, event) => {
          if (event.type === "assistant") return "";
          if (event.type === "assistant_delta") {
            return current + String(event.data.text || "");
          }
          return current;
        }, "");
        setLiveText(TERMINAL_STATUSES.has(session.status) ? "" : partialText);
        setLoadingSession(false);
        if (TERMINAL_STATUSES.has(session.status)) return;

        const lastEventId = session.events.at(-1)?.id || 0;
        const seenEvents = new Set(session.events.map((event) => event.id));
        source = sessionEvents(
          activeId,
          lastEventId,
          (event) => {
            if (disposed) return;
            if (seenEvents.has(event.id)) return;
            seenEvents.add(event.id);
            setActiveSession((current) =>
              current?.id === activeId ? mergeEvent(current, event) : current,
            );

            if (event.type === "assistant_delta") {
              setLiveText((current) => current + String(event.data.text || ""));
            } else if (event.type === "assistant") {
              setLiveText("");
            }

            if (event.type === "phase") {
              const status = event.data.status as SessionStatus;
              const phase = event.data.phase as AgentPhase;
              setSessions((current) =>
                current.map((sessionSummary) =>
                  sessionSummary.id === activeId
                    ? { ...sessionSummary, status, phase, updatedAt: event.at }
                    : sessionSummary,
                ),
              );
            }

            if (event.type === "done" || event.type === "error") {
              source?.close();
              setConnectionLost(false);
              void api.sessions().then(setSessions).catch(() => undefined);
            }
          },
          () => {
            if (!disposed) setConnectionLost(true);
          },
          () => {
            if (!disposed) setConnectionLost(false);
          },
        );
      })
      .catch((cause: unknown) => {
        if (!disposed) {
          setLoadingSession(false);
          setError(cause instanceof Error ? cause.message : String(cause));
        }
      });

    return () => {
      disposed = true;
      source?.close();
    };
  }, [activeId]);

  useEffect(() => {
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setActiveId(null);
        setActiveSession(null);
        setForkSource(null);
        setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    const refresh = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        void api.sessions().then(setSessions).catch(() => undefined);
      }
    }, 5_000);
    return () => window.clearInterval(refresh);
  }, []);

  const saveSettings = (next: AgentSettings) => {
    setSettings(next);
    localStorage.setItem("forge.endpoint", next.endpoint);
    localStorage.setItem("forge.model", next.model);
    localStorage.setItem("forge.fallbackModel", next.fallbackModel);
    localStorage.setItem("forge.maxAgents", String(next.maxAgents));
    if (next.apiKey) sessionStorage.setItem("forge.apiKey", next.apiKey);
    else sessionStorage.removeItem("forge.apiKey");
    setSettingsOpen(false);
  };

  const createSession = async () => {
    const nextPrompt = prompt.trim();
    if (!nextPrompt || sending) return;
    setSending(true);
    setError(null);

    try {
      const session = await api.createSession({
        prompt: nextPrompt,
        endpoint: settings.endpoint || undefined,
        model: settings.model || undefined,
        fallbackModel: settings.fallbackModel || undefined,
        apiKey: settings.apiKey || undefined,
        maxAgents: settings.maxAgents || config?.maxAgents || 60,
        sourceSessionId:
          nextPrompt.toLowerCase() === "/compact"
            ? activeSession?.id || forkSource?.id
            : forkSource?.id,
      });
      setPrompt("");
      setLiveText("");
      setActiveSession(session);
      setActiveId(session.id);
      setForkSource(null);
      setSidebarOpen(false);
      setSessions(await api.sessions());
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : String(cause);
      setError(message);
      if (/api key/i.test(message)) setSettingsOpen(true);
    } finally {
      setSending(false);
    }
  };

  const cancelSession = async () => {
    if (!activeSession || TERMINAL_STATUSES.has(activeSession.status)) return;
    try {
      await api.cancel(activeSession.id);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  };

  const startNew = () => {
    setActiveId(null);
    setActiveSession(null);
    setLiveText("");
    setForkSource(null);
    setError(null);
    setSidebarOpen(false);
  };

  const forkSession = (session: SessionRecord) => {
    setForkSource({ id: session.id, title: session.title });
    setPrompt(session.prompt);
    setActiveId(null);
    setActiveSession(null);
    setLiveText("");
    setError(null);
    setSidebarOpen(false);
  };

  const isRunning = activeSession
    ? activeSession.status === "running" || activeSession.status === "queued"
    : false;

  return (
    <div className="app-shell">
      <div
        className={`mobile-scrim ${sidebarOpen ? "is-visible" : ""}`}
        onClick={() => setSidebarOpen(false)}
      />
      <Sidebar
        sessions={sessions}
        activeId={activeId}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onNew={startNew}
        onSelect={(id) => {
          setForkSource(null);
          setActiveId(id);
          setSidebarOpen(false);
        }}
      />

      <main className="main-stage">
        <Topbar
          config={config}
          session={activeSession}
          settings={settings}
          connectionLost={connectionLost}
          onOpenSidebar={() => setSidebarOpen(true)}
          onOpenSettings={() => setSettingsOpen(true)}
          onCancel={() => void cancelSession()}
        />

        {error && (
          <div className="error-banner" role="alert">
            <XCircle size={15} />
            <span>{error}</span>
            <button type="button" onClick={() => setError(null)} aria-label="Dismiss error">
              <X size={14} />
            </button>
          </div>
        )}

        {!activeId ? (
          <Welcome
            prompt={prompt}
            settings={settings}
            sending={sending}
            config={config}
            forkSource={forkSource}
            onPrompt={setPrompt}
            onSubmit={() => void createSession()}
            onSuggestion={setPrompt}
            onSettings={() => setSettingsOpen(true)}
            onCancelFork={() => setForkSource(null)}
          />
        ) : (
          <div className="session-layout">
            <section className="conversation-pane">
              <div className="conversation-scroll">
                {loadingSession || !activeSession ? (
                  <LoadingSession />
                ) : (
                    <Timeline
                      session={activeSession}
                      liveText={liveText}
                      onFork={forkSession}
                    />
                )}
              </div>
              <div className="session-composer-wrap">
                <Composer
                  value={prompt}
                  settings={settings}
                  disabled={false}
                  sending={sending}
                  compact
                  placeholder={isRunning ? "Type another task while this run continues..." : "Start another task..."}
                  onChange={setPrompt}
                  onSubmit={() => void createSession()}
                  onSettings={() => setSettingsOpen(true)}
                />
              </div>
            </section>
            {activeSession && <PlanPanel session={activeSession} config={config} />}
          </div>
        )}
      </main>

      {settingsOpen && (
        <SettingsModal
          value={settings}
          hasServerApiKey={config?.hasServerApiKey || false}
          onClose={() => setSettingsOpen(false)}
          onSave={saveSettings}
        />
      )}
    </div>
  );
}

function Sidebar(props: {
  sessions: SessionSummary[];
  activeId: string | null;
  open: boolean;
  onClose: () => void;
  onNew: () => void;
  onSelect: (id: string) => void;
}) {
  return (
    <aside className={`sidebar ${props.open ? "is-open" : ""}`}>
      <div className="brand-row">
        <button type="button" className="brand" onClick={props.onNew} aria-label="Forge home">
          <span className="brand-glyph" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
          <span>forge</span>
        </button>
        <button className="icon-button desktop-collapse" type="button" onClick={props.onClose}>
          <PanelLeftClose size={16} />
        </button>
      </div>

      <button className="new-run-button" type="button" onClick={props.onNew}>
        <Plus size={15} />
        New run
        <kbd>Ctrl K</kbd>
      </button>

      <div className="sidebar-section-label">Recent</div>
      <nav className="session-list" aria-label="Recent sessions">
        {props.sessions.length === 0 ? (
          <div className="empty-history">No runs yet.</div>
        ) : (
          props.sessions.map((session) => (
            <button
              className={`session-link ${props.activeId === session.id ? "is-active" : ""}`}
              type="button"
              key={session.id}
              onClick={() => props.onSelect(session.id)}
            >
              <span className={`session-state state-${session.status}`}>
                {session.status === "running" ? (
                  <LoaderCircle size={12} />
                ) : session.status === "queued" ? (
                  <CircleDashed size={12} />
                ) : session.status === "completed" ? (
                  <Check size={12} />
                ) : session.status === "cancelled" ? (
                  <Square size={10} />
                ) : (
                  <X size={12} />
                )}
              </span>
              <span className="session-copy">
                <strong>{session.title}</strong>
                <small>{relativeTime(session.updatedAt)}</small>
              </span>
            </button>
          ))
        )}
      </nav>

      <div className="sidebar-footer">
        <span className="local-indicator"><i /> rust swarm</span>
        <span>v0.2</span>
      </div>
    </aside>
  );
}

function Topbar(props: {
  config: PublicConfig | null;
  session: SessionRecord | null;
  settings: AgentSettings;
  connectionLost: boolean;
  onOpenSidebar: () => void;
  onOpenSettings: () => void;
  onCancel: () => void;
}) {
  const running = props.session?.status === "running" || props.session?.status === "queued";
  return (
    <header className="topbar">
      <div className="workspace-crumb">
        <button className="icon-button mobile-menu" type="button" onClick={props.onOpenSidebar}>
          <Menu size={17} />
        </button>
        <FolderOpen size={14} />
        <span>{props.config?.workspaceName || "workspace"}</span>
        {props.session && (
          <>
            <span className="crumb-separator">/</span>
            <span className={`run-status status-${props.session.status}`}>
              {running && <LoaderCircle size={12} />}
              {statusLabel(props.session.status)}
            </span>
          </>
        )}
        {props.connectionLost && <span className="reconnect-pill">reconnecting</span>}
      </div>
      <div className="topbar-actions">
        {running && (
          <button className="stop-button" type="button" onClick={props.onCancel}>
            <Square size={10} fill="currentColor" /> stop
          </button>
        )}
        {props.session && (
          <span className="swarm-count"><Users size={12} /> {props.session.agents?.length || 0}</span>
        )}
        <button className="model-button" type="button" onClick={props.onOpenSettings}>
          <Cpu size={13} />
          <span>{props.settings.model || "select model"}</span>
          <ChevronDown size={12} />
        </button>
        <button className="icon-button" type="button" onClick={props.onOpenSettings} aria-label="Settings">
          <SettingsIcon size={16} />
        </button>
      </div>
    </header>
  );
}

function Welcome(props: {
  prompt: string;
  settings: AgentSettings;
  sending: boolean;
  config: PublicConfig | null;
  forkSource: ForkSource | null;
  onPrompt: (value: string) => void;
  onSubmit: () => void;
  onSuggestion: (value: string) => void;
  onSettings: () => void;
  onCancelFork: () => void;
}) {
  return (
    <section className="welcome-screen">
      <div className="welcome-grid" aria-hidden="true" />
      <div className="welcome-content">
        <div className="hero-mark" aria-hidden="true">
          <span>F</span>
          <i />
        </div>
        <p className="eyebrow">RUST MULTI-AGENT CODING SESSION</p>
        <h1>What should we change?</h1>
        <p className="welcome-subtitle">
          DuckDuckGo research. Up to 60 specialists. Real edits. Verified code.
        </p>

        {props.forkSource && (
          <div className="fork-banner">
            <GitFork size={13} />
            <span>
              Forked from <strong>{props.forkSource.title}</strong>
            </span>
            <button type="button" onClick={props.onCancelFork} aria-label="Remove fork source">
              <X size={13} />
            </button>
          </div>
        )}

        <Composer
          value={props.prompt}
          settings={props.settings}
          sending={props.sending}
          disabled={false}
          placeholder={`Ask Forge to work in ${props.config?.workspaceName || "your workspace"}...`}
          onChange={props.onPrompt}
          onSubmit={props.onSubmit}
          onSettings={props.onSettings}
        />

        <div className="suggestion-row">
          {suggestions.map((suggestion) => (
            <button
              type="button"
              key={suggestion.label}
              onClick={() => props.onSuggestion(suggestion.prompt)}
            >
              <span>{suggestion.label}</span>
              <ArrowUp size={12} />
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}

function Composer(props: {
  value: string;
  settings: AgentSettings;
  sending: boolean;
  disabled: boolean;
  compact?: boolean;
  placeholder: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onSettings: () => void;
}) {
  const textarea = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const element = textarea.current;
    if (!element) return;
    element.style.height = "0px";
    element.style.height = `${Math.min(element.scrollHeight, props.compact ? 130 : 190)}px`;
  }, [props.value, props.compact]);

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      props.onSubmit();
    }
  };

  return (
    <div className={`composer ${props.compact ? "is-compact" : ""} ${props.disabled ? "is-disabled" : ""}`}>
      <textarea
        ref={textarea}
        rows={1}
        value={props.value}
        disabled={props.disabled}
        placeholder={props.placeholder}
        onChange={(event) => props.onChange(event.target.value)}
        onKeyDown={onKeyDown}
        aria-label="Coding task"
      />
      {props.value.trimStart().startsWith("/") && (
        <div className="command-menu">
          {slashCommands
            .filter(({ command }) =>
              command.startsWith(props.value.trim().toLowerCase()) ||
              props.value.trim() === "/",
            )
            .map(({ command, description }) => (
              <button
                type="button"
                key={command}
                onClick={() =>
                  props.onChange(
                    command === "/compact" || command === "/compact codespace"
                      ? command
                      : `${command} `,
                  )
                }
              >
                <code>{command}</code>
                <span>{description}</span>
              </button>
            ))}
        </div>
      )}
      <div className="composer-footer">
        <button className="composer-model" type="button" onClick={props.onSettings} disabled={props.disabled}>
          <Bot size={13} />
          <span>{props.settings.model || "model"}</span>
          <ChevronDown size={11} />
        </button>
        <span className="agent-limit-chip"><Users size={11} /> up to {props.settings.maxAgents || 60}</span>
        <span className="composer-hint">Enter to run <b>Shift Enter</b> for newline</span>
        <button
          className="send-button"
          type="button"
          disabled={!props.value.trim() || props.sending || props.disabled}
          onClick={props.onSubmit}
          aria-label="Run agent"
        >
          {props.sending ? <LoaderCircle size={15} /> : <ArrowUp size={16} />}
        </button>
      </div>
    </div>
  );
}

function LoadingSession() {
  return (
    <div className="loading-session">
      <div />
      <div />
      <div />
    </div>
  );
}

async function copyText(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.select();
  document.execCommand("copy");
  textarea.remove();
}

function UserRequest({
  session,
  onFork,
}: {
  session: SessionRecord;
  onFork: (session: SessionRecord) => void;
}) {
  const [copied, setCopied] = useState(false);

  const copyPrompt = async () => {
    try {
      await copyText(session.prompt);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1_500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="user-request">
      <div className="timeline-avatar">YOU</div>
      <div className="request-content">
        <span className="message-meta">Request</span>
        <p>{session.prompt}</p>
        <div className="request-actions">
          <button type="button" onClick={() => void copyPrompt()} title="Copy prompt">
            {copied ? <Check size={12} /> : <Copy size={12} />}
            {copied ? "Copied" : "Copy"}
          </button>
          <button type="button" onClick={() => onFork(session)} title="Fork from this prompt">
            <GitFork size={12} />
            Fork
          </button>
        </div>
      </div>
    </div>
  );
}

function Timeline({
  session,
  liveText,
  onFork,
}: {
  session: SessionRecord;
  liveText: string;
  onFork: (session: SessionRecord) => void;
}) {
  const end = useRef<HTMLDivElement>(null);
  const followOutput = useRef(true);
  const results = new Map<string, AgentEvent>();
  const outputs = new Map<string, string>();
  const directRun = session.events.some(
    (event) => event.type === "notice" && event.data.kind === "direct",
  );
  const noPlan = directRun || session.events.some(
    (event) => event.type === "notice" && event.data.kind === "no_plan",
  );

  for (const event of session.events) {
    const callId = String(event.data.callId || "");
    if (event.type === "tool_result") results.set(callId, event);
    if (event.type === "tool_output") {
      outputs.set(callId, `${outputs.get(callId) || ""}${String(event.data.text || "")}`);
    }
  }

  useEffect(() => {
    const container = end.current?.closest(".conversation-scroll");
    if (!(container instanceof HTMLElement)) return;
    container.scrollTop = container.scrollHeight;
    followOutput.current = true;
    const updateFollowState = () => {
      followOutput.current =
        container.scrollHeight - container.scrollTop - container.clientHeight < 120;
    };
    container.addEventListener("scroll", updateFollowState, { passive: true });
    return () => container.removeEventListener("scroll", updateFollowState);
  }, []);

  useEffect(() => {
    if (followOutput.current) end.current?.scrollIntoView({ block: "end" });
  }, [session.events.length, liveText]);

  return (
    <div className="timeline">
      <UserRequest session={session} onFork={onFork} />

      <div className="mobile-plan">
        {noPlan ? (
          <div className="plan-empty"><Check size={12} /> No implementation plan needed.</div>
        ) : (
          <PlanSteps plan={session.plan} />
        )}
        <AgentSwarm agents={session.agents || []} maxAgents={session.maxAgents || 60} direct={directRun} />
      </div>

      {session.events.map((event) => {
        if (event.type === "phase") {
          return <PhaseDivider key={event.id} event={event} />;
        }
        if (event.type === "assistant") {
          return (
            <MarkdownMessage key={event.id} icon={<Bot size={14} />} label="Forge">
              {String(event.data.text || "")}
            </MarkdownMessage>
          );
        }
        if (event.type === "tool_start") {
          const callId = String(event.data.callId || "");
          return (
            <ToolCard
              key={event.id}
              event={event}
              result={results.get(callId)}
              output={outputs.get(callId) || ""}
            />
          );
        }
        if (event.type === "notice") {
          return <Notice key={event.id} event={event} />;
        }
        if (event.type === "agent_status") {
          return <SpecialistEvent key={event.id} event={event} />;
        }
        if (event.type === "agent_activity") {
          return <SpecialistActivity key={event.id} event={event} />;
        }
        if (event.type === "done") {
          return (
            <ResultCard key={event.id} status={String(event.data.status)}>
              {String(event.data.summary || "Run complete.")}
            </ResultCard>
          );
        }
        if (event.type === "error") {
          return (
            <ResultCard key={event.id} status="failed">
              {String(event.data.summary || event.data.error || "Run failed.")}
            </ResultCard>
          );
        }
        return null;
      })}

      {liveText && (
        <MarkdownMessage icon={<Bot size={14} />} label="Forge" live>
          {liveText}
        </MarkdownMessage>
      )}

      {(session.status === "running" || session.status === "queued") && !liveText && (
        <div className="thinking-line">
          <span />
          <span />
          <span />
          <small>{phaseLabel(session.phase)}</small>
        </div>
      )}
      <div ref={end} />
    </div>
  );
}

function PhaseDivider({ event }: { event: AgentEvent }) {
  const phase = event.data.phase as AgentPhase;
  const icons: Record<AgentPhase, ReactNode> = {
    idle: <Circle size={12} />,
    planning: <CircleDashed size={13} />,
    researching: <Globe2 size={13} />,
    security_scanning: <FileSearch size={13} />,
    security_fixing: <Wrench size={13} />,
    quality_fixing: <Code2 size={13} />,
    executing: <Code2 size={13} />,
    verifying: <TerminalSquare size={13} />,
    summarizing: <CheckCircle2 size={13} />,
  };
  return (
    <div className="phase-divider">
      <span>{icons[phase]}</span>
      <strong>{String(event.data.label || phaseLabel(phase))}</strong>
      <i />
      <time>{new Date(event.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</time>
    </div>
  );
}

function MarkdownMessage(props: {
  icon: ReactNode;
  label: string;
  live?: boolean;
  children: string;
}) {
  return (
    <article className={`assistant-message ${props.live ? "is-live" : ""}`}>
      <div className="message-heading">
        <span>{props.icon}</span>
        <strong>{props.label}</strong>
        {props.live && <i className="live-caret" />}
      </div>
      <div className="markdown-body">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{props.children}</ReactMarkdown>
      </div>
    </article>
  );
}

function toolTitle(name: string, args: Record<string, unknown>): string {
  switch (name) {
    case "list_files":
      return `List ${String(args.path || "workspace")}`;
    case "list_host_directory":
      return `List host directory ${String(args.path || "")}`;
    case "read_file":
      return `Read ${String(args.path || "file")}`;
    case "search_files":
      return `Search for "${String(args.query || "")}"`;
    case "web_search":
      return `DuckDuckGo: "${String(args.query || "")}"`;
    case "web_fetch":
      return `Fetch ${String(args.url || "page")}`;
    case "write_file":
      return `Write ${String(args.path || "file")}`;
    case "edit_file":
      return `Edit ${String(args.path || "file")}`;
    case "delete_file":
      return `Delete ${String(args.path || "file")}`;
    case "run_command":
      return String(args.command || "Run command");
    case "strix_scan":
      return "Strix security scan";
    case "update_plan":
      return "Update plan";
    default:
      return name.replaceAll("_", " ");
  }
}

function toolIcon(name: string): ReactNode {
  if (name === "read_file" || name === "write_file" || name === "edit_file") return <FileCode2 size={14} />;
  if (name === "search_files" || name === "list_files" || name === "list_host_directory") return <FileSearch size={14} />;
  if (name === "web_search" || name === "web_fetch") return <Globe2 size={14} />;
  if (name === "run_command") return <TerminalSquare size={14} />;
  if (name === "strix_scan") return <FileSearch size={14} />;
  return <Wrench size={14} />;
}

function ToolCard(props: { event: AgentEvent; result?: AgentEvent; output: string }) {
  const name = String(props.event.data.name || "tool");
  const args = isRecord(props.event.data.arguments) ? props.event.data.arguments : {};
  const ok = props.result?.data.ok === true;
  const failed = props.result?.data.ok === false;
  const automatic = props.event.data.automatic === true;
  const resultOutput = props.result ? String(props.result.data.output || "") : props.output;
  const [open, setOpen] = useState(!props.result || failed);

  return (
    <details
      className={`tool-card ${failed ? "is-failed" : ""}`}
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>
        <span className="tool-icon">{toolIcon(name)}</span>
        <span className="tool-title">{toolTitle(name, args)}</span>
        {automatic && <span className="auto-badge">AUTO</span>}
        <span className={`tool-state ${props.result ? (ok ? "ok" : "bad") : "running"}`}>
          {!props.result ? <LoaderCircle size={13} /> : ok ? <Check size={13} /> : <X size={13} />}
        </span>
        <ChevronDown className="tool-chevron" size={14} />
      </summary>
      <div className="tool-detail">
        {name !== "run_command" && Object.keys(args).length > 0 && (
          <pre className="tool-arguments">{JSON.stringify(args, null, 2)}</pre>
        )}
        {resultOutput && <pre className="tool-output">{resultOutput}</pre>}
      </div>
    </details>
  );
}

function Notice({ event }: { event: AgentEvent }) {
  const kind = String(event.data.kind || "notice");
  return (
    <div className={`notice notice-${kind}`}>
      <span>{kind === "repair" ? <Wrench size={13} /> : <CircleDashed size={13} />}</span>
      {String(event.data.message || "")}
    </div>
  );
}

function ResultCard({ status, children }: { status: string; children: string }) {
  const failed = status === "failed";
  return (
    <article className={`result-card ${failed ? "is-failed" : ""}`}>
      <header>
        {failed ? <XCircle size={15} /> : <CheckCircle2 size={15} />}
        <strong>{failed ? "Run finished with errors" : status === "cancelled" ? "Run cancelled" : "Run complete"}</strong>
      </header>
      <div className="markdown-body">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{children}</ReactMarkdown>
      </div>
    </article>
  );
}

function SpecialistEvent({ event }: { event: AgentEvent }) {
  if (!isRecord(event.data.agent)) return null;
  const agent = event.data.agent as unknown as SpecialistState;
  return (
    <div className={`specialist-event specialist-${agent.status}`}>
      <span className="specialist-event-icon">
        {agent.status === "running" ? <LoaderCircle size={12} /> : agent.status === "completed" ? <Check size={12} /> : agent.status === "cancelled" ? <Square size={10} /> : <X size={12} />}
      </span>
      <strong>{agent.name}</strong>
      <span>{agent.role.replaceAll("_", " ")}</span>
      <small>{agent.status}</small>
    </div>
  );
}

function SpecialistActivity({ event }: { event: AgentEvent }) {
  return (
    <div className="specialist-activity">
      <Globe2 size={11} />
      <strong>{String(event.data.name || "Specialist")}</strong>
      <span>{String(event.data.activity || "researching")}</span>
    </div>
  );
}

function PlanPanel({ session, config }: { session: SessionRecord; config: PublicConfig | null }) {
  const toolCount = session.events.filter((event) => event.type === "tool_start").length;
  const agents = session.agents || [];
  const directRun = session.events.some(
    (event) => event.type === "notice" && event.data.kind === "direct",
  );
  const noPlan = directRun || session.events.some(
    (event) => event.type === "notice" && event.data.kind === "no_plan",
  );
  return (
    <aside className="plan-panel">
      <div className="plan-panel-heading">
        <span>RUN PLAN</span>
        <small>{session.plan.filter((step) => step.status === "completed").length}/{session.plan.length}</small>
      </div>
      {noPlan ? (
        <div className="plan-empty"><Check size={12} /> No implementation plan needed.</div>
      ) : (
        <PlanSteps plan={session.plan} />
      )}
      <AgentSwarm agents={agents} maxAgents={session.maxAgents || 60} direct={directRun} />
      <div className="run-facts">
        <div>
          <span>workspace</span>
          <strong>{config?.workspaceName || "workspace"}</strong>
        </div>
        <div>
          <span>model</span>
          <strong title={session.model}>{session.model}</strong>
        </div>
        {session.fallbackModel && (
          <div>
            <span>fallback</span>
            <strong title={session.fallbackModel}>{session.fallbackModel}</strong>
          </div>
        )}
        <div>
          <span>tool calls</span>
          <strong>{toolCount}</strong>
        </div>
        <div>
          <span>agent pool</span>
          <strong>{agents.length} / {session.maxAgents || 60}</strong>
        </div>
        <div>
          <span>backend</span>
          <strong>{config?.backend || "rust"}</strong>
        </div>
        <div>
          <span>security</span>
          <strong>{config?.strixAvailable ? `Strix ${config.strixVersion}` : "Strix unavailable"}</strong>
        </div>
      </div>
      <div className="safety-note">
        <KeyRound size={13} />
        <span>Writes are restricted to the configured workspace.</span>
      </div>
    </aside>
  );
}

function AgentSwarm({ agents, maxAgents, direct = false }: { agents: SpecialistState[]; maxAgents: number; direct?: boolean }) {
  const running = agents.filter((agent) => agent.status === "running").length;
  const complete = agents.filter((agent) => agent.status === "completed").length;
  return (
    <section className="agent-swarm">
      <header>
        <span><Users size={12} /> SPECIALISTS</span>
        <small>{running ? `${running} active` : `${complete}/${agents.length || 0}`} | cap {maxAgents}</small>
      </header>
      {agents.length === 0 ? (
        <div className="swarm-empty">{direct ? "No specialist agents selected." : "Roster is being designed..."}</div>
      ) : (
        <div className="swarm-agents">
          {agents.map((agent) => (
            <div className={`swarm-agent swarm-${agent.status}`} key={agent.id} title={agent.mission}>
              <span>{agent.status === "running" ? <LoaderCircle size={11} /> : agent.status === "completed" ? <Check size={11} /> : agent.status === "failed" ? <X size={11} /> : agent.status === "cancelled" ? <Square size={9} /> : <Circle size={9} />}</span>
              <div>
                <strong>{agent.name}</strong>
                <small>{agent.role.replaceAll("_", " ")}</small>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function PlanSteps({ plan }: { plan: PlanItem[] }) {
  if (plan.length === 0) {
    return <div className="plan-empty"><LoaderCircle size={13} /> Waiting for plan...</div>;
  }
  return (
    <ol className="plan-list">
      {plan.map((step) => (
        <li key={step.id} className={`plan-${step.status}`}>
          <span>
            {step.status === "completed" ? (
              <Check size={12} />
            ) : step.status === "in_progress" ? (
              <LoaderCircle size={12} />
            ) : (
              <Circle size={10} />
            )}
          </span>
          <p>{step.content}</p>
        </li>
      ))}
    </ol>
  );
}

function SettingsModal(props: {
  value: AgentSettings;
  hasServerApiKey: boolean;
  onClose: () => void;
  onSave: (value: AgentSettings) => void;
}) {
  const [draft, setDraft] = useState(props.value);
  const [showKey, setShowKey] = useState(false);

  const applyPreset = (preset: "nvidia" | "openai" | "openrouter" | "ollama") => {
    if (preset === "nvidia") {
      setDraft((current) => ({
        ...current,
        endpoint: "https://integrate.api.nvidia.com/v1",
        model: "z-ai/glm-5.2",
        fallbackModel: "nvidia/nemotron-3-ultra-550b-a55b",
      }));
    } else if (preset === "openai") {
      setDraft((current) => ({ ...current, endpoint: "https://api.openai.com/v1", model: "gpt-4.1", fallbackModel: "" }));
    } else if (preset === "openrouter") {
      setDraft((current) => ({
        ...current,
        endpoint: "https://openrouter.ai/api/v1",
        model: "anthropic/claude-sonnet-4",
        fallbackModel: "",
      }));
    } else {
      setDraft((current) => ({
        ...current,
        endpoint: "http://localhost:11434/v1",
        model: "qwen2.5-coder:14b",
        fallbackModel: "",
        apiKey: "",
      }));
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    props.onSave({
      endpoint: draft.endpoint.trim(),
      model: draft.model.trim(),
      fallbackModel: draft.fallbackModel.trim(),
      apiKey: draft.apiKey.trim(),
      maxAgents: Math.min(60, Math.max(1, Math.round(draft.maxAgents || 60))),
    });
  };

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={props.onClose}>
      <form className="settings-modal" onSubmit={submit} onMouseDown={(event) => event.stopPropagation()}>
        <header>
          <div>
            <span className="modal-kicker">MODEL CONNECTION</span>
            <h2>Agent settings</h2>
          </div>
          <button className="icon-button" type="button" onClick={props.onClose} aria-label="Close settings">
            <X size={17} />
          </button>
        </header>

        <div className="provider-presets">
          <button type="button" onClick={() => applyPreset("nvidia")}>NVIDIA</button>
          <button type="button" onClick={() => applyPreset("openai")}>OpenAI</button>
          <button type="button" onClick={() => applyPreset("openrouter")}>OpenRouter</button>
          <button type="button" onClick={() => applyPreset("ollama")}>Ollama</button>
        </div>

        <label>
          <span>OpenAI-compatible endpoint</span>
          <input
            type="url"
            required
            value={draft.endpoint}
            onChange={(event) => setDraft({ ...draft, endpoint: event.target.value })}
            placeholder="https://api.openai.com/v1"
          />
        </label>
        <label>
          <span>Model ID</span>
          <input
            required
            value={draft.model}
            onChange={(event) => setDraft({ ...draft, model: event.target.value })}
            placeholder="gpt-4.1"
          />
        </label>
        <label>
          <span>Fallback model ID <em>used if primary fails</em></span>
          <input
            value={draft.fallbackModel}
            onChange={(event) => setDraft({ ...draft, fallbackModel: event.target.value })}
            placeholder="nvidia/nemotron-3-ultra-550b-a55b"
          />
        </label>
        <label>
          <span>API key {props.hasServerApiKey && <em>server key available</em>}</span>
          <div className="secret-input">
            <input
              type={showKey ? "text" : "password"}
              value={draft.apiKey}
              onChange={(event) => setDraft({ ...draft, apiKey: event.target.value })}
              placeholder={props.hasServerApiKey ? "Using server environment key" : "Required for hosted providers"}
              autoComplete="off"
            />
            <button type="button" onClick={() => setShowKey((current) => !current)} aria-label="Toggle key visibility">
              {showKey ? <EyeOff size={15} /> : <Eye size={15} />}
            </button>
          </div>
        </label>
        <label>
          <span>Maximum specialist agents <em>hard cap: 60</em></span>
          <input
            type="number"
            min={1}
            max={60}
            value={draft.maxAgents || 60}
            onChange={(event) => setDraft({ ...draft, maxAgents: Number(event.target.value) })}
          />
        </label>

        <div className="settings-security">
          <Globe2 size={14} />
          <p>Research agents send task-derived search queries to DuckDuckGo. API keys remain tab-scoped and are never written to run history.</p>
        </div>

        <footer>
          <button type="button" className="secondary-button" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary-button">Save connection</button>
        </footer>
      </form>
    </div>
  );
}
