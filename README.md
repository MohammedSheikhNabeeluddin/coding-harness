# Forge

Forge is an independent OpenCode-style coding system with a Rust agent engine and React interface. It does not import, invoke, or depend on OpenCode.

## Agent workflow

Greetings and casual messages receive one direct model response without launching specialists, research, plans, or workspace tools. Substantive requests use this bounded state machine:

1. Inspect the workspace and ask the coordinator model whether specialist investigation adds value.
2. Select zero or more task-specific roles and run only those specialists through a global pool capped at 60 agents.
3. Use a web-research specialist and DuckDuckGo only when current external evidence is relevant.
4. Let repository, architecture, test, security, dependency, performance, UX, or documentation specialists investigate as needed.
5. Let the orchestrator decide whether a separate implementation plan is useful; straightforward work executes directly.
6. When needed, synthesize reports into a plan, then give one coordinator exclusive mutation access.
7. Detect and execute the project's test, check, or build command.
8. Return failures to the coordinator for up to three repair and verification passes.
9. Persist and stream the run, plans, agents, tools, and final result through SSE.

The roster is adaptive. The orchestrator may choose no specialists, a single focused role, or a broader swarm. It can change roles and count for each use case, up to the configurable hard limit of 60.

## Slash commands

- `/research <topic>`: launches only three web-research specialists and returns a sourced report.
- `/plan <task>`: launches repository, architecture, and verification planners; returns a plan without editing files.
- `/test [scope]`: runs the official pinned Strix penetration-testing backend against an isolated workspace snapshot, repairs validated security findings, then launches testing/debugging agents to fix bugs, errors, warnings, broken logic, and regressions before final verification.
- `/coding <task>`: launches exactly 60 predefined specialists, then plans, implements, and verifies the task.
- `/compact`: compacts the active conversation into a reusable handoff summary.
- `/compact codespace`: inspects README, files, folders, architecture, dependencies, tests, and runtime flow; returns a human/AI-readable codebase handoff without editing files.

Slash commands bypass adaptive role selection. Only the agents assigned to that command are launched.

### Strix security backend

Forge invokes upstream Strix `v1.5.3` as its supported headless CLI with the official Kali Docker sandbox. Install the checksum-pinned binary on Windows with:

```powershell
npm run install:strix
```

The installer also pre-pulls the checksum-pinned Kali sandbox image; this image is large and its first download can take several minutes. `/test` is intentionally constrained to a disposable snapshot of `AGENT_WORKSPACE`; it does not implicitly attack URLs or external hosts. Strix telemetry and update checks are disabled. Reports are retained under `.forge/strix/<session>/strix_runs/` as Markdown, JSON, and SARIF, while the snapshot protects the selected source from scanner-side edits. Docker Desktop must be running Linux containers. Use staging and explicit authorization before extending the integration to live targets.

## Requirements

- Rust 1.88 or newer
- Node.js 20 or newer
- An OpenAI-compatible model supporting streaming Chat Completions and function tools

## Development

```powershell
npm install
Copy-Item .env.example .env
npm run dev
```

Open `http://localhost:5173`. The Rust API listens on `http://127.0.0.1:4096`.

Add an API key in Settings or set it in `.env`. Files are changed only under `AGENT_WORKSPACE`, which defaults to `./workspace`.

## Configuration

```env
LLM_API_KEY=your-provider-key
OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1
OPENAI_MODEL=z-ai/glm-5.2
FALLBACK_MODEL=nvidia/nemotron-3-ultra-550b-a55b
AGENT_WORKSPACE=./workspace
MAX_AGENTS=60
HOST=127.0.0.1
PORT=4096
```

The settings dialog includes NVIDIA, OpenAI, OpenRouter, and Ollama presets. Every model call retries with `FALLBACK_MODEL` when the primary model fails. A server API key is only sent to the configured provider origin; custom hosted endpoints require their own browser-provided key. Browser keys remain in tab-scoped session storage and are never written to history.

## Production

```powershell
npm run build
npm start
```

Open `http://127.0.0.1:4096`.

## Rust layout

- `backend/agent.rs`: roster, specialist, execution, verification, repair, and summary loops
- `backend/api.rs`: Axum REST API, SSE replay, cancellation, static UI serving, and endpoint policy
- `backend/llm.rs`: OpenAI-compatible completion, streaming, and fragmented tool-call assembly
- `backend/store.rs`: persisted session state, monotonic events, replay, and crash recovery
- `backend/tools.rs`: workspace tools, command policy, verification detection, and mutation locking
- `backend/web.rs`: DuckDuckGo search, result parsing, and guarded public-page fetching

## Safety boundary

- Specialists are read-only and cannot spawn more agents.
- Only one coordinator can mutate the shared workspace at a time.
- Paths reject absolute locations, parent traversal, and symlink escapes.
- `list_host_directory` is an explicit read-only exception for listing absolute host folders such as `D:\`; it cannot read file contents or mutate host paths.
- Commands are parsed into program and arguments without a shell.
- Shell chaining, destructive commands, and `opencode` invocation are blocked.
- Model-provider credentials are removed from child-process environments.
- Web fetching rejects credentials, nonstandard ports, local/private IPs, unsafe redirects, unsupported content, and oversized responses.
- Web content is treated as untrusted evidence and never grants tool permissions.
- Sessions are stored under `.forge/` without API keys.

Research agents send task-derived queries to DuckDuckGo. Do not include secrets in prompts when online research is enabled.

The command allowlist is a guardrail, not an operating-system sandbox. Package scripts and compilers execute repository code. Use a disposable workspace or container for untrusted projects.

## Verification

```powershell
npm test
npm run check
npm run build
npm audit
```
