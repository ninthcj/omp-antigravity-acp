# omp-antigravity-acp

[中文文档](./README.zh-CN.md)

Standalone [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) provider extension that talks directly to local `agy acp` over stdio JSON-RPC + loopback MCP tool bridging.

## Why

- **Zero dependency on OMP's built-in `antigravity-cli` provider** — keeps working even if OMP retires or removes its bundled Antigravity integration.
- **Native external login** — does not force `--gemini-dir` isolation or `/login`; directly uses your local `agy` login state (including external switchers like Cockpit Tools).
- **Privacy-wrapper friendly** — respects `PI_AGY_PATH` (e.g. a local launcher that blocks `--remote-control` and adds `--disable-telemetry`).
- **Automatic model discovery** — runs `agy models` dynamically and merges effort suffixes (`-low` / `-medium` / `-high` / `-xhigh`) into canonical OMP effort models.
- **Finish the current step before rotation** — after outstanding work is recorded and the old ACP processes have exited, the plugin launches `agy acp` directly. Each replacement must negotiate `initialize` or be closed and reaped. Only then is the main agent asked to review; OMP may start a missing transport on demand.
- **Clean system prompt & strict isolation** — main chat uses a minimal custom agent (`excludeDefaultComponents: true`, `tools: []`) so OMP owns the full system prompt and toolset; optional native `agy` capabilities (`search_web`, `generate_image`) run in dedicated single-tool isolated agents without exposing `agy` shell/file/browser/subagent tools to chat.
- **Model-only by default** — chat, vision input, OMP tools, and pooled subagent sessions work without the Antigravity quota, search, or image-generation hooks.

## Prerequisites

- [Oh My Pi (OMP)](https://omp.sh)
- Local `agy` CLI signed in (`agy --version`, `agy models`)

## Install

Clone and symlink into OMP's extensions directory:

```bash
git clone https://github.com/ninthcj/omp-antigravity-acp.git ~/Project/omp-antigravity-acp
ln -sfn ~/Project/omp-antigravity-acp ~/.omp/agent/extensions/antigravity-acp
```

Optional — point to a custom local `agy` binary/wrapper:

```bash
export PI_AGY_PATH=/path/to/your/agy
```

Verify model discovery:

```bash
omp models antigravity-acp --json
```

Run with any discovered model:

```bash
omp --model antigravity-acp/gemini-4-neon
```

### Important: Recommended OMP Edit Configuration (`sloppy` + `streamingAbort: false`)

Empirical testing and session-log audits on `antigravity-acp` established two critical OMP settings:

1. **Scope `sloppy` by provider (`"antigravity-acp/"`) instead of by individual model name**:
   - OMP's default `hashline` edit schema triggers Google Antigravity false `429 RESOURCE_EXHAUSTED` / hangs — this is an Antigravity backend restriction, not a model-family issue.
   - `apply_patch` passes Google's WAF, but forces verbatim old-line recitation across every hunk, resulting in high failure rates on multi-hunk / long-line / large-block edits (~24.4% on `gemini-4-neon`, ~47.7% on `gemini-4-hydrogen`).
   - OMP's native `sloppy` mode passes Google's WAF cleanly while avoiding old-body recitation (`*** Replace Block: <opener>` rewrites whole blocks without repeating old lines; `*** Find` / `*** Replace` / `*** Insert After` matches short unique substrings).
   - Because OMP matches `edit.modelVariants` keys as case-insensitive substrings against `<provider>/<modelId>`, a single `"antigravity-acp/"` entry covers every model routed through this provider (Gemini, Claude, and future models) while keeping `hashline` untouched for all other providers.
2. **Set `edit.streamingAbort: false`**:
   - `agy` delivers complete MCP `tools/call` arguments in one shot rather than streaming tokens incrementally.
   - With `streamingAbort: true`, OMP's asynchronous preview pass finishes *after* the `edit` tool has already executed and returned `isError: true`, causing a race condition that aborts the **next** live turn (`content=[]`), kills the warm `agy` process, invalidates server-side cache, and forces a full `fresh` cold-replay.

Recommended `~/.omp/agent/config.yml`:

```yaml
edit:
  streamingAbort: false
  modelVariants:
    "antigravity-acp/": sloppy
```

### Optional Native Capabilities (`usage`, `webSearch`, `generateImage`)

Start OMP normally for model-only mode. Run `PI_AGY_MODE=full omp` to enable the three hooks below. Start a new OMP process after changing the environment. This switch only affects this provider; OMP's other providers and model roles are unchanged. If upgrading from an older version, a cached `agy-image` listing can remain until the next catalog refresh (`omp models refresh`).

- **Quota (`/usage` & status bar)**: Automatically fetches Gemini and Claude/GPT 5-hour & weekly remaining quotas from `agy usage --json` (zero tokens consumed).
- **Web Search (Google Vertex Grounding)**: Opt in via `modelRoles.web` (e.g. `antigravity-acp/gemini-4-hydrogen` or `web/hosted` during an `antigravity-acp` session). Runs in an isolated `search_web`-only agent and automatically unwraps `vertexaisearch.cloud.google.com/grounding-api-redirect/...` links to canonical URLs.
- **Image Generation (`antigravity-acp/agy-image`)**: Registered as a dedicated `kind: "image"` model (never shown in chat model pickers). Opt in via `modelRoles.image: antigravity-acp/agy-image` or per-call `model: "antigravity-acp/agy-image"`. Runs in an isolated `generate_image`-only agent (supporting reference input images via `ImagePaths`) and cleans up temporary brain artifacts after reading.

## Architecture

- `index.ts` — registers the `antigravity-acp` provider (`streamSimple`, `usage`, `rules`, `webSearch`, `generateImage`, dynamic discovery) via OMP's public `pi.registerProvider` API.
- `src/models.ts` — parses `agy models` output, groups effort-suffixed entries, and declares `PROVIDER_RULES`.
- `src/acp-client.ts` — zero-dependency stdio NDJSON JSON-RPC 2.0 client for `agy acp`.
- `src/mcp-bridge.ts` — loopback Streamable HTTP MCP server (with token auth and SSE progress keepalives) that parks tool calls across OMP turns.
- `src/reconcile.ts` — conversation reconciliation, pruning/read-supersede-resilient `session/resume` matching, and bounded `USER_INPUT` `<conversation-checkpoint>` cold replay (keeping untrusted history out of `systemPrompt`).
- `src/host.ts` — warm ACP session lifecycle (`AGY_CLI_MODEL_API_MAX_RETRIES=0` so OMP owns retries without silent stalls), tool-call parking/resuming, usage/thinking/text streaming.
- `src/usage.ts` — OMP `UsageProvider` backed by `agy usage --json`.
- `src/isolated-agent.ts` — shared warm-reused, session-isolated `agy acp` runner for single-tool native capability agents.
- `src/web-search.ts` — OMP `webSearch` hook using isolated `search_web` agent with structured extraction and Vertex grounding redirect unwrapping.
- `src/image-gen.ts` — OMP `generateImage` hook and `antigravity-acp/agy-image` catalog entry using isolated `generate_image` agent with brain-directory artifact discovery and cleanup.
- `src/account-switch.ts` — event-driven watcher for external account switches.

## Tests

```bash
bun test
```

## License

MIT
