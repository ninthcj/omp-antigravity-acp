# omp-antigravity-acp

[中文文档](./README.zh-CN.md)

Standalone [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) provider extension that talks directly to local `agy acp` over stdio JSON-RPC + loopback MCP tool bridging.

## Why

- **Zero dependency on OMP's built-in `antigravity-cli` provider** — keeps working even if OMP retires or removes its bundled Antigravity integration.
- **Native external login** — does not force `--gemini-dir` isolation or `/login`; directly uses your local `agy` login state (including external switchers like Cockpit Tools).
- **Privacy-wrapper friendly** — respects `PI_AGY_PATH` (e.g. a local launcher that blocks `--remote-control` and adds `--disable-telemetry`).
- **Automatic model discovery** — runs `agy models` dynamically and merges effort suffixes (`-low` / `-medium` / `-high` / `-xhigh`) into canonical OMP effort models.
- **Finish the current step before rotation** — after outstanding work is recorded and the old ACP processes have exited, the plugin launches `agy acp` directly. Each replacement must negotiate `initialize` or be closed and reaped. Only then is the main agent asked to review; OMP may start a missing transport on demand.
- **Prompt and tool isolation** — main chat uses a minimal agent (`tools: []`, `inheritCustomizations: false`, `excludeDefaultComponents: true`) with OMP tools over MCP. `systemPrompt.append` adds OMP instructions; it does not replace agy's internal instructions. Optional search and image generation use separate single-tool agents.
- **Negotiated recovery** — each process initializes once. Session options determine model and effort selection. The bridge prefers advertised `resume` over `load`; it replays on attachment only when the operation is unavailable or the session is missing. Rate limits, quota and authentication failures do not restart the shared process or trigger replay. Missing required OMP prompt or tool support fails explicitly rather than switching to the default agent.
- **OMP owns history** — no handoff prompt matching. OMP controls compaction and memory; runtime compaction is reported as a notice. The bridge rejects oversized live and one-shot inputs rather than silently summarizing incomplete material. Superseded prompt usage is billed separately from context occupancy.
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
   - `sloppy` locates changes by short unique substrings, reducing the need to reproduce every old line in large, multi-hunk edits. An edit mode alone does not establish the cause of a 429.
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

- `index.ts` — registers the `antigravity-acp` provider (`streamSimple`, `usage`, `rules`, `optionalRules`, `webSearch`, `generateImage`, dynamic discovery) via OMP's public `pi.registerProvider` API on the main thread.
- `src/models.ts` — parses `agy models` output, groups effort-suffixed entries, and declares `PROVIDER_RULES` and `OPTIONAL_PROVIDER_RULES`.
- `src/acp-client.ts` — negotiates `agy acp` capabilities over OMP's ACP transport. Startup excludes default customizations and does not auto-approve native tools.
- `src/mcp-bridge.ts` — loopback Streamable HTTP MCP server (with token auth and SSE progress keepalives) that parks tool calls across OMP turns.
- `src/reconcile.ts` — backward-anchor conversation reconciliation, OMP shake/pruning/image-omission-resilient `session/resume` & `session/fork` matching, and bounded `USER_INPUT` `<conversation-checkpoint>` replay (keeping untrusted history out of `systemPrompt`).
- `src/db-shake.ts` — Copy-on-Write SQLite trajectory compaction, persisted fail-closed sidecar ledgers, and disposable ephemeral `.db` cleanup.
- `src/host.ts` — warm ACP session lifecycle (`AGY_CLI_MODEL_API_MAX_RETRIES=0` so OMP owns retries without silent stalls), tool-call parking/resuming, per-step `turnUsage` delta accounting, and live thinking/text streaming.
- `src/usage.ts` — OMP `UsageProvider` backed by `agy usage --json`.
- `src/isolated-agent.ts` — shared warm-reused, session-isolated `agy acp` runner for single-tool native capability agents.
- `src/web-search.ts` — OMP `webSearch` hook using isolated `search_web` agent with structured extraction and Vertex grounding redirect unwrapping.
- `src/image-gen.ts` — OMP `generateImage` hook and `antigravity-acp/agy-image` catalog entry using isolated `generate_image` agent with brain-directory artifact discovery and cleanup.
- `src/account-switch.ts` — event-driven watcher for external account switches.

OMP controls inference concurrency through `providers.maxInFlightRequests.antigravity-acp`. If you previously set `PI_AGY_MAX_CONCURRENCY`, migrate its value to OMP; the plugin no longer reads it.

## Tests

```bash
bun install --frozen-lockfile
bun test
# Linux: real OMP with mock ACP, and an isolated initialize-only handshake with a trusted agy binary.
OMP_TEST_BINARY="$(command -v omp)" AGY_TEST_BINARY=/usr/bin/agy bun test
```

For upgrade checks, set `OMP_TEST_STABLE_ROOT` and `OMP_TEST_MAIN_ROOT` to OMP source checkouts, and `OMP_TEST_TYPESCRIPT` to a trusted `typescript/lib/typescript.js` installed alongside `@types/bun` and `@types/node`. Run `bun test test/omp-upgrade.test.ts` to check provider types without executing checkout code.

## License

MIT
