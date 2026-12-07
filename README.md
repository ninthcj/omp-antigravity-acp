# omp-antigravity-acp

Standalone [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) provider extension that talks directly to local `agy acp` over stdio JSON-RPC + loopback MCP tool bridging.

## Why

- **Zero dependency on OMP's built-in `antigravity-cli` provider** — keeps working even if OMP retires or removes its bundled Antigravity integration.
- **Native external login** — does not force `--gemini-dir` isolation or `/login`; directly uses your local `agy` login state (including external switchers like Cockpit Tools).
- **Privacy-wrapper friendly** — respects `PI_AGY_PATH` (e.g. a local launcher that blocks `--remote-control` and adds `--disable-telemetry`).
- **Automatic model discovery** — runs `agy models` dynamically and merges effort suffixes (`-low` / `-medium` / `-high` / `-xhigh`) into canonical OMP effort models.
- **Pure event-driven account switch recovery** — watches Antigravity OAuth token files and `app_storage.json`, resetting the warm ACP process cleanly when you switch accounts externally (ignores routine same-account token refreshes).
- **Clean system prompt** — registers a minimal custom agent (`excludeDefaultComponents: true`, `tools: []`) so OMP owns the full system prompt and toolset.

## Prerequisites

- [Oh My Pi (OMP)](https://omp.sh)
- Local `agy` CLI signed in (`agy --version`, `agy models`)
- `nc` (netcat) on `$PATH` (required by `agy acp --ide-mcp-port`)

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

### Important: Avoiding false 429 on OMP's `hashline` edit tool

Google's Antigravity backend currently returns false `429 RESOURCE_EXHAUSTED` responses for OMP's default `hashline` edit tool schema. (The default OMP identity sentence is already stripped automatically by this extension.)

Configure `edit.modelVariants` in `~/.omp/agent/config.yml` to use `apply_patch` for Antigravity models while keeping `hashline` for your other providers:

```yaml
edit:
  modelVariants:
    "gemini-4": apply_patch
    "claude-": apply_patch
```

## Architecture

- `index.ts` — registers the `antigravity-acp` provider via OMP's public `pi.registerProvider` API.
- `src/models.ts` — parses `agy models` output and groups effort-suffixed entries.
- `src/acp-client.ts` — zero-dependency stdio NDJSON JSON-RPC 2.0 client for `agy acp`.
- `src/mcp-bridge.ts` — loopback NDJSON TCP MCP server (`--ide-mcp-port`) that parks tool calls across OMP turns.
- `src/host.ts` — warm ACP session lifecycle, tool-call parking/resuming, usage/thinking/text streaming.
- `src/account-switch.ts` — event-driven watcher for external account switches.

## Tests

```bash
bun test
```

## License

MIT
