---
name: unsloth-studio-mcp
description: Run Unsloth Studio and connect coding agents to its HTTP MCP server with `unsloth mcp add`. Use for Studio launch, --secure remote access, MCP setup for claude-code/codex/cursor/generic, UNSLOTH_API_KEY, or `unsloth doctor --mcp`.
---

# Unsloth Studio MCP

Unsloth Studio exposes an HTTP MCP endpoint at `{studio_base}/mcp/` (default Studio
base `http://127.0.0.1:8888`). Agents do not get a bundled stdio MCP from this
plugin; configure them with the CLI.

Docs: https://unsloth.ai/docs/basics/mcp · https://unsloth.ai/docs/new/studio/

## 1. Run Studio

```bash
unsloth studio
# or
unsloth studio -p 8888
```

Secure / remote Cloudflare link:

```bash
unsloth studio --secure
```

Headless password for exposed launches:

```bash
UNSLOTH_STUDIO_PASSWORD='your-strong-password' unsloth studio --secure
```

Create an API key in Studio under **Settings → API**. Export it where the agent
starts, usually:

```bash
export UNSLOTH_API_KEY='...'
```

## 2. Wire an agent

```bash
unsloth mcp add --help
unsloth mcp add claude-code
unsloth mcp add codex
unsloth mcp add cursor
unsloth mcp add generic --output ./mcp.json
```

Supported `agent` values: `claude-code`, `codex`, `cursor`, `generic`.

Documented options:

| Flag | Role |
| --- | --- |
| `--url` | Unsloth Studio address (default discovery / local Studio) |
| `--env-var` | Env var holding the API key (default `UNSLOTH_API_KEY`) |
| `--name` | Server name in the agent config (default `unsloth-studio`) |
| `--timeout` | Codex `tool_timeout_sec` (minimum 240, default 300) |
| `--output` | For `generic`: merge into this JSON file |
| `--dry-run` | Print the change; write nothing |

`unsloth mcp add` never prints the API key; configs store only the env var name.

After Claude Code setup, for long MCP jobs also set
`MCP_TOOL_TIMEOUT=300000` where Claude Code starts (message printed by the CLI).

## 3. Verify

```bash
unsloth doctor --mcp
unsloth doctor --mcp --env-var UNSLOTH_API_KEY
```

GPU preflight remains `unsloth doctor` (default). Plain `--mcp` skips GPU checks
unless `--gpus` is also passed.

## Safety

Server-side tools are on by default when Studio is exposed. Prefer
`--disable-tools` when publishing a link, keep the remote password private, and
treat API keys as secrets.
