---
name: unsloth-start
description: Launch Claude Code, Codex, VS Code, OpenCode, Hermes, Pi, DeepSeek Harness, OpenClaw, and related agents against a running Unsloth server with `unsloth start`. Use when the user wants local coding agents, Unsloth Start, --lean mode, or `unsloth connect`.
---

# Unsloth Start

`unsloth start` launches a coding agent against a running Unsloth server (Studio or
Desktop). Documented in the repository README under **Unsloth Start** and in
https://unsloth.ai/docs/integrations/unsloth-start.

Prerequisite: Unsloth is installed. By default `unsloth start` auto-starts a local
server for `--model` when none is running (`--serve`, on by default); pass
`--no-serve` to require an already-running Studio/Desktop server.

## Agents

| Agent | Command |
| --- | --- |
| Claude Code | `unsloth start claude` |
| OpenAI Codex | `unsloth start codex` |
| Visual Studio Code | `unsloth start vscode` |
| DeepSeek Harness | `unsloth start dsh` |
| OpenCode | `unsloth start opencode` |
| Hermes Agent | `unsloth start hermes` |
| Pi | `unsloth start pi` |
| OpenClaw | `unsloth start openclaw` |

Also registered in the CLI: `unsloth start antigravity`, `unsloth start vibe`.
`unsloth connect` is a hidden deprecated alias for `unsloth start`.

## Typical invocation

```bash
unsloth start claude --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS
```

Lean mode (smaller prompt / fewer tools — for routine edits on a smaller context):

```bash
unsloth start claude --lean
unsloth start codex --lean
```

Claude Code lean mode exposes Bash, Read, Edit, and Write. Codex lean mode needs
Codex 0.147.0 or newer.

## Useful flags (from `unsloth start --help`)

Do not invent flags. These exist on the start subcommands:

- `--model` — model id, including bare `org/name` or `org/name:variant`
- `--gguf-variant` — GGUF quant (default UD-Q4_K_XL for applicable loads)
- `--context` — context length in tokens (`0` = model default)
- `--load-in-4bit` — 4-bit hub loads (ignored for GGUF)
- `--serve` / `--no-serve` — auto-start a server for `--model` if none is running (default on)
- `--lean` — smaller local-coding prompt
- `--as-subagent` — keep the agent’s current model; add Unsloth as a local subagent
- `--enable-tools` / `--disable-tools` — server-side tools for an auto-started server (default off)

Pass unknown trailing args through to the agent (passthrough commands).

## Troubleshooting

```bash
unsloth doctor           # GPU / host preflight
unsloth doctor --mcp     # Studio MCP + API key + agent timeouts
```

Docs: https://unsloth.ai/docs/basics/claude-code · https://unsloth.ai/docs/basics/codex
