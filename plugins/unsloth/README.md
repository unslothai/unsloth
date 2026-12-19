# Unsloth agent plugin

Shared agent skills for Unsloth: install Desktop / Studio / Core, launch coding
agents with `unsloth start`, fine-tune with the Core API, and connect Studio MCP
with `unsloth mcp add`. Skills name only documented commands from this
repository’s README and CLI.

Primary marketplace entry:
[`.agents/plugins/marketplace.json`](../../.agents/plugins/marketplace.json).
Claude Code and Codex manifests are included for those agents.

## Install

Agents marketplace (any client that reads `.agents/plugins/marketplace.json`):

```sh
# add unslothai/unsloth as a marketplace, then install unsloth@unsloth
```

Codex:

```sh
codex plugin marketplace add unslothai/unsloth
codex plugin add unsloth@unsloth
```

Claude Code:

```sh
claude plugin marketplace add unslothai/unsloth
claude plugin install unsloth@unsloth
```

Manual: copy the folders under [`skills/`](skills/) into your agent’s skills
directory.

## Skills

| Skill | Teaches |
| --- | --- |
| `unsloth` | Install and choose Desktop, Studio, or Core |
| `unsloth-start` | `unsloth start` for Claude, Codex, and other agents |
| `unsloth-finetune` | Core Python API, `unsloth train` / `export`, `unsloth-cli.py` |
| `unsloth-studio-mcp` | Studio launch and `unsloth mcp add` |

Logo asset: official [`images/unsloth logo only.png`](../../images/unsloth%20logo%20only.png)
(copied to [`.claude-plugin/icon.png`](.claude-plugin/icon.png)).
