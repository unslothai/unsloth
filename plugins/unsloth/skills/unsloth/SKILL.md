---
name: unsloth
description: Install and choose among Unsloth Desktop, Studio, and Core. Use when the user asks to install Unsloth, run local LLMs, open Unsloth Studio, pick Desktop vs pip Core, or mentions unsloth.ai, unsloth studio, or the Unsloth Desktop app.
---

# Unsloth

Unsloth runs and trains local models. Prefer documented install paths from the
repository README and https://unsloth.ai/docs. Do not invent CLI flags.

## Which product

| Product | When to use | Entry |
| --- | --- | --- |
| **Unsloth Desktop** | Native app (recommended for most users) | Downloads on https://unsloth.ai/download or GitHub Releases |
| **Unsloth Studio** | Web UI / local server after `install.sh` / `install.ps1` | `unsloth studio` |
| **Unsloth Core** | Code-based fine-tuning in Python | `uv pip install unsloth --torch-backend=auto` |

Docs: https://unsloth.ai/docs · Model catalog: https://unsloth.ai/docs/get-started/unsloth-model-catalog

## Install Studio (macOS, Linux, WSL)

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio
```

Developer / nightly from a clone of this repo:

```bash
./install.sh --local
unsloth studio -p 8888
```

## Install Studio (Windows PowerShell)

```powershell
irm https://unsloth.ai/install.ps1 | iex
unsloth studio
```

Local clone:

```powershell
.\install.ps1 --local
unsloth studio -p 8888
```

Other installers documented in the README: Homebrew (`brew install --cask unsloth`),
Winget (`winget install --id UnslothAI.Unsloth -e`), Docker image `unsloth/unsloth`.

## Install Core (Python)

Linux / WSL:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv unsloth_env --python 3.13
source unsloth_env/bin/activate
uv pip install unsloth --torch-backend=auto
```

Windows: install Python 3.13 and uv via winget, activate the venv, then
`uv pip install torchao` **before** `uv pip install unsloth --torch-backend=auto`
(Windows needs torchao first so the PyTorch index does not resolve an old Unsloth).

## Common Studio commands (documented)

```bash
unsloth studio                 # launch
unsloth studio -p 8888        # port
unsloth studio --secure       # Cloudflare HTTPS remote link
unsloth studio reset-password
unsloth studio stop
unsloth studio verify-install
unsloth --version
```

Exposing Studio (`--secure`, `--cloudflare`, or a non-loopback `-H`) requires an
admin password. For headless secure starts set `UNSLOTH_STUDIO_PASSWORD`.

## Point agents at local models

See the `unsloth-start` skill (`unsloth start …`). For Studio MCP, see
`unsloth-studio-mcp`. For Python fine-tuning, see `unsloth-finetune`.

## If `unsloth` is missing

On locked-down Windows where the generated `unsloth.exe` is blocked, the supported
fallback is:

```bash
python -X utf8 -I -m unsloth_cli studio -p 8888
```

Otherwise finish Studio install (`install.sh` / `install.ps1`) or activate the Core
venv first. Full docs: https://unsloth.ai/docs
