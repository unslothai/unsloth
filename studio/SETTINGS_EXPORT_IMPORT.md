# Unsloth Studio Settings Export & Import

Unsloth provides CLI commands to back up, version-control, and migrate Unsloth Studio settings across installations or machines without leaking secrets or overwriting host-specific paths and hardware limits.

## Quick Start

### Export settings

```bash
# Export current Studio settings to a YAML file
unsloth settings export --output settings.yaml

# Export as JSON (inferred from .json extension or via --format json)
unsloth settings export --output settings.json

# Export only portable settings (omit machine-specific paths/device settings)
unsloth settings export --portable-only --output portable-settings.yaml

# Print to stdout (useful for piping or inspection)
unsloth settings export
```

### Preview and import settings

`unsloth settings import` always displays a diff preview (`+` added, `~` changed, `-` removed) before modifying `studio.db`. By default, it merges **portable** settings only and prompts for confirmation in interactive terminals.

```bash
# Preview changes without modifying studio.db
unsloth settings import settings.yaml --dry-run

# Interactive import (shows diff preview and prompts before applying)
unsloth settings import settings.yaml

# Non-interactive / CI import (applies portable settings without prompting)
unsloth settings import settings.yaml --yes

# Also apply machine-specific settings (for restoring onto the same machine)
unsloth settings import settings.yaml --include-machine

# Replace existing portable settings that are absent from the file
unsloth settings import settings.yaml --replace
```

You can also target a custom Studio directory using `--studio-home /path/to/studio` (or `UNSLOTH_STUDIO_HOME`), including a brand-new installation where `studio.db` has not been created yet.

> **Note:** `unsloth settings import` updates `studio.db` out-of-process. If Unsloth Studio is already running and the import changes process-level settings (such as `hub_hf_endpoint`, `hub_source`, `hub_datasets_server_follows_endpoint`, `lan_access_*`, `projects_home`, or `hugging_face_cache_home`), restart Studio so the live server process reloads them. The CLI prints an explicit reminder listing the affected keys whenever a restart is needed.

## Portable vs. Machine-Specific Settings

Exported files use `schema_version: 1` and separate settings into two sections:

```yaml
schema_version: 1
exported_at: "2026-12-02T00:00:00+00:00"
portable:
  chat_memory_enabled: true
  download_speed_limit_mbps: 50
  hub_source: huggingface
  model_sampling_defaults:
    unsloth/Qwen3-8B:
      temperature: 0.6
machine_specific:
  projects_home: /home/user/projects
  vram_budget_fraction: 0.85
  lan_access_port: 8888
```

- **`portable`** — Applied by default on import. Includes chat/memory preferences, UI `client_preferences`, `personalization`, sampling defaults, model pins/aliases, Hub mirror/source settings, RAG embedding model settings, MCP/API behavior flags, transfer/sandbox limits, and auto-switch/auto-unload policies.
- **`machine_specific`** — Exported separately and **skipped by default** on import unless `--include-machine` is specified. Includes local filesystem paths (`projects_home`, `hugging_face_cache_home`, `trusted_tool_folders`, `custom_llama_cpp_path`), compute/memory settings (`vram_budget_fraction`, `rag_embedding_device`, `stt_device`, `systemone_device`, `model_memory_*`), LAN/remote bindings, and host OS permission grants.

## Security & Excluded Keys

Secrets, tokens, credentials, and ephemeral local state are **strictly excluded from export** and **rejected on import**:

- `auth/auth.db` (API tokens, provider keys, user accounts, and login sessions) is never read or written.
- Internal secret/signing rows in `app_settings` (such as `studio_identity_secret`, `credential_encryption_key_v1`, `preview_link_secret`, and `desktop_secret_hash`) are never exported and are rejected if present in an import file.
- Defense-in-depth scrubbing prevents secret-like nested keys or token-formatted values (e.g. `hf_...`, `sk-...`, `ghp_...`, private key blocks) from being exported or imported.
- Ephemeral/local-only keys (e.g. `translate_history`, `pinnedChatIds`, `sidebarSections`, `chat_background`, `onboarding`, `last_local_model_load:*`) are excluded and are never deleted by `--replace`.
