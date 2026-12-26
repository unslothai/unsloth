# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Export and import Unsloth Studio settings across installations.

Only keys on the allowlists below ever leave or enter `studio.db`, so secrets, auth state and
per-chat UI state never travel. Values are not re-validated here: Studio normalizes each setting
when it reads it, and the import always shows a diff before writing.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any, Optional

import typer

SCHEMA_VERSION = 1

# Preferences and defaults that mean the same thing on any machine. Applied by default on import.
PORTABLE_SETTING_KEYS: frozenset[str] = frozenset(
    {
        # Chat, memory, and UI preferences
        "chat_memory_enabled",
        "learned_memory_enabled",
        "chat_show_model_disclaimer",
        "include_current_date_in_prompt",
        "personalization",
        "client_preferences",
        "chat_image_swap",
        "chat_image_swap_model",
        # Computer use
        "computer_use_enabled",
        "computer_use_coordinates",
        "computer_use_allowed_apps",
        "computer_use_blocked_apps",
        # Transfer, upload, and sandbox limits
        "download_speed_limit_mbps",
        "download_transport_mode",
        "first_token_timeout_minutes",
        "max_upload_size_mb",
        "tool_result_max_chars",
        "sandbox_file_size_limit_mb",
        "sandbox_memory_limit_gb",
        # RAG embedding model (the device is machine-specific)
        "rag_embedding_model",
        "rag_embedding_gguf_repo",
        "rag_embedding_backend",
        "rag_embedding_resolution",
        "rag_embedding_pinned",
        # Hub source and mirror
        "hub_hf_endpoint",
        "hub_datasets_server_follows_endpoint",
        "hub_source",
        # API, MCP, and sharing policy flags
        "keyless_api_access_scope",
        "keyless_api_access_tools",
        "managed_private_provider_urls_allowed",
        "studio_mcp_enabled",
        "studio_mcp_disabled_tools",
        "preview_public_sharing_enabled",
        # Model defaults, pins, and load/unload policy
        "model_picker_pinned",
        "model_picker_pinned_connected",
        "model_sampling_defaults",
        "openai_api_auto_switch_model",
        "openai_api_auto_download_model",
        "openai_api_auto_unload_idle_seconds",
        "openai_api_auto_unload_keep_kv",
        "openai_api_auto_unload_api_only",
        "media_api_auto_switch_model",
        "media_auto_unload_idle_seconds",
        # SystemOne (its model and runtime are machine-specific) and helper models
        "systemone_enabled",
        "helper_model_preload_on_startup",
        "ml_library_warmup_features",
        "keep_multiple_models_loaded",
        "multi_model_mode",
    }
)

# Paths, hardware choices, network bindings and OS grants. Exported in their own section and
# applied only with `--include-machine`, e.g. when restoring onto the same machine.
MACHINE_SPECIFIC_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "hugging_face_cache_home",
        "hugging_face_cache_history",
        "hugging_face_download_homes",
        "projects_home",
        "projects_home_history",
        "trusted_tool_folders",
        "custom_llama_cpp_path",
        "vram_budget_fraction",
        "model_memory_keep_resident",
        "model_memory_no_ram_reserve",
        "rag_embedding_device",
        "stt_device",
        "systemone_device",
        "systemone_backend",
        "systemone_model",
        "systemone_native_ctx",
        "systemone_connection_modalities",
        # Per-model engine, GPU and offload choices
        "openai_api_auto_switch_overrides",
        # Names that must not clash with this machine's models, which only a running Studio can list
        "openai_api_model_aliases",
        "developer_mode_video_cpu",
        "lan_access_auto_start",
        "lan_access_port",
        "lan_access_addresses",
        "remote_access_auto_start",
        "mxc_allow_dacl_fallback",
        "mxc_persistent_read_grants",
    }
)

# One choice stored in four rows (two of them legacy), so they are exported and replaced together.
_RAG_MODEL_KEYS = (
    "rag_embedding_model",
    "rag_embedding_resolution",
    "rag_embedding_gguf_repo",
    "rag_embedding_backend",
)
# Portable when they name a Hub model, machine-specific when they name something only this one has.
_MODEL_REFERENCE_KEYS: frozenset[str] = frozenset({"chat_image_swap_model", *_RAG_MODEL_KEYS})
# The same, one entry at a time: a list or mapping keeps its Hub entries portable, and is exported
# whole as machine-specific when it also has local ones.
_MODEL_COLLECTION_KEYS: frozenset[str] = frozenset(
    {
        "model_picker_pinned",
        "model_picker_pinned_connected",
        "rag_embedding_pinned",
        "model_sampling_defaults",
    }
)
_CUSTOM_TRANSLATE_MODEL = "custom"
# Menu entries stored as ids of this machine's saved prompts, prompt lists and connected apps.
_LOCAL_MENU_IDS = frozenset({"pinnedPromptIds", "pinnedListIds", "recentConnectorIds"})
# How deep Studio itself merges a partial update of these. Personalization is merged all the way.
_MERGE_DEPTHS = {"client_preferences": 2, "personalization": -1}
# Studio's own limit (MAX_PINNED_MODELS).
_MAX_PINS = 512
# A path, or a reference with a scheme (`connection:`, `external::`, `ollama-manifest:`, `C:`), which
# points at something saved on this machine. A Hub id has a colon only after its slash.
_LOCAL_MODEL = re.compile(r"[/~]|\\\\|\.{1,2}[/\\]|[A-Za-z][\w-]*:")

_SECTIONS = {
    "portable": PORTABLE_SETTING_KEYS,
    "machine_specific": MACHINE_SPECIFIC_SETTING_KEYS
    | _MODEL_REFERENCE_KEYS
    | _MODEL_COLLECTION_KEYS
    | {"client_preferences"},
}

# Token formats that must never end up in a shared settings file, even inside an allowlisted value.
# Mirrors studio/backend/utils/log_redaction.py, which the CLI does not import.
_TOKEN_PATTERN = re.compile(
    r"\b(?:hf_(?:oauth_)?[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{16,}"
    r"|gsk_[A-Za-z0-9]{16,}|xai-[A-Za-z0-9]{16,}|xox[abprs]-[A-Za-z0-9-]{10,}|ya29\.[A-Za-z0-9_-]{16,}"
    r"|AIza[A-Za-z0-9_-]{30,}|A[KS]IA[A-Z0-9]{16}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,})"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:\bauthorization[\"']?\s*[:=]\s*[\"']?(?:bearer|digest|token|apikey)\s+)(?=[^\s\"']*(?:[\d=]|[a-z][A-Z]))"
    r"|(?i:\bbearer\s+[a-z0-9._~+/-]{16,})"
    r"|(?i:[?&#][a-z_-]*(?:token|api[_-]?key|secret|password|sig|signature|credential)=[^&#\s])"
    r"|://[^\s/?#@]+@"  # user:password@host, also inside prose
)

_BASIC_HEADER = re.compile(r"(?i:\bauthorization[\"']?\s*[:=]\s*[\"']?basic)\s+([A-Za-z0-9+/_-]+)")

_PREVIEW_CHARS = 500

_APP_SETTINGS_DDL = """
CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT NOT NULL PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

settings_app = typer.Typer(
    help = "Export and import Unsloth Studio settings across installations.",
    no_args_is_help = True,
)


class SettingsTransferError(ValueError):
    pass


def resolve_studio_home(studio_home: Optional[Path] = None) -> Path:
    if studio_home is not None:
        return Path(studio_home).expanduser().resolve()
    from unsloth_cli.commands.studio import _resolve_studio_home

    resolved, _ = _resolve_studio_home()
    return resolved


def _is_basic_login(encoded: str) -> bool:
    """Decoded rather than judged by shape: `ajpq` is j:j, while "checks" is only a word."""
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        login = base64.b64decode(padded, altchars = b"-_" if set(encoded) & set("-_") else None)
        return b":" in login  # Any charset: Latin-1 logins are valid too.
    except ValueError:
        return False


def _find_secret(value: Any, path: str) -> Optional[str]:
    """Return the path of the first token-shaped string or credential-bearing URL in `value`."""
    if isinstance(value, str):
        found = _TOKEN_PATTERN.search(value) or any(
            map(_is_basic_login, _BASIC_HEADER.findall(value))
        )
        return path if found else None
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return None
    for child_key, child in items:
        found = _find_secret(child_key, path) or _find_secret(child, f"{path}.{child_key}")
        if found:
            return found
    return None


def _check_json_value(value: Any, path: str) -> None:
    """Studio stores JSON, so reject YAML-only types (dates, sets) and non-finite floats."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SettingsTransferError(f"'{path}' is not a finite number.")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for child_key, child in value.items():
            if not isinstance(child_key, str):
                raise SettingsTransferError(f"'{path}' has a non-string key {child_key!r}.")
            _check_json_value(child, f"{path}.{child_key}")
        return
    raise SettingsTransferError(f"'{path}' has unsupported type {type(value).__name__}.")


def _read_settings(conn: sqlite3.Connection) -> dict[str, Any]:
    keys = sorted(PORTABLE_SETTING_KEYS | MACHINE_SPECIFIC_SETTING_KEYS)
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'app_settings'"
    ).fetchone()
    if not has_table:
        return {}
    rows = conn.execute(
        f"SELECT key, value_json FROM app_settings WHERE key IN ({','.join('?' * len(keys))})",
        keys,
    ).fetchall()
    settings: dict[str, Any] = {}
    for key, raw in rows:
        try:
            settings[key] = json.loads(raw)
        except (TypeError, ValueError):
            typer.echo(f"Warning: skipped unreadable setting '{key}'.", err = True)
    return settings


def read_studio_settings(studio_home: Path) -> dict[str, Any]:
    """Read the allowlisted rows from `<studio_home>/studio.db`. Never creates the database."""
    db_path = studio_home / "studio.db"
    if not db_path.is_file():
        return {}
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri = True, timeout = 5.0)
    try:
        return _read_settings(conn)
    finally:
        conn.close()


def _is_local_model(entry: Any) -> bool:
    if isinstance(entry, dict):
        entry = entry.get("model")
    if not isinstance(entry, str) or not entry:
        return False
    if _LOCAL_MODEL.match(entry):
        return True
    try:
        # Studio's own rule for a relative path such as outputs/embed. The database doesn't say where
        # Studio ran, so this looks from here and from the folder the desktop app starts it in.
        return Path(entry).exists() or (Path.home() / ".unsloth" / entry).exists()
    except (OSError, ValueError, RuntimeError):
        return False


def _has_local_rag_model(settings: dict[str, Any]) -> bool:
    # A saved default leaves the model row null and names the model in the resolution.
    return _is_local_model(
        settings.get("rag_embedding_model") or settings.get("rag_embedding_resolution")
    )


_LEFT_OUT = object()  # Not None: a stored null is a value, and travels with its group.


def _portable_preferences(value: dict[str, Any]) -> Any:
    kept = dict(value)
    menu, translate = kept.get("plusMenu"), kept.get("translate")
    if isinstance(menu, dict) and _LOCAL_MENU_IDS & menu.keys():
        kept["plusMenu"] = {k: v for k, v in menu.items() if k not in _LOCAL_MENU_IDS}
        if not kept["plusMenu"]:
            del kept["plusMenu"]
    custom = translate.get("customModel") if isinstance(translate, dict) else None
    if isinstance(custom, dict) and _is_local_model(custom.get("id")):
        if translate.get("modelId") == _CUSTOM_TRANSLATE_MODEL:
            del kept["translate"]
        else:  # A built-in model is selected; the custom one is only remembered.
            kept["translate"] = {k: v for k, v in translate.items() if k != "customModel"}
    return kept if kept == value or set(kept) - {"updatedAt"} else _LEFT_OUT


def _portable_part(key: str, settings: dict[str, Any]) -> Any:
    """The setting without the models only this machine has, or `_LEFT_OUT` when nothing is left."""
    value = settings[key]
    if key in _RAG_MODEL_KEYS and _has_local_rag_model(settings):
        return _LEFT_OUT
    if key == "client_preferences" and isinstance(value, dict):
        return _portable_preferences(value)
    if key in _MODEL_REFERENCE_KEYS:
        return _LEFT_OUT if _is_local_model(value) else value
    if key in _MODEL_COLLECTION_KEYS:
        if isinstance(value, dict):
            kept: Any = {name: entry for name, entry in value.items() if not _is_local_model(name)}
        elif isinstance(value, list):
            kept = [entry for entry in value if not _is_local_model(entry)]
        else:
            return value
        return kept if kept or not value else _LEFT_OUT
    return value if key in PORTABLE_SETTING_KEYS else _LEFT_OUT


def build_export_document(settings: dict[str, Any], *, portable_only: bool) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec = "seconds"),
    }
    for section, allowed in _SECTIONS.items():
        if portable_only and section != "portable":
            continue
        values = {}
        for key in sorted(allowed & settings.keys()):
            value = settings[key]
            portable = _portable_part(key, settings)
            if section == "portable":
                if portable is _LEFT_OUT:
                    continue
                value = portable
            elif key in PORTABLE_SETTING_KEYS and portable == value:
                continue
            if _find_secret(value, key):
                typer.echo(f"Warning: omitted '{key}' because it contains a credential.", err = True)
                continue
            values[key] = value
        resolution = values.get("rag_embedding_resolution")
        if isinstance(resolution, dict) and resolution.get("download_pending"):
            # Describes this machine's cache; carried over, it would block the download elsewhere.
            values["rag_embedding_resolution"] = {**resolution, "download_pending": False}
        document[section] = values
    return document


def _load_document(text: str) -> Any:
    # JSON first: YAML 1.1 reads JSON's 1e-05 as a string.
    try:
        return json.loads(text)
    except ValueError:
        pass
    import yaml
    try:
        # Exports never use aliases, and a few nested ones expand without bound.
        if any(isinstance(token, yaml.AliasToken) for token in yaml.scan(text)):
            raise ValueError("YAML aliases are not supported")
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(str(exc)) from exc


def parse_settings_document(text: str, source: str) -> dict[str, dict[str, Any]]:
    """Parse and check an exported file. Returns `{section: {key: value}}`."""
    try:
        document = _load_document(text)
    except (ValueError, RecursionError) as exc:
        raise SettingsTransferError(f"Could not parse '{source}': {exc}") from exc
    if not isinstance(document, dict):
        raise SettingsTransferError(f"'{source}' is not a settings export.")
    version = document.get("schema_version")
    if version != SCHEMA_VERSION:
        raise SettingsTransferError(
            f"'{source}' has schema_version {version!r}; this Unsloth reads version {SCHEMA_VERSION}."
        )
    known = {"schema_version", "exported_at", *_SECTIONS}
    unexpected = sorted(repr(key) for key in document if key not in known)
    if unexpected:
        raise SettingsTransferError(
            f"'{source}' has unknown top-level keys: {', '.join(unexpected)}."
        )

    sections: dict[str, dict[str, Any]] = {}
    for section, allowed in _SECTIONS.items():
        values = document.get(section) or {}
        if not isinstance(values, dict):
            raise SettingsTransferError(f"'{section}' in '{source}' must be a mapping.")
        for key, value in values.items():
            if key not in allowed:
                raise SettingsTransferError(f"{key!r} is not a {section} setting.")
            _check_json_value(value, f"{section}.{key}")
            secret_path = _find_secret(value, f"{section}.{key}")
            if secret_path:
                raise SettingsTransferError(
                    f"'{secret_path}' looks like a credential; refusing to import it."
                )
        sections[section] = values
    return sections


def _same_json(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys = True) == json.dumps(right, sort_keys = True)


def _keep_local_entries(key: str, value: Any, current: Any) -> Any:
    """Add this machine's own local models to an imported collection: the file could not know them."""
    if isinstance(value, dict) and isinstance(current, dict):
        local = {name: entry for name, entry in current.items() if _is_local_model(name)}
        merged: Any = {**value, **local}
        return current if _same_json(merged, current) else merged
    if isinstance(value, list) and isinstance(current, list):
        if _same_json([entry for entry in current if not _is_local_model(entry)], value):
            return current
        kept = [entry for entry in current if _is_local_model(entry) and entry not in value]
        room = max(0, _MAX_PINS - len(value))
        if len(kept) > room:
            typer.echo(
                f"Warning: '{key}' holds at most {_MAX_PINS} entries; "
                f"{len(kept) - room} of this machine's own will be removed.",
                err = True,
            )
        return value + kept[:room]
    return value


def _merge(stored: Any, incoming: Any, depth: int) -> Any:
    """Overlay `incoming` field by field, `depth` mappings deep. What it lacks keeps its value."""
    if depth == 0 or not (isinstance(stored, dict) and isinstance(incoming, dict)):
        return incoming
    merged = {k: _merge(stored[k], v, depth - 1) if k in stored else v for k, v in incoming.items()}
    return {**stored, **merged}


def plan_import(
    sections: dict[str, dict[str, Any]], current: dict[str, Any], *, include_machine: bool
) -> dict[str, Any]:
    """Return the settings that would change. JSON equality, so `1` and `true` differ."""
    incoming = {
        key: _keep_local_entries(key, value, current.get(key))
        if key in _MODEL_COLLECTION_KEYS
        else value
        for key, value in sections.get("portable", {}).items()
    }
    if include_machine:
        incoming.update(sections.get("machine_specific", {}))
    for key, depth in _MERGE_DEPTHS.items():
        if key in incoming:
            incoming[key] = _merge(current.get(key), incoming[key], depth)
    if "rag_embedding_model" in incoming:
        # A stored resolution wins over the legacy rows, so none may outlive the model it was for.
        for key in _RAG_MODEL_KEYS:
            if key not in incoming and current.get(key) is not None:
                incoming[key] = None
    return {
        key: value
        for key, value in sorted(incoming.items())
        if key not in current or not _same_json(current[key], value)
    }


def _preview(value: Any) -> str:
    if _find_secret(value, "value"):
        return "<redacted>"
    text = json.dumps(value)
    if len(text) > _PREVIEW_CHARS:  # e.g. an avatar's data URL
        return f"{text[:_PREVIEW_CHARS]}... ({len(text)} characters)"
    return text


def format_diff(changes: dict[str, Any], current: dict[str, Any]) -> str:
    if not changes:
        return "No changes: Studio settings already match the file."
    lines = []
    for key, value in changes.items():
        if key in current:
            lines.append(f"~ {key}: {_preview(current[key])} -> {_preview(value)}")
        else:
            lines.append(f"+ {key}: {_preview(value)}")
    return "\n".join(lines)


def apply_import(studio_home: Path, changes: dict[str, Any], current: dict[str, Any]) -> None:
    """Write `changes`, unless the settings they were planned from have changed since."""
    studio_home.mkdir(parents = True, exist_ok = True)
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(studio_home / "studio.db"), timeout = 5.0)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if not _same_json(_read_settings(conn), current):
                raise SettingsTransferError(
                    "Studio's settings changed in the meantime; nothing was applied. "
                    "Run the import again to see the new changes."
                )
            conn.execute(_APP_SETTINGS_DDL)
            conn.executemany(
                """
                INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                [(key, json.dumps(value), now) for key, value in changes.items()],
            )
    finally:
        conn.close()


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    fd, tmp = tempfile.mkstemp(prefix = f".{path.name}.", dir = str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok = True)
        raise


def _fail(message: Any) -> typer.Exit:
    typer.echo(f"Error: {message}", err = True)
    return typer.Exit(code = 1)


def _is_database_file(output: Path, home: Path) -> bool:
    database = (home / "studio.db").resolve()
    target = output.resolve()
    names = {database.name.lower() + suffix for suffix in ("", "-wal", "-shm", "-journal")}
    return target.parent == database.parent and target.name.lower() in names


_STUDIO_HOME_OPTION = typer.Option(
    None, "--studio-home", help = "Studio home directory containing studio.db."
)


@settings_app.command("export")
def export_settings_cmd(
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help = "File to write (.yaml or .json). Prints YAML when omitted."
    ),
    portable_only: bool = typer.Option(
        False, "--portable-only", help = "Leave out machine-specific paths, devices and bindings."
    ),
    studio_home: Optional[Path] = _STUDIO_HOME_OPTION,
) -> None:
    """Write Studio settings to a file. Secrets and auth state are never included."""
    try:
        home = resolve_studio_home(studio_home)
        if output is not None and _is_database_file(output, home):
            raise _fail("the output would overwrite Studio's own database.")
        document = build_export_document(read_studio_settings(home), portable_only = portable_only)
    except (OSError, sqlite3.Error) as exc:
        raise _fail(exc) from exc

    if output is not None and output.suffix.lower() == ".json":
        text = json.dumps(document, indent = 2, ensure_ascii = False) + "\n"
    else:
        import yaml

        # Escaped on stdout: a redirect on Windows is written in the console code page, not UTF-8.
        class _Dumper(yaml.SafeDumper):
            def ignore_aliases(self, data: Any) -> bool:
                return (
                    True  # An entry in both sections is written twice; the import refuses aliases.
                )

        text = yaml.dump(
            document, Dumper = _Dumper, sort_keys = False, allow_unicode = output is not None
        )
    if output is None:
        typer.echo(text, nl = False)
        return
    try:
        _write_atomic(output, text)
    except OSError as exc:
        raise _fail(exc) from exc
    count = sum(len(document[s]) for s in _SECTIONS if s in document)
    typer.echo(f"Exported {count} setting(s) to {output}.")


@settings_app.command("import")
def import_settings_cmd(
    file: Path = typer.Argument(..., help = "A file written by `unsloth settings export`."),
    include_machine: bool = typer.Option(
        False, "--include-machine", help = "Also apply machine-specific settings."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help = "Show the changes without applying them."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help = "Apply without asking."),
    studio_home: Optional[Path] = _STUDIO_HOME_OPTION,
) -> None:
    """Show what a settings file would change, then apply it to this Studio."""
    try:
        sections = parse_settings_document(file.read_text(encoding = "utf-8"), str(file))
        home = resolve_studio_home(studio_home)
        current = read_studio_settings(home)
    except (SettingsTransferError, OSError, UnicodeDecodeError, sqlite3.Error) as exc:
        raise _fail(exc) from exc

    changes = plan_import(sections, current, include_machine = include_machine)
    typer.echo(format_diff(changes, current))
    skipped = len(sections.get("machine_specific", {})) if not include_machine else 0
    if skipped:
        typer.echo(
            f"Skipped {skipped} machine-specific setting(s); pass --include-machine to apply them."
        )
    if not changes or dry_run:
        return
    if not yes:
        if not sys.stdin.isatty():
            raise _fail("refusing to apply without confirmation; pass --yes or --dry-run.")
        if not typer.confirm("Apply these changes?", default = False):
            typer.echo("No changes applied.")
            return
    try:
        apply_import(home, changes, current)
    except (SettingsTransferError, OSError, sqlite3.Error) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Applied {len(changes)} setting(s). Restart Unsloth Studio if it is running.")
