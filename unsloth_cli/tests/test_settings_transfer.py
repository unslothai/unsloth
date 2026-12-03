# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for `unsloth settings export` and `unsloth settings import`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys

import pytest
from typer.testing import CliRunner
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import unsloth_cli  # noqa: E402
from unsloth_cli.commands import settings as settings_cmd  # noqa: E402

runner = CliRunner()


def _seed_studio_db(studio_home: Path, rows: dict[str, object]) -> Path:
    studio_home.mkdir(parents = True, exist_ok = True)
    db_path = studio_home / "studio.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT NOT NULL PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
            [(k, json.dumps(v), "2026-01-01T00:00:00+00:00") for k, v in rows.items()],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _read_db_rows(studio_home: Path) -> dict[str, object]:
    db_path = studio_home / "studio.db"
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT key, value_json FROM app_settings ORDER BY key").fetchall()
        return {key: json.loads(value_json) for key, value_json in rows}
    finally:
        conn.close()


def test_setting_key_groups_are_mutually_disjoint():
    portable = settings_cmd.PORTABLE_SETTING_KEYS
    machine = settings_cmd.MACHINE_SPECIFIC_SETTING_KEYS
    excluded = settings_cmd.EXCLUDED_SETTING_KEYS

    assert portable.isdisjoint(machine)
    assert portable.isdisjoint(excluded)
    assert machine.isdisjoint(excluded)


def test_every_allowlisted_setting_has_a_schema_validator():
    expected = settings_cmd.PORTABLE_SETTING_KEYS | settings_cmd.MACHINE_SPECIFIC_SETTING_KEYS
    assert set(settings_cmd._SETTING_VALIDATORS) == expected
    assert settings_cmd.RESTART_REQUIRED_SETTING_KEYS <= expected


def test_non_secret_llm_token_settings_are_not_flagged_as_secrets():
    assert not settings_cmd.is_excluded_key("first_token_timeout_minutes")
    result = settings_cmd.build_export_result(
        {
            "first_token_timeout_minutes": 5,
            "model_sampling_defaults": {
                "unsloth/Qwen3-8B": {"temperature": 0.6, "max_tokens": 2048},
            },
        }
    )
    assert result.scrubbed_keys == []
    assert result.document["portable"]["first_token_timeout_minutes"] == 5
    assert (
        result.document["portable"]["model_sampling_defaults"]["unsloth/Qwen3-8B"]["max_tokens"]
        == 2048
    )


def test_export_yaml_separates_portable_machine_and_excludes_secrets(tmp_path):
    studio_home = tmp_path / "studio"
    _seed_studio_db(
        studio_home,
        {
            # Portable
            "chat_memory_enabled": True,
            "download_speed_limit_mbps": 50,
            "client_preferences": {"interfaceScale": 110, "theme": "dark"},
            # Machine-specific
            "projects_home": "/home/alice/projects",
            "vram_budget_fraction": 0.85,
            "lan_access_port": 8888,
            # Secrets & auth
            "studio_identity_secret": "super-secret-signing-key",
            "credential_encryption_key_v1": "aes-secret-material",
            "preview_link_secret": "hmac-secret",
            "desktop_secret_hash": "pbkdf2$hash",
            "keyless_api_admitted": True,
            # Ephemeral & local-only
            "translate_history": [{"text": "hi"}],
            "pinnedChatIds": ["chat-1"],
            "last_local_model_load:foo": {"ts": 123},
            "memory_disabled:thread-1": True,
            # Unknown key
            "future_unclassified_key": "should-not-leak",
        },
    )

    out_file = tmp_path / "settings.yaml"
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(studio_home)],
    )
    assert res.exit_code == 0, res.output
    assert out_file.is_file()
    assert "Omitted 1 unclassified setting(s)" in res.output
    assert "omitted 1 unclassified key(s)" in res.output
    assert "should-not-leak" not in res.output

    doc = yaml.safe_load(out_file.read_text(encoding = "utf-8"))
    assert doc["schema_version"] == 1
    assert isinstance(doc["exported_at"], str)
    assert doc["portable"] == {
        "chat_memory_enabled": True,
        "client_preferences": {"interfaceScale": 110, "theme": "dark"},
        "download_speed_limit_mbps": 50,
    }
    assert doc["machine_specific"] == {
        "lan_access_port": 8888,
        "projects_home": "/home/alice/projects",
        "vram_budget_fraction": 0.85,
    }

    raw_yaml = out_file.read_text(encoding = "utf-8")
    for forbidden in (
        "studio_identity_secret",
        "super-secret-signing-key",
        "credential_encryption_key_v1",
        "preview_link_secret",
        "desktop_secret_hash",
        "keyless_api_admitted",
        "translate_history",
        "pinnedChatIds",
        "last_local_model_load:foo",
        "memory_disabled:thread-1",
        "future_unclassified_key",
    ):
        assert forbidden not in raw_yaml


def test_export_portable_only_and_json_and_stdout(tmp_path):
    studio_home = tmp_path / "studio"
    _seed_studio_db(
        studio_home,
        {
            "chat_memory_enabled": False,
            "projects_home": "/srv/projects",
        },
    )

    json_file = tmp_path / "settings.json"
    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "export",
            "--portable-only",
            "--output",
            str(json_file),
            "--studio-home",
            str(studio_home),
        ],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(json_file.read_text(encoding = "utf-8"))
    assert doc["portable"] == {"chat_memory_enabled": False}
    assert "machine_specific" not in doc

    stdout_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--format", "json", "--studio-home", str(studio_home)],
    )
    assert stdout_res.exit_code == 0, stdout_res.output
    stdout_doc = json.loads(stdout_res.stdout)
    assert stdout_doc["portable"] == {"chat_memory_enabled": False}
    assert stdout_doc["machine_specific"] == {"projects_home": "/srv/projects"}


def test_export_fresh_install_does_not_create_db(tmp_path):
    fresh_home = tmp_path / "fresh_studio"
    out_file = tmp_path / "empty.yaml"
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(fresh_home)],
    )
    assert res.exit_code == 0, res.output
    assert not (fresh_home / "studio.db").exists()
    doc = yaml.safe_load(out_file.read_text(encoding = "utf-8"))
    assert doc["portable"] == {}
    assert doc["machine_specific"] == {}


def test_export_scrubs_embedded_secrets_from_allowlisted_settings(tmp_path):
    studio_home = tmp_path / "studio"
    _seed_studio_db(
        studio_home,
        {
            "chat_memory_enabled": True,
            "personalization": {
                "nickname": "alice",
                "apiKey": "should-never-export",
            },
            "hub_hf_endpoint": "https://hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234@mirror.local",
        },
    )

    out_file = tmp_path / "scrubbed.yaml"
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(studio_home)],
    )
    assert res.exit_code == 0, res.output
    doc = yaml.safe_load(out_file.read_text(encoding = "utf-8"))
    assert doc["portable"] == {"chat_memory_enabled": True}
    assert "personalization" not in doc["portable"]
    assert "hub_hf_endpoint" not in doc["portable"]
    assert "Warning:" in res.output


def test_import_into_fresh_install_applies_portable_and_skips_machine(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"
    _seed_studio_db(
        source_home,
        {
            "chat_memory_enabled": True,
            "hub_source": "modelscope",
            "projects_home": "/old/machine/projects",
            "vram_budget_fraction": 0.9,
            "studio_identity_secret": "keep-local-secret",
        },
    )

    exported = tmp_path / "settings.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(exported), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output

    # Dry run must show diff and not create studio.db
    dry_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exported), "--dry-run", "--studio-home", str(target_home)],
    )
    assert dry_res.exit_code == 0, dry_res.output
    assert "new install (will create)" in dry_res.output
    assert "+ [portable] chat_memory_enabled: true" in dry_res.output
    assert '+ [portable] hub_source: "modelscope"' in dry_res.output
    assert (
        "Skipped machine-specific settings (2): projects_home, vram_budget_fraction"
        in dry_res.output
    )
    assert "Dry run: no changes applied." in dry_res.output
    assert not (target_home / "studio.db").exists()

    # Apply portable only with --yes
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exported), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert "Applied 2 added, 0 changed, 0 removed setting(s)." in imp_res.output
    assert _read_db_rows(target_home) == {
        "chat_memory_enabled": True,
        "hub_source": "modelscope",
    }

    # Re-importing the same file is a no-op even without --yes
    noop_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exported), "--studio-home", str(target_home)],
    )
    assert noop_res.exit_code == 0, noop_res.output
    assert "No changes to apply (unchanged: 2)." in noop_res.output

    # Re-importing with --include-machine applies the 2 machine-specific keys
    mach_res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(exported),
            "--include-machine",
            "--yes",
            "--studio-home",
            str(target_home),
        ],
    )
    assert mach_res.exit_code == 0, mach_res.output
    assert "+ [machine_specific] projects_home" in mach_res.output
    assert "+ [machine_specific] vram_budget_fraction: 0.9" in mach_res.output
    assert _read_db_rows(target_home) == {
        "chat_memory_enabled": True,
        "hub_source": "modelscope",
        "projects_home": "/old/machine/projects",
        "vram_budget_fraction": 0.9,
    }


def test_import_merge_vs_replace_preserves_secrets_and_unscoped_keys(tmp_path):
    target_home = tmp_path / "target"
    _seed_studio_db(
        target_home,
        {
            "chat_memory_enabled": False,
            "download_speed_limit_mbps": 25,
            "projects_home": "/keep/my/projects",
            "studio_identity_secret": "local-secret-must-survive",
            "translate_history": [{"q": "hello"}],
        },
    )

    doc_path = tmp_path / "incoming.yaml"
    doc_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "chat_memory_enabled": True,
                    "hub_source": "huggingface",
                },
                "machine_specific": {
                    "vram_budget_fraction": 0.75,
                },
            }
        ),
        encoding = "utf-8",
    )

    # Replace portable-only: removes download_speed_limit_mbps, updates chat_memory_enabled,
    # adds hub_source, and preserves projects_home, studio_identity_secret, and translate_history.
    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(doc_path),
            "--replace",
            "--yes",
            "--studio-home",
            str(target_home),
        ],
    )
    assert res.exit_code == 0, res.output
    assert '+ [portable] hub_source: "huggingface"' in res.output
    assert "~ [portable] chat_memory_enabled: false -> true" in res.output
    assert "- [portable] download_speed_limit_mbps: 25" in res.output

    assert _read_db_rows(target_home) == {
        "chat_memory_enabled": True,
        "hub_source": "huggingface",
        "projects_home": "/keep/my/projects",
        "studio_identity_secret": "local-secret-must-survive",
        "translate_history": [{"q": "hello"}],
    }


def test_import_non_interactive_without_yes_refuses_mutation(tmp_path):
    target_home = tmp_path / "target"
    doc_path = tmp_path / "incoming.yaml"
    doc_path.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"chat_memory_enabled": True}}),
        encoding = "utf-8",
    )

    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(doc_path), "--studio-home", str(target_home)],
    )
    assert res.exit_code == 1
    assert "Refusing to apply settings without confirmation" in res.output
    assert not (target_home / "studio.db").exists()


def test_import_interactive_confirmation_accept_and_decline(tmp_path, monkeypatch):
    target_home = tmp_path / "target"
    doc_path = tmp_path / "incoming.yaml"
    doc_path.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"chat_memory_enabled": True}}),
        encoding = "utf-8",
    )

    monkeypatch.setattr(settings_cmd, "_stdin_is_interactive", lambda: True)

    decline_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(doc_path), "--studio-home", str(target_home)],
        input = "n\n",
    )
    assert decline_res.exit_code == 0, decline_res.output
    assert "Aborted; no changes applied." in decline_res.output
    assert not (target_home / "studio.db").exists()

    accept_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(doc_path), "--studio-home", str(target_home)],
        input = "y\n",
    )
    assert accept_res.exit_code == 0, accept_res.output
    assert "Applied 1 added, 0 changed, 0 removed setting(s)." in accept_res.output
    assert _read_db_rows(target_home) == {"chat_memory_enabled": True}


def test_import_from_stdin(tmp_path):
    target_home = tmp_path / "target"
    payload = yaml.safe_dump({"schema_version": 1, "portable": {"studio_mcp_enabled": True}})
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", "-", "--yes", "--studio-home", str(target_home)],
        input = payload,
    )
    assert res.exit_code == 0, res.output
    assert _read_db_rows(target_home) == {"studio_mcp_enabled": True}


@pytest.mark.parametrize(
    ("doc", "expected_error"),
    [
        (
            {"schema_version": 99, "portable": {}},
            "Unsupported or missing schema_version",
        ),
        (
            {"schema_version": True, "portable": {}},
            "Unsupported or missing schema_version",
        ),
        (
            {"schema_version": 1, "portable": {"studio_identity_secret": "abc"}},
            "excluded or secret setting",
        ),
        (
            {"schema_version": 1, "portable": {"hf_token": "hf_12345678901234567890"}},
            "excluded or secret setting",
        ),
        (
            {"schema_version": 1, "portable": {"projects_home": "/tmp/p"}},
            "belongs in 'machine_specific', not 'portable'",
        ),
        (
            {"schema_version": 1, "machine_specific": {"chat_memory_enabled": True}},
            "belongs in 'portable', not 'machine_specific'",
        ),
        (
            {"schema_version": 1, "portable": {"totally_unknown_key": 1}},
            "Unknown setting 'totally_unknown_key'",
        ),
        (
            {
                "schema_version": 1,
                "portable": {"personalization": {"authToken": "secret-val"}},
            },
            "secret-like nested key",
        ),
        (
            {
                "schema_version": 1,
                "portable": {
                    "hub_hf_endpoint": "https://user:sk-proj-abcdefghijklmnop1234@example.com"
                },
            },
            "secret/token-like value",
        ),
        (
            {
                "schema_version": 1,
                "portable": {"personalization": {"bio": "-----BEGIN PRIVATE KEY-----\nabc"}},
            },
            "secret/token-like value",
        ),
        (
            {"schema_version": 1, "extra_top_key": 1, "portable": {}},
            "Unsupported top-level key",
        ),
    ],
)
def test_import_rejects_invalid_or_secret_documents(tmp_path, doc, expected_error):
    target_home = tmp_path / "target"
    doc_path = tmp_path / "bad.yaml"
    doc_path.write_text(yaml.safe_dump(doc), encoding = "utf-8")

    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(doc_path), "--yes", "--studio-home", str(target_home)],
    )
    assert res.exit_code == 1
    assert expected_error in res.output
    assert not (target_home / "studio.db").exists()


def test_import_rejects_non_finite_float_and_yaml_date(tmp_path):
    target_home = tmp_path / "target"

    nan_file = tmp_path / "nan.yaml"
    nan_file.write_text(
        "schema_version: 1\nportable:\n  download_speed_limit_mbps: .nan\n",
        encoding = "utf-8",
    )
    res_nan = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(nan_file), "--yes", "--studio-home", str(target_home)],
    )
    assert res_nan.exit_code == 1
    assert "non-finite float" in res_nan.output

    date_file = tmp_path / "date.yaml"
    date_file.write_text(
        "schema_version: 1\nportable:\n  hub_source: 2026-01-01\n",
        encoding = "utf-8",
    )
    res_date = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(date_file), "--yes", "--studio-home", str(target_home)],
    )
    assert res_date.exit_code == 1
    assert "unsupported value type" in res_date.output


def test_import_detects_bool_vs_int_change(tmp_path):
    target_home = tmp_path / "target"
    _seed_studio_db(target_home, {"chat_memory_enabled": 1})

    doc_path = tmp_path / "bool.yaml"
    doc_path.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"chat_memory_enabled": True}}),
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(doc_path), "--yes", "--studio-home", str(target_home)],
    )
    assert res.exit_code == 0, res.output
    assert "~ [portable] chat_memory_enabled: 1 -> true" in res.output
    rows = _read_db_rows(target_home)
    assert rows["chat_memory_enabled"] is True


def test_settings_help_subcommands():
    res = runner.invoke(unsloth_cli.app, ["settings", "--help"])
    assert res.exit_code == 0, res.output
    assert "export" in res.output
    assert "import" in res.output


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("portable", "systemone_model", {}),
        ("portable", "systemone_model", ""),
        ("portable", "systemone_model", "org/missing"),
        ("portable", "systemone_model", "connection:only-provider"),
        ("portable", "systemone_model", "laya-ft:missing-local-run"),
        ("portable", "systemone_backend", "invalid-backend"),
        ("portable", "systemone_native_ctx", 64),
        ("portable", "systemone_connection_modalities", {"input_modalities": ["image"]}),
        ("portable", "chat_memory_enabled", "yes"),
        ("portable", "first_token_timeout_minutes", True),
        ("portable", "max_upload_size_mb", 0),
        ("portable", "tool_result_max_chars", 500),
        ("portable", "hub_source", "unknown-hub"),
        ("portable", "ml_library_warmup_features", ["bogus"]),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": "not-a-dict"}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"temperature": []}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"temperature": 9}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"top_p": 1.5}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"top_k": 200}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"top_k": 1.5}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"min_p": -0.1}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"repetition_penalty": 0.5}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"presence_penalty": 3.0}}),
        ("portable", "model_sampling_defaults", {"unsloth/Qwen3-8B": {"unknown_param": 1}}),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"engine": "vllm", "engine_parallelism": []}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"unknown_override_key": 1}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--host", "0.0.0.0"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["bare-positional"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--ctx-size"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--ctx_size"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--api_key", "secret"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["-np8"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--chat_template_file", "my_template"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--ctx-size", "--flash-attn"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--ctx-size", "not-an-int"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["-ctk", "fp4"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--split-mode", "bogus"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--gpu-layers", "nope"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--tensor-split", "0,0"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"llama_extra_args": ["--reasoning-budget", "-5"]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"spec_draft_model": "bare-local-dir"}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"gpu_ids": [0, 0]}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"mlx_kv_bits": 7}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"mlx_kv_bits": 4.5}},
        ),
        (
            "portable",
            "openai_api_auto_switch_overrides",
            {"org/model": {"mlx_kv_bits": True}},
        ),
        ("portable", "openai_api_model_aliases", {"alias": "model"}),
        (
            "portable",
            "openai_api_model_aliases",
            [{"name": "default", "model": "unsloth/Qwen3-8B"}],
        ),
        (
            "portable",
            "openai_api_model_aliases",
            [{"name": "fast", "model": "unsloth/Qwen3-8B", "load_settings": {"unknown": True}}],
        ),
        (
            "portable",
            "openai_api_model_aliases",
            [{"name": "fast", "model": "unsloth/Qwen3-8B", "load_settings": {"max_seq_length": 0}}],
        ),
        (
            "portable",
            "openai_api_model_aliases",
            [
                {
                    "name": "fast",
                    "model": "unsloth/Qwen3-8B",
                    "load_settings": {"kv_cache_dtype": "fp4"},
                }
            ],
        ),
        (
            "portable",
            "openai_api_model_aliases",
            [
                {
                    "name": "fast",
                    "model": "unsloth/Qwen3-8B",
                    "load_settings": {"speculative_type": "eagle3"},
                }
            ],
        ),
        ("portable", "computer_use_allowed_apps", [123]),
        ("portable", "personalization", ["not-a-dict"]),
        ("portable", "personalization", {"saved": []}),
        ("portable", "personalization", {"paletteSaved": "yes"}),
        ("portable", "personalization", {"customizationSaved": 1}),
        ("portable", "client_preferences", {"saved": []}),
        ("portable", "personalization", {"appearance": {"theme": "neon"}}),
        ("portable", "personalization", {"appearance": {"theme": []}}),
        ("portable", "personalization", {"appearance": {"customization": {"chatWidth": {}}}}),
        ("portable", "personalization", {"appearance": {"customization": {"sentAttachments": []}}}),
        ("portable", "personalization", {"appearance": {"customization": {"reduceMotion": {}}}}),
        (
            "portable",
            "personalization",
            {"appearance": {"customization": {"sidebarMenu": [{"id": []}]}}},
        ),
        (
            "portable",
            "personalization",
            {"appearance": {"customization": {"sidebarNav": [{"id": {}}]}}},
        ),
        (
            "portable",
            "personalization",
            {"appearance": {"customization": {"sidebarNavAuto": [[]]}}},
        ),
        ("portable", "personalization", {"appearance": {"customization": {"uiFontSize": 99}}}),
        (
            "portable",
            "personalization",
            {"appearance": {"customization": {"colors": {"dark": {"accent": "not-a-hex"}}}}},
        ),
        ("portable", "personalization", {"profile": {"avatarShape": "triangle"}}),
        (
            "portable",
            "personalization",
            {"profile": {"avatarDataUrl": "https://evil.example/a.png"}},
        ),
        ("portable", "client_preferences", {"interfaceScale": 500}),
        ("portable", "client_preferences", {"interfaceScale": True}),
        ("portable", "client_preferences", {"browser": {"searchEngine": "yahoo"}}),
        ("portable", "client_preferences", {"browser": {"defaultZoom": 9.0}}),
        ("portable", "client_preferences", {"chat": {"pastedTextMinChars": 1234}}),
        ("portable", "client_preferences", {"material": {"material": "wood"}}),
        ("portable", "client_preferences", {"translate": {"modelId": ""}}),
        ("machine_specific", "vram_budget_fraction", 1.5),
        ("machine_specific", "vram_budget_fraction", True),
        ("machine_specific", "lan_access_port", 70000),
        ("machine_specific", "lan_access_addresses", ["127.0.0.1"]),
        ("machine_specific", "lan_access_addresses", ["not-an-ip"]),
        ("machine_specific", "systemone_device", "tpu"),
        ("machine_specific", "projects_home", 42),
        ("machine_specific", "projects_home", ""),
        ("machine_specific", "projects_home", "relative/projects"),
        ("machine_specific", "projects_home_history", ["relative/history"]),
        ("machine_specific", "hugging_face_cache_home", "relative/cache"),
        ("machine_specific", "hugging_face_cache_history", ["./cache"]),
        ("machine_specific", "trusted_tool_folders", ["../outside"]),
        ("machine_specific", "custom_llama_cpp_path", "llama-server"),
    ],
)
def test_import_rejects_invalid_setting_value_shapes(tmp_path, section, key, bad_value):
    target_home = tmp_path / "target"
    doc_path = tmp_path / "bad_shape.yaml"
    doc_path.write_text(
        yaml.safe_dump({"schema_version": 1, section: {key: bad_value}}),
        encoding = "utf-8",
    )

    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(doc_path),
            "--include-machine",
            "--yes",
            "--studio-home",
            str(target_home),
        ],
    )
    assert res.exit_code == 1
    assert key in res.output
    assert not (target_home / "studio.db").exists()


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "https://alice:plain-password@example.test",
        "https://alice@example.test",
        "alice:plain-password@example.test",
        "http://remote.example.test",
        "http://127.0.0.1:8080",
        "https://localhost:8443",
        "http://[::1]:8080",
        "https://example.test/?token=abc",
        "ftp://example.test",
    ],
)
def test_hub_endpoint_rejects_credentials_and_unsafe_urls_on_import_and_export(
    tmp_path, bad_endpoint
):
    # Import rejects it
    target_home = tmp_path / "target"
    doc_path = tmp_path / "bad_endpoint.yaml"
    doc_path.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"hub_hf_endpoint": bad_endpoint}}),
        encoding = "utf-8",
    )
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(doc_path), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 1
    assert not (target_home / "studio.db").exists()

    # Export scrubs it
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {"chat_memory_enabled": True, "hub_hf_endpoint": bad_endpoint},
    )
    out_file = tmp_path / "exported.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    doc = yaml.safe_load(out_file.read_text(encoding = "utf-8"))
    assert "hub_hf_endpoint" not in doc["portable"]
    assert "plain-password" not in out_file.read_text(encoding = "utf-8")


def test_valid_hub_endpoints_and_plain_email_round_trip(tmp_path):
    for endpoint in ("https://hf-mirror.com", ""):
        source_home = tmp_path / f"src_{abs(hash(endpoint))}"
        target_home = tmp_path / f"dst_{abs(hash(endpoint))}"
        _seed_studio_db(
            source_home,
            {
                "hub_hf_endpoint": endpoint,
                "personalization": {"contact": "alice@example.test"},
            },
        )
        out_file = tmp_path / f"out_{abs(hash(endpoint))}.yaml"
        exp_res = runner.invoke(
            unsloth_cli.app,
            ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
        )
        assert exp_res.exit_code == 0, exp_res.output
        imp_res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(out_file), "--yes", "--studio-home", str(target_home)],
        )
        assert imp_res.exit_code == 0, imp_res.output
        assert _read_db_rows(target_home) == {
            "hub_hf_endpoint": endpoint,
            "personalization": {"contact": "alice@example.test"},
        }


def test_embedded_url_userinfo_in_other_settings_is_rejected_and_scrubbed(tmp_path):
    secret_url = "see https://alice:plain-password@example.test/path"
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {"personalization": {"notes": secret_url}, "chat_memory_enabled": True},
    )
    out_file = tmp_path / "out.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "plain-password" not in out_file.read_text(encoding = "utf-8")

    doc_path = tmp_path / "bad.yaml"
    doc_path.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "portable": {"personalization": {"notes": secret_url}}}
        ),
        encoding = "utf-8",
    )
    target_home = tmp_path / "target"
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(doc_path), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 1
    assert not (target_home / "studio.db").exists()


def test_resettable_null_limits_and_valid_alias_load_settings_round_trip(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"
    _seed_studio_db(
        source_home,
        {
            "sandbox_memory_limit_gb": None,
            "vram_budget_fraction": None,
            "openai_api_model_aliases": [
                {
                    "name": "fast-qwen",
                    "model": "unsloth/Qwen3-8B",
                    "load_settings": {
                        "max_seq_length": 32768,
                        "kv_cache_dtype": "q8_0",
                        "speculative_type": "mtp",
                    },
                }
            ],
        },
    )

    exported = tmp_path / "resettable.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(exported), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output

    # Portable-only import succeeds even when machine_specific contains vram_budget_fraction: null
    imp_portable = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exported), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_portable.exit_code == 0, imp_portable.output
    assert _read_db_rows(target_home) == {
        "sandbox_memory_limit_gb": None,
        "openai_api_model_aliases": [
            {
                "name": "fast-qwen",
                "model": "unsloth/Qwen3-8B",
                "load_settings": {
                    "max_seq_length": 32768,
                    "kv_cache_dtype": "q8_0",
                    "speculative_type": "mtp",
                },
            }
        ],
    }

    # --include-machine also imports vram_budget_fraction: null cleanly
    imp_machine = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(exported),
            "--include-machine",
            "--yes",
            "--studio-home",
            str(target_home),
        ],
    )
    assert imp_machine.exit_code == 0, imp_machine.output
    assert _read_db_rows(target_home)["vram_budget_fraction"] is None


def test_import_accepts_flow_style_yaml(tmp_path):
    target_home = tmp_path / "target"
    flow_file = tmp_path / "flow.yaml"
    flow_file.write_text(
        "{schema_version: 1, portable: {chat_memory_enabled: true}}\n",
        encoding = "utf-8",
    )

    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(flow_file), "--yes", "--studio-home", str(target_home)],
    )
    assert res.exit_code == 0, res.output
    assert _read_db_rows(target_home) == {"chat_memory_enabled": True}


def test_import_preview_redacts_secret_like_existing_db_values(tmp_path):
    target_home = tmp_path / "target"
    _seed_studio_db(
        target_home,
        {
            "personalization": {
                "profile": {"nickname": "alice"},
                "apiKey": "super-secret-existing-key",
            },
            "hub_hf_endpoint": "https://alice:db-secret-pass@example.test",
        },
    )

    incoming = tmp_path / "incoming.yaml"
    incoming.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "personalization": {"profile": {"nickname": "bob"}},
                },
            }
        ),
        encoding = "utf-8",
    )

    # Change personalization (~) and remove hub_hf_endpoint (-) under --replace:
    # neither existing secret should appear in diff preview output.
    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(incoming),
            "--replace",
            "--yes",
            "--studio-home",
            str(target_home),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "super-secret-existing-key" not in res.output
    assert "db-secret-pass" not in res.output
    assert "~ [portable] personalization: <redacted> ->" in res.output
    assert "- [portable] hub_hf_endpoint: <redacted>" in res.output
    assert _read_db_rows(target_home) == {"personalization": {"profile": {"nickname": "bob"}}}


def test_valid_nested_client_preferences_and_personalization_round_trip(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"
    payload = {
        "client_preferences": {
            "interfaceScale": 125,
            "timeFormat": "24h",
            "spellcheck": True,
            "browser": {"searchEngine": "brave", "defaultZoom": 1.25},
            "chat": {"sendShortcut": "enter", "pastedTextMinChars": 4000},
            "material": {"material": "frosted", "strength": {"light": 40, "dark": 60}},
            "translate": {"modelId": "translategemma-4b"},
        },
        "personalization": {
            "version": 1,
            "profile": {"displayName": "Alice", "avatarShape": "rounded"},
            "appearance": {
                "theme": "dark",
                "palette": "matcha",
                "customization": {
                    "colors": {"dark": {"accent": "#22cc88"}},
                    "uiFontSize": 15,
                    "contrast": 60,
                },
            },
        },
    }
    _seed_studio_db(source_home, payload)
    exported = tmp_path / "nested.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(exported), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exported), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert _read_db_rows(target_home) == payload
    assert "Restart Unsloth Studio" not in imp_res.output


def test_import_reports_restart_requirement_for_hub_and_process_settings(tmp_path):
    target_home = tmp_path / "target"
    incoming = tmp_path / "hub.yaml"
    incoming.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "hub_hf_endpoint": "https://hf-mirror.com",
                    "hub_source": "modelscope",
                },
            }
        ),
        encoding = "utf-8",
    )

    dry_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(incoming), "--dry-run", "--studio-home", str(target_home)],
    )
    assert dry_res.exit_code == 0, dry_res.output
    assert "Restart Unsloth Studio (if currently running)" in dry_res.output
    assert "hub_hf_endpoint, hub_source" in dry_res.output

    apply_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(incoming), "--yes", "--studio-home", str(target_home)],
    )
    assert apply_res.exit_code == 0, apply_res.output
    assert (
        "Restart Unsloth Studio (if currently running) to reload: hub_hf_endpoint, hub_source."
        in apply_res.output
    )


def test_cross_os_machine_paths_skip_on_portable_import_and_reject_on_include_machine(tmp_path):
    target_home = tmp_path / "target"
    other_os_path = (
        "/home/alice/projects" if sys.platform == "win32" else r"C:\Users\alice\projects"
    )
    incoming = tmp_path / "cross_os.yaml"
    incoming.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {"chat_memory_enabled": True},
                "machine_specific": {
                    "projects_home": other_os_path,
                    "projects_home_history": [other_os_path],
                },
            }
        ),
        encoding = "utf-8",
    )

    # Portable-only import succeeds and skips the other-OS machine paths
    portable_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(incoming), "--yes", "--studio-home", str(target_home)],
    )
    assert portable_res.exit_code == 0, portable_res.output
    assert _read_db_rows(target_home) == {"chat_memory_enabled": True}

    # --include-machine rejects paths that are not absolute on this host OS
    machine_res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(incoming),
            "--include-machine",
            "--yes",
            "--studio-home",
            str(target_home),
        ],
    )
    assert machine_res.exit_code == 1
    assert "not a valid absolute path for this OS" in machine_res.output


@pytest.mark.parametrize(
    "secret_url",
    [
        "https://example.test/?access_token=abc123",
        "https://example.test/?apiKey=secret-value",
        "https://example.test/#id_token=xyz789&state=1",
        "https://example.test/?X-Amz-Signature=deadbeef",
    ],
)
def test_url_query_and_fragment_credentials_are_scrubbed_rejected_and_redacted(
    tmp_path, secret_url
):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "personalization": {"profile": {"greetingText": secret_url}},
            "chat_memory_enabled": True,
        },
    )

    # Export scrubs it
    out_file = tmp_path / "out.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert secret_url not in out_file.read_text(encoding = "utf-8")
    doc = yaml.safe_load(out_file.read_text(encoding = "utf-8"))
    assert "personalization" not in doc["portable"]

    # Import rejects it
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {"personalization": {"profile": {"greetingText": secret_url}}},
            }
        ),
        encoding = "utf-8",
    )
    target_home = tmp_path / "target"
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_file), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 1
    assert not (target_home / "studio.db").exists()

    # Existing DB value with query/fragment credential is redacted in diff preview
    clean_file = tmp_path / "clean.yaml"
    clean_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "personalization": {"profile": {"greetingText": "https://example.test/?page=2"}}
                },
            }
        ),
        encoding = "utf-8",
    )
    preview_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(clean_file), "--dry-run", "--studio-home", str(source_home)],
    )
    assert preview_res.exit_code == 0, preview_res.output
    assert secret_url not in preview_res.output
    assert "~ [portable] personalization: <redacted> ->" in preview_res.output


def test_include_machine_rejects_denied_system_root_and_sensitive_paths(tmp_path):
    target_home = tmp_path / "target"
    denied_sys = r"C:\Windows" if sys.platform == "win32" else "/etc"
    root_path = "C:\\" if sys.platform == "win32" else "/"
    ssh_path = str(tmp_path / ".ssh" / "cache")
    aws_path = str(tmp_path / ".aws" / "projects")

    cases = [
        ({"hugging_face_cache_home": denied_sys}, "denied system folder"),
        ({"hugging_face_cache_home": root_path}, "filesystem or drive root"),
        ({"hugging_face_cache_home": ssh_path}, "credential or sensitive config folder"),
        ({"projects_home": aws_path}, "credential or sensitive config folder"),
        ({"trusted_tool_folders": [denied_sys]}, "denied system folder"),
    ]
    for idx, (machine_payload, expected_msg) in enumerate(cases):
        doc_path = tmp_path / f"bad_path_{idx}.yaml"
        doc_path.write_text(
            yaml.safe_dump({"schema_version": 1, "machine_specific": machine_payload}),
            encoding = "utf-8",
        )
        res = runner.invoke(
            unsloth_cli.app,
            [
                "settings",
                "import",
                str(doc_path),
                "--include-machine",
                "--yes",
                "--studio-home",
                str(target_home),
            ],
        )
        assert res.exit_code == 1
        assert expected_msg in res.output
        assert not (target_home / "studio.db").exists()


def test_import_warns_restart_for_runtime_settings_and_validates_good_overrides(tmp_path):
    target_home = tmp_path / "target"
    incoming = tmp_path / "runtime.yaml"
    incoming.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "systemone_native_ctx": 32768,
                    "openai_api_auto_switch_overrides": {
                        "unsloth/Qwen3-8B": {
                            "engine": "vllm",
                            "engine_parallelism": "tensor",
                            "max_seq_length": 32768,
                            "llama_extra_args": [
                                "--flash-attn",
                                "on",
                                "--ctx-size",
                                "8192",
                                "--reasoning-budget",
                                "-1",
                                "-ctk",
                                "q8_0",
                            ],
                            "spec_draft_model": "unsloth/Qwen3-0.6B",
                            "gpu_ids": [0, 1],
                            "tensor_split": [0.5, 0.5],
                        }
                    },
                },
                "machine_specific": {
                    "systemone_device": "gpu",
                    "rag_embedding_device": "cpu",
                },
            }
        ),
        encoding = "utf-8",
    )

    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(incoming),
            "--include-machine",
            "--yes",
            "--studio-home",
            str(target_home),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "rag_embedding_device" in res.output
    assert "systemone_device" in res.output
    assert "systemone_native_ctx" in res.output
    assert "Restart Unsloth Studio (if currently running)" in res.output


def test_local_rag_paths_and_pending_resolution_are_excluded_from_portable_transfer(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"
    _seed_studio_db(
        source_home,
        {
            "chat_memory_enabled": True,
            "rag_embedding_model": "/home/alice/models/bge-m3.gguf",
            "rag_embedding_backend": "llama",
            "rag_embedding_resolution": {
                "model": "BAAI/bge-m3",
                "download_pending": True,
                "gguf_files": ["bge-m3-Q8_0.gguf"],
            },
            "model_picker_pinned": ["unsloth/Qwen3-8B", "/home/alice/models/local.gguf"],
            "openai_api_model_aliases": [
                {"name": "hub-alias", "model": "unsloth/Qwen3-8B"},
                {"name": "local-alias", "model": "/home/alice/models/local.gguf"},
            ],
            "model_sampling_defaults": {
                "unsloth/Qwen3-8B": {"temperature": 0.6},
                "/home/alice/models/local.gguf": {"temperature": 0.2},
            },
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-8B": {
                    "max_seq_length": 32768,
                    "spec_draft_model": "/home/alice/models/draft.gguf",
                    "llama_extra_args": ["--lora", "/home/alice/loras/adapter.gguf"],
                },
                "unsloth/Llama-3": {
                    "spec_draft_model": "/home/alice/models/only-local-draft",
                },
            },
        },
    )

    exported = tmp_path / "portable.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(exported), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "Warning:" in exp_res.output

    doc = yaml.safe_load(exported.read_text(encoding = "utf-8"))
    assert "rag_embedding_model" not in doc["portable"]
    assert "rag_embedding_backend" not in doc["portable"]
    assert "rag_embedding_resolution" not in doc["portable"]
    assert doc["portable"]["model_picker_pinned"] == ["unsloth/Qwen3-8B"]
    assert doc["portable"]["openai_api_model_aliases"] == [
        {"name": "hub-alias", "model": "unsloth/Qwen3-8B"}
    ]
    assert doc["portable"]["model_sampling_defaults"] == {"unsloth/Qwen3-8B": {"temperature": 0.6}}
    assert doc["portable"]["openai_api_auto_switch_overrides"] == {
        "unsloth/Qwen3-8B": {"max_seq_length": 32768}
    }

    # The exported file imports cleanly onto a fresh destination machine
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exported), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 0, imp_res.output

    # Hand-edited imports containing a local RAG path, local drafter path, or rag_embedding_resolution are rejected
    for bad_portable in (
        {"rag_embedding_model": "/home/alice/models/bge-m3.gguf"},
        {"rag_embedding_resolution": {"model": "BAAI/bge-m3", "download_pending": True}},
        {"model_picker_pinned": ["/home/alice/models/local.gguf"]},
        {"openai_api_model_aliases": [{"name": "a", "model": r"C:\models\a.gguf"}]},
        {
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-8B": {"spec_draft_model": "/home/alice/models/draft.gguf"}
            }
        },
        {
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-8B": {"llama_extra_args": ["--lora", "/home/alice/a.gguf"]}
            }
        },
        {
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-8B": {"llama_extra_args": ["--lora", "models/adapter.gguf"]}
            }
        },
        {
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-8B": {"llama_extra_args": ["--grammar-file", "my_grammar"]}
            }
        },
        {
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-8B": {"spec_draft_model": "drafts/qwen-draft.gguf"}
            }
        },
        {"rag_embedding_model": "models/local/bge-m3"},
        {"rag_embedding_model": "bge-m3.gguf"},
    ):
        bad_file = tmp_path / "bad_portable.yaml"
        bad_file.write_text(
            yaml.safe_dump({"schema_version": 1, "portable": bad_portable}),
            encoding = "utf-8",
        )
        bad_res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(bad_file), "--yes", "--studio-home", str(tmp_path / "t2")],
        )
        assert bad_res.exit_code == 1


def test_bare_existing_local_drafter_directory_is_scrubbed_on_export_and_rejected_on_import(
    tmp_path, monkeypatch
):
    source_home = tmp_path / "source"
    local_dir = tmp_path / "models" / "drafter"
    local_dir.mkdir(parents = True)
    monkeypatch.chdir(tmp_path)

    _seed_studio_db(
        source_home,
        {
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-8B": {
                    "max_seq_length": 16384,
                    "spec_draft_model": "models/drafter",
                }
            }
        },
    )

    exported = tmp_path / "exported.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(exported), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "Omitted local-path 'spec_draft_model'" in exp_res.output
    doc = yaml.safe_load(exported.read_text(encoding = "utf-8"))
    assert doc["portable"]["openai_api_auto_switch_overrides"] == {
        "unsloth/Qwen3-8B": {"max_seq_length": 16384}
    }

    bad_file = tmp_path / "bad_drafter.yaml"
    bad_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "unsloth/Qwen3-8B": {"spec_draft_model": "models/drafter"}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_file), "--yes", "--studio-home", str(tmp_path / "dst")],
    )
    assert imp_res.exit_code == 1


def test_bare_local_directory_under_studio_home_is_rejected_in_aliases_and_maps(tmp_path):
    target_home = tmp_path / "target_studio"
    (target_home / "models" / "drafter").mkdir(parents = True)

    for bad_portable in (
        {"openai_api_model_aliases": [{"name": "my-draft", "model": "models/drafter"}]},
        {"model_sampling_defaults": {"models/drafter": {"temperature": 0.5}}},
        {"openai_api_auto_switch_overrides": {"models/drafter": {"max_seq_length": 4096}}},
        {"rag_embedding_model": "models/drafter"},
    ):
        doc_path = tmp_path / "studio_home_local_dir.yaml"
        doc_path.write_text(
            yaml.safe_dump({"schema_version": 1, "portable": bad_portable}),
            encoding = "utf-8",
        )
        res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(doc_path), "--yes", "--studio-home", str(target_home)],
        )
        assert res.exit_code == 1
        assert not (target_home / "studio.db").exists()


@pytest.mark.parametrize(
    "secret_text",
    [
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        "Bearer abcdefghijklmnop1234567890",
        "Basic dXNlcjpzZWNyZXRwYXNzd29yZA==",
        "gsk_1234567890abcdefghij",
        "xai-1234567890abcdefghij",
        "glpat-1234567890abcdefghij",
        "ya29.a0AfH6SMC1234567890abcdefgh",
        "sk-unsloth-localtoken1234",
        "sk-or-v1-1234567890abcdef1234",
        "ASIA1234567890ABCDEF",
    ],
)
def test_compact_jwt_and_bearer_tokens_are_scrubbed_rejected_and_redacted(tmp_path, secret_text):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "personalization": {"profile": {"nickname": secret_text}},
            "chat_memory_enabled": True,
        },
    )

    out_file = tmp_path / "out.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert secret_text not in out_file.read_text(encoding = "utf-8")
    doc = yaml.safe_load(out_file.read_text(encoding = "utf-8"))
    assert "personalization" not in doc["portable"]

    bad_file = tmp_path / "bad_jwt.yaml"
    bad_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {"personalization": {"profile": {"nickname": secret_text}}},
            }
        ),
        encoding = "utf-8",
    )
    target_home = tmp_path / "target"
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_file), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 1
    assert not (target_home / "studio.db").exists()

    clean_file = tmp_path / "clean_nick.yaml"
    clean_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {"personalization": {"profile": {"nickname": "alice"}}},
            }
        ),
        encoding = "utf-8",
    )
    preview_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(clean_file), "--dry-run", "--studio-home", str(source_home)],
    )
    assert preview_res.exit_code == 0, preview_res.output
    assert secret_text not in preview_res.output
    assert "~ [portable] personalization: <redacted> ->" in preview_res.output


def test_apply_settings_import_aborts_on_concurrent_change_during_confirmation(tmp_path):
    target_home = tmp_path / "target"
    _seed_studio_db(
        target_home,
        {
            "chat_memory_enabled": False,
            "download_speed_limit_mbps": 25,
        },
    )

    doc = settings_cmd.parse_settings_document(
        yaml.safe_dump({"schema_version": 1, "portable": {"chat_memory_enabled": True}}),
        studio_home = target_home,
    )
    current, _, db_exists = settings_cmd.read_studio_settings(target_home)
    plan = settings_cmd.plan_settings_import(
        doc,
        current,
        studio_home = target_home,
        db_exists = db_exists,
        replace = True,
    )
    assert plan.removals == ["download_speed_limit_mbps"]

    # Simulate Studio mutating the setting while the CLI waits for confirmation.
    _seed_studio_db(
        target_home,
        {
            "chat_memory_enabled": False,
            "download_speed_limit_mbps": 100,
        },
    )

    with pytest.raises(settings_cmd.SettingsTransferError, match = "changed concurrently"):
        settings_cmd.apply_settings_import(target_home, plan)

    # Concurrent update must survive intact.
    assert _read_db_rows(target_home) == {
        "chat_memory_enabled": False,
        "download_speed_limit_mbps": 100,
    }


def test_portable_rag_resolution_and_legacy_llama_server_backend_round_trip(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"
    _seed_studio_db(
        source_home,
        {
            "rag_embedding_model": "BAAI/bge-m3",
            "rag_embedding_backend": "llama-server",
            "rag_embedding_resolution": {
                "model": "BAAI/bge-m3",
                "gguf_repo": "mirror/off-convention-GGUF",
                "backend": "llama",
                "download_pending": True,
                "gguf_files": ["bge-m3-Q8_0.gguf"],
            },
        },
    )

    exported = tmp_path / "rag_portable.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(exported), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "Stripped transient 'download_pending'" in exp_res.output

    doc = yaml.safe_load(exported.read_text(encoding = "utf-8"))
    assert doc["portable"]["rag_embedding_model"] == "BAAI/bge-m3"
    assert doc["portable"]["rag_embedding_backend"] == "llama-server"
    assert doc["portable"]["rag_embedding_resolution"] == {
        "model": "BAAI/bge-m3",
        "gguf_repo": "mirror/off-convention-GGUF",
        "backend": "llama",
        "gguf_files": ["bge-m3-Q8_0.gguf"],
    }

    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exported), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert _read_db_rows(target_home) == doc["portable"]

    # A resolution record carrying only download_pending (no repo/backend) is omitted on export
    pending_only_home = tmp_path / "pending_only"
    _seed_studio_db(
        pending_only_home,
        {
            "rag_embedding_resolution": {
                "model": "BAAI/bge-m3",
                "gguf_repo": None,
                "backend": None,
                "download_pending": True,
            }
        },
    )
    pending_out = tmp_path / "pending_only.yaml"
    p_res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "export",
            "--output",
            str(pending_out),
            "--studio-home",
            str(pending_only_home),
        ],
    )
    assert p_res.exit_code == 0, p_res.output
    p_doc = yaml.safe_load(pending_out.read_text(encoding = "utf-8"))
    assert "rag_embedding_resolution" not in p_doc["portable"]


def _seed_studio_provider(
    studio_home: Path,
    *,
    provider_id: str,
    display_name: str,
    provider_type: str = "openai",
    api_type: str = "chat_completions",
    models: list[str] | None = None,
    is_enabled: int = 1,
) -> None:
    studio_home.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(str(studio_home / "studio.db"))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_providers (
                id TEXT NOT NULL PRIMARY KEY,
                provider_type TEXT NOT NULL,
                display_name TEXT NOT NULL,
                base_url TEXT NOT NULL,
                is_enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                models_json TEXT NOT NULL DEFAULT '[]',
                api_type TEXT NOT NULL DEFAULT 'chat_completions'
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO llm_providers
            (id, provider_type, display_name, base_url, is_enabled, created_at, updated_at, models_json, api_type)
            VALUES (?, ?, ?, 'https://api.example.test/v1', ?, '2026-01-01', '2026-01-01', ?, ?)
            """,
            (
                provider_id,
                provider_type,
                display_name,
                is_enabled,
                json.dumps(models or []),
                api_type,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_systemone_catalog_and_connection_round_trip_and_local_finetune_omitted(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"

    # Catalog checkpoints round-trip cleanly without any saved connections
    for valid_model in ("laya-multilingual", "clef-flash"):
        doc_path = tmp_path / "sysone_ok.yaml"
        doc_path.write_text(
            yaml.safe_dump({"schema_version": 1, "portable": {"systemone_model": valid_model}}),
            encoding = "utf-8",
        )
        res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(doc_path), "--yes", "--studio-home", str(target_home)],
        )
        assert res.exit_code == 0, res.output
        assert _read_db_rows(target_home)["systemone_model"] == valid_model

    # Connection-backed SystemOne model requires an enabled Decision API provider listing that model
    conn_doc = tmp_path / "sysone_conn.yaml"
    conn_doc.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "systemone_model": "connection:ts-main:laya-cloud",
                    "systemone_connection_modalities": {
                        "name": "connection:ts-main:laya-cloud",
                        "input_modalities": ["text", "image"],
                    },
                },
            }
        ),
        encoding = "utf-8",
    )
    missing_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(conn_doc), "--yes", "--studio-home", str(target_home)],
    )
    assert missing_res.exit_code == 1
    assert "saved connection model" in missing_res.output

    # Non-decision provider fails even when enabled and listing the model
    _seed_studio_provider(
        target_home,
        provider_id = "ts-main",
        display_name = "OpenAI",
        provider_type = "openai",
        models = ["laya-cloud"],
        is_enabled = 1,
    )
    non_decision_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(conn_doc), "--yes", "--studio-home", str(target_home)],
    )
    assert non_decision_res.exit_code == 1

    # Decision provider without the requested model in its model list fails
    _seed_studio_provider(
        target_home,
        provider_id = "ts-main",
        display_name = "TypeSafe",
        provider_type = "typesafe",
        models = ["other-decision-model"],
        is_enabled = 1,
    )
    wrong_model_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(conn_doc), "--yes", "--studio-home", str(target_home)],
    )
    assert wrong_model_res.exit_code == 1

    # Decision provider listing the requested model succeeds
    _seed_studio_provider(
        target_home,
        provider_id = "ts-main",
        display_name = "TypeSafe",
        provider_type = "typesafe",
        models = ["laya-cloud"],
        is_enabled = 1,
    )
    ok_conn_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(conn_doc), "--yes", "--studio-home", str(target_home)],
    )
    assert ok_conn_res.exit_code == 0, ok_conn_res.output
    assert _read_db_rows(target_home)["systemone_model"] == "connection:ts-main:laya-cloud"

    # Connection-backed SystemOne model and modalities are omitted from portable exports with warnings
    conn_exp = tmp_path / "sysone_conn_export.yaml"
    conn_exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(conn_exp), "--studio-home", str(target_home)],
    )
    assert conn_exp_res.exit_code == 0, conn_exp_res.output
    assert "saved provider connection" in conn_exp_res.output
    exported_portable = yaml.safe_load(conn_exp.read_text(encoding = "utf-8"))["portable"]
    assert "systemone_model" not in exported_portable
    assert "systemone_connection_modalities" not in exported_portable

    # Local fine-tune outputs are omitted on portable export with a warning
    _seed_studio_db(
        source_home,
        {"chat_memory_enabled": True, "systemone_model": "laya-ft:my-local-run"},
    )
    out_file = tmp_path / "sysone_ft.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "host-local" in exp_res.output
    doc = yaml.safe_load(out_file.read_text(encoding = "utf-8"))
    assert "systemone_model" not in doc["portable"]


def test_legacy_rag_merge_clears_stale_rag_embedding_resolution(tmp_path):
    target_home = tmp_path / "target"
    _seed_studio_db(
        target_home,
        {
            "chat_memory_enabled": True,
            "rag_embedding_model": "nomic-ai/nomic-embed-text-v1.5",
            "rag_embedding_backend": "llama",
            "rag_embedding_resolution": {
                "model": "nomic-ai/nomic-embed-text-v1.5",
                "gguf_repo": "nomic-ai/nomic-embed-text-v1.5-GGUF",
                "backend": "llama",
                "gguf_files": ["nomic-embed-text-v1.5.Q8_0.gguf"],
            },
        },
    )

    # Merging an unrelated setting keeps rag_embedding_resolution intact
    unrelated = tmp_path / "unrelated.yaml"
    unrelated.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"download_speed_limit_mbps": 50}}),
        encoding = "utf-8",
    )
    res_unrelated = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(unrelated), "--yes", "--studio-home", str(target_home)],
    )
    assert res_unrelated.exit_code == 0, res_unrelated.output
    assert "rag_embedding_resolution" in _read_db_rows(target_home)

    # Merging a legacy backup with rag_embedding_* and no rag_embedding_resolution clears the stale row
    legacy = tmp_path / "legacy_rag.yaml"
    legacy.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "rag_embedding_model": "BAAI/bge-m3",
                    "rag_embedding_backend": "sentence-transformers",
                },
            }
        ),
        encoding = "utf-8",
    )
    dry_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(legacy), "--dry-run", "--studio-home", str(target_home)],
    )
    assert dry_res.exit_code == 0, dry_res.output
    assert "- [portable] rag_embedding_resolution:" in dry_res.output

    apply_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(legacy), "--yes", "--studio-home", str(target_home)],
    )
    assert apply_res.exit_code == 0, apply_res.output
    rows = _read_db_rows(target_home)
    assert "rag_embedding_resolution" not in rows
    assert rows["rag_embedding_model"] == "BAAI/bge-m3"
    assert rows["rag_embedding_backend"] == "sentence-transformers"
    assert rows["chat_memory_enabled"] is True


def test_read_studio_settings_propagates_stat_errors_instead_of_treating_as_missing(
    tmp_path, monkeypatch
):
    studio_home = tmp_path / "studio"
    _seed_studio_db(studio_home, {"chat_memory_enabled": False})
    db_path = studio_home / "studio.db"
    real_stat = os.stat

    def _deny_db_stat(path, *args, **kwargs):
        if Path(path) == db_path:
            raise PermissionError("Permission denied")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", _deny_db_stat)

    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--studio-home", str(studio_home)],
    )
    assert exp_res.exit_code == 1
    assert "Permission denied" in exp_res.output

    backup = tmp_path / "backup.yaml"
    backup.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"chat_memory_enabled": True}}),
        encoding = "utf-8",
    )
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(backup), "--dry-run", "--studio-home", str(studio_home)],
    )
    assert imp_res.exit_code == 1
    assert "Permission denied" in imp_res.output

    # Non-regular file at studio.db also fails loudly
    monkeypatch.setattr(os, "stat", real_stat)
    dir_home = tmp_path / "dir_db"
    (dir_home / "studio.db").mkdir(parents = True)
    dir_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--studio-home", str(dir_home)],
    )
    assert dir_res.exit_code == 1
    assert "not a regular file" in dir_res.output


@pytest.mark.parametrize(
    "payload",
    [
        {"portable": {"download_speed_limit_mbps": 10**400}},
        {"machine_specific": {"vram_budget_fraction": 10**400}},
        {"portable": {"model_sampling_defaults": {"org/model": {"temperature": 10**400}}}},
        {
            "portable": {
                "openai_api_auto_switch_overrides": {"org/model": {"mlx_ple_offload": 10**400}}
            }
        },
        {
            "portable": {
                "openai_api_auto_switch_overrides": {
                    "org/model": {"gpu_ids": [0, 1], "tensor_split": [10**400, 1]}
                }
            }
        },
        {
            "portable": {
                "openai_api_auto_switch_overrides": {
                    "org/model": {"gpu_ids": [0, 1], "tensor_split": [1e308, 1e308]}
                }
            }
        },
        {"portable": {"client_preferences": {"browser": {"defaultZoom": 10**400}}}},
    ],
)
def test_overflowing_numeric_values_raise_clean_validation_error(tmp_path, payload):
    doc = {"schema_version": 1, **payload}
    f = tmp_path / "overflow.json"
    f.write_text(json.dumps(doc), encoding = "utf-8")
    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(f),
            "--include-machine",
            "--dry-run",
            "--studio-home",
            str(tmp_path / "target"),
        ],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "Error:" in res.output


@pytest.mark.parametrize(
    ("setting_key", "token_key", "entry_value"),
    [
        (
            "model_sampling_defaults",
            "hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            {"temperature": 0.7},
        ),
        (
            "openai_api_auto_switch_overrides",
            "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            {"max_seq_length": 4096},
        ),
        (
            "model_sampling_defaults",
            "gsk_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            {"temperature": 0.5},
        ),
    ],
)
def test_credential_like_mapping_keys_are_scrubbed_rejected_and_redacted(
    tmp_path, setting_key, token_key, entry_value
):
    # 1. Export omits settings with credential-like mapping keys without leaking the token
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "chat_memory_enabled": True,
            setting_key: {token_key: entry_value},
        },
    )
    out_file = tmp_path / "export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert token_key not in exp_res.output
    exported_text = out_file.read_text(encoding = "utf-8")
    assert token_key not in exported_text
    doc = yaml.safe_load(exported_text)
    assert setting_key not in doc["portable"]

    # 2. Import rejects documents containing credential-like mapping keys without leaking the token
    bad_file = tmp_path / "bad_import.yaml"
    bad_file.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {setting_key: {token_key: entry_value}}}),
        encoding = "utf-8",
    )
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert imp_res.exit_code == 1
    assert "secret/token-like mapping key" in imp_res.output
    assert token_key not in imp_res.output

    # 3. Preview redacts existing DB values containing credential-like mapping keys
    clean_file = tmp_path / "clean_import.yaml"
    clean_file.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "portable": {setting_key: {"org/safe-model": entry_value}}}
        ),
        encoding = "utf-8",
    )
    preview_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(clean_file), "--dry-run", "--studio-home", str(source_home)],
    )
    assert preview_res.exit_code == 0, preview_res.output
    assert "<redacted>" in preview_res.output
    assert token_key not in preview_res.output


def test_invalid_utf8_and_surrogates_raise_clean_validation_error(tmp_path):
    bad_utf8 = tmp_path / "invalid_utf8.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00not valid utf8")
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_utf8), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "not valid UTF-8" in res.output

    # Unpaired UTF-16 surrogate escapes in JSON fail cleanly instead of crashing UTF-8 encoding
    bad_surrogate = tmp_path / "surrogate.json"
    bad_surrogate.write_text(
        '{"schema_version": 1, "portable": {"openai_api_auto_switch_overrides": {"org/m": {"chat_template_override": "\\ud800"}}}}',
        encoding = "utf-8",
    )
    surr_res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(bad_surrogate),
            "--dry-run",
            "--studio-home",
            str(tmp_path / "t"),
        ],
    )
    assert surr_res.exit_code == 1
    assert surr_res.exception is None or isinstance(surr_res.exception, SystemExit)
    assert "invalid Unicode/surrogate" in surr_res.output


def test_connection_backed_rag_models_omitted_on_export_and_verified_on_import(tmp_path):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "chat_memory_enabled": True,
            "rag_embedding_model": "connection:Scheduler/bge-m3",
            "rag_embedding_backend": "connection",
            "rag_embedding_resolution": {
                "model": "connection:Scheduler/bge-m3",
                "gguf_repo": None,
                "backend": "connection",
            },
            "rag_embedding_pinned": ["BAAI/bge-m3", "connection:Scheduler/bge-m3"],
        },
    )
    out_file = tmp_path / "rag_conn_export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "saved provider connection" in exp_res.output
    exported = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"]
    assert "rag_embedding_model" not in exported
    assert "rag_embedding_backend" not in exported
    assert "rag_embedding_resolution" not in exported
    assert exported["rag_embedding_pinned"] == ["BAAI/bge-m3"]

    # Manual import of connection-backed RAG config fails on a destination without that connection
    conn_backup = tmp_path / "rag_conn_import.yaml"
    conn_backup.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "rag_embedding_model": "connection:Scheduler/bge-m3",
                    "rag_embedding_backend": "connection",
                    "rag_embedding_resolution": {
                        "model": "connection:Scheduler/bge-m3",
                        "gguf_repo": None,
                        "backend": "connection",
                    },
                },
            }
        ),
        encoding = "utf-8",
    )
    empty_target = tmp_path / "empty_target"
    fail_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(conn_backup), "--yes", "--studio-home", str(empty_target)],
    )
    assert fail_res.exit_code == 1
    assert "connection" in fail_res.output

    # Manual import of connection-backed RAG config fails even when a matching enabled provider exists,
    # because offline CLI import cannot probe the remote /embeddings endpoint.
    _seed_studio_provider(
        empty_target, provider_id = "prov-1", display_name = "Scheduler", is_enabled = 1
    )
    for rag_payload in (
        {"rag_embedding_model": "connection:Scheduler/chat-only"},
        {"rag_embedding_backend": "connection"},
        {
            "rag_embedding_resolution": {
                "model": "connection:Scheduler/chat-only",
                "gguf_repo": None,
                "backend": "connection",
            }
        },
    ):
        doc_path = tmp_path / "rag_conn_case.yaml"
        doc_path.write_text(
            yaml.safe_dump({"schema_version": 1, "portable": rag_payload}),
            encoding = "utf-8",
        )
        res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(doc_path), "--yes", "--studio-home", str(empty_target)],
        )
        assert res.exit_code == 1
        assert "live endpoint verification" in res.output


def test_windows_serialized_llama_extra_args_limit_enforced_on_import(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_cmd.sys, "platform", "win32")

    # 24,576 raw UTF-8 bytes but 24,577 chars after list2cmdline spacing -> exceeds 24,575 budget
    too_long = tmp_path / "win_too_long.json"
    too_long.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "org/model": {"llama_extra_args": ["--tensor-split", "0" * 24561 + "1"]}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    fail_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(too_long), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert fail_res.exit_code == 1
    assert "Windows command line" in fail_res.output

    # Exactly 24,575 serialized chars fits the Windows CreateProcess reserve budget
    just_right = tmp_path / "win_just_right.json"
    just_right.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "org/model": {"llama_extra_args": ["--tensor-split", "0" * 24559 + "1"]}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    ok_res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(just_right),
            "--include-machine",
            "--dry-run",
            "--studio-home",
            str(tmp_path / "t"),
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output


@pytest.mark.parametrize(
    "yaml_text",
    [
        "schema_version: 1\nportable:\n  client_preferences: &c\n    self: *c\n",
        "schema_version: 1\nportable:\n  model_picker_pinned: &p\n    - *p\n",
        "schema_version: 1\nportable: &p\n  client_preferences: *p\n",
    ],
)
def test_cyclic_yaml_values_raise_clean_validation_error(tmp_path, yaml_text):
    cyclic_file = tmp_path / "cyclic.yaml"
    cyclic_file.write_text(yaml_text, encoding = "utf-8")
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(cyclic_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "cyclic reference" in res.output


def test_acyclic_shared_yaml_alias_is_accepted(tmp_path):
    shared_file = tmp_path / "shared_alias.yaml"
    shared_file.write_text(
        "schema_version: 1\n"
        "portable:\n"
        "  model_sampling_defaults:\n"
        "    org/model-a: &defaults\n"
        "      temperature: 0.7\n"
        "    org/model-b: *defaults\n",
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(shared_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert res.exit_code == 0, res.output


def test_connected_model_aliases_and_external_refs_omitted_on_export_and_verified_on_import(
    tmp_path,
):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "chat_memory_enabled": True,
            "chat_image_swap_model": "external::prov-1::gpt-4o",
            "model_picker_pinned_connected": ["external::prov-1::gpt-4o"],
            "model_sampling_defaults": {
                "external::prov-1::gpt-4o": {"temperature": 0.4},
                "unsloth/Qwen3-4B": {"temperature": 0.7},
            },
            "openai_api_model_aliases": [
                {"name": "fast", "model": "unsloth/Qwen3-4B"},
                {"name": "cloud", "model": "external::prov-1::gpt-4.1-mini"},
            ],
        },
    )
    out_file = tmp_path / "export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    exported = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"]
    assert "chat_image_swap_model" not in exported
    assert "model_picker_pinned_connected" not in exported
    assert list(exported["model_sampling_defaults"]) == ["unsloth/Qwen3-4B"]
    assert exported["openai_api_model_aliases"] == [{"name": "fast", "model": "unsloth/Qwen3-4B"}]

    # Manual import of external:: alias fails without a matching enabled provider
    alias_doc = tmp_path / "alias_conn.yaml"
    alias_doc.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_model_aliases": [
                        {"name": "cloud", "model": "external::prov-1::gpt-4.1-mini"}
                    ]
                },
            }
        ),
        encoding = "utf-8",
    )
    target_home = tmp_path / "target"
    fail_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(alias_doc), "--yes", "--studio-home", str(target_home)],
    )
    assert fail_res.exit_code == 1
    assert "saved connection model" in fail_res.output

    # Once the provider exists and is enabled in destination studio.db, the import succeeds
    _seed_studio_provider(target_home, provider_id = "prov-1", display_name = "Cloud", is_enabled = 1)
    ok_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(alias_doc), "--yes", "--studio-home", str(target_home)],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert _read_db_rows(target_home)["openai_api_model_aliases"] == [
        {"name": "cloud", "model": "external::prov-1::gpt-4.1-mini"}
    ]


def test_rpc_llama_extra_args_omitted_on_export_and_rejected_on_import(tmp_path):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "openai_api_auto_switch_overrides": {
                "org/model-a": {
                    "max_seq_length": 4096,
                    "llama_extra_args": ["--rpc", "127.0.0.1:50052"],
                },
                "org/rpc-only": {
                    "llama_extra_args": ["--rpc", "127.0.0.1:50052"],
                },
            }
        },
    )
    out_file = tmp_path / "rpc_export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "llama_extra_args" in exp_res.output
    overrides = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"][
        "openai_api_auto_switch_overrides"
    ]
    assert overrides == {"org/model-a": {"max_seq_length": 4096}}

    rpc_doc = tmp_path / "rpc_import.yaml"
    rpc_doc.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "org/model-a": {"llama_extra_args": ["--rpc", "127.0.0.1:50052"]}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(rpc_doc), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert imp_res.exit_code == 1
    assert "--rpc" in imp_res.output


def test_billion_laughs_yaml_alias_expansion_is_bounded(tmp_path):
    lines = [
        "schema_version: 1",
        "portable:",
        "  client_preferences:",
        "    a0: &a0 [1, 1]",
    ]
    for level in range(1, 26):
        prev = f"a{level - 1}"
        lines.append(f"    a{level}: &a{level} [*{prev}, *{prev}]")
    bomb_file = tmp_path / "alias_bomb.yaml"
    bomb_file.write_text("\n".join(lines) + "\n", encoding = "utf-8")

    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bomb_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "exceeds maximum expanded size" in res.output


def test_local_translate_custom_model_id_stripped_on_export_and_rejected_on_import(tmp_path):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "client_preferences": {
                "timeFormat": "24h",
                "translate": {
                    "modelId": "custom",
                    "customModel": {
                        "id": "/home/alice/models/local-translate.gguf",
                        "name": "Local Translate",
                        "sizeBytes": 1024,
                    },
                },
            }
        },
    )
    out_file = tmp_path / "translate_export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "client_preferences.translate" in exp_res.output
    exported_prefs = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"][
        "client_preferences"
    ]
    assert exported_prefs == {"timeFormat": "24h"}

    # Built-in modelId with stale local customModel keeps modelId and clears customModel
    stale_home = tmp_path / "stale_source"
    _seed_studio_db(
        stale_home,
        {
            "client_preferences": {
                "translate": {
                    "modelId": "hy-mt3-1.8b",
                    "customModel": {
                        "id": "/home/alice/models/local-translate.gguf",
                        "name": "Local Translate",
                    },
                }
            }
        },
    )
    stale_out = tmp_path / "stale_export.yaml"
    stale_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(stale_out), "--studio-home", str(stale_home)],
    )
    assert stale_res.exit_code == 0, stale_res.output
    stale_prefs = yaml.safe_load(stale_out.read_text(encoding = "utf-8"))["portable"][
        "client_preferences"
    ]
    assert stale_prefs == {"translate": {"modelId": "hy-mt3-1.8b", "customModel": None}}

    # Importing a local path in translate.customModel.id is rejected
    bad_import = tmp_path / "bad_translate.yaml"
    bad_import.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "client_preferences": {
                        "translate": {
                            "modelId": "custom",
                            "customModel": {
                                "id": "/home/alice/models/local-translate.gguf",
                                "name": "Local Translate",
                            },
                        }
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    bad_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_import), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert bad_res.exit_code == 1
    assert "local filesystem path" in bad_res.output

    # Portable HF repo ID in translate.customModel.id still round-trips cleanly
    good_import = tmp_path / "good_translate.yaml"
    good_import.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "client_preferences": {
                        "translate": {
                            "modelId": "custom",
                            "customModel": {
                                "id": "unsloth/gemma-4-26B-A4B-it-GGUF",
                                "name": "Gemma",
                                "variant": "Q4_K_M",
                                "sizeBytes": 1,
                            },
                        }
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    good_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(good_import), "--yes", "--studio-home", str(tmp_path / "t2")],
    )
    assert good_res.exit_code == 0, good_res.output
    assert (
        _read_db_rows(tmp_path / "t2")["client_preferences"]["translate"]["customModel"]["id"]
        == "unsloth/gemma-4-26B-A4B-it-GGUF"
    )


def test_gpu_selectors_stripped_on_portable_export_and_require_include_machine_on_import(tmp_path):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "openai_api_auto_switch_overrides": {
                "org/model-a": {
                    "max_seq_length": 4096,
                    "gpu_ids": [0, 1],
                    "gpu_index_kind": "cuda_device",
                    "tensor_split": [0.5, 0.5],
                },
                "org/gpu-only": {
                    "gpu_ids": [1],
                },
                "org/device-flag": {
                    "max_seq_length": 8192,
                    "llama_extra_args": ["--device", "CUDA1"],
                },
            }
        },
    )
    out_file = tmp_path / "gpu_export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert "GPU selector" in exp_res.output
    overrides = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"][
        "openai_api_auto_switch_overrides"
    ]
    assert overrides == {
        "org/model-a": {"max_seq_length": 4096},
        "org/device-flag": {"max_seq_length": 8192},
    }

    # Portable-only import rejects GPU selector fields and device flags unless --include-machine is passed
    for bad_override in (
        {"org/model-a": {"max_seq_length": 4096, "gpu_ids": [0, 1], "tensor_split": [0.5, 0.5]}},
        {"org/model-a": {"llama_extra_args": ["--main-gpu", "1"]}},
    ):
        doc_path = tmp_path / "gpu_import.yaml"
        doc_path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "portable": {"openai_api_auto_switch_overrides": bad_override},
                }
            ),
            encoding = "utf-8",
        )
        portable_res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(doc_path), "--yes", "--studio-home", str(tmp_path / "t1")],
        )
        assert portable_res.exit_code == 1
        assert "--include-machine" in portable_res.output

        machine_res = runner.invoke(
            unsloth_cli.app,
            [
                "settings",
                "import",
                str(doc_path),
                "--include-machine",
                "--yes",
                "--studio-home",
                str(tmp_path / "t2"),
            ],
        )
        assert machine_res.exit_code == 0, machine_res.output


def test_export_refuses_to_overwrite_source_studio_db(tmp_path):
    studio_home = tmp_path / "studio"
    _seed_studio_db(studio_home, {"chat_memory_enabled": True})
    db_path = studio_home / "studio.db"
    original_bytes = db_path.read_bytes()

    symlink_path = tmp_path / "db_link.yaml"
    symlink_path.symlink_to(db_path)

    for bad_out in (db_path, symlink_path, Path(f"{db_path}-wal")):
        res = runner.invoke(
            unsloth_cli.app,
            ["settings", "export", "--output", str(bad_out), "--studio-home", str(studio_home)],
        )
        assert res.exit_code == 1
        assert "Refusing to overwrite Studio database file" in res.output

    assert db_path.read_bytes() == original_bytes
    assert _read_db_rows(studio_home)["chat_memory_enabled"] is True


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://127.1",
        "https://0177.0.0.1",
        "https://0x7f000001",
        "https://2130706433",
        "https://[::ffff:127.0.0.1]",
        "https://0.0.0.0",
        "https://localhost.",
    ],
)
def test_shorthand_loopback_hub_endpoints_excluded_on_export_and_rejected_on_import(
    tmp_path, endpoint
):
    source_home = tmp_path / "source"
    _seed_studio_db(
        source_home,
        {
            "chat_memory_enabled": True,
            "hub_hf_endpoint": endpoint,
            "hub_datasets_server_follows_endpoint": True,
        },
    )
    out_file = tmp_path / "export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    exported = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"]
    assert "hub_hf_endpoint" not in exported
    assert "hub_datasets_server_follows_endpoint" not in exported

    imp_file = tmp_path / "import.yaml"
    imp_file.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"hub_hf_endpoint": endpoint}}),
        encoding = "utf-8",
    )
    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(imp_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert imp_res.exit_code == 1
    assert "loopback" in imp_res.output


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_oversized_integer_in_json_and_yaml_raises_clean_error(tmp_path, fmt):
    huge = "9" * 4500
    f = tmp_path / f"huge.{fmt}"
    if fmt == "json":
        f.write_text(
            f'{{"schema_version": 1, "portable": {{"download_speed_limit_mbps": {huge}}}}}',
            encoding = "utf-8",
        )
    else:
        f.write_text(
            f"schema_version: 1\nportable:\n  download_speed_limit_mbps: {huge}\n",
            encoding = "utf-8",
        )
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(f), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "Error:" in res.output


def test_ngl_minus_one_sentinel_allowed_and_below_minus_one_rejected(tmp_path):
    ok_file = tmp_path / "ngl_auto.yaml"
    ok_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "org/model": {"llama_extra_args": ["-ngl", "-1"]}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    ok_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(ok_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert ok_res.exit_code == 0, ok_res.output

    bad_file = tmp_path / "ngl_bad.yaml"
    bad_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "org/model": {"llama_extra_args": ["-ngl", "-2"]}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    bad_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert bad_res.exit_code == 1
    assert ">= -1" in bad_res.output


@pytest.mark.parametrize(
    "override",
    [
        {"llama_extra_args": ["--tensor-split", "1e39,1"]},
        {"llama_extra_args": ["--tensor-split", "1e-50,1"]},
        {"llama_extra_args": ["--tensor-split", "3e38,3e38"]},
        {"gpu_ids": [0, 1], "tensor_split": [1e39, 1]},
        {"gpu_ids": [0, 1], "tensor_split": [1e-50, 1]},
        {"gpu_ids": [0, 1], "tensor_split": [3e38, 3e38]},
    ],
)
def test_tensor_split_float32_bounds_enforced(tmp_path, override):
    f = tmp_path / "ts_f32.json"
    f.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "portable": {"openai_api_auto_switch_overrides": {"org/model": override}},
            }
        ),
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(f),
            "--include-machine",
            "--dry-run",
            "--studio-home",
            str(tmp_path / "t"),
        ],
    )
    assert res.exit_code == 1
    assert "32-bit float" in res.output or "subnormal" in res.output


def test_reasoning_budget_message_utf8_byte_limit_enforced(tmp_path):
    # 3,000 4-byte emoji chars = 12,000 UTF-8 bytes (> 8,192 limit even though < 4,096 chars)
    too_many_bytes = "\U0001f600" * 3000
    for override in (
        {"llama_extra_args": ["--reasoning-budget-message", too_many_bytes]},
        {"reasoning_budget_message": too_many_bytes},
    ):
        f = tmp_path / "rbm_bad.json"
        f.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "portable": {"openai_api_auto_switch_overrides": {"org/model": override}},
                }
            ),
            encoding = "utf-8",
        )
        res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(f), "--dry-run", "--studio-home", str(tmp_path / "t")],
        )
        assert res.exit_code == 1
        assert "8192-byte UTF-8 limit" in res.output

    # Exactly 8,192 UTF-8 bytes is accepted
    exact_ok = tmp_path / "rbm_ok.json"
    exact_ok.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "org/model": {"reasoning_budget_message": "a" * 8192}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    ok_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(exact_ok), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert ok_res.exit_code == 0, ok_res.output


def test_apply_handles_existing_oversized_int_row_without_traceback(tmp_path):
    target_home = tmp_path / "target"
    _seed_studio_db(target_home, {"chat_memory_enabled": False})
    conn = sqlite3.connect(str(target_home / "studio.db"))
    try:
        conn.execute(
            "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
            ("download_speed_limit_mbps", "9" * 4500, "2026-01-01T00:00:00Z"),
        )
        conn.commit()
    finally:
        conn.close()

    incoming = tmp_path / "incoming.yaml"
    incoming.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"chat_memory_enabled": True}}),
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(incoming), "--yes", "--studio-home", str(target_home)],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "became unreadable before apply" in res.output


@pytest.mark.parametrize(
    "personalization_patch",
    [
        {"appearance": {"palette": "not-a-real-palette"}},
        {"appearance": {"palette": []}},
        {"profile": {"greetingStyle": "video"}},
        {"profile": {"greetingStyle": []}},
        {"profile": {"greetingIcon": "rocket"}},
        {"profile": {"greetingIcon": {}}},
    ],
)
def test_personalization_invalid_palette_and_greeting_enums_rejected(
    tmp_path, personalization_patch
):
    f = tmp_path / "bad_pers.yaml"
    f.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "portable": {"personalization": personalization_patch}}
        ),
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(f), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "Error:" in res.output


def test_personalization_valid_palette_and_greeting_enums_round_trip(tmp_path):
    f = tmp_path / "good_pers.yaml"
    f.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "personalization": {
                        "appearance": {"palette": "matcha"},
                        "profile": {"greetingStyle": "image", "greetingIcon": "custom"},
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    target = tmp_path / "target"
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(f), "--yes", "--studio-home", str(target)],
    )
    assert res.exit_code == 0, res.output
    stored = _read_db_rows(target)["personalization"]
    assert stored["appearance"]["palette"] == "matcha"
    assert stored["profile"]["greetingStyle"] == "image"
    assert stored["profile"]["greetingIcon"] == "custom"


@pytest.mark.parametrize(
    "portable_payload",
    [
        {"rag_embedding_model": "external::prov-1::text-embedding-3-small"},
        {"rag_embedding_gguf_repo": "external::prov-1::text-embedding-3-small"},
        {
            "rag_embedding_resolution": {
                "model": "external::prov-1::text-embedding-3-small",
                "backend": "llama",
            }
        },
        {"chat_image_swap_model": "external::prov-1::gpt-image-1"},
        {
            "openai_api_auto_switch_overrides": {
                "external::prov-1::gpt-4o": {"max_seq_length": 4096}
            }
        },
        {
            "client_preferences": {
                "translate": {
                    "modelId": "custom",
                    "customModel": {"id": "external::prov-1::gpt-4o", "name": "Cloud"},
                }
            }
        },
    ],
)
def test_external_provider_ids_rejected_for_non_external_model_settings_even_when_provider_exists(
    tmp_path, portable_payload
):
    target_home = tmp_path / "target"
    _seed_studio_provider(target_home, provider_id = "prov-1", display_name = "Cloud", is_enabled = 1)
    f = tmp_path / "bad_external.yaml"
    f.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": portable_payload}),
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(f), "--dry-run", "--studio-home", str(target_home)],
    )
    assert res.exit_code == 1
    assert "Error:" in res.output


def test_llama_batch_size_floor_validated_against_n_parallel(tmp_path):
    for bad_override in (
        {"llama_extra_args": ["--batch-size", "1"]},
        {"llama_extra_args": ["-b", "0"]},
        {"llama_extra_args": ["--batch-size", "abc"]},
        {"n_parallel": 4, "llama_extra_args": ["-b", "3"]},
    ):
        f = tmp_path / "bad_batch.yaml"
        f.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "portable": {"openai_api_auto_switch_overrides": {"org/m": bad_override}},
                }
            ),
            encoding = "utf-8",
        )
        res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(f), "--dry-run", "--studio-home", str(tmp_path / "t")],
        )
        assert res.exit_code == 1, res.output

    ok_file = tmp_path / "ok_batch.yaml"
    ok_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_auto_switch_overrides": {
                        "org/m": {"n_parallel": 4, "llama_extra_args": ["--batch-size", "4"]}
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    ok_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(ok_file), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert ok_res.exit_code == 0, ok_res.output


def test_model_alias_shadowing_destination_model_or_decision_id_rejected(tmp_path):
    target_home = tmp_path / "target"
    (target_home / "outputs" / "my-local-model").mkdir(parents = True)
    scan_dir = tmp_path / "extra_models"
    scan_dir.mkdir(parents = True)
    (scan_dir / "custom-gguf.gguf").write_bytes(b"GGUF")
    _seed_studio_db(target_home, {"chat_memory_enabled": True})
    conn = sqlite3.connect(str(target_home / "studio.db"))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS scan_folders (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, recursive INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "INSERT INTO scan_folders (path, created_at, recursive) VALUES (?, '2026-01-01', 0)",
            (str(scan_dir),),
        )
        conn.commit()
    finally:
        conn.close()

    for colliding_name in ("clef", "laya-multilingual", "my-local-model", "custom-gguf"):
        doc = tmp_path / f"alias_{colliding_name}.yaml"
        doc.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "portable": {
                        "openai_api_model_aliases": [
                            {"name": colliding_name, "model": "unsloth/Qwen3-4B"}
                        ]
                    },
                }
            ),
            encoding = "utf-8",
        )
        res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(doc), "--dry-run", "--studio-home", str(target_home)],
        )
        assert res.exit_code == 1, res.output
        assert "conflicts with a reserved or existing model ID" in res.output

    safe_doc = tmp_path / "alias_safe.yaml"
    safe_doc.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "openai_api_model_aliases": [{"name": "fast-chat", "model": "unsloth/Qwen3-4B"}]
                },
            }
        ),
        encoding = "utf-8",
    )
    ok_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(safe_doc), "--yes", "--studio-home", str(target_home)],
    )
    assert ok_res.exit_code == 0, ok_res.output


def test_untrusted_setting_keys_with_ansi_or_newlines_are_escaped_in_errors(tmp_path):
    bad_section_key = tmp_path / "ansi_section_key.json"
    bad_section_key.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "portable": {"\x1b[2Jforged\nApplied 1\x9b2J": True},
            }
        ),
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        [
            "settings",
            "import",
            str(bad_section_key),
            "--dry-run",
            "--studio-home",
            str(tmp_path / "t"),
        ],
    )
    assert res.exit_code == 1
    assert "\x1b" not in res.output
    assert "\x9b" not in res.output
    assert "\\x1b[2Jforged\\nApplied 1\\x9b2J" in res.output
    assert len(res.output.strip().splitlines()) == 1

    bad_top_key = tmp_path / "ansi_top_key.json"
    bad_top_key.write_text(
        json.dumps({"schema_version": 1, "\x1b[31mred\rspoof": {}}),
        encoding = "utf-8",
    )
    top_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_top_key), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert top_res.exit_code == 1
    assert "\x1b" not in top_res.output
    assert "\r" not in top_res.output
    assert "\\x1b[31mred\\rspoof" in top_res.output


def test_free_text_llama_extra_args_with_urls_and_slashes_round_trip(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"
    extra_args = [
        "--reasoning-budget-message",
        "See https://example.com/docs/v1 for details",
        "--grammar",
        'root ::= "a/b" | "c/d"',
        "--json-schema",
        '{"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object"}',
    ]
    _seed_studio_db(
        source_home,
        {
            "openai_api_auto_switch_overrides": {
                "unsloth/Qwen3-4B": {"llama_extra_args": extra_args},
            }
        },
    )
    out_file = tmp_path / "free_text_export.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    exported = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"]
    assert exported["openai_api_auto_switch_overrides"]["unsloth/Qwen3-4B"]["llama_extra_args"] == (
        extra_args
    )

    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(out_file), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert (
        _read_db_rows(target_home)["openai_api_auto_switch_overrides"]["unsloth/Qwen3-4B"][
            "llama_extra_args"
        ]
        == extra_args
    )


def test_merge_clears_stale_legacy_rag_companions_when_model_changes(tmp_path):
    target_home = tmp_path / "target"
    _seed_studio_db(
        target_home,
        {
            "chat_memory_enabled": True,
            "rag_embedding_model": "nomic-ai/nomic-embed-text-v1.5",
            "rag_embedding_gguf_repo": "nomic-ai/nomic-embed-text-v1.5-GGUF",
            "rag_embedding_backend": "llama",
        },
    )

    # Importing the exact same model preserves existing companion rows
    same_model = tmp_path / "same_rag.yaml"
    same_model.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {"rag_embedding_model": "nomic-ai/nomic-embed-text-v1.5"},
            }
        ),
        encoding = "utf-8",
    )
    same_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(same_model), "--yes", "--studio-home", str(target_home)],
    )
    assert same_res.exit_code == 0, same_res.output
    rows_same = _read_db_rows(target_home)
    assert rows_same["rag_embedding_gguf_repo"] == "nomic-ai/nomic-embed-text-v1.5-GGUF"
    assert rows_same["rag_embedding_backend"] == "llama"

    # Importing a new model without companions clears the stale pre-resolution companions
    new_model = tmp_path / "new_rag.yaml"
    new_model.write_text(
        yaml.safe_dump({"schema_version": 1, "portable": {"rag_embedding_model": "BAAI/bge-m3"}}),
        encoding = "utf-8",
    )
    dry_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(new_model), "--dry-run", "--studio-home", str(target_home)],
    )
    assert dry_res.exit_code == 0, dry_res.output
    assert "- [portable] rag_embedding_gguf_repo:" in dry_res.output
    assert "- [portable] rag_embedding_backend:" in dry_res.output

    apply_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(new_model), "--yes", "--studio-home", str(target_home)],
    )
    assert apply_res.exit_code == 0, apply_res.output
    rows_after = _read_db_rows(target_home)
    assert rows_after["rag_embedding_model"] == "BAAI/bge-m3"
    assert "rag_embedding_gguf_repo" not in rows_after
    assert "rag_embedding_backend" not in rows_after
    assert rows_after["chat_memory_enabled"] is True


def test_malformed_avatar_url_raises_clean_validation_error(tmp_path):
    bad_avatar = tmp_path / "bad_avatar.yaml"
    bad_avatar.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "portable": {
                    "personalization": {
                        "profile": {"avatarDataUrl": "http://[invalid"},
                    }
                },
            }
        ),
        encoding = "utf-8",
    )
    res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(bad_avatar), "--dry-run", "--studio-home", str(tmp_path / "t")],
    )
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "avatarDataUrl" in res.output


def test_nested_repo_relative_rag_gguf_files_preserved_and_unsafe_paths_rejected(tmp_path):
    source_home = tmp_path / "source"
    target_home = tmp_path / "target"
    nested_files = ["Q8_0/model-00001-of-00002.gguf", "Q8_0/model-00002-of-00002.gguf"]
    _seed_studio_db(
        source_home,
        {
            "rag_embedding_resolution": {
                "model": "nomic-ai/nomic-embed-text-v1.5",
                "gguf_repo": "nomic-ai/nomic-embed-text-v1.5-GGUF",
                "backend": "llama",
                "gguf_files": [*nested_files, "../escape.gguf", "/abs/model.gguf"],
            }
        },
    )
    out_file = tmp_path / "nested_rag.yaml"
    exp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "export", "--output", str(out_file), "--studio-home", str(source_home)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    exported_res = yaml.safe_load(out_file.read_text(encoding = "utf-8"))["portable"][
        "rag_embedding_resolution"
    ]
    assert exported_res["gguf_files"] == nested_files

    imp_res = runner.invoke(
        unsloth_cli.app,
        ["settings", "import", str(out_file), "--yes", "--studio-home", str(target_home)],
    )
    assert imp_res.exit_code == 0, imp_res.output
    assert _read_db_rows(target_home)["rag_embedding_resolution"]["gguf_files"] == nested_files

    for bad_file in (
        "/abs/model.gguf",
        "../escape.gguf",
        "Q8_0/../escape.gguf",
        "C:/model.gguf",
        "Q8_0\\model.gguf",
        "./Q8_0/model.gguf",
    ):
        bad_doc = tmp_path / "bad_rag_file.yaml"
        bad_doc.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "portable": {
                        "rag_embedding_resolution": {
                            "model": "nomic-ai/nomic-embed-text-v1.5",
                            "gguf_repo": "nomic-ai/nomic-embed-text-v1.5-GGUF",
                            "backend": "llama",
                            "gguf_files": [bad_file],
                        }
                    },
                }
            ),
            encoding = "utf-8",
        )
        bad_res = runner.invoke(
            unsloth_cli.app,
            ["settings", "import", str(bad_doc), "--dry-run", "--studio-home", str(target_home)],
        )
        assert bad_res.exit_code == 1, f"expected failure for {bad_file!r}: {bad_res.output}"


def test_linux_run_media_removable_paths_allowed_while_other_run_paths_denied(
    tmp_path, monkeypatch
):
    if os.name == "nt":
        pytest.skip("Linux POSIX path test")
    monkeypatch.setattr(settings_cmd.platform, "system", lambda: "Linux")

    for allowed_path in ("/run/media/alice/usb-drive/hf_cache", "/run/media/alice/usb-drive"):
        ok_doc = tmp_path / "run_media_ok.yaml"
        ok_doc.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "portable": {},
                    "machine_specific": {"hugging_face_cache_home": allowed_path},
                }
            ),
            encoding = "utf-8",
        )
        ok_res = runner.invoke(
            unsloth_cli.app,
            [
                "settings",
                "import",
                str(ok_doc),
                "--include-machine",
                "--dry-run",
                "--studio-home",
                str(tmp_path / "t"),
            ],
        )
        assert ok_res.exit_code == 0, ok_res.output

    for denied_path in ("/run/media/alice", "/run/media", "/run/user/1000/cache"):
        bad_doc = tmp_path / "run_media_bad.yaml"
        bad_doc.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "portable": {},
                    "machine_specific": {"hugging_face_cache_home": denied_path},
                }
            ),
            encoding = "utf-8",
        )
        bad_res = runner.invoke(
            unsloth_cli.app,
            [
                "settings",
                "import",
                str(bad_doc),
                "--include-machine",
                "--dry-run",
                "--studio-home",
                str(tmp_path / "t"),
            ],
        )
        assert bad_res.exit_code == 1, f"expected denial for {denied_path!r}: {bad_res.output}"
        assert "denied system folder" in bad_res.output
