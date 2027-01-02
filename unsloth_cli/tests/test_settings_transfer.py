# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for `unsloth settings export` and `unsloth settings import`."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from unsloth_cli.commands import settings as settings_cmd  # noqa: E402

runner = CliRunner()
app = settings_cmd.settings_app


def _seed(home: Path, rows: dict[str, object]) -> None:
    home.mkdir(parents = True, exist_ok = True)
    with sqlite3.connect(home / "studio.db") as conn:
        conn.execute(settings_cmd._APP_SETTINGS_DDL)
        conn.executemany(
            "INSERT OR REPLACE INTO app_settings VALUES (?, ?, '2026-01-01T00:00:00+00:00')",
            [(k, json.dumps(v)) for k, v in rows.items()],
        )
    conn.close()


def _rows(home: Path) -> dict[str, object]:
    conn = sqlite3.connect(home / "studio.db")
    try:
        return {
            k: json.loads(v) for k, v in conn.execute("SELECT key, value_json FROM app_settings")
        }
    finally:
        conn.close()


def _write(path: Path, document: dict) -> Path:
    path.write_text(yaml.safe_dump(document), encoding = "utf-8")
    return path


SOURCE_ROWS = {
    "chat_memory_enabled": True,
    "download_speed_limit_mbps": 50,
    "model_sampling_defaults": {"unsloth/Qwen3-8B": {"temperature": 0.6}},
    "projects_home": "/home/a/projects",
    "studio_identity_secret": "do-not-export",
    "pinnedChatIds": ["c1"],
}


def test_key_groups_are_disjoint():
    assert not settings_cmd.PORTABLE_SETTING_KEYS & settings_cmd.MACHINE_SPECIFIC_SETTING_KEYS


def test_export_splits_sections_and_skips_unlisted_keys(tmp_path):
    home = tmp_path / "studio"
    _seed(home, SOURCE_ROWS)
    out = tmp_path / "settings.yaml"
    result = runner.invoke(app, ["export", "-o", str(out), "--studio-home", str(home)])
    assert result.exit_code == 0, result.output
    document = yaml.safe_load(out.read_text())
    assert document["schema_version"] == 1
    assert document["portable"] == {
        "chat_memory_enabled": True,
        "download_speed_limit_mbps": 50,
        "model_sampling_defaults": {"unsloth/Qwen3-8B": {"temperature": 0.6}},
    }
    assert document["machine_specific"] == {"projects_home": "/home/a/projects"}
    assert "do-not-export" not in out.read_text()


def test_export_json_portable_only_and_stdout(tmp_path):
    home = tmp_path / "studio"
    _seed(home, SOURCE_ROWS)
    out = tmp_path / "settings.json"
    result = runner.invoke(
        app, ["export", "-o", str(out), "--portable-only", "--studio-home", str(home)]
    )
    assert result.exit_code == 0, result.output
    document = json.loads(out.read_text())
    assert "machine_specific" not in document and document["portable"]

    result = runner.invoke(app, ["export", "--studio-home", str(home)])
    assert result.exit_code == 0
    assert yaml.safe_load(result.stdout)["portable"]["chat_memory_enabled"] is True


def test_export_on_fresh_install_does_not_create_db(tmp_path):
    home = tmp_path / "fresh"
    result = runner.invoke(app, ["export", "--studio-home", str(home)])
    assert result.exit_code == 0
    assert not (home / "studio.db").exists()


def test_export_omits_values_holding_credentials(tmp_path):
    home = tmp_path / "studio"
    _seed(
        home,
        {
            "hub_hf_endpoint": "https://user:pw@mirror.example.com",
            "personalization": {"note": "hf_" + "a" * 30},
            "client_preferences": {"prompt": "Use https://alice:pw@service.example/v1 for calls."},
            "hub_source": "huggingface",
            # An @ outside the host part is not a credential.
            "model_picker_pinned": ["mail me@example.com or see https://h.example/@org/model"],
        },
    )
    result = runner.invoke(app, ["export", "--studio-home", str(home)])
    assert result.exit_code == 0
    portable = yaml.safe_load(result.stdout)["portable"]
    assert sorted(portable) == ["hub_source", "model_picker_pinned"]


def test_round_trip_applies_portable_and_skips_machine_by_default(tmp_path):
    source, dest = tmp_path / "a", tmp_path / "b"
    _seed(source, SOURCE_ROWS)
    _seed(dest, {"download_speed_limit_mbps": 10, "studio_identity_secret": "dest-secret"})
    out = tmp_path / "s.yaml"
    runner.invoke(app, ["export", "-o", str(out), "--studio-home", str(source)])

    result = runner.invoke(app, ["import", str(out), "--yes", "--studio-home", str(dest)])
    assert result.exit_code == 0, result.output
    assert "~ download_speed_limit_mbps: 10 -> 50" in result.output
    assert "+ chat_memory_enabled: true" in result.output
    assert "Skipped 1 machine-specific" in result.output
    rows = _rows(dest)
    assert rows["download_speed_limit_mbps"] == 50
    assert rows["studio_identity_secret"] == "dest-secret"
    assert "projects_home" not in rows

    result = runner.invoke(
        app, ["import", str(out), "--yes", "--include-machine", "--studio-home", str(dest)]
    )
    assert result.exit_code == 0
    assert _rows(dest)["projects_home"] == "/home/a/projects"

    result = runner.invoke(
        app, ["import", str(out), "--yes", "--include-machine", "--studio-home", str(dest)]
    )
    assert "No changes" in result.output


def test_import_into_fresh_install_creates_db(tmp_path):
    out = _write(
        tmp_path / "s.yaml", {"schema_version": 1, "portable": {"hub_source": "modelscope"}}
    )
    home = tmp_path / "fresh"
    result = runner.invoke(app, ["import", str(out), "--yes", "--studio-home", str(home)])
    assert result.exit_code == 0, result.output
    assert _rows(home) == {"hub_source": "modelscope"}


def test_dry_run_and_non_interactive_without_yes_do_not_write(tmp_path):
    home = tmp_path / "studio"
    _seed(home, {"hub_source": "huggingface"})
    out = _write(
        tmp_path / "s.yaml", {"schema_version": 1, "portable": {"hub_source": "modelscope"}}
    )

    result = runner.invoke(app, ["import", str(out), "--dry-run", "--studio-home", str(home)])
    assert result.exit_code == 0 and "~ hub_source" in result.output
    result = runner.invoke(app, ["import", str(out), "--studio-home", str(home)])
    assert result.exit_code == 1
    assert _rows(home) == {"hub_source": "huggingface"}


def test_bool_to_int_change_is_detected(tmp_path):
    home = tmp_path / "studio"
    _seed(home, {"sandbox_memory_limit_gb": 1})
    out = _write(
        tmp_path / "s.yaml", {"schema_version": 1, "portable": {"sandbox_memory_limit_gb": True}}
    )
    result = runner.invoke(app, ["import", str(out), "--dry-run", "--studio-home", str(home)])
    assert "~ sandbox_memory_limit_gb: 1 -> true" in result.output


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ("- not a mapping\n", "not a settings export"),
        ("schema_version: 2\n", "schema_version 2"),
        ("schema_version: 1\nextra: 1\n", "unknown top-level keys"),
        ("schema_version: 1\nportable: [1]\n", "must be a mapping"),
        ("schema_version: 1\nportable:\n  studio_identity_secret: x\n", "not a portable setting"),
        ("schema_version: 1\nportable:\n  projects_home: /x\n", "not a portable setting"),
        ("schema_version: 1\nportable:\n  max_upload_size_mb: .nan\n", "not a finite number"),
        (
            "schema_version: 1\nportable:\n  personalization: {d: 2026-01-01}\n",
            "unsupported type date",
        ),
        ("schema_version: 1\nportable:\n  hub_hf_endpoint: https://u:p@h.example\n", "credential"),
        (
            "schema_version: 1\nportable:\n  hub_hf_endpoint: https://h.example/?access_token=abc\n",
            "credential",
        ),
        (
            "schema_version: 1\nportable: {personalization: {x: ghp_" + "a" * 30 + "}}\n",
            "credential",
        ),
        ("schema_version: 1\nportable: [\n", "Could not parse"),
        ("schema_version: 1\nportable: {personalization: 2026-13-45}\n", "Could not parse"),
        ("schema_version: 1\n1: a\nfoo: b\n", "unknown top-level keys"),
        ("schema_version: 1\nportable: {personalization: &a [*a]}\n", "aliases are not supported"),
    ],
)
def test_import_rejects_invalid_documents(tmp_path, document, error):
    path = tmp_path / "bad.yaml"
    path.write_text(document, encoding = "utf-8")
    home = tmp_path / "studio"
    result = runner.invoke(app, ["import", str(path), "--yes", "--studio-home", str(home)])
    assert result.exit_code == 1
    assert error in result.output
    assert not (home / "studio.db").exists()


def test_import_reads_json_files(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"schema_version": 1, "portable": {"hub_source": "modelscope"}}))
    home = tmp_path / "studio"
    result = runner.invoke(app, ["import", str(path), "--yes", "--studio-home", str(home)])
    assert result.exit_code == 0, result.output
    assert _rows(home) == {"hub_source": "modelscope"}


def test_small_floats_survive_both_formats(tmp_path):
    home = tmp_path / "studio"
    sampling = {"m": {"min_p": 1e-05}}
    _seed(home, {"model_sampling_defaults": sampling})
    for name in ("s.json", "s.yaml"):
        out, dest = tmp_path / name, tmp_path / f"dest-{name}"
        runner.invoke(app, ["export", "-o", str(out), "--studio-home", str(home)])
        result = runner.invoke(app, ["import", str(out), "--yes", "--studio-home", str(dest)])
        assert result.exit_code == 0, result.output
        assert _rows(dest)["model_sampling_defaults"] == sampling


def test_diff_redacts_stored_credentials_and_shortens_long_values(tmp_path):
    home = tmp_path / "studio"
    _seed(home, {"hub_hf_endpoint": "https://user:pw@mirror.example.com"})
    out = _write(
        tmp_path / "s.yaml",
        {
            "schema_version": 1,
            "portable": {
                "hub_hf_endpoint": "https://mirror.example.com",
                "personalization": {"avatar": "A" * 5000},
            },
        },
    )
    result = runner.invoke(app, ["import", str(out), "--dry-run", "--studio-home", str(home)])
    assert result.exit_code == 0, result.output
    assert '~ hub_hf_endpoint: <redacted> -> "https://mirror.example.com"' in result.output
    assert "user:pw" not in result.output
    assert "characters)" in result.output and "A" * 1000 not in result.output


def test_export_clears_the_pending_download_marker(tmp_path):
    home = tmp_path / "studio"
    record = {"model": "org/embed", "gguf_repo": "org/embed-GGUF", "download_pending": True}
    _seed(home, {"rag_embedding_resolution": record})
    result = runner.invoke(app, ["export", "--studio-home", str(home)])
    assert yaml.safe_load(result.stdout)["portable"]["rag_embedding_resolution"] == {
        **record,
        "download_pending": False,
    }


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_export_refuses_to_overwrite_the_database(tmp_path, suffix):
    home = tmp_path / "studio"
    _seed(home, SOURCE_ROWS)
    result = runner.invoke(
        app, ["export", "-o", str(home / f"studio.db{suffix}"), "--studio-home", str(home)]
    )
    assert result.exit_code == 1 and "own database" in result.output
    assert _rows(home) == SOURCE_ROWS


def test_export_refuses_to_overwrite_a_symlinked_database_with_capitals(tmp_path):
    home, data = tmp_path / "studio", tmp_path / "data"
    _seed(home, SOURCE_ROWS)
    data.mkdir()
    (home / "studio.db").rename(data / "Studio.db")
    try:
        (home / "studio.db").symlink_to(data / "Studio.db")
    except OSError:
        pytest.skip("symlinks are unavailable")
    for output in (data / "Studio.db", data / "Studio.db-wal", home / "studio.db"):
        result = runner.invoke(app, ["export", "-o", str(output), "--studio-home", str(home)])
        assert result.exit_code == 1 and "own database" in result.output
    assert _rows(home) == SOURCE_ROWS


@pytest.mark.parametrize(
    "path",
    [
        "/models/embed",
        "~/embed",
        "./embed",
        "external::p1::m",
        "connection:My Server/embed-model",
        "Connection:My Server/embed-model",
        "ollama-manifest:%2Fusr%2Fshare%2Follama%2Fgemma",
        "ollama-mlx:%2Fhome%2Fme%2Fgemma",
        r"C:\embed",
        r"\\nas\embed",
    ],
)
def test_local_model_paths_are_machine_specific(tmp_path, path):
    source, dest = tmp_path / "a", tmp_path / "b"
    _seed(
        source,
        {
            "rag_embedding_model": path,
            "rag_embedding_resolution": {"model": path, "gguf_repo": None},
            "chat_image_swap_model": "org/model",
        },
    )
    out = tmp_path / "s.yaml"
    runner.invoke(app, ["export", "-o", str(out), "--studio-home", str(source)])
    document = yaml.safe_load(out.read_text())
    assert document["portable"] == {"chat_image_swap_model": "org/model"}
    assert document["machine_specific"]["rag_embedding_model"] == path

    runner.invoke(app, ["import", str(out), "--yes", "--studio-home", str(dest)])
    assert _rows(dest) == {"chat_image_swap_model": "org/model"}
    runner.invoke(
        app, ["import", str(out), "--yes", "--include-machine", "--studio-home", str(dest)]
    )
    assert _rows(dest) == _rows(source)


# Built from parts so secret scanners do not flag this file.
@pytest.mark.parametrize(
    "token",
    [
        "hf_" + "a" * 30,
        "hf_oauth_" + "a" * 30,
        "sk-proj-" + "a" * 30,
        "ghp_" + "a" * 30,
        "github_pat_" + "a1_" * 10,
        "glpat-" + "a" * 20,
        "gsk_" + "a" * 30,
        "xoxb-" + "1" * 12,
        "AIza" + "a" * 35,
        "AKIA" + "A" * 16,
        "Authorization: Basic dXNlcjpwYXNzd29yZA==",
        "Authorization: Basic dXNlcjpwYXNz",
        "Authorization: Basic ajpq",
        "Authorization: Basic dXNlcjpw5HNz",  # Latin-1
        '"Authorization": "Token abc123"',
        "bearer " + "a" * 20,
        "https://acct.blob.core.windows.net/c/file?sv=2024-11-04&sig=ab%2Fc",
        ".".join(["eyJ" + "a" * 20, "b" * 20, "c" * 20]),
        "OPENAI_API_KEY=" + "example-123456789-Fake",
        "hf_" + "oauth_" + "x" * 11 + "." + "y" * 22,
        "1//0g" + "aB3_" * 10,
        "-----BEGIN " + "RSA PRIVATE KEY-----",
    ],
)
def test_known_token_formats_are_found_inside_prose(token):
    prompt = {"systemPrompt": f"Call the API with {token} please."}
    assert settings_cmd._find_secret(prompt, "p") == "p.systemPrompt"


@pytest.mark.parametrize("key", ["OPENAI_API_KEY", "HF_TOKEN", "password"])
def test_a_portable_export_leaves_out_a_system_prompt_with_an_assigned_secret(tmp_path, key):
    home = tmp_path / "studio"
    prompt = f"{key}=example-123456789-Fake"
    _seed(
        home,
        {
            "chat_memory_enabled": True,
            "client_preferences": {"globalSystemPrompt": {"systemPrompt": prompt}},
        },
    )
    result = runner.invoke(app, ["export", "--portable-only", "--studio-home", str(home)])
    assert result.exit_code == 0
    assert prompt not in result.output
    assert "omitted 'client_preferences'" in result.output
    assert yaml.safe_load(result.stdout)["portable"] == {"chat_memory_enabled": True}


def test_ordinary_text_is_not_mistaken_for_a_token():
    for text in (
        "unsloth/task-sk-large-GGUF",
        "hf_transfer is on",
        "Ask me? token=none",
        "a@b.com",
        "Authorization: ask first",
        "Authorization: basic checks only",
        "Authorization: Basic authentication is required",
        "bearer tokens",
        "Never reveal the password: explain why instead.",
        "Set OPENAI_API_KEY=$OPENAI_API_KEY first",
    ):
        assert settings_cmd._find_secret(text, "p") is None


def test_hardware_and_engine_choices_stay_on_their_machine():
    document = settings_cmd.build_export_document(
        {
            "systemone_backend": "mlx",
            "systemone_model": "clef-omni",
            "openai_api_auto_switch_overrides": {"org/model": {"engine": "vllm", "gpu_ids": [1]}},
            "systemone_enabled": True,
        },
        portable_only = True,
    )
    assert document["portable"] == {"systemone_enabled": True}


def test_collections_keep_hub_entries_portable_and_travel_whole_as_machine_specific(tmp_path):
    rows = {
        "model_sampling_defaults": {"org/model": {"top_p": 0.9}, "/models/a.gguf": {"top_p": 1}},
        "model_picker_pinned": ["org/model", "org/model-GGUF::Q4_K_M", "org/model-GGUF:Q8_0"],
        "rag_embedding_pinned": ["/models/embed"],
        "model_picker_pinned_connected": [],
    }
    document = settings_cmd.build_export_document(rows, portable_only = False)
    assert document["portable"] == {
        "model_sampling_defaults": {"org/model": {"top_p": 0.9}},
        "model_picker_pinned": rows["model_picker_pinned"],
        "model_picker_pinned_connected": [],
    }
    assert document["machine_specific"] == {
        key: rows[key] for key in ("model_sampling_defaults", "rag_embedding_pinned")
    }
    # The whole list wins over its portable part when both are applied.
    sections = settings_cmd.parse_settings_document(json.dumps(document), "s.json")
    assert settings_cmd.plan_import(sections, {}, include_machine = True) == rows


def test_a_stored_null_is_exported_once(tmp_path):
    document = settings_cmd.build_export_document(
        {
            "sandbox_memory_limit_gb": None,
            "vram_budget_fraction": None,
            "rag_embedding_model": None,
        },
        portable_only = False,
    )
    assert document["portable"] == {"rag_embedding_model": None, "sandbox_memory_limit_gb": None}
    assert document["machine_specific"] == {"vram_budget_fraction": None}


@pytest.mark.parametrize("name", ["s.yaml", "s.json"])
def test_split_collections_round_trip_and_keep_the_destination_local_models(tmp_path, name):
    source, dest, out = tmp_path / "a", tmp_path / "b", tmp_path / name
    source_rows = {
        "model_sampling_defaults": {"/source/a": {"top_p": 1}, "org/model": {"top_p": 0.9}},
        "model_picker_pinned": ["/source/a", "org/model"],
    }
    _seed(source, source_rows)
    _seed(
        dest,
        {
            "model_sampling_defaults": {"/dest/b": {"top_p": 0.5}, "org/old": {"top_p": 0.1}},
            "model_picker_pinned": ["/dest/b"],
        },
    )
    assert (
        runner.invoke(app, ["export", "-o", str(out), "--studio-home", str(source)]).exit_code == 0
    )
    for _ in range(2):
        result = runner.invoke(app, ["import", str(out), "--yes", "--studio-home", str(dest)])
        assert result.exit_code == 0, result.output
        assert _rows(dest) == {
            "model_sampling_defaults": {"org/model": {"top_p": 0.9}, "/dest/b": {"top_p": 0.5}},
            "model_picker_pinned": ["org/model", "/dest/b"],
        }
    assert "No changes" in result.output

    # Back on the source: nothing to change with or without its machine-specific section.
    for extra in ([], ["--include-machine"]):
        result = runner.invoke(
            app, ["import", str(out), "--yes", *extra, "--studio-home", str(source)]
        )
        assert "No changes" in result.output


def _transfer(tmp_path, source_rows, dest_rows, *extra):
    source, dest, out = tmp_path / "a", tmp_path / "b", tmp_path / "s.yaml"
    _seed(source, source_rows)
    _seed(dest, dest_rows)
    assert (
        runner.invoke(app, ["export", "-o", str(out), "--studio-home", str(source)]).exit_code == 0
    )
    result = runner.invoke(app, ["import", str(out), "--yes", *extra, "--studio-home", str(dest)])
    assert result.exit_code == 0, result.output
    return _rows(dest)


def test_a_translate_model_from_a_saved_connection_stays_on_its_machine(tmp_path):
    custom = {"modelId": "custom", "customModel": {"id": "external::p1::gpt"}}
    source = {"client_preferences": {"interfaceScale": 120, "translate": custom}}
    own = {"modelId": "m1"}
    dest = {"client_preferences": {"interfaceScale": 100, "translate": own}}
    assert _transfer(tmp_path, source, dest) == {
        "client_preferences": {"interfaceScale": 120, "translate": own}
    }
    assert _transfer(tmp_path, source, dest, "--include-machine") == source


def test_aliases_only_travel_with_the_machine_settings(tmp_path):
    source = {"openai_api_model_aliases": [{"name": "chat", "model": "org/model"}]}
    dest = {"openai_api_model_aliases": [{"name": "home", "model": "gpt2"}]}
    assert _transfer(tmp_path, source, dest) == dest
    assert _transfer(tmp_path, source, dest, "--include-machine") == source


def test_the_rag_model_rows_travel_and_reset_together(tmp_path):
    legacy = {
        "rag_embedding_model": "org/a",
        "rag_embedding_gguf_repo": "other/a-GGUF",
        "rag_embedding_backend": "gguf",
    }
    dest = {
        "rag_embedding_model": "org/b",
        "rag_embedding_resolution": {"model": "org/b", "gguf_repo": "org/b-GGUF"},
    }
    assert _transfer(tmp_path, legacy, dest) == {**legacy, "rag_embedding_resolution": None}
    # A local model takes its companions with it, so the destination's own choice is untouched.
    local = {**legacy, "rag_embedding_model": "/models/a"}
    document = settings_cmd.build_export_document(local, portable_only = False)
    assert document["portable"] == {} and document["machine_specific"] == local


def test_null_rag_companions_stay_with_their_local_model(tmp_path):
    source = {
        "rag_embedding_model": "/models/a",
        "rag_embedding_resolution": {"model": "/models/a"},
        "rag_embedding_gguf_repo": None,
        "rag_embedding_backend": None,
    }
    dest = {"rag_embedding_model": "org/b", "rag_embedding_gguf_repo": "other/b-GGUF"}
    assert _transfer(tmp_path, source, dest) == dest
    assert _transfer(tmp_path, source, dest, "--include-machine") == source


def test_kept_local_pins_never_exceed_the_limit(capsys):
    imported = [f"org/m{i}" for i in range(511)]
    current = ["/m0", "/m1", "/m2"]
    changes = settings_cmd.plan_import(
        {"portable": {"model_picker_pinned": imported}},
        {"model_picker_pinned": current},
        include_machine = False,
    )
    assert changes["model_picker_pinned"] == imported + current[:1]
    assert "2 of this machine's own will be removed" in capsys.readouterr().err


def test_a_built_in_translate_model_travels_without_the_remembered_custom_one(tmp_path):
    def prefs(model, custom):
        return {"client_preferences": {"translate": {"modelId": model, "customModel": custom}}}

    source = prefs("hy-mt3-7b", {"id": "/models/a"})
    dest = prefs("m1", {"id": "external::p2::own"})
    assert _transfer(tmp_path, source, dest) == prefs("hy-mt3-7b", {"id": "external::p2::own"})


def test_a_local_rag_default_named_only_by_its_resolution_stays_on_its_machine(tmp_path):
    source = {
        "rag_embedding_model": None,
        "rag_embedding_resolution": {"model": "/models/a"},
        "rag_embedding_gguf_repo": None,
        "rag_embedding_backend": None,
    }
    dest = {"rag_embedding_model": "org/b", "rag_embedding_resolution": {"model": "org/b"}}
    assert _transfer(tmp_path, source, dest) == dest


@pytest.mark.parametrize("studio_dir", ["work", "home/.unsloth"])
def test_an_existing_relative_path_is_a_local_model(tmp_path, monkeypatch, studio_dir):
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    (tmp_path / studio_dir / "outputs" / "embed").mkdir(parents = True)
    settings = {"rag_embedding_model": "outputs/embed", "chat_image_swap_model": "org/model"}
    document = settings_cmd.build_export_document(settings, portable_only = False)
    assert document["portable"] == {"chat_image_swap_model": "org/model"}
    assert document["machine_specific"] == {"rag_embedding_model": "outputs/embed"}


def test_client_preferences_the_file_does_not_carry_are_kept(tmp_path):
    custom = {"modelId": "custom", "customModel": {"id": "/models/a"}}
    dest = {"client_preferences": {"interfaceScale": 110, "chat": {"a": True}, "updatedAt": 5}}
    only_translate = {"client_preferences": {"translate": custom, "updatedAt": 9}}
    assert _transfer(tmp_path, only_translate, dest) == dest
    scale = {"client_preferences": {"interfaceScale": 90, "updatedAt": 9}}
    assert _transfer(tmp_path, scale, dest) == {
        "client_preferences": {"interfaceScale": 90, "chat": {"a": True}, "updatedAt": 9}
    }


def test_including_machine_settings_keeps_the_other_client_preferences(tmp_path):
    custom = {"modelId": "custom", "customModel": {"id": "/models/translate"}}
    source = {"client_preferences": {"translate": custom, "updatedAt": 9}}
    dest = {"client_preferences": {"interfaceScale": 110, "chat": {"a": True}, "updatedAt": 5}}
    assert _transfer(tmp_path, source, dest) == dest
    assert _transfer(tmp_path, source, dest, "--include-machine") == {
        "client_preferences": {
            "interfaceScale": 110,
            "chat": {"a": True},
            "translate": custom,
            "updatedAt": 9,
        }
    }


def test_import_applies_nothing_when_studio_saves_during_the_prompt(tmp_path, monkeypatch):
    home, out = tmp_path / "studio", tmp_path / "s.json"
    _seed(home, {"client_preferences": {"interfaceScale": 100}})
    saved = {"client_preferences": {"interfaceScale": 100, "globalSystemPrompt": "new"}}
    portable = {"client_preferences": {"interfaceScale": 120}}
    out.write_text(json.dumps({"schema_version": 1, "portable": portable}))

    def confirm(*_args, **_kwargs):
        settings_cmd.apply_import(home, saved, settings_cmd.read_studio_settings(home))
        return True

    monkeypatch.setattr(settings_cmd.typer, "confirm", confirm)
    monkeypatch.setattr(
        settings_cmd, "sys", SimpleNamespace(stdin = SimpleNamespace(isatty = lambda: True))
    )
    result = runner.invoke(app, ["import", str(out), "--studio-home", str(home)])
    assert result.exit_code == 1 and "changed in the meantime" in result.output
    assert _rows(home) == saved


def test_fields_a_preference_group_in_the_file_does_not_carry_are_kept(tmp_path):
    source = {"client_preferences": {"browser": {"defaultZoom": 125}, "updatedAt": 9}}
    browser = {"saveHistory": False, "defaultZoom": 100}
    dest = {"client_preferences": {"browser": browser, "updatedAt": 5}}
    assert _transfer(tmp_path, source, dest) == {
        "client_preferences": {
            "browser": {"saveHistory": False, "defaultZoom": 125},
            "updatedAt": 9,
        }
    }


def test_personalization_fields_the_file_does_not_carry_are_kept(tmp_path):
    source = {"personalization": {"profile": {"displayName": "New"}}}
    fonts = {"customization": {"fonts": {"ui": "Inter"}}, "palette": "standard"}
    dest = {
        "personalization": {
            "profile": {"displayName": "Old", "nickname": "o"},
            "appearance": fonts,
        }
    }
    assert _transfer(tmp_path, source, dest) == {
        "personalization": {
            "profile": {"displayName": "New", "nickname": "o"},
            "appearance": fonts,
        }
    }
    chat_width = {"personalization": {"appearance": {"customization": {"chatWidth": 80}}}}
    assert _transfer(tmp_path, chat_width, dest)["personalization"]["appearance"] == {
        "customization": {"fonts": {"ui": "Inter"}, "chatWidth": 80},
        "palette": "standard",
    }


def test_menu_entries_that_point_at_saved_prompts_and_apps_stay_on_their_machine(tmp_path):
    def menu(name, **layout):
        ids = {"pinnedPromptIds": [name], "pinnedListIds": [name], "recentConnectorIds": [name]}
        return {"client_preferences": {"plusMenu": {**ids, **layout}}}

    source = menu("a", pins = {"web": True})
    dest = menu("b", pins = {"mcp": True}, widthPercent = 60)
    assert _transfer(tmp_path, source, dest) == menu("b", pins = {"web": True}, widthPercent = 60)
    assert _transfer(tmp_path, source, dest, "--include-machine") == menu(
        "a", pins = {"web": True}, widthPercent = 60
    )
    # Nothing portable is left of a menu that only has such entries.
    assert _transfer(tmp_path, menu("a"), dest) == dest
