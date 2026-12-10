# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

import unsloth_cli.commands.chat as chatmod
import unsloth_cli.commands.inference as inferencemod
import unsloth_cli.commands.start as start
from unsloth_cli import _model_catalog as catalog
from unsloth_cli import app
from unsloth_cli._inference import ensure_studio_backend_path
from unsloth_cli.tests.test_start import fake_studio  # noqa: F401
from unsloth_cli.tests.test_start_model_picker import (  # noqa: F401
    _autostart,
    _empty_server,
    _loads,
    picker,
)
from unsloth_cli.tests.test_start_picker_variant import MODES, REAL_CATALOG, _pick


def _blob(blobs: Path, data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    (blobs / f"sha256-{digest}").write_bytes(data)
    return f"sha256:{digest}"


def _tag(
    store: Path,
    name: str,
    weights: bytes,
    system: str = "",
) -> Path:
    blobs = store / "blobs"
    blobs.mkdir(parents = True, exist_ok = True)
    config = json.dumps({"model_format": "gguf", "model_type": "135M", "file_type": "Q4_K_M"})
    layers = [{"mediaType": "application/vnd.ollama.image.model", "digest": _blob(blobs, weights)}]
    if system:
        layers.append(
            {
                "mediaType": "application/vnd.ollama.image.system",
                "digest": _blob(blobs, system.encode()),
            }
        )
    manifest = {
        "schemaVersion": 2,
        "config": {"digest": _blob(blobs, config.encode())},
        "layers": layers,
    }
    repo, tag = name.split(":")
    path = store / "manifests" / "registry.ollama.ai" / "library" / repo / tag
    path.parent.mkdir(parents = True)
    path.write_text(json.dumps(manifest))
    return blobs / f"sha256-{hashlib.sha256(weights).hexdigest()}"


@pytest.fixture()
def ollama_store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    store = home / ".ollama" / "models"
    weights = _tag(store, "smollm2:135m", b"GGUF" + bytes(4092), system = "You are Smol.")
    _tag(store, "nomic-embed-text:latest", b"GGUF" + bytes(4093))
    work = tmp_path / "work"
    (work / "models").mkdir(parents = True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home / ".unsloth" / "studio"))
    monkeypatch.delenv("OLLAMA_MODELS", raising = False)
    monkeypatch.delenv("UNSLOTH_STUDIO_URL", raising = False)
    monkeypatch.chdir(work)
    ensure_studio_backend_path(seed_cache_env = False)
    monkeypatch.setattr(catalog, "list_chat_models", REAL_CATALOG)
    for source in ("trained_entries", "exported_entries", "cached_entries"):
        monkeypatch.setattr(catalog, source, lambda **kwargs: [])
    return weights, work / "models"


class _Backend:
    supports_images = False

    def __init__(self, seen):
        self.seen = seen

    def stream(
        self,
        messages,
        system_prompt = "",
        **kwargs,
    ):
        self.seen["system_prompt"] = system_prompt
        yield "Paris."

    def generate(
        self,
        messages,
        system_prompt = "",
        **kwargs,
    ):
        self.seen["system_prompt"] = system_prompt
        return "Paris."

    def close(self):
        pass


def _fake_local_load(monkeypatch, module):
    seen = {}

    def resolve(model, **kwargs):
        seen["model"] = model
        return SimpleNamespace(
            display_name = "smollm2",
            is_gguf = True,
            is_lora = False,
            path = model,
            base_model = None,
            gguf_variant = None,
        )

    def load(model, **kwargs):
        seen["model"] = model
        return _Backend(seen)

    if hasattr(module, "resolve_model_config"):
        monkeypatch.setattr(module, "resolve_model_config", resolve)
    monkeypatch.setattr(module, "load_chat_backend", load)
    return seen


@pytest.mark.parametrize("args", [[], ["ollama/smollm2:135m"]])
def test_chat_loads_an_installed_ollama_model_with_its_system_prompt(
    ollama_store, monkeypatch, args
):
    weights, _ = ollama_store
    seen = _fake_local_load(monkeypatch, chatmod)
    answers = iter(["", "What is the capital of France?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt = "": next(answers))

    result = CliRunner().invoke(app, ["chat", *args, "--no-server"])

    assert result.exit_code == 0, result.output
    assert Path(seen["model"]).samefile(weights)
    assert seen["system_prompt"] == "You are Smol."


def test_inference_loads_an_installed_ollama_model_by_its_id(ollama_store, monkeypatch):
    weights, _ = ollama_store
    seen = _fake_local_load(monkeypatch, inferencemod)

    result = CliRunner().invoke(
        app, ["inference", "ollama/smollm2:135m", "Capital of France?", "--no-server"]
    )

    assert result.exit_code == 0, result.output
    assert Path(seen["model"]).samefile(weights)
    assert seen["system_prompt"] == "You are Smol."


@pytest.mark.parametrize("mode", MODES)
def test_start_loads_an_ollama_model_named_by_its_id(ollama_store, fake_studio, monkeypatch, mode):
    weights, _ = ollama_store
    _empty_server(fake_studio, monkeypatch)
    if mode == "idle-server":
        start._connect(None, "ollama/smollm2:135m", launch = False)
        [payload] = _loads(fake_studio)
        model = payload["model_path"]
    else:
        attempts = _autostart(monkeypatch)
        with pytest.raises(typer.Exit):
            start._connect(None, "ollama/smollm2:135m", serve = True, launch = True)
        [(model, load)] = attempts
        assert load.gguf_variant is None

    assert Path(model).samefile(weights)


@pytest.mark.parametrize("mode", MODES)
def test_start_picker_offers_and_loads_an_installed_ollama_model(
    ollama_store, picker, fake_studio, monkeypatch, mode
):
    weights, _ = ollama_store
    monkeypatch.setattr(catalog, "list_chat_models", REAL_CATALOG)

    model, variant = _pick(mode, None, fake_studio, monkeypatch, picker)

    assert Path(model).samefile(weights)
    assert variant is None
    assert "ollama/smollm2:135m" in start._public_model_ids(model)


def test_ollama_tag_is_listed_beside_a_standalone_gguf(ollama_store):
    _, models_dir = ollama_store
    standalone = models_dir / "Tiny-Q4_K_M.gguf"
    standalone.write_bytes(b"GGUF" + bytes(4092))

    entries = catalog.list_chat_models()

    assert sorted(entry.name for entry in entries) == ["Tiny-Q4_K_M", "smollm2:135m (135M Q4_K_M)"]
    assert str(standalone) in [entry.model for entry in entries]


def test_quant_request_does_not_offer_an_ollama_tag(ollama_store):
    assert catalog.list_chat_models(gguf_variant = "Q4_K_M") == []


def test_start_attaches_to_a_resident_ollama_tag_without_reloading(ollama_store, fake_studio):
    fake_studio.state["models"] = [{"id": "ollama/smollm2:135m", "context_length": 32768}]

    start._connect(None, "ollama/smollm2:135m", launch = False)

    assert _loads(fake_studio) == []


def test_chat_and_inference_keep_a_resident_ollama_tag_settings(ollama_store, monkeypatch):
    from hub.services.models.ollama import ollama_manifest_ref_for_path
    from unsloth_cli.tests.test_inference_chat import _RESIDENT_Q8, _untyped_load_payload

    model = catalog.ollama_load_target("ollama/smollm2:135m")
    status = {
        **_RESIDENT_Q8,
        "model_identifier": ollama_manifest_ref_for_path(model),
        "requested_context_length": 65536,
        "cache_type_kv": "q8_0",
    }

    payload = _untyped_load_payload(monkeypatch, status, model = model)

    assert payload["max_seq_length"] == 65536
    assert payload["cache_type_kv"] == "q8_0"
    assert "use_saved_settings" not in payload
