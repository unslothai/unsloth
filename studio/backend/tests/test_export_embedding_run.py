# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An embedding run exports as the sentence encoder it is, and Chat does not offer it."""

from __future__ import annotations

import json
import sys
import types

import pytest

import routes.models as models_routes
from core.export import embedding, fp32_decay

try:
    from .test_export_adapter_only import _backend
except ImportError:
    from test_export_adapter_only import _backend


def _run_folder(
    folder,
    model_type = None,
    adapter = True,
):
    folder.mkdir(parents = True, exist_ok = True)
    (folder / "modules.json").write_text("[]")
    (folder / "sentence_bert_config.json").write_text('{"max_seq_length": 128}')
    if adapter:
        base = folder / "base"
        base.mkdir()
        (base / "config.json").write_text(json.dumps({"model_type": model_type}))
        config = {"task_type": "FEATURE_EXTRACTION", "base_model_name_or_path": str(base)}
        (folder / "adapter_config.json").write_text(json.dumps(config))
    elif model_type:
        (folder / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(folder)


class _Encoder:
    """A plain encoder; `_backend` declares SimpleNamespace to be the PEFT class."""

    def __init__(self, config):
        self.config = config


class _SentenceModel(list):
    tokenizer = types.SimpleNamespace(save_pretrained = lambda folder: None)

    def __init__(
        self,
        model_type,
        adapter = True,
    ):
        config = types.SimpleNamespace(model_type = model_type)
        encoder = types.SimpleNamespace(config = config) if adapter else _Encoder(config)
        super().__init__([types.SimpleNamespace(auto_model = encoder)])
        self.saved = []

    def save_pretrained(self, folder):
        self.saved.append(str(folder))

    def save_pretrained_merged(self, folder, tokenizer, save_method):
        self.saved.append(save_method)

    def save_pretrained_gguf(self, *args, **kwargs):
        self.saved.append("gguf")


@pytest.fixture
def exporter(monkeypatch, tmp_path):
    def load(
        model_type = "bert",
        adapter_only = False,
        adapter = True,
    ):
        backend = _backend(monkeypatch, None)
        module = sys.modules["test_core_export_backend_adapter_only"]
        monkeypatch.setattr(module, "_IS_CPU_BACKEND", False)
        monkeypatch.setitem(sys.modules, "core.export.fp32_decay", fp32_decay)
        monkeypatch.setattr(module, "_export_runtime_available", lambda: True)
        model = _SentenceModel(model_type, adapter)

        def from_pretrained(**kwargs):
            # The scan does not read the code that modules.json can name.
            assert kwargs["trust_remote_code"] is False
            assert kwargs["max_seq_length"] == 128
            return model

        monkeypatch.setattr(
            sys.modules["unsloth"],
            "FastSentenceTransformer",
            types.SimpleNamespace(from_pretrained = from_pretrained),
            raising = False,
        )
        ok, message = backend.load_checkpoint(
            _run_folder(tmp_path / "run", model_type, adapter),
            trust_remote_code = True,
            adapter_only = adapter_only,
        )
        assert ok, message
        return backend, model

    return load


@pytest.mark.parametrize("adapter_only, adapter", [(False, True), (True, True), (False, False)])
def test_an_embedding_run_loads_as_sentence_model_with_its_pooling(exporter, adapter_only, adapter):
    # Without an adapter it is a full finetune, which was exported without its pooling.
    backend, model = exporter(adapter_only = adapter_only, adapter = adapter)

    assert backend.current_model is model and backend.current_tokenizer is model.tokenizer
    assert backend.is_peft is adapter and backend.is_embedding
    assert not backend.adapter_only
    assert backend.trust_remote_code is False


@pytest.mark.parametrize(
    "text, length",
    [
        ('{"max_seq_length": 256}', 256),
        ('{"max_seq_length": null}', None),
        ("[]", None),
        ("", None),
    ],
)
def test_the_text_length_of_the_run_is_read_from_its_folder(tmp_path, text, length):
    assert embedding.trained_max_length(tmp_path) is None
    (tmp_path / "sentence_bert_config.json").write_text(text)
    assert embedding.trained_max_length(tmp_path) == length


@pytest.mark.parametrize("vision", [False, True])
def test_a_hub_model_is_an_embedding_model_by_its_modules(monkeypatch, tmp_path, vision):
    from core.export import reap

    asked, tokens = [], set()
    files = {
        "org/encoder": ("modules.json",),
        "org/reranker": ("modules.json", "config_sentence_transformers.json"),
        "org/unreadable": ("modules.json", "config_sentence_transformers.json"),
    }
    kind = tmp_path / "config_sentence_transformers.json"
    kind.write_text('{"model_type": "CrossEncoder"}')

    def download(
        repo,
        name,
        token = None,
    ):
        tokens.add(token)
        if repo == "org/reranker" and name == kind.name:
            return str(kind)
        raise ConnectionError(name)

    def exists(
        repo,
        name,
        token = None,
    ):
        asked.append((repo, name))
        tokens.add(token)
        # The kind of org/unreadable is there, but its download fails.
        return name in files.get(repo, ())

    monkeypatch.setattr(reap, "hub_file_exists", exists)
    backend = _backend(monkeypatch, None)
    module = sys.modules["test_core_export_backend_adapter_only"]
    monkeypatch.setitem(sys.modules, "core.export.reap", reap)
    hub = sys.modules["huggingface_hub"]
    monkeypatch.setattr(hub, "hf_hub_download", download, raising = False)
    monkeypatch.setattr(module, "is_vision_model", lambda *a, **k: vision)
    monkeypatch.setattr(module, "_IS_CPU_BACKEND", False)
    monkeypatch.setattr(module, "_export_runtime_available", lambda: True)
    loads = []

    def from_pretrained(**kwargs):
        loads.append(kwargs["model_name"])
        raise RuntimeError("far enough")

    loader = types.SimpleNamespace(from_pretrained = from_pretrained)
    monkeypatch.setattr(sys.modules["unsloth"], "FastSentenceTransformer", loader, raising = False)

    repos = (*files, "org/chat")
    for repo in repos:
        backend.load_checkpoint(repo, hf_token = False)

    # An embedding model for images too keeps its vision tower: it is not even asked about.
    assert [r for r, name in asked if name == "modules.json"] == ([] if vision else list(repos))
    assert [name for r, name in asked if r == "org/chat"] == ([] if vision else ["modules.json"])
    assert loads == ([] if vision else ["org/encoder"])
    # A denied token stays denied: None would use the host's stored login.
    assert tokens == (set() if vision else {False})


@pytest.mark.parametrize(
    "kind, embeds",
    [
        (None, True),
        ("{}", True),
        ('{"model_type": "SentenceTransformer"}', True),
        ('{"model_type": "CrossEncoder"}', False),
        ('{"model_type": "SparseEncoder"}', False),
    ],
)
def test_a_reranker_folder_is_not_an_embedding_model(tmp_path, kind, embeds):
    folder = _run_folder(tmp_path / "run", "qwen3", adapter = False)
    if kind is not None:
        (tmp_path / "run" / "config_sentence_transformers.json").write_text(kind)
    assert embedding.is_embedding_folder(folder) is embeds


def test_formats_an_embedding_model_has_not_are_refused_with_the_alternative(exporter, tmp_path):
    backend, model = exporter("mpnet")
    out = str(tmp_path / "out")

    for answer in (
        backend.export_merged_model(out, format_type = "4-bit (FP4)"),
        backend.export_merged_model(out, compressed_method = "fp8"),
    ):
        assert answer == (False, embedding.MERGED_REFUSAL, None)
    assert backend.export_lora_adapter(out, gguf = True) == (
        False,
        embedding.GGUF_ADAPTER_REFUSAL,
        None,
    )
    ok, message, _ = backend.export_gguf(out)
    assert not ok and "llama.cpp cannot convert MPNet" in message
    assert model.saved == []


@pytest.mark.parametrize("adapter", [True, False])
def test_the_page_disables_gguf_only_where_llama_cpp_has_no_converter(tmp_path, adapter):
    limits = embedding.embedding_export_limits(_run_folder(tmp_path / "a", "mpnet", adapter))
    assert limits["disabled_methods"] == ["gguf"] and "MPNet" in limits["reason"]
    assert embedding.embedding_export_limits(_run_folder(tmp_path / "b", "bert", adapter)) is None
    # Not an embedding run.
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "config.json").write_text(json.dumps({"model_type": "mpnet"}))
    assert embedding.embedding_export_limits(str(tmp_path / "c")) is None


@pytest.mark.parametrize(
    "name, text",
    [
        ("adapter_config.json", '{"base_model_name_or_path": "unsloth/not-in-the-cache"}'),
        ("adapter_config.json", '{"base_model_name_or_path": "/deleted/base"}'),
        ("adapter_config.json", '{"base_model_name_or_path": 5}'),
        ("config.json", "{"),
        ("config.json", "[1]"),
        ("config.json", '{"model_type": ["mpnet"]}'),
    ],
)
def test_the_page_opens_when_the_base_of_the_run_cannot_be_read(tmp_path, name, text):
    (tmp_path / "modules.json").write_text("[]")
    (tmp_path / name).write_text(text)
    assert embedding.embedding_export_limits(str(tmp_path)) is None


def test_the_inventory_marks_embedding_runs_and_exports(tmp_path, monkeypatch):
    encoder = _run_folder(tmp_path / "outputs" / "encoder", "bert")
    merged = _run_folder(tmp_path / "exports" / "merged", "bert", adapter = False)
    chat = tmp_path / "outputs" / "chat"
    chat.mkdir()
    (chat / "adapter_config.json").write_text("{}")
    gguf = tmp_path / "exports" / "gguf" / "encoder.gguf"
    gguf.parent.mkdir()
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(
        models_routes,
        "scan_trained_models",
        lambda **kw: [("encoder", encoder, "lora"), ("chat", str(chat), "lora")],
    )
    monkeypatch.setattr(
        models_routes,
        "scan_exported_models",
        lambda **kw: [("merged", merged, "merged", None), ("gguf", str(gguf), "gguf", None)],
    )

    rows = models_routes._scan_loras_sync(
        str(tmp_path / "outputs"), str(tmp_path / "exports"), None
    )

    # The GGUF stays: llama-server serves it as an embedding model.
    assert {row.display_name: row.is_embedding for row in rows} == {
        "encoder": True,
        "chat": False,
        "merged": True,
        "gguf": False,
    }
