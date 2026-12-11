# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from types import ModuleType, SimpleNamespace

import huggingface_hub
import pytest

import unsloth.save as save_mod


class _Merged(Exception):
    pass


class _RecordingApi:
    calls = []

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: _RecordingApi.calls.append((name, kwargs))


def _compressed(**kwargs):
    save_mod._unsloth_save_compressed_tensors(
        object(), "u/m", None, "FP8_DYNAMIC", False, "fp8", push_to_hub = True, token = "t", **kwargs
    )


def _torchao(**kwargs):
    save_mod._unsloth_save_torchao(
        object(), "u/m", None, "fp8", "torchao", push_to_hub = True, token = "t", **kwargs
    )


def _openvino(**kwargs):
    model = SimpleNamespace(config = SimpleNamespace(model_type = "llama"))
    save_mod._unsloth_save_openvino(model, "u/m", push_to_hub = True, token = "t", **kwargs)


@pytest.fixture
def push(monkeypatch):
    _RecordingApi.calls = []

    def merge(**kwargs):
        _RecordingApi.calls.append(("merge", kwargs))
        raise _Merged

    torchao = ModuleType("torchao.quantization")
    torchao.Float8WeightOnlyConfig = torchao.Int8WeightOnlyConfig = object
    monkeypatch.setitem(sys.modules, "torchao", ModuleType("torchao"))
    monkeypatch.setitem(sys.modules, "torchao.quantization", torchao)
    monkeypatch.setattr(huggingface_hub, "HfApi", _RecordingApi)
    monkeypatch.setattr(save_mod, "HfApi", _RecordingApi)
    monkeypatch.setattr(save_mod, "unsloth_generic_save", merge)
    monkeypatch.setattr(save_mod, "_compressed_quantize_pythonpath", lambda: "shadow")
    monkeypatch.setattr(save_mod, "_compressed_ignore_patterns", lambda model: [])
    monkeypatch.setattr(save_mod, "_report_lora_quant_survival", lambda *args: None)
    monkeypatch.setattr(save_mod, "_source_tokenizer_class", lambda *args, **kwargs: None)
    monkeypatch.setattr(save_mod, "_openvino_export_args", lambda *args: [])
    monkeypatch.setattr(save_mod, "_openvino_transformers_mismatch", lambda *args: None)

    def run(export, **kwargs):
        with pytest.raises(_Merged):
            export(**kwargs)
        return [name for name, _ in _RecordingApi.calls]

    return run


_EXPORTS = pytest.mark.parametrize("export", [_compressed, _torchao, _openvino])


@_EXPORTS
def test_new_revision_is_created_before_the_merge(push, export):
    names = push(export, revision = "v2")
    assert names.index("create_repo") < names.index("create_branch") < names.index("merge")
    branch = next(kw for name, kw in _RecordingApi.calls if name == "create_branch")
    assert branch == {"repo_id": "u/m", "repo_type": "model", "branch": "v2", "exist_ok": True}


@_EXPORTS
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"create_pr": True}, {"revision": "refs/pr/3"}, {"revision": "v2", "create_pr": True}],
)
def test_no_branch_is_created_without_a_new_revision(push, export, kwargs):
    names = push(export, **kwargs)
    assert "create_branch" not in names and "merge" in names
