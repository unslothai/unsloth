# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fast_inference + use_async must refuse before vLLM is imported or started.

vLLM's async engine runs its engine core in a separate process, so the loader cannot read or
share its weights: the load used to fail late with "'coroutine' object is not subscriptable"
after the engine had already taken GPU memory."""

import ast
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("use_async", [True, 1, "yes"])
def test_use_async_is_refused(use_async):
    from unsloth.models.loader_utils import refuse_fast_inference_use_async

    with pytest.raises(NotImplementedError, match = "use_async = True is not supported") as err:
        refuse_fast_inference_use_async(use_async)
    message = str(err.value)
    assert "fast_inference = True" in message
    assert "separate process" in message
    assert "Remove use_async" in message
    assert "AsyncGRPOTrainer" in message


@pytest.mark.parametrize("use_async", [False, None, 0])
def test_sync_engine_passes(use_async):
    from unsloth.models.loader_utils import refuse_fast_inference_use_async
    refuse_fast_inference_use_async(use_async)


def _from_pretrained(path, class_name):
    tree = ast.parse((ROOT / path).read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "from_pretrained":
                    return item
    raise AssertionError(f"{class_name}.from_pretrained not found in {path}")


def _parents(function):
    parents = {}
    for node in ast.walk(function):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _enclosing_if(node, parents):
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.If):
            return node
    return None


@pytest.mark.parametrize(
    "path, class_name",
    [
        ("unsloth/models/llama.py", "FastLlamaModel"),
        ("unsloth/models/vision.py", "FastBaseModel"),
    ],
)
def test_guard_runs_before_vllm_is_imported(path, class_name):
    function = _from_pretrained(path, class_name)
    guards = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "refuse_fast_inference_use_async"
    ]
    loads = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "load_vllm"
    ]
    zoo_imports = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.ImportFrom)
        and node.module == "unsloth_zoo.vllm_utils"
        and any(alias.name == "load_vllm" for alias in node.names)
    ]
    assert len(guards) == 1, f"{path}: missing the use_async fast_inference refusal"
    assert len(loads) == 1, f"{path}: expected one load_vllm call"
    guard = guards[0]
    assert ast.unparse(guard.args[0]) == "kwargs.get('use_async', False)"
    parents = _parents(function)
    branch = _enclosing_if(loads[0], parents)
    assert branch is not None and _enclosing_if(guard, parents) is branch
    # Before load_vllm and before the vllm_utils import in that branch (which imports vLLM).
    assert guard.lineno < loads[0].lineno
    same_branch_imports = [node for node in zoo_imports if _enclosing_if(node, parents) is branch]
    assert same_branch_imports and all(guard.lineno < node.lineno for node in same_branch_imports)


class _EngineReached(Exception):
    pass


def _fake_vllm_utils():
    """Stands in for unsloth_zoo.vllm_utils (which imports vLLM): any engine work raises _EngineReached."""
    module = types.ModuleType("unsloth_zoo.vllm_utils")

    def reached(*args, **kwargs):
        raise _EngineReached("the loader went on to build the vLLM engine")

    for name in (
        "load_vllm",
        "get_vllm_state_dict",
        "convert_vllm_to_huggingface",
        "generate_batches",
    ):
        setattr(module, name, reached)
    module.__getattr__ = lambda name: reached
    return module


@pytest.mark.parametrize("use_async", [True, False])
def test_from_pretrained_refuses_use_async_before_the_engine(tmp_path, monkeypatch, use_async):
    """Public loader path: FastLlamaModel.from_pretrained(fast_inference = True, use_async = True) on CPU, vLLM mocked."""
    import torch
    from transformers import LlamaConfig
    from unsloth.models import llama

    LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        max_position_embeddings = 256,
    ).save_pretrained(tmp_path)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", _fake_vllm_utils())
    monkeypatch.setattr(llama, "is_vLLM_available", lambda: True)
    monkeypatch.setattr(llama, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    monkeypatch.setattr(llama, "get_device_stats", lambda: ("", "", 16.0))
    monkeypatch.setattr(llama, "get_statistics", lambda *a, **k: None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    if use_async:
        with pytest.raises(NotImplementedError, match = "use_async = True is not supported") as err:
            llama.FastLlamaModel.from_pretrained(
                str(tmp_path),
                max_seq_length = 128,
                load_in_4bit = False,
                fast_inference = True,
                use_async = True,
                local_files_only = True,
            )
        assert "AsyncGRPOTrainer" in str(err.value)
    else:
        # Same path without use_async goes on to the (mocked) engine: the guard is not over-eager.
        with pytest.raises(_EngineReached):
            llama.FastLlamaModel.from_pretrained(
                str(tmp_path),
                max_seq_length = 128,
                load_in_4bit = False,
                fast_inference = True,
                local_files_only = True,
            )
