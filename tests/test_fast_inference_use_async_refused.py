# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import sys
import types
from pathlib import Path

import pytest
from llama_patch_isolation import restore_llama_patches  # noqa: F401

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
    assert guard.lineno < loads[0].lineno
    same_branch_imports = [node for node in zoo_imports if _enclosing_if(node, parents) is branch]
    assert same_branch_imports and all(guard.lineno < node.lineno for node in same_branch_imports)


class _EngineReached(Exception):
    pass


def _fake_vllm_utils():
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


# pre_patch runs before the use_async guard and swaps the stock Llama classes process-wide; restore them.
@pytest.mark.usefixtures("restore_llama_patches")
@pytest.mark.parametrize("use_async", [True, False])
def test_from_pretrained_refuses_use_async_before_the_engine(tmp_path, monkeypatch, use_async):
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
        with pytest.raises(_EngineReached):
            llama.FastLlamaModel.from_pretrained(
                str(tmp_path),
                max_seq_length = 128,
                load_in_4bit = False,
                fast_inference = True,
                local_files_only = True,
            )


@pytest.mark.usefixtures("restore_llama_patches")
@pytest.mark.parametrize("dropout", [0, 0.1])
@pytest.mark.parametrize("fast_inference", [True, False])
def test_passed_attention_dropout_reaches_the_config(
    tmp_path, monkeypatch, dropout, fast_inference
):
    import torch
    from transformers import LlamaConfig
    from unsloth.models import llama

    config = LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        max_position_embeddings = 256,
        attention_dropout = 0.25,
    )
    config.save_pretrained(tmp_path)

    def rebuild(state, config, *args):
        raise _EngineReached(config.attention_dropout)

    def load(name, config, **kwargs):
        assert "attention_dropout" not in kwargs
        raise _EngineReached(config.attention_dropout)

    vllm_utils = _fake_vllm_utils()
    vllm_utils.load_vllm = lambda model_name = None, config = None, **kwargs: None
    vllm_utils.get_vllm_state_dict = lambda llm, **kwargs: (None, {})
    vllm_utils.convert_vllm_to_huggingface = rebuild
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", vllm_utils)
    monkeypatch.setattr(llama.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(llama, "is_vLLM_available", lambda: True)
    monkeypatch.setattr(llama, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    monkeypatch.setattr(llama, "get_device_stats", lambda: ("", "", 16.0))
    monkeypatch.setattr(llama, "get_statistics", lambda *a, **k: None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    with pytest.raises(_EngineReached) as reached:
        llama.FastLlamaModel.from_pretrained(
            str(tmp_path),
            max_seq_length = 128,
            dtype = torch.float32,
            load_in_4bit = False,
            fast_inference = fast_inference,
            local_files_only = True,
            attention_dropout = dropout,
            # Transformers takes no keyword overrides next to a config object.
            **({} if fast_inference else {"config": config}),
        )
    assert reached.value.args == (dropout,)
