# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""fast_inference on Inkling 2: the training copy built next to vLLM keeps the released NVFP4 / MXFP8 experts packed.
Dequantized they were copied to the GPU in 16 bit (about 49 GB for Inkling-2-Mini) and the load ran out of memory on
a 40 GB A100 after vLLM had started."""

import ast
import inspect
import types

import pytest

import unsloth  # noqa: F401
from unsloth.models import inkling2_packed, vision

INKLING2_MINI = types.SimpleNamespace(
    model_type = "inkling2_loop", text_config = types.SimpleNamespace(model_type = "inkling2_loop_text")
)
LLAMA = types.SimpleNamespace(model_type = "llama")


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(inkling2_packed.INKLING2_PACKED_EXPERTS_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    installed = []
    monkeypatch.setattr(
        inkling2_packed,
        "install_inkling2_packed_expert_loading",
        lambda: installed.append(1) or True,
    )
    return installed


def test_inkling2_training_copy_loads_packed_experts(_clean_env):
    assert not inkling2_packed.inkling2_packed_experts_enabled()
    with inkling2_packed.inkling2_vllm_training_copy_packed(INKLING2_MINI) as engaged:
        assert engaged
        assert inkling2_packed.inkling2_packed_experts_enabled()
    assert _clean_env == [1]
    # Scoped to the training copy: later loads in the process keep their own choice.
    assert not inkling2_packed.inkling2_packed_experts_enabled()


def test_scope_resets_after_an_error():
    with pytest.raises(RuntimeError):
        with inkling2_packed.inkling2_vllm_training_copy_packed(INKLING2_MINI):
            raise RuntimeError("load failed")
    assert not inkling2_packed.inkling2_packed_experts_enabled()


@pytest.mark.parametrize(
    "env", [("UNSLOTH_INKLING2_PACKED_EXPERTS", "0"), ("UNSLOTH_ENABLE_FULL_FINETUNING", "1")]
)
def test_opt_out_and_full_finetuning_keep_dequantized_experts(monkeypatch, env):
    monkeypatch.setenv(*env)
    with inkling2_packed.inkling2_vllm_training_copy_packed(INKLING2_MINI) as engaged:
        assert not engaged
        assert not inkling2_packed.inkling2_packed_experts_enabled()


def test_other_models_and_old_transformers_unchanged(monkeypatch, _clean_env):
    with inkling2_packed.inkling2_vllm_training_copy_packed(LLAMA) as engaged:
        assert not engaged
        assert not inkling2_packed.inkling2_packed_experts_enabled()
    assert _clean_env == []
    monkeypatch.setattr(inkling2_packed, "install_inkling2_packed_expert_loading", lambda: False)
    with inkling2_packed.inkling2_vllm_training_copy_packed(INKLING2_MINI) as engaged:
        assert not engaged
        assert not inkling2_packed.inkling2_packed_experts_enabled()


def test_fast_inference_builds_the_training_copy_inside_the_scope():
    tree = ast.parse(inspect.getsource(vision))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "convert_vllm_to_huggingface"
    ]
    assert calls, "vision.py no longer calls convert_vllm_to_huggingface"
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for call in calls:
        node, scoped = call, False
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.With) and any(
                getattr(item.context_expr.func, "id", None) == "inkling2_vllm_training_copy_packed"
                for item in node.items
                if isinstance(item.context_expr, ast.Call)
            ):
                scoped = True
                break
        assert scoped, f"convert_vllm_to_huggingface at line {call.lineno} runs outside the packed experts scope"
