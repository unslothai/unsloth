# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.

"""Drift detectors for the public API the notebooks call, so a rename or dropped kwarg fails."""

from __future__ import annotations

import inspect

import pytest


def _signature_param_names(callable_obj) -> set[str]:
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return set()
    return set(sig.parameters)


def _accepts(callable_obj, kwargs: set[str]) -> tuple[bool, set[str]]:
    """(ok, missing): True if every kwarg is a named param or the signature has **kwargs."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True, set()
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return True, set()
    missing = kwargs - set(params)
    return (not missing), missing


def test_fast_language_model_class_present():
    unsloth = pytest.importorskip("unsloth")
    if not hasattr(unsloth, "FastLanguageModel"):
        pytest.fail(
            "DRIFT DETECTED: unsloth.FastLanguageModel is missing; every "
            "LoRA notebook fails at the first import cell."
        )


def test_fast_language_model_from_pretrained_kwargs():
    """from_pretrained must accept the canonical kwargs the notebooks pass."""
    unsloth = pytest.importorskip("unsloth")
    required = {"model_name", "max_seq_length", "dtype", "load_in_4bit"}
    ok, missing = _accepts(unsloth.FastLanguageModel.from_pretrained, required)
    if not ok:
        pytest.fail(
            f"DRIFT DETECTED: FastLanguageModel.from_pretrained dropped "
            f"kwargs {sorted(missing)}; 506 notebook call sites would "
            f"crash with TypeError."
        )


def test_fast_language_model_get_peft_model_kwargs():
    unsloth = pytest.importorskip("unsloth")
    required = {
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "bias",
        "use_gradient_checkpointing",
        "random_state",
    }
    ok, missing = _accepts(unsloth.FastLanguageModel.get_peft_model, required)
    if not ok:
        pytest.fail(
            f"DRIFT DETECTED: FastLanguageModel.get_peft_model dropped "
            f"kwargs {sorted(missing)}; 304 notebook call sites would crash."
        )


def test_fast_language_model_for_inference_callable():
    unsloth = pytest.importorskip("unsloth")
    if not callable(getattr(unsloth.FastLanguageModel, "for_inference", None)):
        pytest.fail(
            "DRIFT DETECTED: FastLanguageModel.for_inference is missing; "
            "370 inference-cell call sites would crash."
        )


def test_fast_vision_model_class_and_methods():
    unsloth = pytest.importorskip("unsloth")
    if not hasattr(unsloth, "FastVisionModel"):
        pytest.fail(
            "DRIFT DETECTED: unsloth.FastVisionModel is missing; every "
            "vision fine-tuning notebook fails at import."
        )
    cls = unsloth.FastVisionModel
    missing = [
        m
        for m in ("from_pretrained", "get_peft_model", "for_inference", "for_training")
        if not callable(getattr(cls, m, None))
    ]
    if missing:
        pytest.fail(f"DRIFT DETECTED: FastVisionModel is missing methods {missing}.")


def test_fast_vision_model_get_peft_model_vision_kwargs():
    """Vision-specific kwargs the notebooks pass on the vision LoRA path."""
    unsloth = pytest.importorskip("unsloth")
    required = {
        "finetune_vision_layers",
        "finetune_language_layers",
        "finetune_attention_modules",
        "finetune_mlp_modules",
    }
    ok, missing = _accepts(unsloth.FastVisionModel.get_peft_model, required)
    if not ok:
        pytest.fail(
            f"DRIFT DETECTED: FastVisionModel.get_peft_model dropped "
            f"vision kwargs {sorted(missing)}."
        )


def test_fast_model_class_and_methods():
    unsloth = pytest.importorskip("unsloth")
    if not hasattr(unsloth, "FastModel"):
        pytest.fail(
            "DRIFT DETECTED: unsloth.FastModel is missing; the modern "
            "unified entry point used by 100+ notebooks would crash."
        )
    missing = [
        m
        for m in ("from_pretrained", "get_peft_model")
        if not callable(getattr(unsloth.FastModel, m, None))
    ]
    if missing:
        pytest.fail(f"DRIFT DETECTED: FastModel is missing methods {missing}.")


def test_fast_model_from_pretrained_kwargs():
    unsloth = pytest.importorskip("unsloth")
    required = {"model_name", "max_seq_length", "dtype", "load_in_4bit"}
    ok, missing = _accepts(unsloth.FastModel.from_pretrained, required)
    if not ok:
        pytest.fail(
            f"DRIFT DETECTED: FastModel.from_pretrained dropped kwargs "
            f"{sorted(missing)}; 103 notebook call sites would crash."
        )


def test_is_bf16_supported_or_alias_callable():
    """is_bf16_supported or the legacy is_bfloat16_supported alias must remain importable."""
    unsloth = pytest.importorskip("unsloth")
    has_new = callable(getattr(unsloth, "is_bf16_supported", None))
    has_old = callable(getattr(unsloth, "is_bfloat16_supported", None))
    if not (has_new or has_old):
        pytest.fail(
            "DRIFT DETECTED: neither unsloth.is_bf16_supported nor "
            "unsloth.is_bfloat16_supported is callable; dtype probing "
            "in 50+ notebooks fails."
        )


# FastDecisionModel: decision model (Laya) fine-tuning, called like the other Fast*Model classes.
def test_fast_decision_model_follows_the_fast_model_api():
    unsloth = pytest.importorskip("unsloth")
    if getattr(unsloth, "_IS_MLX", False):
        pytest.skip("FastDecisionModel is a stub on MLX")
    cls = getattr(unsloth, "FastDecisionModel", None)
    if cls is None or not hasattr(unsloth, "DecisionTrainer"):
        pytest.fail(
            "DRIFT DETECTED: unsloth.FastDecisionModel or unsloth.DecisionTrainer is missing."
        )
    methods = [
        m
        for m in ("from_pretrained", "get_peft_model", "for_inference", "for_training")
        if not callable(getattr(cls, m, None))
    ]
    load = {"model_name", "max_seq_length", "dtype", "load_in_4bit", "full_finetuning"}
    peft = {
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "bias",
        "use_gradient_checkpointing",
    }
    load -= _signature_param_names(getattr(cls, "from_pretrained", None))
    peft -= _signature_param_names(getattr(cls, "get_peft_model", None))
    if methods or load or peft:
        pytest.fail(
            f"DRIFT DETECTED: FastDecisionModel is missing methods {methods}, from_pretrained "
            f"kwargs {sorted(load)} or get_peft_model kwargs {sorted(peft)}."
        )


_MACHINERY = {"np", "subprocess", "warnings", "functools", "inspect", "re", "torch", "triton"}


def test_gpu_init_and_models_declare_all():
    """Static: both star-imported GPU modules curate __all__ (runs on any host)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "unsloth"
    for rel in ("_gpu_init.py", "models/__init__.py"):
        tree = ast.parse((root / rel).read_text())
        names = set()
        for node in tree.body:
            targets = (
                node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            )
            if any(getattr(t, "id", None) == "__all__" for t in targets):
                names |= {
                    c.value
                    for c in ast.walk(node.value)
                    if isinstance(c, ast.Constant) and isinstance(c.value, str)
                }
        if not names:
            pytest.fail(f"DRIFT DETECTED: unsloth/{rel} has no __all__.")
        if names & _MACHINERY:
            pytest.fail(f"DRIFT DETECTED: unsloth/{rel} exports {sorted(names & _MACHINERY)}.")


def test_gpu_namespace_is_curated():
    """GPU path only: every __all__ name is bound and helper imports stay out of unsloth.*."""
    import importlib

    unsloth = pytest.importorskip("unsloth")
    if getattr(unsloth, "_IS_MLX", False) or getattr(unsloth, "_IS_CPU_BACKEND", True):
        pytest.skip("GPU backend only; CPU and MLX use their own namespaces")
    gpu_init = importlib.import_module("unsloth._gpu_init")
    models = importlib.import_module("unsloth.models")
    for module in (gpu_init, models):
        unbound = [n for n in module.__all__ if not hasattr(module, n)]
        if unbound:
            pytest.fail(f"DRIFT DETECTED: {module.__name__}.__all__ lists unbound {unbound}.")
    missing = [n for n in gpu_init.__all__ if not hasattr(unsloth, n)]
    if missing:
        pytest.fail(f"DRIFT DETECTED: unsloth is missing {missing}.")
    notebook_imports = {
        "DecisionTrainer",
        "DiffusionConfig",
        "DiffusionTrainer",
        "FastDecisionModel",
        "FastLanguageModel",
        "FastModel",
        "FastQwen2Model",
        "FastSentenceTransformer",
        "FastVisionModel",
        "PatchDPOTrainer",
        "UnslothTrainer",
        "UnslothTrainingArguments",
        "apply_chat_template",
        "check_python_modules",
        "create_locked_down_function",
        "execute_with_time_limit",
        "get_chat_template",
        "is_bfloat16_supported",
        "is_port_open",
        "launch_openenv",
        "standardize_sharegpt",
        "to_sharegpt",
    }
    if gpu_init.DEVICE_TYPE == "hip" or (
        gpu_init.DEVICE_TYPE == "cuda" and gpu_init.torch.cuda.is_available()
    ):
        notebook_imports.add("is_bf16_supported")
    assert notebook_imports <= set(gpu_init.__all__)
    leaked = sorted(n for n in ("np", "subprocess", "warnings", "functools") if n in vars(unsloth))
    if leaked:
        pytest.fail(f"DRIFT DETECTED: {leaked} leak into the unsloth namespace.")
