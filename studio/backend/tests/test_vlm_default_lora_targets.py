# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Optional, Union
from unittest.mock import Mock

import pytest
import structlog

_DEFAULT = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _vlm_prepare():
    source = Path(__file__).resolve().parents[1] / "core/training/trainer.py"
    tree = ast.parse(source.read_text(encoding = "utf-8"))
    trainer = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer"
    )
    method = next(
        n
        for n in trainer.body
        if isinstance(n, ast.FunctionDef) and n.name == "prepare_model_for_training"
    )
    helpers = [
        n
        for n in trainer.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_report_low_precision", "_low_precision_requested")
    ]
    module_level = [
        n
        for n in tree.body
        if (
            isinstance(n, ast.FunctionDef)
            and n.name in ("normalize_gradient_checkpointing", "_loftq_peft_kwargs")
        )
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_UNSET" for t in n.targets)
        )
    ]
    adapter = Mock(side_effect = lambda model, **kw: SimpleNamespace(config = object()))
    namespace = {
        "logger": structlog.get_logger(),
        "Optional": Optional,
        "Union": Union,
        "FastVisionModel": SimpleNamespace(get_peft_model = adapter),
    }
    body = module_level + helpers + [method]
    exec(compile(ast.Module(body = body, type_ignores = []), str(source), "exec"), namespace)
    instance = SimpleNamespace(
        model = SimpleNamespace(config = object()),
        _audio_type = None,
        is_audio_vlm = False,
        is_vlm = True,
        should_stop = False,
        _update_progress = Mock(),
        _use_gradient_checkpointing = "unsloth",
        _offload_peft_kwargs = lambda: {},
        _qat_peft_kwargs = lambda: {},
        lora_base_precision = None,
        qat_scheme = None,
    )
    for name in ("_report_low_precision", "_low_precision_requested"):
        setattr(instance, name, MethodType(namespace[name], instance))
    return namespace["prepare_model_for_training"], instance, adapter


@pytest.mark.parametrize(
    "requested", [None, [], list(_DEFAULT), list(reversed(_DEFAULT))], ids = repr
)
def test_vlm_default_targets_defer_to_finetune_flags(requested):
    # Qwen4's vision tower (qkv/proj) and linear attention never match the Llama names.
    prepare, instance, adapter = _vlm_prepare()
    assert prepare(instance, target_modules = requested) is True
    assert adapter.call_args.kwargs["target_modules"] is None
    assert adapter.call_args.kwargs["finetune_vision_layers"] is True


@pytest.mark.parametrize("requested", [["q_proj", "v_proj"], ["all-linear"]], ids = repr)
def test_vlm_custom_targets_are_kept(requested):
    prepare, instance, adapter = _vlm_prepare()
    assert prepare(instance, target_modules = list(requested)) is True
    expected = "all-linear" if requested == ["all-linear"] else requested
    assert adapter.call_args.kwargs["target_modules"] == expected
