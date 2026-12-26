# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import ast
import os
import textwrap
import types
from pathlib import Path

import torch

REPL_SRC = (
    Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
).read_text(encoding = "utf-8")


def _function(name, parent = None):
    tree = ast.parse(REPL_SRC)
    scope = tree.body
    if parent is not None:
        scope = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == parent
        ).body
    node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)
    return textwrap.dedent(ast.get_source_segment(REPL_SRC, node))


def _namespace():
    ns = {"torch": torch, "os": os}
    exec(_function("_unsloth_grpo_autocast_forced_float32"), ns)
    exec(_function("_unsloth_grpo_autocast"), ns)
    exec(_function("_unsloth_grpo_autocast_unscored"), ns)
    exec(_function("_unsloth_grpo_support_mismatch"), ns)
    exec(_function("_unsloth_grpo_refuse_unscored_support"), ns)
    exec(
        _function(
            "_get_per_token_logps_and_entropies", "grpo_trainer__get_per_token_logps_and_entropies"
        ),
        ns,
    )
    return ns


def test_efficient_call_latches_this_trainers_precision(monkeypatch):
    ns = _namespace()
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "fp16")
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(mixed_precision = "bf16", bf16 = True, fp16 = False),
        model = None,
        use_vllm = True,
    )
    out = ns["_get_per_token_logps_and_entropies"](
        trainer, None, None, None, 4, compute_efficient = True
    )
    assert out == (None, None)
    assert trainer._autocast_enabled is True
    assert trainer._autocast_dtype is torch.bfloat16


def test_efficient_call_keeps_an_existing_latch(monkeypatch):
    ns = _namespace()
    trainer = types.SimpleNamespace(
        args = None,
        model = None,
        use_vllm = True,
        _autocast_enabled = False,
        _autocast_dtype = torch.float16,
    )
    ns["_get_per_token_logps_and_entropies"](trainer, None, None, None, 4, compute_efficient = True)
    assert trainer._autocast_enabled is False
    assert trainer._autocast_dtype is torch.float16


def test_legacy_logprob_replacement_latches_too(monkeypatch):
    ns = {"torch": torch, "os": os}
    exec(_function("_unsloth_grpo_autocast_forced_float32"), ns)
    exec(_function("_unsloth_grpo_autocast"), ns)
    exec(_function("_unsloth_grpo_autocast_unscored"), ns)
    exec(_function("_get_per_token_logps", "grpo_trainer__get_per_token_logps"), ns)
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "fp16")
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(mixed_precision = "bf16", bf16 = True, fp16 = False),
        model = None,
        use_vllm = True,
    )
    assert ns["_get_per_token_logps"](trainer, None, None, None, 4) is None
    assert trainer._autocast_dtype is torch.bfloat16


def _forced_float32_trainer(use_vllm):
    return types.SimpleNamespace(
        args = types.SimpleNamespace(mixed_precision = "no", bf16 = False, fp16 = False),
        model = types.SimpleNamespace(_unsloth_forced_float32 = True),
        use_vllm = use_vllm,
    )


def test_efficient_call_without_vllm_records_no_autocast_for_forced_float32(monkeypatch):
    # Without vLLM or scoring, a latch here would turn on float16 autocast for forced float32.
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    ns = _namespace()
    trainer = _forced_float32_trainer(use_vllm = False)
    assert ns["_get_per_token_logps_and_entropies"](
        trainer, None, None, None, 4, compute_efficient = True
    ) == (None, None)
    assert trainer._autocast_enabled is False

    # The latch is on the trainer, so later resets of the process-wide flags change nothing.
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "fp16")
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    ns["_get_per_token_logps_and_entropies"](trainer, None, None, None, 4, compute_efficient = True)
    assert trainer._autocast_enabled is False

    legacy = {"torch": torch, "os": os}
    exec(_function("_unsloth_grpo_autocast_forced_float32"), legacy)
    exec(_function("_unsloth_grpo_autocast"), legacy)
    exec(_function("_unsloth_grpo_autocast_unscored"), legacy)
    exec(_function("_get_per_token_logps", "grpo_trainer__get_per_token_logps"), legacy)
    trainer = _forced_float32_trainer(use_vllm = False)
    assert legacy["_get_per_token_logps"](trainer, None, None, None, 4) is None
    assert trainer._autocast_enabled is False


def test_efficient_call_with_vllm_latches_forced_float32_as_the_old_forward_did(monkeypatch):
    # Under vLLM the old-policy forward always latched float16 autocast, so this must too.
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    ns = _namespace()
    trainer = _forced_float32_trainer(use_vllm = True)
    ns["_get_per_token_logps_and_entropies"](trainer, None, None, None, 4, compute_efficient = True)
    assert trainer._autocast_enabled is True
    assert trainer._autocast_dtype is torch.float16
    assert trainer._autocast_force_float32 is True


def test_efficient_call_without_vllm_still_latches_an_ordinary_trainer(monkeypatch):
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "fp16")
    monkeypatch.delenv("UNSLOTH_FORCE_FLOAT32", raising = False)
    ns = _namespace()
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(mixed_precision = "bf16", bf16 = True, fp16 = False),
        model = types.SimpleNamespace(_unsloth_forced_float32 = False),
        use_vllm = False,
    )
    ns["_get_per_token_logps_and_entropies"](trainer, None, None, None, 4, compute_efficient = True)
    assert trainer._autocast_enabled is True
    assert trainer._autocast_dtype is torch.bfloat16

    legacy = {"torch": torch, "os": os}
    exec(_function("_unsloth_grpo_autocast_forced_float32"), legacy)
    exec(_function("_unsloth_grpo_autocast"), legacy)
    exec(_function("_unsloth_grpo_autocast_unscored"), legacy)
    exec(_function("_get_per_token_logps", "grpo_trainer__get_per_token_logps"), legacy)
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(mixed_precision = "bf16", bf16 = True, fp16 = False),
        model = None,
        use_vllm = False,
    )
    assert legacy["_get_per_token_logps"](trainer, None, None, None, 4) is None
    assert trainer._autocast_dtype is torch.bfloat16


def test_efficient_call_without_vllm_keeps_bf16_for_a_forced_family_full_finetune(monkeypatch):
    # rl.py lets forced-family models full finetune in bf16, so that latch must be kept.
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    ns = _namespace()
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(mixed_precision = "bf16", bf16 = True, fp16 = False),
        model = types.SimpleNamespace(_unsloth_forced_float32 = True),
        use_vllm = False,
    )
    ns["_get_per_token_logps_and_entropies"](trainer, None, None, None, 4, compute_efficient = True)
    assert trainer._autocast_enabled is True
    assert trainer._autocast_dtype is torch.bfloat16
