# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM adds LoRA to a bf16-rounded base output, dropping small updates."""

from __future__ import annotations

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import utils as kernel_utils
from unsloth.models.rl import _wrap_grpo_vllm_lora_rounding


def _kept(y, base, delta):
    got = y.double() - base.double()
    return float((got * delta).sum() / (delta * delta).sum())


def _small_update_layer():
    # A LoRA update well below half a bf16 step of the base output.
    torch.manual_seed(3407)
    X = torch.randn(64, 256).bfloat16()
    W = (torch.randn(384, 256) * 0.03).bfloat16()
    A = (torch.randn(8, 256) * 0.05).bfloat16()
    B = (torch.randn(384, 8) * 5e-5).bfloat16()
    s = 2.0
    delta = X.double() @ (s * (B.double() @ A.double())).T
    base = X @ W.T
    # vLLM's order: LoRA accumulates onto the bf16 base.
    rollout = (base.float() + (X.float() @ A.float().T) @ (B.float() * s).T).to(torch.bfloat16)
    return X, W, A, B, s, delta, base, rollout


@pytest.fixture
def fused_state(monkeypatch):
    monkeypatch.setattr(kernel_utils, "_LORA_FUSED_PASSES_ENV", None)
    monkeypatch.setattr(kernel_utils, "LORA_FUSED_PASSES", True)
    return kernel_utils


def test_trainer_keeps_what_the_rollout_keeps(fused_state):
    X, W, A, B, s, delta, base, rollout = _small_update_layer()
    kept_rollout = _kept(rollout, base, delta)
    assert kept_rollout < 0.5
    assert _kept(fused_state.matmul_lora(X, W, None, A, B, s), base, delta) > 0.9
    with fused_state.vllm_lora_rounding() as off:
        assert off is True and fused_state.LORA_FUSED_PASSES is False
        trainer = fused_state.matmul_lora(X, W, None, A, B, s)
    assert abs(_kept(trainer, base, delta) - kept_rollout) < 0.05
    assert fused_state.LORA_FUSED_PASSES is True


def test_restored_after_exception_and_nesting(fused_state):
    with pytest.raises(RuntimeError):
        with fused_state.vllm_lora_rounding():
            with fused_state.vllm_lora_rounding():
                assert fused_state.LORA_FUSED_PASSES is False
            assert fused_state.LORA_FUSED_PASSES is False
            raise RuntimeError
    assert fused_state.LORA_FUSED_PASSES is True
    with fused_state.vllm_lora_rounding(False) as off:
        assert off is False and fused_state.LORA_FUSED_PASSES is True


def test_explicit_env_wins(monkeypatch):
    monkeypatch.setattr(kernel_utils, "_LORA_FUSED_PASSES_ENV", "1")
    monkeypatch.setattr(kernel_utils, "LORA_FUSED_PASSES", True)
    with kernel_utils.vllm_lora_rounding() as off:
        assert off is False and kernel_utils.LORA_FUSED_PASSES is True


class _Trainer:
    def __init__(
        self,
        use_vllm,
        fail = False,
    ):
        self.use_vllm, self.fail, self.seen = use_vllm, fail, []

    def train(self, *args, **kwargs):
        self.seen.append(("train", kernel_utils.LORA_FUSED_PASSES))
        self.evaluate()
        if self.fail:
            raise ValueError("boom")
        return "trained"

    def evaluate(self, *args, **kwargs):
        self.seen.append(("evaluate", kernel_utils.LORA_FUSED_PASSES))
        return {}


@pytest.mark.parametrize("use_vllm", [True, False])
def test_grpo_train_scopes_the_order(fused_state, use_vllm):
    cls = type("T", (_Trainer,), {})
    _wrap_grpo_vllm_lora_rounding(cls)
    _wrap_grpo_vllm_lora_rounding(cls)
    trainer = cls(use_vllm)
    assert trainer.train() == "trained"
    assert trainer.seen == [("train", not use_vllm), ("evaluate", not use_vllm)]
    assert fused_state.LORA_FUSED_PASSES is True
    trainer.seen.clear()
    trainer.evaluate()
    assert trainer.seen == [("evaluate", not use_vllm)]
    assert fused_state.LORA_FUSED_PASSES is True


def test_grpo_train_restores_after_failure(fused_state):
    cls = type("T", (_Trainer,), {})
    _wrap_grpo_vllm_lora_rounding(cls)
    with pytest.raises(ValueError):
        cls(True, fail = True).train()
    assert fused_state.LORA_FUSED_PASSES is True


@pytest.mark.parametrize("keeps", [True, False])
def test_grpo_train_follows_the_rollout(fused_state, monkeypatch, keeps):
    # Merged rollouts with chance rounding sample from the whole update: the trainer then keeps it too.
    asked = []

    def keeps_lora(model):
        asked.append(model)
        return keeps

    vllm_utils = pytest.importorskip("unsloth_zoo.vllm_utils")
    monkeypatch.setattr(vllm_utils, "merged_rollout_keeps_lora", keeps_lora, raising = False)

    class T(_Trainer):
        def evaluate(self, *args, **kwargs):
            # unsloth_zoo reads the trainer's step through this link, also after a nested evaluate.
            super().evaluate()
            link = getattr(self.model, "_unsloth_rollout_trainer", None)
            self.linked.append(link is not None and link() is self)

        def train(self, *args, **kwargs):
            out = super().train()
            link = getattr(self.model, "_unsloth_rollout_trainer", None)
            self.linked.append(link is not None and link() is self)
            return out

    cls = T
    _wrap_grpo_vllm_lora_rounding(cls)
    trainer = cls(True)
    trainer.linked = []
    trainer.model = type("Model", (), {"vllm_engine": object()})()
    trainer.train()
    assert trainer.seen == [("train", keeps), ("evaluate", keeps)] and asked[0] is trainer.model
    assert trainer.linked == [True, True] and not hasattr(trainer.model, "_unsloth_rollout_trainer")
    trainer.fail = True
    with pytest.raises(ValueError):
        trainer.train()
    assert not hasattr(trainer.model, "_unsloth_rollout_trainer")
    trainer.fail = False
    # A vLLM server or an older rollout samples as before.
    del type(trainer.model).vllm_engine
    trainer.seen.clear()
    trainer.train()
    assert trainer.seen[0] == ("train", False)
    assert fused_state.LORA_FUSED_PASSES is True
