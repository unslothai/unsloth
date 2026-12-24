# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""Q-GaLore weight_quant: the projected update is added to a bf16 saved weight, then stochastically rounded to
INT8. Summing in bf16 first rounds away any update below a bf16 ulp, so a quarter-code update is never promoted
(the expected rate is 25%). The step must form decayed weight + update in fp32 for the code decision while the
scales, zeros and dequantized weight stay bf16 and the per-parameter seeding stays deterministic."""

import importlib.util
import os
import sys

import pytest
import torch
import torch.nn as nn

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_optimizers_dir = os.path.join(_repo_root, "unsloth", "optimizers")


def _load_module(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_projector_mod = _load_module(
    "unsloth.optimizers.q_galore_projector", os.path.join(_optimizers_dir, "q_galore_projector.py")
)
_adamw_mod = _load_module(
    "unsloth.optimizers.q_galore_adamw", os.path.join(_optimizers_dir, "q_galore_adamw.py")
)

UNIT = 2.0**-13  # the INT8 scale the min / max columns pin below
ROWS, COLS = 512, 128


def _step_once(
    weight_decay = 0.0,
    stochastic = True,
    update_scale = 0.25,
    weight_out = None,
):
    w = torch.full((ROWS, COLS), 128 * UNIT, dtype = torch.bfloat16)
    w[:, 0] = 0
    w[:, 1] = 255 * UNIT
    weight = nn.Parameter(w)
    if weight_out is not None:
        weight_out.append(weight)
    weight._q_scales = None  # what init_weight_quantization tags
    weight._q_zeros = None
    weight._q_shape = weight.shape
    group = {"params": [weight], "rank": 4, "weight_quant": True, "stochastic_round": stochastic}
    group["weight_decay"] = weight_decay
    optimizer = _adamw_mod.QGaLoreAdamW8bit([group], lr = 1e-2)

    delta = torch.full((ROWS, COLS), update_scale * UNIT, dtype = torch.bfloat16)
    delta[:, :2] = 0

    class _Projector:
        def project(
            self,
            grad,
            step,
            seed = None,
        ):
            return grad[:, :4]

        def project_back(self, low_rank):
            return delta.clone()

    optimizer.state[weight]["projector"] = _Projector()
    optimizer.init_state = lambda *a, **k: optimizer.state[weight].setdefault("state1", None)
    optimizer.prefetch_state = lambda *a, **k: None
    optimizer.update_step = lambda *a, **k: None
    optimizer.check_overrides = lambda: None
    optimizer.to_gpu = lambda: None
    weight.grad = torch.zeros(ROWS, COLS, dtype = torch.bfloat16)
    optimizer.step()
    return weight


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_quarter_code_update_is_promoted_at_its_expected_rate():
    weight = _step_once()
    assert weight.dtype == torch.bfloat16 and weight.shape == (1,)
    assert weight._q_scales.dtype == torch.bfloat16
    assert torch.equal(weight._q_scales, torch.full_like(weight._q_scales, UNIT))
    interior = weight._q_data[:, 2:]
    assert set(interior.unique().tolist()) <= {128, 129}
    rate = (interior == 129).float().mean().item()
    assert 0.23 < rate < 0.27, f"promotion rate {rate:.4f}, expected about 0.25"
    dequantized = _adamw_mod._dequantized(weight)
    assert dequantized.dtype == torch.bfloat16 and dequantized.shape == (ROWS, COLS)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_requant_codes_are_deterministic_per_parameter():
    a, b = _step_once(), _step_once()
    assert torch.equal(a._q_data, b._q_data)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_weight_decay_is_applied_before_the_update():
    # lr * wd = 1e-2 * 0.05 shrinks 128 codes by 0.064 of a code; with +0.25 the expected rate is ~0.186.
    weight = _step_once(weight_decay = 0.05)
    rate = (weight._q_data[:, 2:] == 129).float().mean().item()
    assert 0.16 < rate < 0.21, rate


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_deterministic_requant_unchanged():
    weight = _step_once(stochastic = False)
    assert weight._q_data[:, 2:].eq(128).all()


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
def test_failed_fp32_copy_restores_the_low_rank_swap(monkeypatch):
    """An OOM allocating the fp32 sum must leave the weight, gradient and weight decay as before the step."""
    original = torch.Tensor.float

    def oom(self, *args, **kwargs):
        if self.shape == (ROWS, COLS):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", oom)
    weights = []
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _step_once(weight_decay = 0.05, weight_out = weights)
    (weight,) = weights
    assert weight.shape == (ROWS, COLS) and weight.dtype == torch.bfloat16
    assert weight[0, 1].item() == 255 * UNIT and weight[0, 2].item() == 128 * UNIT
    assert weight.grad.shape == (ROWS, COLS)
    assert not hasattr(weight, "_saved_data")
