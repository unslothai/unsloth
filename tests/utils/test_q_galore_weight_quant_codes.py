# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""Q-GaLore weight_quant INT8 codes.

1. Once the forward pre-hook densifies a weight, the dense copy is the weight until step()
   requantizes it, so its INT8 codes must not stay alive as well: that held 3 bytes per parameter
   (16-bit weight + INT8 codes) through forward and backward instead of 2.
2. Requantizing an unchanged weight must give back the same codes. Re-deriving the min-max grid from
   the dequantized weight and stochastically rounding its 16-bit image moved about a fifth of the
   codes every step even at a zero update: a gradient-free random walk."""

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

needs_bnb = pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
ROWS, COLS = 256, 128


def _zero_update_optimizer(dtype, stochastic):
    torch.manual_seed(0)
    weight = nn.Parameter((torch.randn(ROWS, COLS) * 0.02).to(dtype))
    weight._q_scales = None  # what init_weight_quantization tags
    weight._q_zeros = None
    weight._q_shape = weight.shape
    group = {
        "params": [weight],
        "rank": 4,
        "weight_quant": True,
        "stochastic_round": stochastic,
        "weight_group_size": 128,
        "weight_decay": 0.0,
    }
    optimizer = _adamw_mod.QGaLoreAdamW8bit([group], lr = 0.0)

    class _Projector:
        def project(
            self,
            grad,
            step,
            seed = None,
        ):
            return grad[:, :4]

        def project_back(self, low_rank):
            return torch.zeros(ROWS, COLS, dtype = dtype)

    optimizer.state[weight]["projector"] = _Projector()
    optimizer.init_state = lambda *a, **k: optimizer.state[weight].setdefault("state1", None)
    optimizer.prefetch_state = lambda *a, **k: None
    optimizer.update_step = lambda *a, **k: None
    optimizer.check_overrides = lambda: None
    optimizer.to_gpu = lambda: None
    return weight, optimizer


@needs_bnb
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("stochastic", [True, False])
def test_zero_update_keeps_the_codes(dtype, stochastic):
    weight, optimizer = _zero_update_optimizer(dtype, stochastic)
    dense = []
    for step in range(12):
        _adamw_mod._materialize_weight(weight)
        weight.grad = torch.zeros(ROWS, COLS, dtype = dtype)
        optimizer.state[weight]["step"] = step
        optimizer.step()
        dense.append(_adamw_mod._dequantized(weight))
    # The first requant may swap a code for a neighbour with the same 16-bit image; after that
    # neither the codes nor the weight the model sees may move.
    for later in dense[1:]:
        assert torch.equal(later, dense[0])


@needs_bnb
def test_grid_values_recover_the_exact_codes():
    torch.manual_seed(0)
    w = (torch.randn(64, 128) * 0.02).bfloat16()
    q, scales, zeros, shape = _projector_mod._quantize_stochastic(
        w, q_group_size = 128, scale_dtype = torch.bfloat16
    )
    dense = _projector_mod._dequantize(q, scales, zeros, shape)
    exact = _projector_mod._grid_values(dense, scales, zeros)
    assert exact.dtype == torch.float32
    # Every element is the FP32 value of a code whose 16-bit image is the dense weight.
    codes = (exact.view(-1, 128) / scales.float() + zeros.float()).view(shape)
    assert torch.equal(codes, codes.round())
    image = _projector_mod._dequantize(codes.round().to(torch.uint8), scales, zeros, shape)
    assert torch.equal(image, dense)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(64, 64, bias = False)
        self.k_proj = nn.Linear(64, 64, bias = False)

    def forward(self, x):
        return self.k_proj(self.q_proj(x))


@needs_bnb
def test_densified_weights_drop_their_int8_codes():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = _Block().to(device)
    groups = _adamw_mod.make_q_galore_param_groups(
        model, rank = 4, proj_quant = False, weight_quant = True, weight_group_size = 32
    )
    _adamw_mod.QGaLoreAdamW8bit.init_weight_quantization(model, groups, group_size = 32)
    _adamw_mod.install_weight_quant_hooks(model)
    optimizer = _adamw_mod.QGaLoreAdamW8bit(groups, lr = 1e-2)
    x = torch.randn(4, 64, device = device)
    for _ in range(2):
        model(x).square().sum().backward()
        optimizer.step()
        optimizer.zero_grad()
    weights = [model.q_proj.weight, model.k_proj.weight]
    assert all(w.shape == (1,) and w._q_data.dtype == torch.uint8 for w in weights)
    expected = [_adamw_mod._dequantized(w) for w in weights]

    out = model(x)
    for w, dense in zip(weights, expected):
        assert w.shape == (64, 64) and torch.equal(w.detach(), dense)
        # Dense weight only: no INT8 codes held beside it through forward and backward.
        assert w._q_data is None
    out.square().sum().backward()
    optimizer.step()
    assert all(w.shape == (1,) and w._q_data.dtype == torch.uint8 for w in weights)

    # Checkpoints still hold the full weights, and a load still replaces the live copy.
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert state["q_proj.weight"].shape == (64, 64)
    target = {k: torch.randn_like(v) for k, v in state.items()}
    model.load_state_dict(target)
    assert torch.equal(model.q_proj.weight.detach(), target["q_proj.weight"])
    model(x)  # materialized weights after a load stay usable
    assert torch.equal(model.q_proj.weight.detach(), target["q_proj.weight"])


def test_grid_values_slices_match_one_pass(monkeypatch):
    torch.manual_seed(1)
    w = (torch.randn(96, 128) * 0.05).bfloat16()
    q, scales, zeros, shape = _projector_mod._quantize(w, q_group_size = 32)
    dense = _projector_mod._dequantize(q, scales, zeros, shape)
    whole = _projector_mod._grid_values(dense, scales, zeros)
    monkeypatch.setattr(_projector_mod, "_GRID_CHUNK", 100)  # 3 groups of 32 per slice
    assert torch.equal(_projector_mod._grid_values(dense, scales, zeros), whole)
