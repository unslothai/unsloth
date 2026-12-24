# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Moments and codes saved with non-contiguous strides load contiguous and step like contiguous copies."""

import pytest
import torch

from unsloth.optimizers import adamw_4bit
from unsloth.optimizers.adamw_4bit import AdamW4bit

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
# fp32 as well: below sm80 bf16 weights skip the Triton kernels.
DTYPES = [torch.float32, torch.bfloat16]
SHAPE = (64, 128)


def _strided(t):
    out = t.t().contiguous().t()
    assert not out.is_contiguous() and torch.equal(out, t)
    return out


def _optimizer(
    bits,
    device,
    dtype,
    strided_param = False,
):
    torch.manual_seed(0)
    data, grad = torch.randn(SHAPE).to(device, dtype), torch.randn(SHAPE)
    p = torch.nn.Parameter(_strided(data) if strided_param else data)
    p.grad = grad.to(device, dtype)
    return AdamW4bit([{"params": [p], "optim_bits": bits}], lr = 1e-2, min_4bit_numel = 64), p


def _load(opt, state):
    opt.load_state_dict({"state": {0: state}, "param_groups": opt.state_dict()["param_groups"]})


def _moments():
    g = torch.Generator().manual_seed(1)
    m, v = torch.randn(SHAPE, generator = g), torch.rand(SHAPE, generator = g) + 0.1
    return {"step": torch.tensor(1.0), "exp_avg": m, "exp_avg_sq": v}


def _restride(state):
    return {k: _strided(v) if v.dim() == 2 else v for k, v in state.items()}


def _assert_same(got, p, want, q):
    assert torch.equal(p, q)
    a, b = got.state[p], want.state[q]
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].is_contiguous(), k
        assert torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("strided_param", [False, True])
@pytest.mark.parametrize("bits", [32, 8, 4])
def test_strided_moments_step_like_contiguous(bits, strided_param, device, dtype):
    got, p = _optimizer(bits, device, dtype, strided_param)
    want, q = _optimizer(bits, device, dtype, strided_param)
    state = {k: v.to(device) if v.dim() else v for k, v in _moments().items()}
    _load(got, _restride(state))
    _load(want, state)
    _assert_same(got, p, want, q)
    for _ in range(2):
        got.step()
        want.step()
        _assert_same(got, p, want, q)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_strided_8bit_codes_step_like_contiguous(device, dtype):
    source, _ = _optimizer(8, device, dtype)
    _load(source, _moments())
    state = source.state_dict()["state"][0]
    assert state["state1"].dim() == 2
    got, p = _optimizer(8, device, dtype)
    want, q = _optimizer(8, device, dtype)
    _load(got, _restride(state))
    _load(want, state)
    for _ in range(2):
        got.step()
        want.step()
        _assert_same(got, p, want, q)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [32, 8, 4])
def test_strided_parameter_steps_like_contiguous(bits, device, dtype, monkeypatch):
    got, p = _optimizer(bits, device, dtype, strided_param = True)
    want, q = _optimizer(bits, device, dtype)
    # A strided weight takes the torch path, 1 ULP off the native CPU step: compare on the same path.
    monkeypatch.setattr(adamw_4bit, "_NATIVE_CPU_STEP", [None])
    got._use_triton = want._use_triton = False
    _load(got, _moments())
    _load(want, _moments())
    for _ in range(2):
        got.step()
        want.step()
        _assert_same(got, p, want, q)
