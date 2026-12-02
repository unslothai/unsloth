# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Mixed-quant GGUF files (UD / K_M) give the layers of one decoder class different ggml types and packed widths.
A compiled block must not be specialized on them: one graph for every type mix, not one per mix (the 27B
UD-Q4_K_XL has 48 mixes over 64 layers, and each recompiled the whole block)."""

import contextlib

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import _block_compile as bc
from unsloth.models import gguf_packed as gp

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "needs CUDA (zoo GGUF kernels)"
)

_F16_FIELDS = {"Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "IQ4_XS": (0,), "Q8_0": (0,)}


def _packed(name, rows, cols, seed):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    scale = np.array([0.01], dtype = np.float16).view(np.uint8)
    for offset in _F16_FIELDS[name]:
        raw[:, offset : offset + 2] = scale
    return torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy()).cuda()


class _Block(nn.Module):
    def __init__(self, up, down):
        super().__init__()
        self.up, self.down = up, down

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.up(x))) + x


def _block(types, seed):
    up_type, down_type = types
    up = gp.UnslothGGUFLinear.from_packed(
        _packed(up_type, 512, 256, seed),
        ref.GGML_TYPE_IDS[up_type],
        256,
        512,
        compute_dtype = torch.bfloat16,
    )
    down = gp.UnslothGGUFLinear.from_packed(
        _packed(down_type, 256, 512, seed + 1),
        ref.GGML_TYPE_IDS[down_type],
        512,
        256,
        compute_dtype = torch.bfloat16,
    )
    return _Block(up, down)


def _dense(block, x):
    w_up = ref.dequantize_gguf(
        block.up.weight_packed.cpu(), block.up.ggml_type, block.up.shape, torch.float32
    )
    w_down = ref.dequantize_gguf(
        block.down.weight_packed.cpu(), block.down.ggml_type, block.down.shape, torch.float32
    )
    x = x.float()
    return torch.nn.functional.silu(x @ w_up.cuda().t()) @ w_down.cuda().t() + x


@pytest.mark.parametrize("recompute", (False, True))
def test_one_compiled_graph_for_every_ggml_type_mix(recompute):
    if getattr(gp, "_shared_graph_ops", lambda: True)() is None:
        pytest.skip(
            reason = "unsloth_zoo has no gguf_linear / gguf_dequantize custom ops (older zoo or UNSLOTH_GGUF_KERNELS=reference)"
        )
    torch._dynamo.reset()
    previous = gp._IN_CHECKPOINT_RECOMPUTE[0]
    gp._IN_CHECKPOINT_RECOMPUTE[0] = recompute
    try:
        _check_one_graph()
    finally:
        gp._IN_CHECKPOINT_RECOMPUTE[0] = previous
        torch._dynamo.reset()


def _check_one_graph():
    from torch._dynamo.testing import CompileCounterWithBackend

    mixes = [
        ("Q4_K", "Q6_K"),
        ("Q5_K", "Q4_K"),
        ("IQ4_XS", "Q5_K"),
        ("Q6_K", "Q8_0"),
        ("Q4_K", "Q4_K"),
    ]
    blocks = [_block(mix, seed) for seed, mix in enumerate(mixes)]
    counter = CompileCounterWithBackend("aot_eager")
    run = torch.compile(lambda block, x: block(x), backend = counter, dynamic = None)
    scope = getattr(bc, "_gguf_dynamic_params", contextlib.nullcontext)
    torch.manual_seed(0)
    for block in blocks:
        x = torch.randn(2, 7, 256, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        with scope():
            y = run(block, x)
        # The custom ops pick the eager kernels: compiled matches eager bit for bit, forward and dX.
        x_eager = x.detach().clone().requires_grad_(True)
        y_eager = block(x_eager)
        assert torch.equal(y, y_eager)
        grad = torch.randn_like(y)
        y.backward(grad)
        y_eager.backward(grad)
        assert torch.equal(x.grad, x_eager.grad)
        expected = _dense(block, x.detach())
        assert ((y.float() - expected).norm() / expected.norm()).item() < 1e-2
    # Main compiled one graph per type mix (guards on the type key and the packed row width).
    assert (
        counter.frame_count == 1
    ), f"{counter.frame_count} graphs for {len(mixes)} ggml type mixes"


def test_kill_switch_keeps_per_type_graphs(monkeypatch):
    if gp._shared_graph_ops() is None:
        pytest.skip(
            reason = "unsloth_zoo has no gguf_linear / gguf_dequantize custom ops (older zoo or UNSLOTH_GGUF_KERNELS=reference)"
        )
    from torch._dynamo.testing import CompileCounterWithBackend

    torch._dynamo.reset()
    blocks = [_block(mix, seed) for seed, mix in enumerate((("Q4_K", "Q6_K"), ("Q5_K", "Q4_K")))]
    monkeypatch.setattr(gp, "_SHARED_OPS", [None])
    for block in blocks:
        gp._set_type_tag(block.up)
        gp._set_type_tag(block.down)
        assert not block.up.__dict__["_unsloth_gguf_shared"]
    counter = CompileCounterWithBackend("aot_eager")
    run = torch.compile(lambda block, x: block(x), backend = counter)
    for block in blocks:
        with bc._gguf_dynamic_params():
            run(block, torch.randn(3, 256, device = "cuda", dtype = torch.bfloat16))
    assert counter.frame_count == 2
    torch._dynamo.reset()


def test_type_tag_follows_the_module():
    block = _block(("Q4_K", "Q6_K"), 0)
    tag = block.up._ggml_tag
    assert (
        tuple(tag.shape) == (ref.GGML_TYPE_IDS["Q4_K"], 0)
        and tag.device == block.up.weight_packed.device
    )
    # Not saved: checkpoints and adapter saves are unchanged.
    assert "_ggml_tag" not in "".join(block.state_dict())
    block.to(torch.float16)
    assert (
        block.up.compute_dtype == torch.float16
        and block.up._ggml_tag.shape[0] == block.up.ggml_type
    )


def test_dequant_cache_route_keeps_its_own_ops(monkeypatch):
    # A weight the dequant cache serves runs through unsloth::gguf_cached_*, never the shared-graph ops.
    block = _block(("Q4_K", "Q6_K"), 0)
    if not block.up.__dict__.get("_unsloth_gguf_shared", False):
        pytest.skip(
            reason = "unsloth_zoo has no gguf_linear / gguf_dequantize custom ops (older zoo or UNSLOTH_GGUF_KERNELS=reference)"
        )
    assert gp._shared_graph_args(block.up) is not None
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: True)
    assert gp._shared_graph_args(block.up) is None
