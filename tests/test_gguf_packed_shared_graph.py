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

import contextlib

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import dequant_cache as dc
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


@pytest.mark.parametrize("cache", ("auto", "forced", "off"))
@pytest.mark.parametrize("recompute", (False, True))
def test_one_compiled_graph_for_every_ggml_type_mix(recompute, cache, monkeypatch):
    # auto: the dequant cache serves the Linears only on the reference decode (torch < 2.14, ROCm); forced: on any
    # decode (UNSLOTH_NF4_DEQUANT_CACHE=1); off: never (UNSLOTH_NF4_DEQUANT_CACHE=0). One graph in every case.
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    if cache == "forced":
        monkeypatch.setattr(dc, "_GGUF_EXPLICIT", True)
    elif cache == "off":
        monkeypatch.setattr(dc, "_MODE", None)
    if getattr(gp, "_shared_graph_ops", lambda: True)() is None:
        pytest.skip(
            reason = "unsloth_zoo has no gguf_linear / gguf_dequantize custom ops (older zoo or UNSLOTH_GGUF_KERNELS=reference)"
        )
    torch._dynamo.reset()
    previous = gp._IN_CHECKPOINT_RECOMPUTE[0]
    gp._IN_CHECKPOINT_RECOMPUTE[0] = recompute
    try:
        _check_one_graph(cache)
    finally:
        gp._IN_CHECKPOINT_RECOMPUTE[0] = previous
        torch._dynamo.reset()


def _check_one_graph(cache = "auto"):
    from torch._dynamo.testing import CompileCounterWithBackend

    mixes = [
        ("Q4_K", "Q6_K"),
        ("Q5_K", "Q4_K"),
        ("IQ4_XS", "Q5_K"),
        ("Q6_K", "Q8_0"),
        ("Q4_K", "Q4_K"),
    ]
    blocks = [_block(mix, seed) for seed, mix in enumerate(mixes)]
    # The census is only real if each cache mode takes its own route.
    routed = gp._shared_graph_args(blocks[0].up)[-1]
    if cache == "off":
        assert not routed
    elif cache == "forced":
        assert routed
    # Eager on the reference decode (torch < 2.14, ROCm) multiplies a torch-decoded weight; off the cache route the
    # compiled zoo op fuses decode and GEMM, so the two agree only to bf16 rounding.
    exact = routed or gp.gguf_ops().name != "reference"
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
        grad = torch.randn_like(y)
        y.backward(grad)
        y_eager.backward(grad)
        if exact:
            assert torch.equal(y, y_eager) and torch.equal(x.grad, x_eager.grad)
        else:
            for got, want in ((y, y_eager), (x.grad, x_eager.grad)):
                assert ((got.float() - want.float()).norm() / want.float().norm()).item() < 1e-2
        expected = _dense(block, x.detach())
        assert ((y.float() - expected).norm() / expected.norm()).item() < 1e-2
    assert (
        counter.frame_count == 1
    ), f"{counter.frame_count} graphs for {len(mixes)} ggml type mixes"


def _permuted(name, rows, cols, seed):
    perm = torch.randperm(cols, generator = torch.Generator().manual_seed(seed)).cuda()
    return gp.UnslothGGUFLinear.from_packed(
        _packed(name, rows, cols, seed),
        ref.GGML_TYPE_IDS[name],
        cols,
        rows,
        input_permutation = perm,
        compute_dtype = torch.bfloat16,
    )


@pytest.mark.parametrize("recompute", (False, True))
def test_input_permuted_linears_share_the_graph(recompute, monkeypatch):
    # Qwen3.5 / 3.8 linear-attention `out_proj` keeps its columns permuted (transformers' PermuteInputFeatures). It
    # used to keep per-type graphs inside a shared block: 27B UD-Q4_K_XL compiled its linear-attention layers once per
    # out_proj type.
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    if getattr(gp, "_shared_graph_ops", lambda: True)() is None or not dc.GGUF_OPS_SYMBOLIC:
        pytest.skip(reason = "needs the zoo GGUF custom ops and the dequant cache ops with autograd")
    from torch._dynamo.testing import CompileCounterWithBackend

    torch._dynamo.reset()
    previous = gp._IN_CHECKPOINT_RECOMPUTE[0]
    gp._IN_CHECKPOINT_RECOMPUTE[0] = recompute
    try:
        names = ("Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "Q8_0")
        linears = [_permuted(name, 256, 512, seed) for seed, name in enumerate(names)]
        assert all(m.__dict__["_unsloth_gguf_shared"] for m in linears)
        counter = CompileCounterWithBackend("aot_eager")
        run = torch.compile(lambda m, x: m(x), backend = counter, dynamic = None)
        torch.manual_seed(0)
        for m in linears:
            x = torch.randn(2, 7, 512, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
            with bc._gguf_dynamic_params():
                y = run(m, x)
            x_eager = x.detach().clone().requires_grad_(True)
            y_eager = m(x_eager)
            grad = torch.randn_like(y)
            y.backward(grad)
            y_eager.backward(grad)
            # Both decode, permute the columns and multiply: equal bit for bit, forward and dX.
            assert torch.equal(y, y_eager) and torch.equal(x.grad, x_eager.grad)
            dense = ref.dequantize_gguf(m.weight_packed.cpu(), m.ggml_type, m.shape, torch.float32)
            dense = dense[:, torch.argsort(m.input_permutation.cpu())].cuda()
            expected = x.detach().float() @ dense.t()
            assert ((y.float() - expected).norm() / expected.norm()).item() < 1e-2
        assert counter.frame_count == 1, f"{counter.frame_count} graphs for {len(names)} ggml types"
    finally:
        gp._IN_CHECKPOINT_RECOMPUTE[0] = previous
        torch._dynamo.reset()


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


def test_type_tag_follows_the_module(monkeypatch):
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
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


def test_dequant_cache_route_shares_the_graph(monkeypatch):
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    block = _block(("Q4_K", "Q6_K"), 0)
    if not block.up.__dict__.get("_unsloth_gguf_shared", False):
        pytest.skip(
            reason = "unsloth_zoo has no gguf_linear / gguf_dequantize custom ops (older zoo or UNSLOTH_GGUF_KERNELS=reference)"
        )
    monkeypatch.setattr(dc, "_GGUF_EXPLICIT", True)
    shared = gp._shared_graph_args(block.up)
    assert shared is not None and shared[-1] == dc.GGUF_OPS_SYMBOLIC
    monkeypatch.setattr(dc, "GGUF_OPS_SYMBOLIC", False)
    assert gp._shared_graph_args(block.up) is None


class _Layer(nn.Module):
    def __init__(self, mix, seed):
        super().__init__()
        self.mlp = _block(mix, seed)


@pytest.mark.parametrize(
    "mode, n_mixes, budget, shared",
    (
        ("auto", 4, 32, False),  # Qwen3 UD: per-type graphs are faster in steady state
        ("auto", 9, 999, True),  # more mixes than UNSLOTH_GGUF_SHARED_GRAPH_MIXES
        ("auto", 4, 8, True),  # per-type graphs would pass the recompile limit (torch < 2.13)
        ("on", 1, 32, True),
        ("off", 20, 32, False),
    ),
)
def test_shared_graph_only_where_per_type_graphs_do_not_fit(
    mode, n_mixes, budget, shared, monkeypatch
):
    if gp._shared_graph_ops() is None:
        pytest.skip(
            reason = "unsloth_zoo has no gguf_linear / gguf_dequantize custom ops (older zoo or UNSLOTH_GGUF_KERNELS=reference)"
        )
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", mode)
    names = ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS")
    pairs = [(a, b) for a in names for b in names][:n_mixes]
    layers = [_Layer(pair, seed) for seed, pair in enumerate(pairs + pairs[:1])]
    assert not layers[0].mlp.up.__dict__["_unsloth_gguf_shared"] or mode == "on"
    mixes, chosen = gp.choose_shared_graph(layers, budget)
    assert (mixes, chosen) == (n_mixes, shared)
    for layer in layers:
        assert layer._unsloth_gguf_shared_graph == shared
        assert (gp._shared_graph_args(layer.mlp.up) is not None) == shared
        scoped = not isinstance(bc._gguf_dynamic_params(layer), contextlib.nullcontext)
        assert scoped == (shared and torch._dynamo.config.force_parameter_static_shapes)
    # A dense round trip (merge / export) keeps the choice.
    gp._densify_in_place(layers[0].mlp.up)
    gp._restore_packed_in_place(layers[0].mlp.up)
    assert layers[0].mlp.up.__dict__["_unsloth_gguf_shared"] == shared
