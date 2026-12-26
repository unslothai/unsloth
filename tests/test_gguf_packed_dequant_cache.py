# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import numpy as np
import pytest
import torch
from real_accelerator import has_real_cuda

from unsloth.kernels import dequant_cache as dc
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "the cache serves CUDA weights"
)

GiB = 2**30
_F16_FIELDS = {"Q4_K": (0, 2), "Q8_0": (0,), "Q6_K": (208,)}


def _packed_linear(
    name = "Q4_K",
    rows = 512,
    cols = 1024,
    seed = 0,
    permutation = None,
    bias = False,
):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(seed).integers(
        0, 256, size = (rows * cols // elems, size), dtype = np.uint8
    )
    scale = np.array([1e-2], dtype = np.float16).view(np.uint8)
    for offset in _F16_FIELDS[name]:
        raw[:, offset : offset + 2] = scale
    packed = torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())
    b = torch.randn(rows, dtype = torch.bfloat16) if bias else None
    module = gp.UnslothGGUFLinear.from_packed(
        packed, t, cols, rows, bias = b, input_permutation = permutation, compute_dtype = torch.bfloat16
    )
    return module.cuda()


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_ACTIVE", 1)
    monkeypatch.setattr(dc, "_GGUF_EXPLICIT", True)  # admit on the zoo kernels too
    dc.clear_dequant_cache()
    dc.STATS.clear()
    index = torch.cuda.current_device()
    dc._ROWS_SEEN[index] = 1 << 20
    dc._BUDGET[index] = 4 * GiB
    dc._CHECKED.add(index)
    yield index
    dc.clear_dequant_cache()
    dc._ROWS_SEEN.pop(index, None)
    dc._ROWS_NEW.pop(index, None)


def _uncached(monkeypatch, fn):
    with monkeypatch.context() as m:
        m.setattr(dc, "_MODE", None)
        return fn()


@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_forward_and_input_gradient_hit_and_match_the_packed_kernels(
    monkeypatch, cache, permuted, bias
):
    permutation = (
        torch.randperm(1024, generator = torch.Generator().manual_seed(1)) if permuted else None
    )
    module = _packed_linear(permutation = permutation, bias = bias)
    x = torch.randn(4, 64, 1024, device = "cuda", dtype = torch.bfloat16)

    def run():
        xi = x.clone().requires_grad_(True)
        y = module(xi)
        y.backward(torch.ones_like(y))
        with torch.no_grad():
            z = module(x)
        return y.detach(), xi.grad, z

    reference = _uncached(monkeypatch, run)
    assert dc.cached_count() == 0
    first = run()
    assert dc.cached_count() == 1 and dc.STATS["admits"] == 1
    second = run()
    assert dc.STATS["hits"] >= 3
    for got in (first, second):
        for a, b in zip(got, reference):
            assert torch.equal(a, b)


def test_checkpoint_replay_keeps_the_cached_weight(monkeypatch, cache):
    module = _packed_linear()
    x = torch.randn(256, 1024, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    monkeypatch.setattr(gp, "_IN_CHECKPOINT_RECOMPUTE", [True])
    module(x).sum().backward()
    dense = dc._CACHE[(module.weight_packed.data_ptr(), torch.bfloat16)][4]
    hits = dc.STATS["hits"]
    y = module(x)
    assert any(t.data_ptr() == dense.data_ptr() for t in y.grad_fn.saved_tensors if t is not None)
    y.sum().backward()
    assert dc.STATS["hits"] == hits + 1


def test_fused_lora_kernels_read_the_cache(monkeypatch, cache):
    from unsloth.kernels.utils import matmul_lora

    module = _packed_linear()
    state = module.mxfp4_quant_state()
    x = torch.randn(256, 1024, device = "cuda", dtype = torch.bfloat16)
    g = torch.randn(256, 512, device = "cuda", dtype = torch.bfloat16)
    W = module.weight_packed

    def run():
        return matmul_lora(x, W, state, None, None, None), matmul_lora(
            g, W.t(), state, None, None, None
        )

    reference = _uncached(monkeypatch, run)
    run()
    got = run()
    assert dc.STATS["hits"] >= 2
    for a, b in zip(got, reference):
        assert torch.equal(a, b)


def test_no_budget_runs_the_packed_kernels(monkeypatch, cache):
    module = _packed_linear()
    dc._BUDGET[cache] = 0
    calls = []
    original = gp._packed_matmul

    def spy(*args, **kwargs):
        calls.append(args[6])
        assert args[7] is gp.gguf_eager_ops()
        return original(*args, **kwargs)

    monkeypatch.setattr(gp, "_packed_matmul", spy)
    x = torch.randn(256, 1024, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    module(x).sum().backward()
    assert calls == [False, True] and dc.cached_count() == 0
    assert cache in dc._SEEN and dc._ROWS_NEW[cache] == 256


def test_declined_admission_runs_the_packed_kernels(monkeypatch, cache):
    module = _packed_linear()
    dc._BUDGET[cache] = 1  # a budget, too small for this weight
    calls = []
    original = gp._packed_matmul
    monkeypatch.setattr(gp, "_packed_matmul", lambda *a: calls.append(a[6]) or original(*a))
    x = torch.randn(256, 1024, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    module(x).sum().backward()
    assert calls == [False, True] and dc.cached_count() == 0 and dc.STATS["declined"] == 2


def test_kill_switch_keeps_the_packed_path(monkeypatch):
    monkeypatch.setattr(dc, "_MODE", None)
    module = _packed_linear()
    assert not gp._gguf_route(module.weight_packed)
    calls = []
    original = gp._packed_matmul
    monkeypatch.setattr(gp, "_packed_matmul", lambda *a: calls.append(a[6]) or original(*a))
    module(torch.randn(8, 1024, device = "cuda", dtype = torch.bfloat16))
    assert calls == [False] and dc.cached_count() == 0


def test_inference_runs_mains_path_and_custom_loops_keep_eager_ops(monkeypatch, cache):
    monkeypatch.setattr(dc, "_ACTIVE", 0)  # a custom loop: no Trainer scope
    module = _packed_linear()
    calls = []
    original = gp._packed_matmul

    def spy(*args):
        calls.append(args[7] if len(args) > 7 else None)  # None: main's call, gguf_ops()
        return original(*args)

    monkeypatch.setattr(gp, "_packed_matmul", spy)
    dc._BUDGET[cache] = 0
    with torch.inference_mode():
        module(torch.randn(8, 1024, device = "cuda", dtype = torch.bfloat16))
    module(torch.randn(8, 1024, device = "cuda", dtype = torch.bfloat16))
    assert calls == [None, gp.gguf_eager_ops()] and dc.cached_count() == 0


@pytest.mark.skipif(
    not (has_real_cuda() and torch.cuda.is_bf16_supported(including_emulation = False)),
    reason = "needs a card with bf16",
)
def test_compiled_layer_has_no_graph_break_and_hits(monkeypatch, cache):
    module = _packed_linear()
    x = torch.randn(256, 1024, device = "cuda", dtype = torch.bfloat16, requires_grad = True)

    def step(inp):
        return module(inp).float().pow(2).mean()

    compiled = torch.compile(step, fullgraph = True)
    reference = _uncached(monkeypatch, lambda: step(x.detach().requires_grad_(True)))
    loss = compiled(x)
    loss.backward()
    hits = dc.STATS["hits"]
    x.grad = None
    loss = compiled(x)
    loss.backward()
    assert dc.STATS["hits"] >= hits + 2
    assert torch.allclose(loss, reference, rtol = 1e-5, atol = 0)


def test_trainer_scope_counts_gguf_models(monkeypatch):
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_GGUF_EXPLICIT", True)
    module = torch.nn.Sequential(_packed_linear())
    assert dc._has_nf4_weights(module)
    assert not dc._has_nf4_weights(torch.nn.Sequential(torch.nn.Linear(4, 4)))
