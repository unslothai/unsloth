# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""NVFP4 QAT reuses a trainable weight's amax until optimizer.step() (CPU): one amax per stack per step under
gradient accumulation + checkpoint recompute, bitwise-identical losses / grads / weights, invalidated by any
in-place write and by every optimizer step."""

import importlib
import os
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from real_accelerator import has_real_cuda

pytest.importorskip("torchao")
try:
    from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
except Exception:  # pragma: no cover
    pytest.skip(
        "torchao without the NVFP4 prototype: nothing here can be built", allow_module_level = True
    )

_ROOT = pathlib.Path(__file__).resolve().parents[1] / "unsloth"
_PKG = "_nvfp4_amax_cache_pkg"


def _load(name):
    # unsloth/ as a bare package: relative imports (..kernels) resolve without importing unsloth.
    if _PKG not in sys.modules:
        for sub, path in (
            ("", _ROOT),
            (".models", _ROOT / "models"),
            (".kernels", _ROOT / "kernels"),
        ):
            mod = types.ModuleType(_PKG + sub)
            mod.__path__ = [str(path)]
            sys.modules[_PKG + sub] = mod
    return importlib.import_module(f"{_PKG}.{name}")


cache = _load("kernels.nvfp4_amax_cache")
fused = _load("kernels.nvfp4_fused_quant")
qes = _load("models.qat_expert_stacks")

E, H, I = 4, 32, 32


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.delenv(cache.NVFP4_AMAX_CACHE_ENV, raising = False)
    cache.clear_nvfp4_amax_cache()
    yield
    cache.clear_nvfp4_amax_cache()


@pytest.fixture
def counted(monkeypatch):
    calls = []
    real = fused.nvfp4_expert_amax

    def nvfp4_expert_amax(w):
        calls.append(w.shape)
        return real(w)

    monkeypatch.setattr(fused, "nvfp4_expert_amax", nvfp4_expert_amax)
    return calls


class Qwen3MoeExperts(torch.nn.Module):  # the name marks (E, N, K) storage
    def __init__(self):
        super().__init__()
        self.hidden_dim = H
        self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * I, H) * 0.1)
        self.down_proj = torch.nn.Parameter(torch.randn(E, H, I) * 0.1)

    def forward(self, x, probs):
        out = 0
        for e in range(E):
            g, u = torch.nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, -1)
            h = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, self.down_proj[e])
            out = out + probs[..., e : e + 1] * h
        return out


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.router = torch.nn.Linear(H, E, bias = False)
        self.experts = Qwen3MoeExperts()

    def forward(self, x):
        return x + self.experts(x, self.router(x).softmax(-1))


class Tiny(torch.nn.Module):
    def __init__(self, layers = 2):
        super().__init__()
        self.layers = torch.nn.ModuleList(Block() for _ in range(layers))
        self.head = torch.nn.Linear(H, 8, bias = False)

    def forward(self, x):
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant = False)  # backward recomputes the forward
        return self.head(x)


def _model(dtype = torch.float32):
    torch.manual_seed(0)
    model = Tiny().to(dtype)
    config = SimpleNamespace(
        qat_scheme = "nvfp4",
        base_config_and_filter_fns = [
            (NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel = False), None)
        ],
    )
    assert qes.prepare_expert_stacks_for_qat(model, config) == 4
    return model


def _train(
    model,
    steps = 2,
    ga = 4,
    dtype = torch.float32,
):
    gen = torch.Generator().manual_seed(1)
    batches = [torch.randn(2, 5, H, generator = gen).to(dtype) for _ in range(steps * ga)]
    targets = [torch.randint(0, 8, (2, 5), generator = gen) for _ in range(steps * ga)]
    opt = torch.optim.AdamW(model.parameters(), lr = 1e-2)
    losses, grads = [], []
    for s in range(steps):
        for m in range(ga):
            i = s * ga + m
            logits = model(batches[i])
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), targets[i].flatten()
            )
            (loss / ga).backward()
            losses.append(loss.detach())
        grads.append([p.grad.clone() for p in model.parameters()])
        opt.step()
        opt.zero_grad(set_to_none = True)
    return losses, grads, [p.detach().clone() for p in model.parameters()]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_one_amax_per_stack_per_step_and_bitwise_identical(counted, monkeypatch, dtype):
    stacks, ga, steps = 4, 4, 2
    model = _model(dtype)
    counted.clear()  # prepare's one-expert shape probe
    cache.clear_nvfp4_amax_cache()
    hits0 = cache.nvfp4_amax_cache_stats()["hits"]
    on = _train(model, steps, ga, dtype)
    on_calls = len(counted)
    # Forward + checkpoint recompute per micro batch would be 2 * ga per stack; the cache keeps one per step.
    assert on_calls == stacks * steps, on_calls
    hits = cache.nvfp4_amax_cache_stats()["hits"] - hits0
    assert hits == stacks * steps * (2 * ga - 1), hits

    counted.clear()
    monkeypatch.setenv(cache.NVFP4_AMAX_CACHE_ENV, "0")
    model = _model(dtype)
    counted.clear()
    off = _train(model, steps, ga, dtype)
    assert len(counted) == stacks * steps * 2 * ga

    for a, b in zip(on[0], off[0]):
        assert torch.equal(a, b)
    for ga_on, ga_off in zip(on[1], off[1]):
        for a, b in zip(ga_on, ga_off):
            assert torch.equal(a, b)
    for a, b in zip(on[2], off[2]):
        assert torch.equal(a, b)


@torch.no_grad()  # as the fake quantizers call it: an amax carrying a graph is never cached
def test_invalidation():
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    a1 = cache.cached_weight_amax(p, amax)
    assert cache.cached_weight_amax(p, amax) is a1
    # A transposed view of the same parameter: its own entry, then a hit.
    v = cache.cached_weight_amax(p.transpose(1, 2), amax)
    assert cache.cached_weight_amax(p.transpose(1, 2), amax) is v
    # An in-place write bumps the version: recomputed, new value.
    p.mul_(2)
    a2 = cache.cached_weight_amax(p, amax)
    assert a2 is not a1 and torch.equal(a2, a1 * 2)

    # Any optimizer step drops the cache, also one that writes without bumping the version.
    class RawWrite(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self, closure = None):
            for group in self.param_groups:
                for q in group["params"]:
                    q.data.mul_(3)  # .data: no version bump on q

    before = p._version
    RawWrite([p]).step()
    assert p._version == before
    a3 = cache.cached_weight_amax(p, amax)
    assert torch.equal(a3, a1 * 6)


@torch.no_grad()
def test_not_cached():
    amax = fused.nvfp4_expert_amax
    frozen = torch.nn.Parameter(torch.randn(E, 16, 32), requires_grad = False)
    plain = torch.randn(E, 16, 32, requires_grad = True)  # merged QAT-LoRA's W + delta
    for t in (frozen, plain):
        assert cache.cached_weight_amax(t, amax) is not cache.cached_weight_amax(t, amax)
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    os.environ[cache.NVFP4_AMAX_CACHE_ENV] = "0"
    try:
        assert cache.cached_weight_amax(p, amax) is not cache.cached_weight_amax(p, amax)
    finally:
        del os.environ[cache.NVFP4_AMAX_CACHE_ENV]
    assert cache.nvfp4_amax_cache_stats()["entries"] == 0
    with torch.inference_mode():
        inf = torch.nn.Parameter(torch.randn(E, 16, 32))
        assert cache.cached_weight_amax(inf, amax) is not cache.cached_weight_amax(inf, amax)
    with torch.enable_grad():  # an amax with a graph (amax outside no_grad) is not kept
        assert cache.cached_weight_amax(p, amax) is not cache.cached_weight_amax(p, amax)
    assert cache.cached_weight_amax(p, amax) is cache.cached_weight_amax(p, amax)


class _swap_future:
    def __enter__(self):
        self.old = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)

    def __exit__(self, *exc):
        torch.__future__.set_swap_module_params_on_conversion(self.old)


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA graph capture needs a GPU")
@torch.no_grad()
def test_not_cached_during_cuda_graph_capture():
    p = torch.nn.Parameter(torch.randn(E, 16, 32, device = "cuda"))
    amax = fused.nvfp4_expert_amax
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        amax(p)  # warm up outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = cache.cached_weight_amax(p, amax)
    graph.replay()
    assert cache.nvfp4_amax_cache_stats()["entries"] == 0
    assert torch.equal(out, amax(p))


@torch.no_grad()
def test_no_weakref_on_parameter_and_entries_die_with_it():
    import copy
    import gc
    import io
    import pickle

    amax = fused.nvfp4_expert_amax
    model = torch.nn.Linear(32, 16)
    a1 = cache.cached_weight_amax(model.weight, amax)
    assert cache.cached_weight_amax(model.weight, amax) is a1
    # swap_tensors refuses a Parameter with Python weakrefs: load_state_dict with swapping must still work.
    with _swap_future():
        model.load_state_dict({"weight": torch.ones(16, 32), "bias": torch.zeros(16)})
    assert torch.equal(cache.cached_weight_amax(model.weight, amax), torch.ones(()))
    clone = pickle.loads(pickle.dumps(copy.deepcopy(model)))
    buf = io.BytesIO()
    torch.save(model.state_dict(keep_vars = True), buf)
    buf.seek(0)
    assert torch.equal(torch.load(buf, weights_only = True)["weight"], model.weight)
    assert torch.equal(cache.cached_weight_amax(clone.weight, amax), torch.ones(()))
    assert cache.nvfp4_amax_cache_stats()["entries"] > 0
    del model, clone
    gc.collect()
    assert cache.nvfp4_amax_cache_stats()["entries"] == 0


@torch.no_grad()
def test_not_cached_inside_optimizer_step():
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    seen = []

    class RawWrite(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self):
            p.data.mul_(2)  # no version bump on p

    opt = RawWrite([p])
    cache.cached_weight_amax(p, amax)
    opt.register_step_post_hook(lambda *a: seen.append(cache.cached_weight_amax(p, amax)))
    opt.step()  # per-optimizer post hooks run before the global one that clears the cache
    assert torch.equal(seen[0], amax(p))
    assert cache.cached_weight_amax(p, amax) is cache.cached_weight_amax(p, amax)


def test_fake_cuda_weight_needs_no_gpu():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from tests._fake_cuda import require_fake_cuda_ops

    # A CPU-only torch aborts the whole worker (std::terminate, not an exception) on abs / amax of a fake CUDA
    # tensor: probe with an op that raises instead, and skip there.
    require_fake_cuda_ops(FakeTensorMode())
    with FakeTensorMode():
        p = torch.nn.Parameter(torch.empty(E, 16, 32, device = "cuda"))
        out = cache.cached_weight_amax(p, fused.nvfp4_expert_amax)
    assert out.shape == (E, 1, 1) and out.device.type == "cuda"


def test_failed_step_does_not_disable_cache():
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.randn(E, 16, 32))

    class Boom(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self):
            raise RuntimeError("boom")

    cache.cached_weight_amax(p, amax)
    with pytest.raises(RuntimeError):
        Boom([p]).step()
    torch.optim.SGD([p], lr = 0.0).step()
    with torch.no_grad():
        assert cache.cached_weight_amax(p, amax) is cache.cached_weight_amax(p, amax)


@torch.no_grad()
def test_not_cached_after_a_nested_step_returns():
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    seen = []

    class Inner(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self):
            pass

    class Wrapper(
        torch.optim.Optimizer
    ):  # e.g. a lookahead style wrapper stepping its base optimizer
        def __init__(self, params):
            super().__init__(params, {})
            self.inner = Inner(params)

        def step(self):
            self.inner.step()
            cache.cached_weight_amax(p, amax)
            p.data.mul_(2)  # no version bump on p
            seen.append(cache.cached_weight_amax(p, amax))

    Wrapper([p]).step()
    assert torch.equal(seen[0], amax(p))
    assert cache.cached_weight_amax(p, amax) is cache.cached_weight_amax(p, amax)


@torch.no_grad()
def test_hooks_first_installed_inside_a_step(monkeypatch):
    # The first cache read happens inside a wrapper step, before the step hooks exist.
    for handle in cache._HOOK:
        handle.remove()
    cache._HOOK.clear()  # the handles installed below stay with the cache after the test
    monkeypatch.setattr(cache, "_STEPPING", [0])
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    seen = []

    class Wrapper(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self):
            cache.cached_weight_amax(p, amax)
            p.data.mul_(2)  # no version bump on p
            seen.append(cache.cached_weight_amax(p, amax))

    Wrapper([p]).step()
    assert torch.equal(seen[0], amax(p))
    assert cache._STEPPING[0] == 0
    assert cache.cached_weight_amax(p, amax) is cache.cached_weight_amax(p, amax)


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA graph replay needs a GPU")
@pytest.mark.skipif(
    not hasattr(torch.cuda.graphs, "register_graph_replay_start_hook"),
    reason = "torch without CUDA graph replay hooks",
)
@torch.no_grad()
def test_graph_replay_clears_cache():
    p = torch.nn.Parameter(torch.randn(E, 16, 32, device = "cuda"))
    amax = fused.nvfp4_expert_amax
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        p.data.mul_(1)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        p.data.mul_(
            2
        )  # a captured optimizer-like write: no version bump, no optimizer hook on replay
    stale = cache.cached_weight_amax(p, amax).clone()
    graph.replay()
    assert torch.equal(cache.cached_weight_amax(p, amax), stale * 2)


@torch.no_grad()
def test_storage_replacement_and_in_backward_optimizers():
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.zeros(E, 16, 32))
    for i in range(1, 6):  # p.data = ...: version resets, the freed address can come back
        p.data = torch.full((E, 16, 32), float(i))
        assert torch.equal(cache.cached_weight_amax(p, amax), torch.full((E, 1, 1), float(i)))
    q = torch.nn.Parameter(torch.randn(E, 16, 32))
    q.register_post_accumulate_grad_hook(lambda t: None)
    assert cache.cached_weight_amax(q, amax) is not cache.cached_weight_amax(q, amax)


def test_not_cached_under_inference_mode():
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    with torch.inference_mode():
        cache.cached_weight_amax(p, amax)
    assert cache.nvfp4_amax_cache_stats()["entries"] == 0
    with torch.no_grad():
        assert not cache.cached_weight_amax(p, amax).is_inference()


@torch.no_grad()
def test_declined_modes_and_distinct_amax_fns():
    from torch.autograd import forward_ad

    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    per_expert = lambda x: x.abs().amax(dim = (1, 2), keepdim = True)  # noqa: E731
    scalar = lambda x: x.abs().max()  # noqa: E731
    assert cache.cached_weight_amax(p, per_expert).shape == (E, 1, 1)
    assert cache.cached_weight_amax(p, scalar).shape == ()
    cache.clear_nvfp4_amax_cache()
    with forward_ad.dual_level():
        d = forward_ad.make_dual(p, torch.ones_like(p))
        cache.cached_weight_amax(d, fused.nvfp4_expert_amax)

    class Passthrough(torch.overrides.TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    with Passthrough():
        cache.cached_weight_amax(p, fused.nvfp4_expert_amax)
    assert cache.nvfp4_amax_cache_stats()["entries"] == 0


@torch.no_grad()
def test_not_cached_with_a_process_group(monkeypatch):
    # FSDP2 regathers into the same storage under a preserved version counter: no cache with any process group.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    cache.cached_weight_amax(p, fused.nvfp4_expert_amax)
    assert cache.nvfp4_amax_cache_stats()["entries"] == 0


def test_fullgraph_compiled_optimizer_step_still_invalidates(monkeypatch):
    import collections

    import torch._dynamo.utils as dynamo_utils
    import torch.optim.optimizer as optim_mod

    torch._dynamo.reset()
    amax = fused.nvfp4_expert_amax
    p = torch.nn.Parameter(torch.randn(E, 16, 32))
    with torch.no_grad():
        cache.cached_weight_amax(p, amax)  # installs the global step hooks
    # Only this cache's global step hooks: other step counters installed on import (DoRA norm cache,
    # LoRA cast cache) bump an int each step, which torch < 2.11 guards on, recompiling every step.
    own = {
        "_global_optimizer_pre_hooks": cache._on_optimizer_step_pre,
        "_global_optimizer_post_hooks": cache._on_optimizer_step,
    }
    for name, hook in own.items():
        kept = collections.OrderedDict(
            (k, h) for k, h in getattr(optim_mod, name).items() if h is hook
        )
        assert len(kept) == 1, (name, kept)
        monkeypatch.setattr(optim_mod, name, kept)

    class Plain(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self):
            with torch.no_grad():
                for group in self.param_groups:
                    for q in group["params"]:
                        q.sub_(0.1 * q.grad)

    step = torch.compile(Plain([p]).step, fullgraph = True)
    graphs0 = dynamo_utils.counters["stats"]["unique_graphs"]
    for _ in range(4):
        p.grad = torch.ones_like(p)
        with torch.no_grad():
            before = cache.cached_weight_amax(p, amax)
        step()
        with torch.no_grad():
            assert not torch.equal(cache.cached_weight_amax(p, amax), before)
    assert dynamo_utils.counters["stats"]["unique_graphs"] - graphs0 == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_torchao_fallback_stack_matches_base_and_exports(monkeypatch, dtype):
    from torchao.prototype.qat import NVFP4FakeQuantizeConfig

    monkeypatch.setattr(fused, "nvfp4_fake_quantize_fused", lambda *a, **k: None)
    monkeypatch.setattr(fused, "to_nvfp4_fused", lambda *a, **k: None)
    qz = NVFP4FakeQuantizeConfig(use_per_tensor_scale = True)
    torch.manual_seed(0)
    w = (torch.randn(E, 64, 32) * torch.tensor([0.01, 1, 10, 100]).view(E, 1, 1)).to(dtype)

    class Qdq(torch.nn.Module):
        def forward(self, x):
            return qes._qdq_2d_or_3d(x, qz)

    import torchao
    from packaging.version import Version

    if Version(torchao.__version__.split("+")[0]) < Version("0.18.0"):
        stacked = qes._qdq_2d_or_3d(w, qz)  # per expert, eager only
        assert stacked.shape == w.shape
        return
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, per_tensor_amax_to_scale

    scale = per_tensor_amax_to_scale(w.abs().amax(dim = (1, 2), keepdim = True))
    want = NVFP4Tensor.to_nvfp4(w, per_tensor_scale = scale).dequantize(dtype)
    assert torch.equal(qes._qdq_2d_or_3d(w, qz), want)
    dim = torch.export.Dim("E", min = 2, max = 64)
    ep = torch.export.export(Qdq(), (w,), dynamic_shapes = {"x": {0: dim}})
    w2 = torch.cat([w, w.flip(0)])
    assert torch.equal(ep.module()(w2), qes._qdq_2d_or_3d(w2, qz))


@pytest.mark.parametrize("use_per_tensor_scale", [True, False])
def test_torchao_fallback_stack_compiles_per_expert(monkeypatch, use_per_tensor_scale):
    # torchao < 0.18 rejects a 3-D stack with an (E, 1, 1) scale. The per-expert fallback must run under
    # torch.compile as well (it used to fall through to the rejected 3-D call there). Old torchao is emulated
    # on any version: to_nvfp4 refuses 3-D input.
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
    from torchao.prototype.qat import NVFP4FakeQuantizeConfig

    real = NVFP4Tensor.to_nvfp4

    def old_to_nvfp4(data_hp, *args, **kwargs):
        if data_hp.dim() != 2:
            raise ValueError("torchao < 0.18 takes a 2-D tensor here")
        return real(data_hp, *args, **kwargs)

    monkeypatch.setattr(NVFP4Tensor, "to_nvfp4", staticmethod(old_to_nvfp4))
    monkeypatch.setattr(qes, "_torchao_rejects_3d_scale", lambda: True)
    monkeypatch.setattr(fused, "nvfp4_fake_quantize_fused", lambda *a, **k: None)
    monkeypatch.setattr(fused, "to_nvfp4_fused", lambda *a, **k: None)
    qz = NVFP4FakeQuantizeConfig(use_per_tensor_scale = use_per_tensor_scale)
    torch.manual_seed(0)
    stack = (
        torch.randn(E, 64, 32) * torch.tensor([0.01, 1, 10, 100]).view(E, 1, 1)
    ).requires_grad_()
    want = qes.fake_quantize_expert_stack(stack, qz, transposed = True)
    assert torch.equal(want, qes.fake_quantize_expert_stack_per_expert(stack, qz, transposed = True))
    for options in ({"fullgraph": True}, {"fullgraph": True, "dynamic": True}):
        torch._dynamo.reset()
        fn = torch.compile(
            lambda w: qes.fake_quantize_expert_stack(w, qz, transposed = True),
            backend = "aot_eager",
            **options,
        )
        got = fn(stack)
        assert torch.equal(got, want), options
        g = torch.randn_like(got)
        (grad,) = torch.autograd.grad(got, stack, g)
        assert torch.equal(grad, g)
    torch._dynamo.reset()
