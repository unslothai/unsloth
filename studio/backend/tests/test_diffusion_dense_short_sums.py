# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import inspect
import threading
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from core.inference import diffusion_dense_short_sums as ds
from core.inference import diffusion_dense_short_sums_cuda as source

BF16, FP16 = torch.bfloat16, torch.float16
K = 1024


def reference(x, w16, scale, bias):
    """What the kernel computes, in torch: input rows over powers of two, fp16 sums of 64 products, fp32 totals."""
    top = x.abs().amax(1).float()
    up = torch.where(top > 0, torch.exp2(torch.floor(torch.log2(top.clamp_min(1e-30))) - 2), 1.0)
    x16 = (x.float() / up[:, None]).to(FP16)
    total = torch.zeros(x.shape[0], w16.shape[0])
    for k in range(0, x.shape[1], source.BLOCK_K):
        part = x16[:, k : k + source.BLOCK_K].float() @ w16[:, k : k + source.BLOCK_K].float().t()
        assert part.abs().max() < 65504
        total += part.to(FP16).float()
    total = total * up[:, None] * scale[None]
    return (total if bias is None else total + bias.float()).to(BF16)


class Attn(nn.Module):
    def __init__(self, bias = False):
        super().__init__()
        self.to_q = nn.Linear(K, K, bias = bias)
        self.to_k = nn.Linear(K, K, bias = bias)
        self.to_v = nn.Linear(K, K, bias = bias)

    def forward(self, x):
        return self.to_q(x) + self.to_k(x) * self.to_v(x)


class Block(nn.Module):
    def __init__(self, bias = False):
        super().__init__()
        self.norm1_linear = nn.Linear(K, 2 * K)
        self.attn = Attn(bias)
        self.up = nn.Linear(K, 2 * K, bias = bias)
        self.down = nn.Linear(2 * K, K, bias = bias)
        self.odd = nn.Linear(K, K + 1)

    def forward(self, x):
        return x + self.down(F.silu(self.up(self.attn(x))))


class Net(nn.Module):
    def __init__(self, bias = False):
        super().__init__()
        self.x_embedder = nn.Linear(K, K)
        self.blocks = nn.ModuleList(Block(bias) for _ in range(2))
        self.proj_out = nn.Linear(K, K)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


SERVED = ("attn.to_q", "attn.to_k", "attn.to_v", "up", "down")


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(ds.ENV, raising = False)
    monkeypatch.setattr(ds, "_DEVICE", "cpu")
    for key in ("verdict", "failed"):
        monkeypatch.setitem(ds._STATE, key, {})
    monkeypatch.setattr(
        ds, "_STORE", [types.SimpleNamespace(get = lambda *a: None, put = lambda *a: None)]
    )


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setattr(ds, "card_index", lambda target: 0 if ds.enabled() else None)
    ds._STATE["verdict"][0] = {"ok": True}


def net(bias = False, seed = 0):
    torch.manual_seed(seed)
    return Net(bias).to(BF16).requires_grad_(False)


def pipe_of(module):
    return types.SimpleNamespace(transformer = module, components = {"transformer": module})


def converted(root):
    return sorted(n for n, m in root.named_modules() if ds.is_short_sum_linear(m))


def tokens(rows = 77, seed = 3):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(2, rows, K, generator = g) * torch.exp(torch.randn(2, rows, 1, generator = g))
    ).to(BF16)


def test_weight_rows_are_scaled_by_powers_of_two_in_the_same_storage():
    w = (torch.randn(384, K) * torch.exp2(torch.randint(-20, 20, (384, 1)).float())).to(BF16)
    w[5] = 0
    before, start = w.clone(), w.data_ptr()
    w16, scale = ds._scale_in_place(w, ds._row_exponents(w))
    assert w16.dtype is FP16 and w16.data_ptr() == start and scale.dtype is torch.float32
    top = w16.float().abs().amax(1)
    rows = torch.arange(384) != 5
    assert (top[rows] >= 8).all() and (top[rows] < 16).all() and top[5] == 0
    assert (torch.frexp(scale).mantissa == 0.5).all()
    back = ds.unpacked(w16, scale)
    # only entries more than 2^17 below their row's largest lose bits
    small = before.float().abs() < before.float().abs().amax(1, keepdim = True) * 2.0**-17
    assert torch.equal(torch.where(small, 0, back), torch.where(small, 0, before))


def test_rows_with_inf_or_nan_leave_the_layer_alone():
    root = net()
    root.blocks[0].up.weight.data[3, 4] = float("inf")
    root.blocks[1].down.weight.data[0, 0] = float("nan")
    keep = root.blocks[0].up.weight.data.clone()
    ds._convert(ds._groups(root, 0))
    assert not ds.is_short_sum_linear(root.blocks[0].up) and not ds.is_short_sum_linear(
        root.blocks[1].down
    )
    assert torch.equal(root.blocks[0].up.weight.data, keep)
    assert ds.is_short_sum_linear(root.blocks[0].down)


@pytest.mark.parametrize("bias", [False, True])
def test_short_sums_are_as_close_as_one_clean_rounding(bias):
    x, w = ds._operands("random", "cpu", 256, 3072, 256)
    b = (torch.randn(256) * 3).to(BF16) if bias else None
    exact = x.double() @ w.double().t() + (0 if b is None else b.double())
    clean = ds._error(exact.float().to(BF16), exact)
    assert ds._error(reference(x, *ds._scaled(w), b), exact) <= 1.1 * clean
    x, w = ds._operands("outliers", "cpu", 256, 3072, 256)
    exact = x.double() @ w.double().t()
    clean = ds._error(exact.float().to(BF16), exact)
    assert ds._error(reference(x, *ds._scaled(w), None), exact) <= ds._ERROR_OUTLIERS * clean


def test_only_large_block_layers_are_served(card):
    root = net()
    assert ds.engage(pipe_of(root), None) == 10
    assert converted(root) == sorted(f"blocks.{i}.{n}" for i in range(2) for n in SERVED)
    # the model still reports its own dtype
    assert next(root.parameters()).dtype is BF16


@pytest.mark.parametrize("bias", [False, True])
def test_layers_take_the_kernel_and_agree_with_the_stock_product(card, monkeypatch, bias):
    root, x = net(bias), tokens()
    want = root(x)
    seen = []

    def run(x, w, scale, b):
        seen.append(w.shape)
        assert w.dtype is FP16 and (b is not None) == bias
        return reference(x.reshape(-1, K if w.shape[1] == K else 2 * K), w, scale, b).view(
            *x.shape[:-1], -1
        )

    monkeypatch.setattr(ds, "_run", run)
    ds.engage(pipe_of(root), None)
    got = root(x)
    assert len(seen) == 10 and got.dtype is BF16 and got.shape == want.shape
    assert ((got - want).float().norm() / want.float().norm()) < 0.02


def test_joined_qkv_and_its_parts_share_one_scaled_weight(card):
    from core.inference.diffusion_zimage_fused import _QKV_ATTR, _fuse_linears, _share_storage

    root = net()
    attn = root.blocks[0].attn
    parts = [attn.to_q, attn.to_k, attn.to_v]
    x = tokens()
    want = [p(x) for p in parts]
    joined = _fuse_linears(parts)
    assert _share_storage(joined, parts)
    attn.__dict__[_QKV_ATTR] = (joined, *parts)
    assert ds.engage(pipe_of(root), None) == 8
    assert all(ds.is_short_sum_linear(m) for m in (joined, *parts))
    assert parts[1].weight.data_ptr() == joined.weight.data_ptr() + K * K * 2
    for got, single, stock in zip(joined(x).chunk(3, dim = -1), (p(x) for p in parts), want):
        assert torch.equal(got, single)
        assert ((got - stock).float().norm() / stock.float().norm()) < 0.01


def test_a_weight_somebody_else_reads_is_not_touched(card):
    root = net()
    attn, block = root.blocks[0].attn, root.blocks[1]
    attn.__dict__["_record"] = (
        attn.to_q.weight.data[:7],
    )  # a raw view, as Qwen-Image-2.1's joined MLP keeps
    block.up.weight = nn.Parameter(
        root.blocks[0].up.weight.data, requires_grad = False
    )  # tied by storage
    block.attn.to_k.weight = block.attn.to_v.weight  # tied by parameter
    kept = {n: m.weight.data.clone() for n, m in root.named_modules() if isinstance(m, nn.Linear)}
    ds.engage(pipe_of(root), None)
    names = converted(root)
    for name in ("blocks.0.attn.to_q", "blocks.1.attn.to_k", "blocks.1.attn.to_v"):
        assert name not in names
        assert torch.equal(root.get_submodule(name).weight.data, kept[name])
    assert ("blocks.0.up" in names) == ("blocks.1.up" in names)


def test_a_bf16_weight_runs_the_stock_product(card, monkeypatch):
    """Streaming hands a layer its untouched host copy back."""
    root, x = net(), tokens()
    up = root.blocks[0].up
    host, want = up.weight.data.clone(), up(x)
    ds.engage(pipe_of(root), None)
    up.weight.data = host
    monkeypatch.setattr(ds, "_run", None)
    assert torch.equal(up(x), want)


def test_layers_pinned_back_from_the_host_are_scaled_again(card):
    root, x = net(), tokens()
    host = {n: m.weight.data.clone() for n, m in root.named_modules() if isinstance(m, nn.Linear)}
    ds.engage(pipe_of(root), None)
    want, scale = root(x), root.blocks[0].up._unsloth_short_sums_scale
    for name in converted(root):
        root.get_submodule(name).weight.data = host[name].clone()
    assert ds.repinned(root) == 10
    assert torch.equal(root(x), want) and root.blocks[0].up._unsloth_short_sums_scale is scale
    assert ds.repinned(net()) == 0


def test_casts_copies_and_state_dicts_see_the_real_weight(card):
    root = net()
    stock = root.blocks[0].up.weight.data.clone()
    ds.engage(pipe_of(root), None)
    close = lambda t: (t.float() - stock.float()).abs().max() < 1e-6  # noqa: E731
    saved = root.state_dict()["blocks.0.up.weight"]
    assert saved.dtype is BF16 and close(saved)
    twin, x = copy.deepcopy(root), tokens()
    assert torch.equal(twin(x), root(x))
    twin.to("cpu")
    assert twin.blocks[0].up.weight.dtype is FP16
    twin.float()
    assert twin.blocks[0].up.weight.dtype is torch.float32 and close(twin.blocks[0].up.weight)
    root.to(BF16)
    assert root.blocks[0].up.weight.dtype is BF16 and close(root.blocks[0].up.weight)


def test_a_lora_keeps_its_own_precision_and_is_never_folded(card):
    peft = pytest.importorskip("peft")
    from core.inference.diffusion_lora_fuse import _plan

    root = net()
    ds.engage(pipe_of(root), None)
    model = peft.inject_adapter_in_model(peft.LoraConfig(r = 4, target_modules = ["up"]), root)
    layer = model.blocks[0].up
    assert ds.is_short_sum_linear(layer.get_base_layer())
    assert layer.lora_A["default"].weight.dtype is not FP16
    assert _plan([model]) is None
    layer.lora_B["default"].weight.data.fill_(0.01)
    assert torch.isfinite(model(tokens())).all()


def test_compiled_blocks_keep_the_product_as_one_call(card, monkeypatch):
    root, x = net(), tokens()
    calls = []
    real = ds._run
    monkeypatch.setattr(ds, "_run", lambda *a: calls.append(1) or real(*a))
    ds.engage(pipe_of(root), None)
    want = root.blocks[0].attn(x)
    n = len(calls)
    block = torch.compile(root.blocks[0].attn, fullgraph = True, dynamic = True)
    with torch.no_grad():
        got = block(x)
        assert len(calls) == 2 * n == 6
        block(tokens(rows = 91))
    assert ((got - want).float().norm() / want.float().norm()) < 0.01


@pytest.mark.parametrize(
    "case", ["env", "inactive", "slow", "unchecked", "hooked", "quantised", "caching"]
)
def test_what_keeps_cublas(card, monkeypatch, case):
    root = net()
    pipe, kwargs = pipe_of(root), {}
    if case == "env":
        monkeypatch.setenv(ds.ENV, "0")
    elif case == "inactive":
        kwargs["active"] = False
    elif case == "slow":
        ds._STATE["verdict"][0] = {"ok": False, "gain": 0.98}
    elif case == "unchecked":
        ds._STATE["verdict"].clear()
    elif case == "hooked":
        root.blocks[0]._hf_hook = object()
    elif case == "quantised":

        class Packed(torch.Tensor):
            pass

        root.proj_out.weight = nn.Parameter(
            torch.zeros(4, 4).as_subclass(Packed), requires_grad = False
        )
    else:
        kwargs["writes"] = types.SimpleNamespace(
            _finished = threading.Event(), _cands = [types.SimpleNamespace(component = "transformer")]
        )
    want = root(tokens()) if case != "quantised" else None
    assert ds.engage(pipe, None, **kwargs) == 0 and converted(root) == []
    if want is not None:
        assert torch.equal(root(tokens()), want)
    if case == "caching":
        # remembered: the third picture asks again, and gets it once the write is done
        assert ds.engage(pipe, None) == 0
        kwargs["writes"]._finished.set()
        assert ds.engage(pipe, None) == 10


def test_a_card_without_a_verdict_is_measured_only_when_asked(card, monkeypatch):
    ds._STATE["verdict"].clear()
    asked = []

    def verify(index):
        asked.append(index)
        ds._STATE["verdict"][index] = {"ok": True}
        return ds._STATE["verdict"][index]

    monkeypatch.setattr(ds, "verify", verify)
    root = net()
    assert ds.engage(pipe_of(root), None) == 0 and asked == []
    assert ds.engage(pipe_of(root), None, measure = True) == 10 and asked == [0]


def test_only_served_loads_get_their_own_compile_cache_key(card):
    assert ds.cache_fields(None, dense = True) == {ds.SPEED_OPTIM: True}
    assert ds.cache_fields(None, dense = False) == {}
    ds._STATE["verdict"][0] = {"ok": False}
    assert ds.cache_fields(None, dense = True) == {}


def test_a_failed_launch_falls_back_to_the_same_product(card, monkeypatch):
    x, w = ds._operands("random", "cpu", 33, 3072, 256)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True, raising = False)
    monkeypatch.setattr(ds, "_launch", lambda *a: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(ds, "_STATE", dict(ds._STATE, failed = {None: None}))
    got = ds._run(x, *ds._scaled(w), None)
    assert torch.allclose(
        got.float(), F.linear(x, w).float(), rtol = 0.02, atol = 0.02 * float(got.abs().max())
    )
    assert any("no" in str(v) for v in ds._STATE["failed"].values())
    assert ds.verdict(None) is False


@pytest.mark.parametrize(
    "target, caps, cards, want",
    [
        (("cuda", BF16), (8, 9), 1, 0),
        (("cuda", BF16), (8, 9), 2, None),
        (("cuda", BF16), (8, 6), 1, None),
        (("cuda", BF16), (12, 0), 1, None),
        (("cuda", BF16), (7, 5), 1, None),
        (("cuda", FP16), (8, 9), 1, None),
        (("mps", BF16), (8, 9), 1, None),
    ],
)
def test_cards(monkeypatch, target, caps, cards, want):
    from core.inference import diffusion_int8_attention_cuda as cuda

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: cards)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: caps)
    monkeypatch.setattr(cuda, "nvrtc_arch_supported", lambda cap: True)
    assert ds.card_index(types.SimpleNamespace(device = target[0], dtype = target[1])) == want


def test_idle_check_waits_for_the_first_picture(card, monkeypatch):
    from core.inference import diffusion_vae_fold_race as race

    ds._STATE["verdict"].clear()
    made, checked = [0], threading.Event()
    monkeypatch.setattr(ds, "IDLE_S", 0.0)
    monkeypatch.setattr(race, "studio_busy", lambda: False)
    monkeypatch.setattr(race, "_last_request", lambda: 0.0)
    monkeypatch.setattr(race, "_lower_thread_priority", lambda: None)

    def verify(index):
        ds._STATE["verdict"][index] = {"ok": True}
        checked.set()
        return ds._STATE["verdict"][index]

    monkeypatch.setattr(ds, "verify", verify)
    pipe = net()
    thread = ds.check_when_idle(pipe, None, threading.Lock(), lambda: made[0])
    assert not checked.wait(0.8)
    made[0] = 1
    assert checked.wait(5)
    thread.join(5)
    assert not thread.is_alive()
    assert ds.check_when_idle(pipe, None, threading.Lock(), lambda: 1) is None  # known by now


def test_where_the_loads_switch_it_on():
    """Never for Speed off or for the exact first pictures; after the passes that join layers, before any trace."""
    from core.inference import diffusion as dmod
    from core.inference import diffusion_memory as mem
    from core.inference import video as vmod

    load = inspect.getsource(dmod.DiffusionBackend.load_pipeline)
    at = load.index("dense_short_sums.engage(")
    assert (
        load.index("shift_weights_for_short_sums(pipe, logger)")
        < at
        < load.index("cuda_graph.arm_block_graphs(")
    )
    assert "active = effective_speed != SPEED_OFF and not speed_deferred" in load[at : at + 300]
    late = inspect.getsource(dmod.DiffusionBackend._engage_deferred_profile)
    at = late.index("dense_short_sums.engage(")
    assert late.index("autoopt.run_speed_layer(") < at < late.index("arm_graphs_after_placement(")
    clip = inspect.getsource(vmod)
    at = clip.index("dense_short_sums.engage(")
    assert at < clip.index("arm_graphs_after_placement(", at)
    assert "active = effective_speed != SPEED_OFF" in clip[at : at + 200]
    assert "scale_repinned_layers(module, logger)" in inspect.getsource(mem._keep_groups_resident)
