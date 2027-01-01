# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import gc
import inspect
import threading
import time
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


class Pipe:
    def __init__(self, module):
        self.transformer, self.components = module, {"transformer": module}


pipe_of = Pipe


def converted(root):
    return sorted(n for n, m in root.named_modules() if ds.is_short_sum_linear(m))


def bits(t):
    return t.detach().view(torch.int16).clone()


def weights(root):
    return {n: bits(m.weight.data) for n, m in root.named_modules() if isinstance(m, nn.Linear)}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def engage(root):
    pipe = pipe_of(root)
    return ds.arm(pipe, None), ds.flip(pipe)


def spread(root):
    for i, m in enumerate(m for m in root.modules() if isinstance(m, nn.Linear)):
        g = torch.Generator().manual_seed(i)
        w = m.weight.data
        at = torch.randint(0, w.numel(), (40,), generator = g)
        w.view(-1)[at] = (torch.randn(40, generator = g) * 1e-9).to(BF16)
        w.view(-1)[at[:4]] = -0.0
        w[3] = 0
    return root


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
    small = before.float().abs() < before.float().abs().amax(1, keepdim = True) * 2.0**-17
    assert torch.equal(torch.where(small, 0, back), torch.where(small, 0, before))


def test_rows_with_inf_or_nan_leave_the_layer_alone(card):
    root = net()
    root.blocks[0].up.weight.data[3, 4] = float("inf")
    root.blocks[1].down.weight.data[0, 0] = float("nan")
    keep = root.blocks[0].up.weight.data.clone()
    assert engage(root) == (10, 8)
    assert not ds._flipped(root.blocks[0].up) and not ds._flipped(root.blocks[1].down)
    assert torch.equal(root.blocks[0].up.weight.data, keep)
    assert ds._flipped(root.blocks[0].down)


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
    before = weights(root)
    assert ds.arm(pipe_of(root), None) == 10
    assert same(weights(root), before) and torch.equal(root(tokens()), net()(tokens()))
    assert converted(root) == sorted(f"blocks.{i}.{n}" for i in range(2) for n in SERVED)
    assert next(root.parameters()).dtype is BF16


@pytest.mark.parametrize("bias", [False, True])
def test_layers_take_the_kernel_and_agree_with_the_stock_product(card, monkeypatch, bias):
    root, x = net(bias), tokens()
    want = root(x)
    seen = []

    def run(x, w, b, scale, flag):
        seen.append(w.shape)
        assert int(flag) == w.data_ptr() and (b is not None) == bias
        return reference(x.reshape(-1, w.shape[1]), w.view(FP16), scale, b).view(*x.shape[:-1], -1)

    monkeypatch.setattr(ds, "_run", run)
    assert engage(root) == (10, 10)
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
    # with AMX the stock product of a wider layer rounds differently, so its bits are its own
    want_joined = joined(x)
    before = [bits(p.weight.data) for p in parts]
    assert engage(root) == (8, 8)
    assert all(ds.is_short_sum_linear(m) for m in (joined, *parts))
    assert parts[1].weight.data_ptr() == joined.weight.data_ptr() + K * K * 2
    served = [
        ds.unpacked(ds._as_fp16(m.weight.data), m._unsloth_short_sums_scale)
        for m in (joined, *parts)
    ]
    assert torch.equal(served[0], torch.cat(served[1:]))
    for got, single, stock in zip(joined(x).chunk(3, dim = -1), (p(x) for p in parts), want):
        for out in (got, single):
            assert ((out - stock).float().norm() / stock.float().norm()) < 0.01
    assert torch.equal(bits(parts[1]._unsloth_short_sums_group.exact(parts[1])), before[1])
    parts[1].to("cpu")
    assert all(torch.equal(bits(p.weight.data), b) for p, b in zip(parts, before))
    assert torch.equal(joined(x), want_joined) and not ds._flipped(joined)


def test_the_parts_come_back_after_their_joined_layer_is_gone(card):
    from core.inference.diffusion_zimage_fused import _QKV_ATTR, _fuse_linears, _share_storage

    root = spread(net())
    before = weights(root)
    attn = root.blocks[0].attn
    parts = [attn.to_q, attn.to_k, attn.to_v]
    joined = _fuse_linears(parts)
    assert _share_storage(joined, parts)
    attn.__dict__[_QKV_ATTR] = (joined, *parts)
    assert engage(root) == (8, 8)
    del attn.__dict__[_QKV_ATTR], joined
    gc.collect()
    ds.flip(pipe_of(root))
    assert ds.give_back(pipe_of(root)) == 8
    assert same(weights(root), before) and converted(root) == []


def test_parts_with_storage_of_their_own_are_not_rewritten(card):
    from core.inference.diffusion_zimage_fused import _share_storage

    root, x = net(), tokens()
    attn = root.blocks[0].attn
    parts = [attn.to_q, attn.to_k, attn.to_v]
    attn.joined = nn.Linear(K, 3 * K, bias = False, dtype = BF16).requires_grad_(False)
    attn.joined.weight.data = torch.cat([m.weight.data for m in parts])
    assert _share_storage(attn.joined, parts)
    before, want = weights(root), [m(x) for m in (attn.joined, *parts)]
    pipe = pipe_of(root)
    assert ds.arm(pipe, None) == 8
    root._apply(lambda t: t.clone())
    assert ds.flip(pipe) == 7
    assert not any(ds._flipped(m) for m in (attn.joined, *parts))
    assert all(torch.equal(m(x), out) for m, out in zip((attn.joined, *parts), want))
    saved = root.state_dict()
    assert all(torch.equal(bits(saved[k + ".weight"]), v) for k, v in before.items())


def test_a_weight_on_the_host_is_not_rewritten(card, monkeypatch):
    root = net()
    pipe, before = pipe_of(root), weights(root)
    ds.arm(pipe, None)
    monkeypatch.setattr(ds, "_DEVICE", "cuda")
    assert ds.flip(pipe) == 0 and same(weights(root), before)


def test_a_weight_somebody_else_reads_is_not_touched(card):
    root = net()
    attn, block = root.blocks[0].attn, root.blocks[1]
    attn.__dict__["_record"] = (
        attn.to_q.weight.data[:7],
    )  # a raw view, as Qwen-Image-2.1's joined MLP keeps
    block.up.weight = nn.Parameter(root.blocks[0].up.weight.data, requires_grad = False)
    block.attn.to_k.weight = block.attn.to_v.weight
    kept = {n: m.weight.data.clone() for n, m in root.named_modules() if isinstance(m, nn.Linear)}
    engage(root)
    names = converted(root)
    for name in ("blocks.0.attn.to_q", "blocks.1.attn.to_k", "blocks.1.attn.to_v"):
        assert name not in names
        assert torch.equal(root.get_submodule(name).weight.data, kept[name])
    assert ("blocks.0.up" in names) == ("blocks.1.up" in names)


def test_a_replaced_weight_runs_the_stock_product(card):
    """A plain bf16 weight put in place of a rewritten one must not be read as scaled fp16."""
    root, x = net(), tokens()
    up = root.blocks[0].up
    host, want = up.weight.data.clone(), up(x)
    engage(root)
    up.weight.data = host
    assert torch.equal(up(x), want)
    assert torch.equal(root.state_dict()["blocks.0.up.weight"], host)
    assert torch.equal(copy.deepcopy(root).blocks[0].up.weight, host)
    ds.give_back(pipe_of(root))
    assert torch.equal(up.weight, host) and torch.equal(up(x), want)


@pytest.mark.parametrize("disarm", [True, False])
def test_give_back_restores_every_bit(card, monkeypatch, disarm):
    monkeypatch.setattr(ds, "_CHUNK", 100 * K)
    root, x = spread(net()), tokens()
    before, want = weights(root), root(x)
    where = root.blocks[0].up.weight.data_ptr()
    assert engage(root) == (10, 10)
    assert not same(weights(root), before)
    group = root.blocks[0].up._unsloth_short_sums_group
    assert group.kept[0].numel() > 0
    assert ds.give_back(pipe_of(root), disarm = disarm) == 10
    assert same(weights(root), before) and torch.equal(root(x), want)
    assert root.blocks[0].up.weight.data_ptr() == where
    assert converted(root) == (
        [] if disarm else sorted(f"blocks.{i}.{n}" for i in range(2) for n in SERVED)
    )
    assert ds.give_back(pipe_of(root)) == 0
    if disarm:
        assert not any("short_sums" in k for m in root.modules() for k in m.__dict__)
        assert engage(root) == (10, 10)


def test_weights_come_back_when_the_card_is_full(card, monkeypatch):
    root = spread(net())
    before = weights(root)
    engage(root)
    real, asked = torch.empty, []

    def empty(size, *a, **k):
        if isinstance(size, tuple) and len(size) == 2 and k.get("dtype") is torch.float32:
            asked.append(size[0])
            if size[0] > 40:
                raise torch.OutOfMemoryError("CUDA out of memory.")
        return real(size, *a, **k)

    monkeypatch.setattr(torch, "empty", empty)
    root.to("cpu")
    monkeypatch.undo()
    assert min(asked) <= 40 < max(asked) and same(weights(root), before)


def test_a_layer_that_would_change_too_much_stays_as_it_is(card):
    root = net()
    w = root.blocks[0].up.weight.data
    w[:, 1:] *= 1e-7
    before = weights(root)
    assert engage(root) == (10, 9)
    assert torch.equal(bits(w), before["blocks.0.up"]) and not ds._flipped(root.blocks[0].up)


def test_casts_moves_copies_and_state_dicts_see_the_real_weight(card):
    root, x = spread(net()), tokens()
    stock, before = net(), weights(root)
    stock.load_state_dict(root.state_dict())
    engage(root)
    saved = root.state_dict()
    assert not any("short_sums" in k for k in saved)
    assert all(torch.equal(bits(saved[k + ".weight"]), v) for k, v in before.items())
    twin = copy.deepcopy(root)
    assert converted(twin) == [] and same(weights(twin), before)
    assert torch.equal(twin(x), stock(x))
    assert ds._flipped(root.blocks[0].up)
    root.float()
    assert root.blocks[0].up.weight.dtype is torch.float32
    assert torch.equal(root.blocks[0].up.weight, stock.blocks[0].up.weight.float())
    assert torch.equal(root(x.float()), stock.float()(x.float()))


def test_a_lora_added_later_gets_stock_layers(card):
    peft = pytest.importorskip("peft")
    from core.inference import diffusion as dmod

    root = spread(net())
    before = weights(root)
    engage(root)
    source = inspect.getsource(dmod.DiffusionBackend._apply_loras)
    assert (
        source.index("if unavailable:")
        < source.index("dense_short_sums.give_back(pipe)")
        < source.index("self._fuse_constant_loras(")
    )
    ds.give_back(pipe_of(root))
    model = peft.inject_adapter_in_model(peft.LoraConfig(r = 4, target_modules = ["up"]), root)
    base = model.blocks[0].up.get_base_layer()
    assert type(base) is nn.Linear and torch.equal(bits(base.weight.data), before["blocks.0.up"])
    assert ds.arm(pipe_of(root), None) == 0


def test_a_lora_gives_the_weights_back_and_without_it_they_are_served_again(card):
    from core.inference import diffusion as dmod
    from core.inference import diffusion_lora_uncompiled as uncompiled

    root = spread(net())
    before = weights(root)
    pipe = pipe_of(root)
    engage(root)
    served = converted(root)
    assert served and not same(weights(root), before)
    state = types.SimpleNamespace(
        pipe = pipe,
        family = None,
        transformer_cache = None,
        speed_optims = ("compiled", "tf32", ds.SPEED_OPTIM),
    )
    uncompiled.pause(state, dmod.logger)
    assert converted(root) == [] and same(weights(root), before)
    assert state.speed_optims == ("tf32",)
    assert uncompiled.resume(state, None, dmod.logger)["short_sums"] is True
    assert converted(root) == served and ds.SPEED_OPTIM not in state.speed_optims
    assert ds.flip(pipe) > 0


def test_compiled_blocks_keep_the_product_as_one_call(card, monkeypatch):
    root, x = net(), tokens()
    calls = []
    real = ds._run
    monkeypatch.setattr(ds, "_run", lambda *a: calls.append(1) or real(*a))
    pipe = pipe_of(root)
    ds.arm(pipe, None)
    want = root.blocks[0].attn(x)
    n = len(calls)
    # aot_eager: Inductor needs a C++ compiler on the CPU, which a Windows machine may not have
    block = torch.compile(root.blocks[0].attn, fullgraph = True, dynamic = True, backend = "aot_eager")
    with torch.no_grad():
        first = block(x)
        assert len(calls) == 2 * n == 6
        block(tokens(rows = 91))
        with torch.compiler.set_stance("fail_on_recompile"):
            assert ds.flip(pipe) == 10
            got = block(x)
            assert ds.give_back(pipe, disarm = False) == 10
            assert torch.equal(block(x), first)
    for out in (first, got):
        assert ((out - want).float().norm() / want.float().norm()) < 0.01


@pytest.mark.parametrize("case", ["env", "slow", "hooked", "offloaded", "quantised", "lora"])
def test_what_keeps_cublas(card, monkeypatch, case):
    root = net()
    pipe = pipe_of(root)
    if case == "env":
        monkeypatch.setenv(ds.ENV, "0")
    elif case == "slow":
        ds._STATE["verdict"][0] = {"ok": False, "gain": 0.98}
    elif case == "hooked":
        root.blocks[0]._hf_hook = object()
    elif case == "offloaded":
        root._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    elif case == "lora":
        pipe._unsloth_loras = (("a", "/a", 1.0),)
    else:

        class Packed(torch.Tensor):
            pass

        root.proj_out.weight = nn.Parameter(
            torch.zeros(4, 4).as_subclass(Packed), requires_grad = False
        )
    assert ds.arm(pipe, None) == 0 and converted(root) == [] and ds.flip(pipe) == 0


def test_only_served_loads_get_their_own_compile_cache_key(card):
    assert ds.cache_fields(None, dense = True) == {ds.SPEED_OPTIM: True}
    assert ds.cache_fields(None, dense = False) == {}
    ds._STATE["verdict"].clear()  # not checked yet: the op is in the graphs already
    assert ds.cache_fields(None, dense = True) == {ds.SPEED_OPTIM: True}
    ds._STATE["verdict"][0] = {"ok": False}
    assert ds.cache_fields(None, dense = True) == {}


def test_a_failed_launch_falls_back_to_the_same_product(card, monkeypatch):
    x, w = ds._operands("random", "cpu", 33, 3072, 256)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True, raising = False)
    monkeypatch.setattr(ds, "_launch", lambda *a: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(ds, "_STATE", dict(ds._STATE, failed = {None: None}))
    w16, scale = ds._scaled(w)
    got = ds._run(x, w16.view(BF16), None, scale, torch.tensor(w16.data_ptr()))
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


@pytest.fixture
def idle(card, monkeypatch):
    from core.inference import diffusion_gguf_int8 as gguf
    from core.inference import diffusion_vae_fold_race as race
    from core.rag import conversation_archive

    ds._STATE["verdict"].clear()
    monkeypatch.setattr(ds, "IDLE_S", 0.0)
    monkeypatch.setattr(ds, "_POLL_S", 0.01)
    monkeypatch.setattr(race, "studio_busy", lambda: False)
    monkeypatch.setattr(race, "_last_request", lambda: 0.0)
    monkeypatch.setattr(race, "_lower_thread_priority", lambda: None)
    monkeypatch.setattr(gguf, "_training", lambda: False)
    monkeypatch.setattr(conversation_archive, "inference_holders", lambda: 0)
    monkeypatch.setattr(ds, "_kernels", lambda index: load.steps.append("kernels"))
    load = types.SimpleNamespace(
        root = net(), made = 0, compiled = False, ok = True, steps = [], lock = threading.Lock()
    )
    load.pipe = pipe_of(load.root)

    def verify(index):
        assert load.lock.locked()
        load.steps.append("check")
        ds._STATE["verdict"][index] = {"ok": load.ok}
        return ds._STATE["verdict"][index]

    monkeypatch.setattr(ds, "verify", verify)

    def start():
        load.thread = ds.serve_when_idle(
            load.pipe,
            None,
            load.lock,
            renders = lambda: load.made,
            compiled = lambda: load.compiled,
            before = lambda: load.steps.append("graphs dropped"),
            engaged = lambda: load.steps.append("engaged"),
        )
        return load.thread

    load.start = start
    yield load
    load.made = None
    if getattr(load, "thread", None) is not None:
        load.thread.join(5)
        assert not load.thread.is_alive()


def until(check, seconds = 10):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.01)
    return check()


def test_all_work_waits_for_idle_time(idle):
    before = weights(idle.root)
    idle.start()
    time.sleep(0.2)
    assert idle.steps == []
    idle.made = 1
    assert until(lambda: idle.steps == ["check"])
    idle.made = 3
    ds.arm(idle.pipe, None)
    time.sleep(0.2)
    assert idle.steps == ["check"] and same(weights(idle.root), before)
    with idle.lock:
        idle.compiled = True
        time.sleep(0.2)
        assert idle.steps == ["check"] and same(weights(idle.root), before)
    idle.thread.join(10)
    assert not idle.thread.is_alive()
    assert idle.steps == ["check", "kernels", "graphs dropped", "engaged"]
    assert all(ds._flipped(m) for m in idle.root.modules() if ds.is_short_sum_linear(m))


def test_weights_wait_for_the_cache_writer(idle):
    writes = types.SimpleNamespace(
        _finished = threading.Event(), _cands = [types.SimpleNamespace(component = "transformer")]
    )
    setattr(idle.pipe, ds.WRITES_ATTR, writes)
    ds._STATE["verdict"][0] = {"ok": True}
    ds.arm(idle.pipe, None)
    idle.made, idle.compiled = 3, True
    idle.start()
    time.sleep(0.2)
    assert idle.steps == [] and idle.thread.is_alive()
    writes._finished.set()
    assert until(lambda: idle.steps == ["kernels", "graphs dropped", "engaged"])


def test_a_slow_card_ends_the_watch_and_the_next_load_starts_none(idle):
    idle.ok, idle.made = False, 1
    before = weights(idle.root)
    idle.start()
    idle.thread.join(10)
    assert idle.steps == ["check"] and same(weights(idle.root), before)
    assert idle.start() is None


def test_a_model_without_a_served_denoiser_never_waits_for_the_card_check(idle):
    class SDXL:
        unet = idle.root

    idle.pipe, idle.made = SDXL(), 1
    thread = idle.start()
    if thread is not None:
        thread.join(10)
    assert idle.steps == [] and thread is None


def test_a_second_load_of_the_same_files_starts_from_the_exact_weights(card):
    first = spread(net())
    files = {k: v.clone() for k, v in first.state_dict().items()}
    engage(first)
    second = net(seed = 9)
    second.load_state_dict(first.state_dict())
    assert all(torch.equal(bits(second.state_dict()[k]), bits(v)) for k, v in files.items())
    assert converted(second) == [] and engage(second) == (10, 10)


def test_speed_off_and_explicit_tiers_never_get_the_op():
    """Only the deferred profile arms layers: Speed off never runs it, and pictures 1 and 2 come before it."""
    from core.inference import diffusion as dmod

    whole = inspect.getsource(dmod)
    assert whole.count("dense_short_sums.arm(") == 1
    late = inspect.getsource(dmod.DiffusionBackend._engage_deferred_profile)
    at = late.index("dense_short_sums.arm(")
    assert late.index("autoopt.run_speed_layer(") < at < late.index("arm_graphs_after_placement(")
    load = inspect.getsource(dmod.DiffusionBackend.load_pipeline)
    at = load.index("self._serve_dense_short_sums_on_idle(state, target)")
    assert "if speed_deferred and not gguf_transformer:" in load[at - 300 : at]
