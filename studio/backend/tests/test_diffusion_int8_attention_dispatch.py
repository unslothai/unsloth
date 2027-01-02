# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import copy
import pickle
import types

import pytest
import torch
import torch._dynamo
import torch.nn.functional as F

from core.inference import diffusion_int8_attention as I
from core.inference import diffusion_int8_attention_dispatch as D

attention_dispatch = pytest.importorskip("diffusers.models.attention_dispatch")
AttentionBackendName = attention_dispatch.AttentionBackendName


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(I.INT8_ATTENTION_ENV, raising = False)
    monkeypatch.delenv(I.IMPL_ENV, raising = False)
    monkeypatch.delenv(D.DISPATCH_ENV, raising = False)
    stats = dict(I.STATS)
    D.ROUTE_STATS.clear()
    D._DECISIONS.clear()
    # the toy DiTs here run a few dozen tokens: floors are tested on their own
    monkeypatch.setattr(D, "MIN_TOKENS", 0)
    yield
    I.STATS.clear()
    I.STATS.update(stats)
    D.ROUTE_STATS.clear()


def _route(
    min_tokens = 0,
    dtype = torch.bfloat16,
    head_dim = 64,
    incumbent = None,
):
    incumbent = AttentionBackendName.NATIVE if incumbent is None else incumbent
    return D.Int8Route(incumbent, min_tokens, dtype, 0, head_dim, "cuda")


def _qkv(
    sq = 32,
    sk = None,
    heads = 2,
    head_dim = 64,
    dtype = torch.bfloat16,
    grad = False,
):
    g = torch.Generator().manual_seed(0)
    sk = sq if sk is None else sk
    q = torch.randn(1, sq, heads, head_dim, generator = g).to(dtype)
    k = torch.randn(1, sk, heads, head_dim, generator = g).to(dtype)
    v = torch.randn(1, sk, heads, head_dim, generator = g).to(dtype)
    if grad:
        q.requires_grad_(True)
    return q, k, v


@pytest.fixture
def card(monkeypatch):
    calls = []
    monkeypatch.setattr(D, "_on_card", lambda x, route: True)

    def impl(q, k, v):
        calls.append((tuple(q.shape), tuple(k.shape)))
        return I.native_attention(q, k, v) * 0.5

    monkeypatch.setattr(I, "int8_attention_impl", impl)
    I.int8_attention_op()
    return calls


def _fake_cuda(
    monkeypatch,
    found = None,
    capability = (8, 9),
    impl = "cuda",
):
    from core.inference import rocm_bf16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: False)
    monkeypatch.setattr(I, "implementation", lambda index, head_dim: impl)
    # the extra race points lose unless a test says otherwise
    monkeypatch.setattr(D, "_race_wins", lambda *a, **k: False)
    seen = []

    def verdict(
        device,
        dtype,
        heads,
        head_dim,
        incumbent = None,
        incumbent_name = "native",
        timed = True,
    ):
        seen.append(
            {
                "heads": heads,
                "head_dim": head_dim,
                "name": incumbent_name,
                "timed": timed,
                "incumbent": incumbent,
            }
        )
        out = found(head_dim) if callable(found) else found
        return {"impl": impl, **(out or {"ok": True, "min_tokens": 0})}

    monkeypatch.setattr(I, "verdict", verdict)
    return seen


def test_route_reads_as_its_incumbent():
    route = _route(incumbent = AttentionBackendName._NATIVE_CUDNN)
    assert route == "_native_cudnn" and route.value == "_native_cudnn"
    assert AttentionBackendName(route) is AttentionBackendName._NATIVE_CUDNN
    assert str(getattr(route, "value", route)) == "_native_cudnn"
    assert I._sdpa_incumbent(route)[0] == "_native_cudnn"
    assert D._backend_name(None) == "native" and _route(incumbent = "sage") == "sage"
    assert (
        D.Int8Route(route, 0, torch.float16, 0, 64).incumbent is AttentionBackendName._NATIVE_CUDNN
    )


def test_route_survives_copies():
    route = _route(min_tokens = 2560, dtype = torch.float16, head_dim = 128)
    for clone in (copy.deepcopy(route), copy.copy(route), pickle.loads(pickle.dumps(route))):
        assert isinstance(clone, D.Int8Route) and clone == route
        assert (clone.min_tokens, clone.dtype, clone.head_dim, clone.index, clone.impl) == (
            2560,
            torch.float16,
            128,
            0,
            "cuda",
        )
        assert clone.incumbent is AttentionBackendName.NATIVE


@pytest.mark.parametrize("mode", [1, 2])
def test_route_copies_keep_the_sink_mode(mode):
    route = _route(min_tokens = 2560, dtype = torch.float16, head_dim = 128)
    route.sinks = mode
    for clone in (copy.deepcopy(route), copy.copy(route), pickle.loads(pickle.dumps(route))):
        assert clone.sinks == mode


def _call(route, *args, **kwargs):
    return D._reason(route, args, {"backend": route, **kwargs})


def test_clean_self_and_cross_attention_route(card):
    q, k, v = _qkv()
    assert _call(_route(), q, k, v) is None
    assert _call(_route(), q, k, v, attn_mask = None, dropout_p = 0.0, is_causal = False) is None
    assert _call(_route(), q, k, v, scale = 64**-0.5) is None
    q, k, v = _qkv(sq = 40, sk = 24)
    assert _call(_route(), q, k, v) is None


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"attn_mask": torch.ones(1, 1, 1, 32, dtype = torch.bool)}, "mask"),
        ({"is_causal": True}, "causal"),
        ({"dropout_p": 0.1}, "dropout"),
        ({"enable_gqa": True}, "gqa"),
        ({"scale": 0.5}, "scale"),
        ({"attention_kwargs": {"x": 1}}, "attention kwargs"),
        ({"parallel_config": object()}, "context parallel"),
        ({"return_lse": True}, "unknown arguments"),
    ],
)
def test_calls_the_kernel_cannot_take_keep_the_incumbent(card, kwargs, reason):
    q, k, v = _qkv()
    assert _call(_route(), q, k, v, **kwargs) == reason


def test_tensor_checks(card, monkeypatch):
    q, k, v = _qkv()
    assert _call(_route(dtype = torch.float16), q, k, v) == "dtype"
    assert _call(_route(head_dim = 128), q, k, v) == "shapes"
    assert _call(_route(min_tokens = 33), q, k, v) == "short"
    q2, k2, v2 = _qkv(sq = 4096, sk = 512)
    assert (
        _call(_route(min_tokens = 1024), q2, k2, v2) == "short"
    )  # short text keys of a cross-attention
    assert _call(_route(), q, k, v[:, :16]) == "not [B, S, H, D]"
    assert _call(_route(), q[0], k, v) == "not [B, S, H, D]"
    qg, kg, vg = _qkv(grad = True)
    assert _call(_route(), qg, kg, vg) == "needs gradients"
    with torch.no_grad():
        assert _call(_route(), qg, kg, vg) is None
    monkeypatch.setattr(D, "_on_card", lambda x, route: False)
    assert _call(_route(), q, k, v) == "device"


def test_real_device_check_on_cpu():
    q, k, v = _qkv()
    assert _call(_route(), q, k, v) == "device"


def test_wrapper_routes_and_passes_the_incumbent(card, monkeypatch):
    seen = []

    def original(*args, **kwargs):
        seen.append(kwargs.get("backend"))
        return I.native_attention(args[0], args[1], args[2])

    monkeypatch.setitem(D._STATE, "original", original)
    q, k, v = _qkv()
    route = _route(incumbent = AttentionBackendName._NATIVE_CUDNN)
    out = D.routed_dispatch_attention_fn(q, k, v, backend = route)
    assert card == [((1, 32, 2, 64), (1, 32, 2, 64))] and not seen
    assert torch.allclose(out.float(), I.native_attention(q, k, v).float() * 0.5, atol = 1e-2)
    mask = torch.ones(1, 1, 1, 32, dtype = torch.bool)
    D.routed_dispatch_attention_fn(q, k, v, attn_mask = mask, backend = route)
    # the incumbent gets its own backend, never the marker
    assert seen == [AttentionBackendName._NATIVE_CUDNN] and type(seen[0]) is AttentionBackendName
    D.routed_dispatch_attention_fn(q, k, v, backend = AttentionBackendName.NATIVE)
    assert seen[-1] is AttentionBackendName.NATIVE and len(card) == 1
    assert D.ROUTE_STATS == {"int8": 1, "mask": 1}


def test_wrapper_patches_diffusers_modules():
    from diffusers.models.transformers import transformer_wan

    original = D.original_dispatch()
    assert original is not None and not getattr(original, "_unsloth_int8_dispatch", False)
    assert D.install_dispatch_route() >= 2
    assert transformer_wan.dispatch_attention_fn is D.routed_dispatch_attention_fn
    assert attention_dispatch.dispatch_attention_fn is D.routed_dispatch_attention_fn
    assert D.original_dispatch() is original
    q, k, v = _qkv(dtype = torch.float32)
    ref = original(q, k, v, backend = AttentionBackendName.NATIVE)
    out = D.routed_dispatch_attention_fn(q, k, v, backend = AttentionBackendName.NATIVE)
    assert torch.equal(out, ref)


def _wan_dit():
    from diffusers import WanTransformer3DModel
    torch.manual_seed(0)
    return WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 64,
        in_channels = 4,
        out_channels = 4,
        text_dim = 32,
        freq_dim = 32,
        ffn_dim = 64,
        num_layers = 2,
        rope_max_seq_len = 32,
    ).to(torch.bfloat16)


def _wan_inputs(
    frames = 2,
    size = 8,
    text = 6,
):
    g = torch.Generator().manual_seed(1)
    return dict(
        hidden_states = torch.randn(1, 4, frames, size, size, generator = g).to(torch.bfloat16),
        timestep = torch.tensor([500]),
        encoder_hidden_states = torch.randn(1, text, 32, generator = g).to(torch.bfloat16),
        return_dict = False,
    )


class _Pipe:
    def __init__(self, transformer):
        self.transformer = transformer


_TARGET = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)


def test_wan_routes_self_and_cross_attention_unmasked(card, monkeypatch):
    _fake_cuda(monkeypatch)
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    dit = _wan_dit()
    dit.set_attention_backend("native")
    pipe = _Pipe(dit)
    assert D.install(pipe, _TARGET) == 4 and D.routed_count(pipe) == 4
    with torch.no_grad():
        dit(**_wan_inputs())
    # The 6 text tokens route too, because the forced route has no token floor.
    assert sorted(card) == sorted(
        [((1, 32, 2, 64), (1, 32, 2, 64))] * 2 + [((1, 32, 2, 64), (1, 6, 2, 64))] * 2
    )
    assert D.ROUTE_STATS == {"int8": 4}
    assert D.remove(pipe) == 4 and D.routed_count(pipe) == 0
    assert all(
        type(m.processor._attention_backend) is AttentionBackendName
        for m in D.routable_modules(dit)
    )


def test_speed_off_keeps_the_automatic_route_off(card, monkeypatch):
    dit = _wan_dit()
    dit.set_attention_backend("native")
    pipe = _Pipe(dit)
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0})
    assert D.install(pipe, _TARGET, speed_active = False) == 0 and not seen
    assert D.install(pipe, _TARGET, requested = I.BACKEND, speed_active = False) == 4
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    assert D.install(pipe, _TARGET, speed_active = False) == 4


def test_auto_leaves_a_two_expert_wan_alone_and_keeps_a_one_expert_wan(card, monkeypatch):
    pipe = _Pipe(_wan_dit())
    pipe.transformer_2 = _wan_dit()
    for dit in (pipe.transformer, pipe.transformer_2):
        dit.set_attention_backend("native")
    one = _Pipe(_wan_dit())
    one.transformer.set_attention_backend("native")
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0})
    assert D.install(pipe, _TARGET) == 0 and not seen
    assert D.routed_count(pipe) == 0
    assert D.install(pipe, _TARGET, requested = I.BACKEND) == 8
    assert D.install(pipe, _TARGET, policy = "on") == 8
    assert D.install(one, _TARGET) == 4
    assert "WanTransformer3DModel" in D.AUTO_SINGLE_EXPERT_ONLY
    assert D.two_expert_pipeline(pipe) and not D.two_expert_pipeline(one)


@pytest.mark.parametrize(
    "arch, platform, quantized, routed",
    [
        ("gfx1151", "linux", True, 8),
        ("gfx1151", "linux", False, 0),
        ("gfx1151", "win32", True, 0),
        ("gfx1201", "linux", True, 0),
    ],
)
def test_a_two_expert_wan_takes_it_on_ryzen_ai_max_with_quantized_weights(
    card, monkeypatch, arch, platform, quantized, routed
):
    pipe = _Pipe(_wan_dit())
    pipe.transformer_2 = _wan_dit()
    for dit in (pipe.transformer, pipe.transformer_2):
        dit.set_attention_backend("native")
        if quantized:
            linear = dit.blocks[0].ffn.net[2]
            linear.weight = torch.nn.Parameter(
                torch.zeros_like(linear.weight, dtype = torch.int8), requires_grad = False
            )
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0}, impl = "triton")
    _rocm_arch(monkeypatch, arch)
    monkeypatch.setattr(
        D, "ROCM_AUTO_DITS", {(arch, platform): frozenset({"WanTransformer3DModel"})}
    )
    monkeypatch.setattr(D.sys, "platform", platform)
    assert D.install(pipe, _TARGET) == routed
    assert D.routed_count(pipe) == routed
    pipe.transformer_2 = None
    D.remove(pipe)
    assert D.install(pipe, _TARGET) == 4


@pytest.mark.parametrize("second", [True, False])
@pytest.mark.parametrize("first", [True, False])
def test_every_decider_judges_each_of_two_experts_by_its_own_weights(
    card, monkeypatch, first, second
):
    from core.inference.video import _SecondDiTView

    def quantize(dit, on):
        linear = dit.blocks[0].ffn.net[2]
        dtype = torch.int8 if on else torch.bfloat16
        linear.weight = torch.nn.Parameter(linear.weight.detach().to(dtype), requires_grad = False)

    pipe = _Pipe(_wan_dit())
    pipe.transformer_2 = _wan_dit()
    ms = {4096: {"incumbent": 20.0, "int8": 9.0}}
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0, "ms": ms}, impl = "triton")
    _rocm_arch(monkeypatch, "gfx1151")
    monkeypatch.setattr(D.sys, "platform", "linux")
    judged = []
    monkeypatch.setattr(I, "install_int8_attention", lambda dit, **k: judged.append(dit) or 0)

    def check(wanted):
        dits = (pipe.transformer, pipe.transformer_2)
        for dit, on in zip(dits, wanted):
            dit.set_attention_backend("native")
            quantize(dit, on)
        for view, seen in ((pipe, wanted), (_SecondDiTView(pipe), wanted[1:])):
            assert D.settles_without_flash(view, _TARGET) == all(seen)
            judged.clear()
            I.install_auto(view, _TARGET)
            assert [d is view.transformer for d in judged] == [True] * seen[0]
            assert D.install(view, _TARGET) == 4 * sum(seen)
            routed = [D.routed_count(_Pipe(d)) for d in dits]
            assert routed == [4 * on for on in wanted]

    check((first, second))
    pipe.transformer_2 = _wan_dit()
    check((first, not second))


def test_the_unset_speed_rule_leaves_wan_as_on_base(card, monkeypatch):
    assert (
        D.SPEED_UNSET_DITS
        == {
            "Flux3Transformer2DModel",
            "QwenImage21Transformer2DModel",
            "ZImageTransformer2DModel",
        }
        and D.SPEED_UNSET_DITS <= D.AUTO_DITS
        and "WanTransformer3DModel" in D.AUTO_DITS
    )
    dit = _wan_dit()
    dit.set_attention_backend("native")
    pipe = _Pipe(dit)
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0})
    assert D.install(pipe, _TARGET, speed_unset_only = True) == 0 and not seen
    assert D.install(pipe, _TARGET, requested = I.BACKEND, speed_unset_only = True) == 4
    assert D.install(pipe, _TARGET) == 4


def test_wan_auto_race_floor_keeps_short_cross_attention(card, monkeypatch):
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0})
    monkeypatch.setattr(I, "RACE_TOKENS", (64, 16))
    monkeypatch.setattr(D, "MIN_TOKENS", 16)
    dit = _wan_dit()
    dit.set_attention_backend("native")
    pipe = _Pipe(dit)
    assert D.install(pipe, _TARGET) == 4
    assert all(s["timed"] and s["name"] == "dispatch:native" for s in seen)
    routes = {m.processor._attention_backend.min_tokens for m in D.routable_modules(dit)}
    assert routes == {16}
    with torch.no_grad():
        dit(**_wan_inputs())
    assert len(card) == 2 and D.ROUTE_STATS == {"int8": 2, "short": 2}


def test_race_incumbent_is_the_processor_backend(monkeypatch):
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": None})
    calls = []
    original = D.original_dispatch()

    def spy(*args, **kwargs):
        calls.append(kwargs.get("backend"))
        return original(*args, **kwargs)

    dit = _wan_dit()
    dit.set_attention_backend("native")
    D.install_dispatch_route()
    monkeypatch.setitem(D._STATE, "original", spy)
    monkeypatch.setattr(D, "long_verdict", lambda *a, **k: None)
    assert D.install(_Pipe(dit), _TARGET) == 0
    q, k, v = _qkv(dtype = torch.float32)
    seen[0]["incumbent"](q, k, v)
    assert calls == [AttentionBackendName.NATIVE]


def _selection(
    monkeypatch,
    primary = 0,
    secondaries = (1,),
):
    from core.inference import diffusion_multigpu as mg
    monkeypatch.setattr(
        mg,
        "current_selection",
        lambda: mg.MultiGpuSelection(primary = primary, secondaries = tuple(secondaries)),
    )


def test_gate_and_race_run_per_card_of_a_multi_gpu_load(monkeypatch):
    seen = _fake_cuda(
        monkeypatch,
        found = lambda head_dim: {"ok": True, "min_tokens": 2560},
    )
    _selection(monkeypatch, secondaries = (1, 2))
    monkeypatch.setattr(D, "MIN_TOKENS", 1024)
    floors = {
        "cuda:0": {"ok": True, "min_tokens": 2560},
        "cuda:1": {"ok": True, "min_tokens": 0},
        "cuda:2": {"ok": False, "min_tokens": None},
    }
    devices = []

    def verdict(
        device,
        dtype,
        heads,
        head_dim,
        incumbent = None,
        incumbent_name = "native",
        timed = True,
    ):
        devices.append(str(device))
        return {"impl": "cuda", **floors[str(device)]}

    monkeypatch.setattr(I, "verdict", verdict)
    pipe = _Pipe(_wan_dit())
    assert D.install(pipe, _TARGET) == 4 and not seen
    assert sorted(set(devices)) == ["cuda:0", "cuda:1", "cuda:2"]
    routes = [m.processor._attention_backend for m in D.routable_modules(pipe.transformer)]
    # Card 0 lost the 2048 point, so its floor is between 2048 and 4096; card 1 gets MIN_TOKENS.
    assert all(r.cards == {0: 3072, 1: 1024} and r.index == 0 for r in routes)
    assert routes[0].min_tokens == 1024
    assert copy.deepcopy(routes[0]).cards == routes[0].cards
    _selection(monkeypatch, primary = 3)
    devices.clear()
    D.install(pipe, _TARGET)
    assert set(devices) == {"cuda:0"}


def test_route_cards_decide_the_device():
    route = D.Int8Route(
        AttentionBackendName.NATIVE, 0, torch.bfloat16, 0, 64, "cuda", cards = {0: 0, 1: 4096}
    )
    on = lambda index: types.SimpleNamespace(is_cuda = True, device = torch.device("cuda", index))
    assert D._on_card(on(0), route) and D._on_card(on(1), route) and not D._on_card(on(2), route)
    assert not D._on_card(types.SimpleNamespace(is_cuda = False, device = torch.device("cpu")), route)
    assert route.min_tokens == 0 and route.cards[1] == 4096


def test_long_race_routes_long_calls_only(card, monkeypatch):
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": None})
    asked = []
    monkeypatch.setattr(D, "long_verdict", lambda *a, **k: asked.append(a[2:5]) or 24)
    dit = _wan_dit()
    dit.set_attention_backend("native")
    pipe = _Pipe(dit)
    assert D.install(pipe, _TARGET) == 4 and asked
    assert {m.processor._attention_backend.min_tokens for m in D.routable_modules(dit)} == {24}
    with torch.no_grad():
        dit(**_wan_inputs())
    assert D.ROUTE_STATS == {"int8": 2, "short": 2}
    asked.clear()
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    assert D.install(pipe, _TARGET) == 4 and not asked


def test_floors_from_the_race_points(monkeypatch):
    _fake_cuda(monkeypatch)
    monkeypatch.setattr(D, "MIN_TOKENS", 1024)
    wins = {}
    monkeypatch.setattr(D, "_race_wins", lambda *a, **k: wins.get(a[-1], False))

    def floor(found, forced = False):
        monkeypatch.setattr(I, "verdict", lambda *a, **k: {"impl": "cuda", **found})
        return D._card_floor("cuda:0", torch.bfloat16, 2, 64, None, "x", forced, forced)[1]

    assert floor({"ok": True, "min_tokens": 0}) == 1024
    assert floor({"ok": True, "min_tokens": 0}, forced = True) == 1024
    assert floor({"ok": True, "min_tokens": 2560}) == 3072
    wins[D.MID_RACE_TOKENS] = True
    assert floor({"ok": True, "min_tokens": 2560}) == 1536
    assert floor({"ok": True, "min_tokens": None}) is None
    wins[D.LONG_RACE_TOKENS[0]] = True
    assert (
        floor({"ok": True, "min_tokens": None})
        == (D.LONG_RACE_TOKENS[0] + D.LONG_RACE_TOKENS[1]) // 2
    )
    assert floor({"ok": False, "min_tokens": None}, forced = True) is None


def test_eager_decisions_are_cached_per_signature(card, monkeypatch):
    calls = []
    real = D._reason
    monkeypatch.setattr(D, "_reason", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setitem(D._STATE, "original", lambda *a, **k: I.native_attention(a[0], a[1], a[2]))
    route = _route()
    q, k, v = _qkv()
    for _ in range(3):
        D.routed_dispatch_attention_fn(q, k, v, backend = route)
    assert len(calls) == 1 and len(card) == 3
    mask = torch.ones(1, 1, 1, 32, dtype = torch.bool)
    D.routed_dispatch_attention_fn(q, k, v, attn_mask = mask, backend = route)
    D.routed_dispatch_attention_fn(q[:, :16], k, v, backend = route)
    qg = q.clone().requires_grad_(True)
    D.routed_dispatch_attention_fn(qg, k, v, backend = route)
    with torch.no_grad():
        D.routed_dispatch_attention_fn(qg, k, v, backend = route)
    assert len(calls) == 5 and D.ROUTE_STATS == {"int8": 5, "mask": 1, "needs gradients": 1}
    # a new route (a reinstall) decides afresh
    D.routed_dispatch_attention_fn(q, k, v, backend = _route(min_tokens = 64))
    assert len(calls) == 6 and D.ROUTE_STATS["short"] == 1


def test_long_verdict_thresholds(monkeypatch):
    times = {}

    def race_ms(fns, burst = True):
        return dict(times[current[0]])

    current = [None]

    def probe(
        device,
        dtype,
        tokens,
        heads,
        head_dim,
        seed = 0,
    ):
        current[0] = tokens
        return (None, None, None)

    monkeypatch.setattr(I, "_race_ms", race_ms)
    monkeypatch.setattr(I, "probe_inputs", probe)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    large, small = D.LONG_RACE_TOKENS
    cases = [
        ({large: (10.0, 9.0), small: (5.0, 4.0)}, (small + I.RACE_TOKENS[0]) // 2),
        ({large: (10.0, 9.0), small: (5.0, 4.95)}, (large + small) // 2),
        ({large: (10.0, 9.9), small: (5.0, 4.0)}, None),
    ]
    for n, (rows, want) in enumerate(cases):
        times.clear()
        times.update({t: {"incumbent": a, "int8": b} for t, (a, b) in rows.items()})
        assert D.long_verdict("cuda:0", torch.bfloat16, 2, 64, None, f"case{n}") == want
    times.clear()
    assert D.long_verdict("cuda:0", torch.bfloat16, 2, 64, None, "case0") == cases[0][1]


def test_extra_races_time_on_the_probed_card(monkeypatch):
    current = [None]
    seen = []

    @contextlib.contextmanager
    def device_ctx(device):
        prev, current[0] = current[0], device
        try:
            yield
        finally:
            current[0] = prev

    def race_ms(fns, burst = True):
        seen.append(current[0])
        return {"incumbent": 10.0, "int8": 5.0}

    monkeypatch.setattr(I, "_race_ms", race_ms)
    monkeypatch.setattr(I, "probe_inputs", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", device_ctx)
    assert D._race_wins("cuda:1", torch.bfloat16, 2, 64, None, "probe_device", 4096)
    assert seen == ["cuda:1"]


def test_masked_processors_keep_the_incumbent(card, monkeypatch):
    from diffusers.models.attention_processor import Attention
    from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor

    _fake_cuda(monkeypatch)
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    attn = Attention(
        query_dim = 128,
        dim_head = 64,
        heads = 2,
        qk_norm = "rms_norm",
        eps = 1e-5,
        bias = False,
        out_bias = False,
        processor = ZSingleStreamAttnProcessor(),
    ).to(torch.bfloat16)
    dit = torch.nn.Module()
    dit.attention = attn
    D.install(_Pipe(dit), _TARGET)
    assert isinstance(attn.processor._attention_backend, D.Int8Route)
    x = torch.randn(2, 12, 128).to(torch.bfloat16)
    mask = torch.ones(2, 12, dtype = torch.bool)
    mask[1, 9:] = False
    with torch.no_grad():
        attn(x, attention_mask = mask)
        attn(x)
    assert D.ROUTE_STATS == {"mask": 1, "int8": 1} and len(card) == 1


def test_ltx2_text_cross_attention_masked(card, monkeypatch):
    ltx2 = pytest.importorskip("diffusers.models.transformers.transformer_ltx2")
    _fake_cuda(monkeypatch)
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    attn = ltx2.LTX2Attention(query_dim = 128, heads = 2, kv_heads = 2, dim_head = 64).to(torch.bfloat16)
    dit = torch.nn.Module()
    dit.attn = attn
    assert D.install(_Pipe(dit), _TARGET) == 1
    x = torch.randn(1, 16, 128).to(torch.bfloat16)
    text = torch.randn(1, 8, 128).to(torch.bfloat16)
    bias = torch.zeros(1, 1, 8).to(torch.bfloat16)
    bias[..., 6:] = -10000.0
    with torch.no_grad():
        attn(x)
        attn(x, encoder_hidden_states = text, attention_mask = bias)
    assert D.ROUTE_STATS == {"int8": 1, "mask": 1}


def test_strided_and_non_dispatch_processors_are_left_alone(monkeypatch):
    _fake_cuda(monkeypatch)
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")

    class Strided:
        _unsloth_int8 = False
        _attention_backend = None
        _parallel_config = None

        def __call__(self, attn, x):
            from diffusers.models.attention_dispatch import dispatch_attention_fn
            return dispatch_attention_fn(x, x, x)

    class Plain:
        _attention_backend = None
        _parallel_config = None

        def __call__(self, attn, x):
            return F.scaled_dot_product_attention(x, x, x)

    class Parallel:
        _attention_backend = None
        _parallel_config = None

        def __call__(self, attn, x):
            from diffusers.models.attention_dispatch import dispatch_attention_fn
            return dispatch_attention_fn(x, x, x)

    dit = torch.nn.Module()
    for name, proc in (("a", Strided()), ("b", Plain()), ("c", Parallel())):
        m = torch.nn.Module()
        m.heads = 2
        m.head_dim = 64
        m.processor = proc
        setattr(dit, name, m)
    dit.c.processor._parallel_config = object()
    assert D.routable_modules(dit) == []
    dit.c.processor._parallel_config = None
    assert D.routable_modules(dit) == [dit.c]


def test_kill_switches_and_off_card(monkeypatch):
    dit = _wan_dit()
    pipe = _Pipe(dit)
    assert D.install(pipe, types.SimpleNamespace(device = "cpu", dtype = torch.bfloat16)) == 0
    seen = _fake_cuda(monkeypatch)
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "0")
    assert D.install(pipe, _TARGET, requested = "unsloth_int8") == 0
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    monkeypatch.setenv(D.DISPATCH_ENV, "0")
    assert D.install(pipe, _TARGET) == 0 and not seen
    monkeypatch.delenv(D.DISPATCH_ENV)
    assert D.install(pipe, _TARGET) == 4
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "0")
    assert D.install(pipe, _TARGET) == 0 and D.routed_count(pipe) == 0


def test_auto_only_races_listed_families(monkeypatch):
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0})
    dit = _wan_dit()
    pipe = _Pipe(dit)
    monkeypatch.setattr(D, "AUTO_DITS", frozenset())
    assert D.install(pipe, _TARGET) == 0 and not seen
    assert D.install(pipe, _TARGET, requested = "unsloth_int8") == 4
    assert seen and not any(s["timed"] for s in seen)
    routes = {m.processor._attention_backend.min_tokens for m in D.routable_modules(dit)}
    assert routes == {0}


def test_gate_failure_keeps_native_even_when_forced(monkeypatch):
    _fake_cuda(monkeypatch, found = {"ok": False, "min_tokens": None})
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    pipe = _Pipe(_wan_dit())
    assert D.install(pipe, _TARGET) == 0 and D.routed_count(pipe) == 0


def test_no_kernel_for_the_card(monkeypatch):
    seen = _fake_cuda(monkeypatch, impl = None)
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    assert D.install(_Pipe(_wan_dit()), _TARGET) == 0 and not seen


def test_triton_stand_in_races_even_by_name(monkeypatch):
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 2560}, impl = "triton")
    pipe = _Pipe(_wan_dit())
    assert D.install(pipe, _TARGET, requested = "unsloth_int8") == 4
    assert [s["timed"] for s in seen[:2]] == [False, True]
    assert {
        m.processor._attention_backend.min_tokens for m in D.routable_modules(pipe.transformer)
    } == {3072}


def _rocm_arch(monkeypatch, arch):
    from core.inference import rocm_bf16
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *a, **k: types.SimpleNamespace(gcnArchName = arch)
    )


def _rocm_table(
    monkeypatch,
    *dits,
    platform = None,
):
    import sys
    monkeypatch.setattr(
        D, "ROCM_AUTO_DITS", {("gfx1151", platform or sys.platform): frozenset(dits)}
    )


def test_rocm_auto_races_a_listed_dit_on_its_arch_and_os(monkeypatch):
    pipe = _Pipe(
        _wan_dit()
    )  # built before the card is faked (diffusers' lazy imports probe Triton)
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0}, impl = "triton")
    monkeypatch.setattr(D, "MIN_TOKENS", 1024)
    _rocm_arch(monkeypatch, "gfx1151:sramecc-:xnack-")
    _rocm_table(monkeypatch, "WanTransformer3DModel")
    assert D.install(pipe, _TARGET) == 4
    assert seen and all(s["timed"] for s in seen)
    assert {
        m.processor._attention_backend.min_tokens for m in D.routable_modules(pipe.transformer)
    } == {1024}


def test_rocm_auto_stays_off_elsewhere(monkeypatch):
    pipes = [_Pipe(_wan_dit()) for _ in range(7)]
    seen = _fake_cuda(monkeypatch, impl = "triton")
    _rocm_table(monkeypatch, "WanTransformer3DModel")
    for arch, pipe in zip(("gfx1100", "gfx942:sramecc+:xnack-", ""), pipes):
        _rocm_arch(monkeypatch, arch)
        assert D.install(pipe, _TARGET) == 0 and not seen, arch
    _rocm_arch(monkeypatch, "gfx1151")
    _rocm_table(monkeypatch, "QwenImage21Transformer2DModel")
    assert D.install(pipes[3], _TARGET) == 0 and not seen
    _rocm_table(monkeypatch, "WanTransformer3DModel", platform = "another-os")
    assert D.install(pipes[4], _TARGET) == 0 and not seen
    _rocm_table(monkeypatch, "WanTransformer3DModel")
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": None}, impl = "triton")
    _rocm_arch(monkeypatch, "gfx1151")
    monkeypatch.setattr(D, "long_verdict", lambda *a, **k: None)
    assert D.install(pipes[5], _TARGET) == 0
    _rocm_arch(monkeypatch, "gfx1100")
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    assert D.install(pipes[6], _TARGET) == 4


def test_rocm_auto_checks_each_card_of_a_mixed_load(monkeypatch):
    import sys

    pipes = [_Pipe(_wan_dit()) for _ in range(2)]
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0}, impl = "triton")
    _selection(monkeypatch, secondaries = (1,))
    from core.inference import rocm_bf16

    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: True)
    archs = {0: "gfx1151", 1: "gfx1201"}
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index = 0, *a, **k: types.SimpleNamespace(gcnArchName = archs[int(index)]),
    )
    devices = []

    def verdict(
        device,
        dtype,
        heads,
        head_dim,
        incumbent = None,
        incumbent_name = "native",
        timed = True,
    ):
        devices.append(str(device))
        return {"impl": "triton", "ok": True, "min_tokens": 0}

    monkeypatch.setattr(I, "verdict", verdict)
    wan = frozenset({"WanTransformer3DModel"})
    monkeypatch.setattr(D, "ROCM_AUTO_DITS", {("gfx1151", sys.platform): wan})
    assert D.install(pipes[0], _TARGET) == 4
    assert set(devices) == {"cuda:0"}
    assert {
        tuple(m.processor._attention_backend.cards)
        for m in D.routable_modules(pipes[0].transformer)
    } == {(0,)}
    devices.clear()
    monkeypatch.setattr(
        D, "ROCM_AUTO_DITS", {("gfx1151", sys.platform): wan, ("gfx1201", sys.platform): wan}
    )
    assert D.install(pipes[1], _TARGET) == 4
    assert set(devices) == {"cuda:0", "cuda:1"}


@pytest.mark.parametrize(
    "name, routes",
    [
        ("Flux3Transformer2DModel", True),
        ("Krea2Transformer2DModel", True),
        ("ZImageTransformer2DModel", True),
        ("WanTransformer3DModel", False),
    ],
)
def test_rocm_shipped_table_routes_on_r9700(monkeypatch, name, routes):
    from diffusers import WanTransformer3DModel

    dits = [_wan_dit(), _wan_dit(), _wan_dit()]
    for dit in dits:
        dit.__class__ = type(name, (WanTransformer3DModel,), {})
    seen = _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0}, impl = "triton")
    _rocm_arch(monkeypatch, "gfx1201")
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D.install(_Pipe(dits[0]), _TARGET) == (4 if routes else 0)
    assert bool(seen) == routes and all(s["timed"] for s in seen)
    seen.clear()
    monkeypatch.setattr(D.sys, "platform", "win32")
    assert D.install(_Pipe(dits[1]), _TARGET) == (4 if routes else 0)
    seen.clear()
    monkeypatch.setenv(D.ROCM_WINDOWS_CARDS_ENV, "0")
    assert D.install(_Pipe(dits[2]), _TARGET) == 0 and not seen


@pytest.mark.parametrize("arch, dense", [("gfx1151", 0), ("gfx1201", 4)])
def test_krea2_with_16_bit_weights_takes_the_kernel_only_where_that_was_measured(
    monkeypatch, arch, dense
):
    from diffusers import WanTransformer3DModel

    dits = [_wan_dit(), _wan_dit()]
    for dit in dits:
        dit.__class__ = type("Krea2Transformer2DModel", (WanTransformer3DModel,), {})
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0}, impl = "triton")
    _rocm_arch(monkeypatch, arch)
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D.install(_Pipe(dits[0]), _TARGET) == dense
    monkeypatch.setattr(D, "quantized_weights", lambda dit: True)
    assert D.install(_Pipe(dits[1]), _TARGET) == 4


@pytest.mark.parametrize(
    "arch, weights, routed",
    [
        ("gfx1200", "int8", 4),
        ("gfx1200", "native_int8", 4),
        ("gfx1200", "bf16", 0),
        ("gfx1200", "gguf", 0),
        ("gfx1201", "bf16", 4),
        ("gfx1201", "gguf", 4),
    ],
)
def test_z_image_on_the_rx_9060_xt_takes_the_kernel_with_int8_weights_only(
    monkeypatch, arch, weights, routed
):
    from core.inference.diffusion_native_quant import NATIVE_INT8, apply_native_weight_quant
    from diffusers import WanTransformer3DModel

    dit = _wan_dit()
    dit.__class__ = type("ZImageTransformer2DModel", (WanTransformer3DModel,), {})
    linear = dit.blocks[0].ffn.net[2]
    if weights == "int8":
        linear.weight = torch.nn.Parameter(
            torch.zeros_like(linear.weight, dtype = torch.int8), requires_grad = False
        )
    elif weights == "native_int8":
        assert apply_native_weight_quant(
            dit, NATIVE_INT8, filter_fn = lambda m, n: m is linear, act_int8 = False
        )
    elif weights == "gguf":
        gguf = pytest.importorskip("gguf")
        from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter

        dit.blocks[0].ffn.net[2] = linear = GGUFLinear(32, 4)
        linear.weight = GGUFParameter(
            torch.zeros(4, 34, dtype = torch.uint8), quant_type = gguf.GGMLQuantizationType.Q8_0
        )
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 0}, impl = "triton")
    _rocm_arch(monkeypatch, arch)
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D.install(_Pipe(dit), _TARGET) == routed


def test_a_clear_int8_win_settles_the_load_without_flash(monkeypatch):
    pipe = _Pipe(_wan_dit())

    def ms(int8):
        return {"ok": True, "min_tokens": 1024, "ms": {4096: {"incumbent": 20.0, "int8": int8}}}

    seen = _fake_cuda(monkeypatch, found = ms(9.0), impl = "triton")
    _rocm_arch(monkeypatch, "gfx1151")
    _rocm_table(monkeypatch, "WanTransformer3DModel")
    assert D.settles_without_flash(pipe, _TARGET)
    settled = {(s["heads"], s["head_dim"], s["name"], s["timed"]) for s in seen}
    seen.clear()
    assert D.install(pipe, _TARGET) == 4
    assert {(s["heads"], s["head_dim"], s["name"], s["timed"]) for s in seen} == settled
    D.remove(pipe)
    for off in ({"policy": I.Int8Policy(request = "off")}, {"speed_active": False}):
        assert not D.settles_without_flash(pipe, _TARGET, **off), off
    _rocm_arch(monkeypatch, "gfx1201")
    assert not D.settles_without_flash(pipe, _TARGET)
    _rocm_arch(monkeypatch, "gfx1151")
    for found in (ms(12.5), {**ms(9.0), "ok": False}, {"ok": True, "min_tokens": 0}):
        _fake_cuda(monkeypatch, found = found, impl = "triton")
        _rocm_arch(monkeypatch, "gfx1151")
        assert not D.settles_without_flash(pipe, _TARGET), found
    _fake_cuda(monkeypatch, found = ms(9.0), impl = "triton")
    _rocm_arch(monkeypatch, "gfx1151")
    _rocm_table(monkeypatch, "QwenImage21Transformer2DModel")
    assert not D.settles_without_flash(pipe, _TARGET)


def test_rocm_auto_table_is_the_measured_one():
    assert D.ROCM_AUTO_DITS == {
        ("gfx1100", "linux"): {"QwenImage21Transformer2DModel", "Flux3Transformer2DModel"},
        ("gfx1200", "linux"): {
            "QwenImage21Transformer2DModel",
            "Flux3Transformer2DModel",
            "ZImageTransformer2DModel",
        },
        ("gfx1151", "linux"): {
            "Krea2Transformer2DModel",
            "MOSSImageTransformer",
            "QwenImage21Transformer2DModel",
            "WanTransformer3DModel",
        },
        ("gfx1151", "win32"): {"MOSSImageTransformer", "QwenImage21Transformer2DModel"},
        ("gfx1201", "linux"): {
            "QwenImage21Transformer2DModel",
            "Flux3Transformer2DModel",
            "Krea2Transformer2DModel",
            "ZImageTransformer2DModel",
        },
    }


def test_install_never_raises(monkeypatch):
    _fake_cuda(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(I, "verdict", boom)
    pipe = _Pipe(_wan_dit())
    assert D.install(pipe, _TARGET) == 0 and D.routed_count(pipe) == 0


def test_status_reports_routes(card, monkeypatch):
    _fake_cuda(monkeypatch, found = {"ok": True, "min_tokens": 2560})
    pipe = _Pipe(_wan_dit())
    D.install(pipe, _TARGET)
    found = D.status(pipe)
    assert found["modules"] == 4 and found["enabled"]
    assert list(found["routes"].values()) == [4]


def test_apply_attention_backend_installs_the_route(monkeypatch):
    from core.inference import diffusion_attention as A

    monkeypatch.setattr(A, "_apply_attention_backend", lambda *a, **k: "_native_cudnn")
    monkeypatch.setattr(I, "install_requested", lambda *a, **k: 0)
    got = []
    monkeypatch.setattr(
        D,
        "install",
        lambda pipe, target, requested = None, logger = None, **_: got.append(requested) or 3,
    )
    assert (
        A.apply_attention_backend(object(), "_native_cudnn", target = _TARGET, requested = "auto")
        == I.BACKEND
    )
    monkeypatch.setattr(D, "install", lambda *a, **k: 0)
    assert A.apply_attention_backend(object(), "_native_cudnn", target = _TARGET) == "_native_cudnn"
    assert got == ["auto"]
    monkeypatch.setattr(D, "install", lambda *a, **k: pytest.fail("probed without a target"))
    assert A.apply_attention_backend(object(), None) == "_native_cudnn"


def test_video_load_passes_the_request():
    import inspect

    from core.inference import video

    source = inspect.getsource(video)
    assert "requested = attention_backend," in source


def test_compiled_wan_block_has_no_graph_break(card):
    dit = _wan_dit()
    dit.set_attention_backend("native")
    assert D.install_dispatch_route()
    for m in D.routable_modules(dit):
        m.processor._attention_backend = _route()
    block = dit.blocks[0]
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 32, 128, generator = g).to(torch.bfloat16)
    text = torch.randn(1, 6, 128, generator = g).to(torch.bfloat16)
    temb = torch.randn(1, 6, 128, generator = g).to(torch.bfloat16)
    rope = dit.rope(torch.zeros(1, 4, 2, 8, 8))
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    with torch.no_grad():
        eager = block(x, text, temb, rope)
        n_eager = len(card)
        compiled = torch.compile(block, backend = backend, fullgraph = True)
        out = compiled(x, text, temb, rope)
    assert len(graphs) == 1
    op = torch.ops.unsloth_studio.int8_attention_nhd
    ops = [n.target for n in graphs[0].graph.nodes if n.op == "call_function"]
    assert sum(1 for t in ops if t is op or t is op.default) == 2
    assert len(card) == 2 * n_eager and torch.allclose(out.float(), eager.float(), atol = 1e-2)
    torch._dynamo.reset()


def test_compiled_masked_call_stays_in_graph(card, monkeypatch):
    seen = []

    def original(*args, **kwargs):
        seen.append(kwargs.get("backend"))
        return F.scaled_dot_product_attention(
            args[0].transpose(1, 2),
            args[1].transpose(1, 2),
            args[2].transpose(1, 2),
            attn_mask = kwargs.get("attn_mask"),
        ).transpose(1, 2)

    monkeypatch.setitem(D._STATE, "original", original)
    route = _route(min_tokens = 16)

    def fn(q, k, v, mask):
        a = D.routed_dispatch_attention_fn(q, k, v, attn_mask = mask, backend = route)
        b = D.routed_dispatch_attention_fn(q, k, v, backend = route)
        return a + b

    q, k, v = _qkv()
    mask = torch.ones(1, 1, 1, 32, dtype = torch.bool)
    torch._dynamo.reset()
    with torch.no_grad():
        explain = torch._dynamo.explain(fn)(q, k, v, mask)
    assert explain.graph_break_count == 0 and explain.graph_count == 1
    torch._dynamo.reset()


def _card_dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16


needs_kernel = pytest.mark.skipif(
    not torch.cuda.is_available()
    or I.implementation(torch.cuda.current_device(), 64) is None
    or I.implementation(torch.cuda.current_device(), 128) is None,
    reason = "needs a CUDA card with an INT8 attention kernel",
)


@pytest.mark.gpu
@needs_kernel
def test_cuda_wan_dit_routes_and_matches(monkeypatch):
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    monkeypatch.setattr(D, "MIN_TOKENS", 1024)
    dtype = _card_dtype()
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    dit = WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 4,
        attention_head_dim = 128,
        in_channels = 16,
        out_channels = 16,
        text_dim = 64,
        freq_dim = 64,
        ffn_dim = 256,
        num_layers = 2,
        rope_max_seq_len = 64,
    ).to("cuda", dtype)
    dit.set_attention_backend("native")
    g = torch.Generator().manual_seed(3)
    kwargs = dict(
        hidden_states = torch.randn(1, 16, 4, 48, 48, generator = g).to("cuda", dtype),
        timestep = torch.tensor([500], device = "cuda"),
        encoder_hidden_states = torch.randn(1, 64, 64, generator = g).to("cuda", dtype),
        return_dict = False,
    )
    with torch.no_grad():
        ref = dit(**kwargs)[0].float()
        target = types.SimpleNamespace(device = "cuda", dtype = dtype)
        assert D.install(_Pipe(dit), target) == 4
        before = I.STATS["int8"]
        got = dit(**kwargs)[0].float()
        # Only the 2 self-attention calls count; the text cross-attention stays under the floor.
        assert I.STATS["int8"] - before == 2
        D.remove(_Pipe(dit))
    rel = float((got - ref).norm() / ref.norm())
    cos = float(F.cosine_similarity(got.flatten(), ref.flatten(), dim = 0))
    assert rel < 0.05 and cos > 0.998, (rel, cos)


two_kernel_cards = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or any(I.implementation(i, 128) is None for i in range(2)),
    reason = "needs two CUDA cards with an INT8 attention kernel",
)


@pytest.mark.gpu
@two_kernel_cards
def test_cuda_route_engages_on_both_cards(monkeypatch):
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    monkeypatch.setattr(D, "MIN_TOKENS", 1024)
    _selection(monkeypatch, primary = 0, secondaries = (1,))
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0) >= (8, 0) else torch.float16
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    dit = WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 4,
        attention_head_dim = 128,
        in_channels = 16,
        out_channels = 16,
        text_dim = 64,
        freq_dim = 64,
        ffn_dim = 256,
        num_layers = 1,
        rope_max_seq_len = 64,
    ).to(dtype)
    dit.set_attention_backend("native")
    target = types.SimpleNamespace(device = "cuda:0", dtype = dtype)
    assert D.install(_Pipe(dit), target) == 2
    route = dit.blocks[0].attn1.processor._attention_backend
    assert route.cards == {0: 1024, 1: 1024}
    assert {k for k in I._VERIFIED if k[1] == 128 and k[2] == str(dtype)} >= {
        (0, 128, str(dtype), route.impl),
        (1, 128, str(dtype), route.impl),
    }
    for card in (0, 1):
        q, k, v = (
            torch.randn(1, 2048, 4, 128, device = f"cuda:{card}", dtype = dtype) for _ in range(3)
        )
        before = I.STATS["int8"]
        with torch.no_grad():
            out = D.routed_dispatch_attention_fn(q, k, v, backend = route)
        assert I.STATS["int8"] == before + 1 and out.device == q.device
        assert I.accuracy(out, I.reference_attention(q, k, v))["cos"] > 0.999
    q = torch.randn(1, 2048, 4, 128, device = "cuda:0", dtype = dtype)
    k = q.to("cuda:1")
    before = I.STATS["int8"]
    with pytest.raises(Exception) as stock:
        D.original_dispatch()(q, k, k, backend = AttentionBackendName.NATIVE)
    with pytest.raises(type(stock.value)):
        D.routed_dispatch_attention_fn(q, k, k, backend = route)
    assert I.STATS["int8"] == before


@pytest.mark.gpu
@needs_kernel
def test_cuda_compiled_and_graphed_dispatch_call(monkeypatch):
    dtype = _card_dtype()
    I.int8_attention_op()
    index = torch.cuda.current_device()
    found = I.verdict(torch.device("cuda", index), dtype, 4, 128, None, "native", timed = False)
    assert found["ok"]
    D.install_dispatch_route()
    route = D.Int8Route(AttentionBackendName.NATIVE, 0, dtype, index, 128, found["impl"])
    q, k, v = (torch.randn(1, 2048, 4, 128, device = "cuda", dtype = dtype) for _ in range(3))

    def fn(q, k, v):
        return D.routed_dispatch_attention_fn(q, k, v, backend = route)

    torch._dynamo.reset()
    with torch.no_grad():
        ref = I.reference_attention(q, k, v)
        compiled = torch.compile(fn, fullgraph = True)
        out = compiled(q, k, v)
        assert I.accuracy(out, ref)["cos"] > 0.999
        static = [x.clone() for x in (q, k, v)]
        fn(*static)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = fn(*static)
        for x, y in zip(static, (k, q, v)):
            x.copy_(y)
        graph.replay()
        torch.cuda.synchronize()
        assert I.accuracy(captured, I.reference_attention(k, q, v))["cos"] > 0.999
    torch._dynamo.reset()


def test_auto_list_matches_the_measured_families():
    assert D.AUTO_DITS == {
        "Flux3Transformer2DModel",
        "Krea2Transformer2DModel",
        "MOSSImageTransformer",
        "HunyuanVideo15Transformer3DModel",
        "QwenImage21Transformer2DModel",
        "WanTransformer3DModel",
        "ZImageTransformer2DModel",
    }
    assert D.AUTO_CUDA_ONLY <= D.AUTO_DITS
