# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio's INT8 attention on ROCm: the Triton form of the kernel (``diffusion_int8_attention_triton``).

CPU: routing by gfx arch (only measured arches engage; NVIDIA keeps its capability table), the dispatch to the Triton
kernel, and the kernel's numerics under the Triton interpreter. ROCm GPU: the kernel against fp64 attention (also
with sharp scores), the quantisers' rounding, engagement through the registered op and the kill switch."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from core.inference import diffusion_int8_attention as I

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _rocm_config(head_dim: int = 128):
    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        return None
    try:
        return I.device_config(torch.cuda.current_device(), head_dim)
    except Exception:  # noqa: BLE001
        return None


def _triton_ok() -> bool:
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


needs_rocm_kernel = pytest.mark.skipif(
    _rocm_config() is None or not _triton_ok(),
    reason = "needs a ROCm card with an INT8 attention config and Triton",
)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(I.INT8_ATTENTION_ENV, raising = False)
    monkeypatch.delenv(I.IMPL_ENV, raising = False)
    stats = dict(I.STATS)
    yield
    I.STATS.update(stats)


def _fake_rocm(
    monkeypatch,
    arch = "gfx1151:sramecc-:xnack-",
    found = None,
):
    from core.inference import rocm_bf16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (11, 5))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *a, **k: types.SimpleNamespace(gcnArchName = arch)
    )
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: True)
    monkeypatch.setattr(I, "int8_attention_op", lambda: None)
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
        seen.append((heads, head_dim, incumbent_name, timed))
        return found(head_dim) if callable(found) else found

    monkeypatch.setattr(I, "verdict", verdict)
    return seen


class _Proc:
    _unsloth_int8 = False


class _Attention(torch.nn.Module):
    def __init__(self, heads, head_dim):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.processor = _Proc()


def _fake_dit(head_dims = (128, 128, 64, 96)):
    dit = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList([_Attention(2, d) for d in head_dims])
    return dit


def test_rocm_config_is_keyed_by_measured_gfx_arch(monkeypatch):
    _fake_rocm(monkeypatch)
    assert I.device_config(0, 128) == I.ROCM_KERNEL_CONFIGS["gfx1151"][128]
    assert I.device_config(0, 64) == I.ROCM_KERNEL_CONFIGS["gfx1151"][64]
    assert I.device_config(0, 96) is None
    for arch in ("gfx1101", "gfx1150", "gfx942:sramecc+:xnack-", "gfx950", ""):
        _fake_rocm(monkeypatch, arch = arch)
        assert I.device_config(0, 128) is None, arch
    assert (11, 5) not in I.KERNEL_CONFIGS
    for config in I.ROCM_KERNEL_CONFIGS.values():
        assert set(config) <= set(I.HEAD_DIMS)
        assert all(
            c["pv"] in ("int8", "half", "half_strided", "half_t", "int8_t", "f16_t")
            and c.get("kscale", "key") in ("key", "tile")
            for c in config.values()
        )


def test_gfx1201_runs_the_short_gfx1151_kernel_at_head_dim_128_only(monkeypatch):
    """R9700 at the Qwen-Image-2.1 1024^2 joint length (4160 / 4301 tokens, 32 heads): the gfx1151 short config was
    within 1% of the sweep's best, 2.68 ms per call vs 5.69 ms for AOTriton flash. Long calls take 128-row tiles
    (MiniMax-H3 video, 15431 rows). No head dim 64 entry (no gfx1201 measurement)."""
    _fake_rocm(monkeypatch, arch = "gfx1201")
    short = {
        k: v
        for k, v in I.ROCM_KERNEL_CONFIGS["gfx1151"][128].items()
        if k not in ("long_keys", "long", "long_vblk_heads")
    }
    config = I.device_config(0, 128)
    assert I.select_config(config, 4301) == short
    assert I.select_config(config, 15431) == {**short, "bm": 128}
    # measured with MiniMax-H3's 56 heads; other head counts keep the 64-row tile at every length
    assert I._for_heads(config, 56) is config
    assert I._for_heads(config, 32) == I._for_heads(config, 24) == short
    assert I.device_config(0, 64) is None
    assert I.ROCM_KERNEL_CONFIGS["gfx1151"][128]["long_keys"] == 8000


def test_nvidia_keeps_its_capability_table(monkeypatch):
    from core.inference import diffusion_int8_attention_cuda as cuda_kernel
    from core.inference import rocm_bf16

    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: False)
    # a toolchain that targets every arch: the fallback is then the nearest listed card's entry
    monkeypatch.setattr(cuda_kernel, "nvrtc_arch_supported", lambda capability: True)
    for capability in [*I.KERNEL_CONFIGS, (9, 0), (7, 5), (11, 5), (7, 0)]:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, c = capability, **k: c)
        for head_dim in (64, 128, 96):
            # a listed card its own entry, an unlisted newer one the nearest lower listed card's (raced there)
            assert I.device_config(0, head_dim) == I.nearest_kernel_config(capability, head_dim)[1]
            if capability in I.KERNEL_CONFIGS:
                assert I.device_config(0, head_dim) == I.kernel_config(capability, head_dim)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    assert I.device_config(0, 128) == I.KERNEL_CONFIGS[(8, 9)][128]


def test_install_on_rocm_engages_only_the_measured_arch(monkeypatch):
    seen = _fake_rocm(monkeypatch, found = {"ok": True, "min_tokens": 0})
    dit = _fake_dit()
    assert I.install_int8_attention(dit, device = "cuda", dtype = torch.bfloat16, force = True) == 3
    assert [m.processor._unsloth_int8 for m in dit.blocks] == [True, True, True, False]
    assert {s[1] for s in seen} == {128, 64}
    _fake_rocm(monkeypatch, arch = "gfx1101", found = {"ok": True, "min_tokens": 0})
    assert (
        I.install_int8_attention(_fake_dit(), device = "cuda", dtype = torch.bfloat16, force = True) == 0
    )
    _fake_rocm(monkeypatch, found = {"ok": False, "min_tokens": None})
    assert (
        I.install_int8_attention(_fake_dit(), device = "cuda", dtype = torch.bfloat16, force = True) == 0
    )
    _fake_rocm(monkeypatch, found = {"ok": True, "min_tokens": 0})
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "0")
    assert (
        I.install_int8_attention(_fake_dit(), device = "cuda", dtype = torch.bfloat16, force = True) == 0
    )


def test_install_on_rocm_follows_the_race(monkeypatch):
    seen = _fake_rocm(
        monkeypatch,
        found = lambda head_dim: {"ok": True, "min_tokens": 2560 if head_dim == 128 else None},
    )
    dit = _fake_dit()
    assert I.install_int8_attention(dit, device = "cuda", dtype = torch.bfloat16) == 2
    assert [m.processor._unsloth_int8 for m in dit.blocks] == [True, True, False, False]
    assert all(s[3] for s in seen)


def test_rocm_call_runs_the_triton_kernel(monkeypatch):
    from core.inference import diffusion_int8_attention_triton as T

    _fake_rocm(monkeypatch)
    calls = []

    def fake(
        q,
        k,
        v,
        config = None,
        pv = None,
        scale = None,
    ):
        calls.append((tuple(q.shape), dict(config), pv, scale))
        return v.clone()

    monkeypatch.setattr(T, "_int8_attention", fake)
    monkeypatch.setattr(I, "unsupported_reason", lambda q, k, v: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    q = torch.randn(1, 8, 2, 128, dtype = torch.bfloat16)
    out = I.int8_attention(q, q, q)
    assert out.shape == q.shape
    cfg = I.ROCM_KERNEL_CONFIGS["gfx1151"][128]
    assert calls == [((1, 8, 2, 128), cfg, None, None)]  # P.V mode and key scale ride in the config
    from core.inference import rocm_bf16

    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: False)
    monkeypatch.setattr(I, "attend", lambda p: "cuda")
    monkeypatch.setattr(I, "quantise", lambda *a, **k: None)
    assert I.int8_attention(q, q, q, config = {"bn": 64}) == "cuda" and len(calls) == 1


def test_triton_module_imports_without_triton():
    code = textwrap.dedent(
        """
        import builtins, sys
        real = builtins.__import__
        def guard(name, *a, **k):
            if name == "triton" or name.startswith("triton."):
                raise ImportError("no triton")
            return real(name, *a, **k)
        builtins.__import__ = guard
        from core.inference import diffusion_int8_attention_triton as T
        try:
            T.kernels()
        except RuntimeError as e:
            print("OK", e)
        """
    )
    r = subprocess.run(
        [sys.executable, "-c", code], cwd = BACKEND_DIR, capture_output = True, text = True, timeout = 120
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]


_INTERPRET = textwrap.dedent(
    """
    import json, sys, torch, torch.nn.functional as F
    from core.inference import diffusion_int8_attention as I
    from core.inference import diffusion_int8_attention_triton as T
    out = {}
    for tokens, D in ((131, 64), (200, 128)):
        for gain in (1.0, 5.0):
            q, k, v = I.probe_inputs("cpu", torch.float16, tokens, 2, D, seed = tokens)
            q, k = q * gain, k * gain
            ref = F.scaled_dot_product_attention(*(t.double().permute(0, 2, 1, 3) for t in (q, k, v))).permute(0, 2, 1, 3)
            for pv in ("int8", "half_strided", "half_t", "int8_t", "f16_t"):
                for cfg in ({"bm": 64, "bn": 64, "warps": 4, "stages": 1, "kscale": "key"},
                            {"bm": 32, "bn": 32, "warps": 2, "stages": 1, "kscale": "tile", "long_keys": 150,
                             "long": {"bm": 64}, "acc_in_dot": True}):
                    got = T.int8_attention(q, k, v, cfg, pv = pv).double()
                    key = f"{tokens}/{D}/{gain}/{pv}/{cfg['bm']}x{cfg['bn']}/{cfg['kscale']}"
                    out[key] = {"cos": float(F.cosine_similarity(got.flatten(), ref.flatten(), 0)),
                                "rel_l1": float((got - ref).abs().mean() / ref.abs().mean()),
                                "finite": bool(torch.isfinite(got).all())}
    print("RESULT " + json.dumps(out))
    """
)


def _interpreter_ok() -> bool:
    try:
        import triton
        return tuple(int(x) for x in triton.__version__.split(".")[:2]) >= (3, 7)
    except Exception:  # noqa: BLE001
        return False


# Triton 3.6's interpreter fails on this kernel (InterpreterError on a 0-d array); 3.7 runs it.
@pytest.mark.skipif(not _interpreter_ok(), reason = "needs the Triton >= 3.7 interpreter")
def test_triton_kernel_numerics_interpreted():
    """The kernel's algorithm (quantisers, online softmax, INT8 and 16-bit P.V, ragged key tiles) vs fp64 attention,
    run by the Triton interpreter on CPU (fp16: the interpreter has no bf16 dot)."""
    env = dict(os.environ, TRITON_INTERPRET = "1")
    r = subprocess.run(
        [sys.executable, "-c", _INTERPRET],
        cwd = BACKEND_DIR,
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, (r.stdout[-2000:], r.stderr[-3000:])
    res = json.loads(line[0][7:])
    assert len(res) == 40
    for key, m in res.items():
        gain = float(key.split("/")[2])
        assert m["finite"], key
        assert m["cos"] >= (I.MIN_COSINE if gain == 1.0 else I.MIN_SHARP_COSINE), (key, m)
        if gain == 1.0:
            assert m["rel_l1"] <= I.MAX_REL_L1 / 2, (key, m)


_LAUNCHES = textwrap.dedent(
    """
    import json, torch
    from core.inference import diffusion_int8_attention_triton as T
    out = {}
    for tokens, D, strided in ((131, 64, False), (200, 128, True)):
        g = torch.Generator().manual_seed(tokens)
        if strided:
            q, k, v = (torch.randn(1, tokens, 3, 2, D, generator = g) * 1.6).half().unbind(2)
        else:
            q, k, v = ((torch.randn(1, tokens, 2, D, generator = g) * 1.6).half() for _ in range(3))
        for pv in ("int8", "half_strided", "f16_t"):
            cfg = {"bm": 64, "bn": 32, "warps": 4, "stages": 1, "kscale": "tile"}
            fused = T.int8_attention(q, k, v, cfg, pv = pv)
            again = T.int8_attention(q, k, v, cfg, pv = pv)
            T.GRID_LIMIT, limit = 0, T.GRID_LIMIT
            T._PLANS.clear()
            single = T.int8_attention(q, k, v, cfg, pv = pv)
            T.GRID_LIMIT = limit
            T._PLANS.clear()
            out[f"{tokens}/{D}/{pv}"] = [torch.equal(single, x) for x in (fused, again)]
    print("RESULT " + json.dumps(out))
    """
)


@pytest.mark.skipif(not _interpreter_ok(), reason = "needs the Triton >= 3.7 interpreter")
def test_fused_launches_match_one_launch_per_quantiser_interpreted():
    """The two quantiser launches (prep_kernel, kv_kernel) and a cached launch plan give the output of one launch per
    quantiser bit for bit (Triton interpreter, CPU)."""
    env = dict(os.environ, TRITON_INTERPRET = "1")
    r = subprocess.run(
        [sys.executable, "-c", _LAUNCHES],
        cwd = BACKEND_DIR,
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, (r.stdout[-2000:], r.stderr[-3000:])
    res = json.loads(line[0][7:])
    assert len(res) == 6 and all(all(v) for v in res.values()), res


def test_launch_plan_is_made_once_per_call_signature(monkeypatch):
    from core.inference import diffusion_int8_attention_triton as T

    monkeypatch.setattr(T, "_PLANS", {})
    q = torch.zeros(1, 1000, 4, 128, dtype = torch.float16)
    cfg = {
        "bm": 64,
        "bn": 32,
        "warps": 4,
        "stages": 1,
        "pv": "f16_t",
        "kscale": "tile",
        "long_keys": 800,
        "long": {"bm": 128, "warps": 8},
    }
    p = T._plan(q, q, q, dict(cfg), None, None)
    assert T._plan(q, q, q, dict(cfg), None, None) is p
    # the long overrides apply from long_keys keys on; Q tiles and the channel-major V copy share the first launch
    assert (
        p["bm"] == 128 and p["attn_meta"]["num_warps"] == 8 and p["attn_grid"] == (1024 // 128, 4)
    )
    assert (
        p["fused"]
        and p["prep_grid"] == (4, 1 + 1024 // 64 + 1024 // 64)
        and p["kv_grid"] == (4, 1024 // 32)
    )
    strided = torch.zeros(1, 1000, 3, 4, 128, dtype = torch.float16)[:, :, 0]
    assert T._plan(strided, q, q, dict(cfg), None, None) is not p and len(T._PLANS) == 2
    # past the grid limit: one launch per quantiser
    monkeypatch.setattr(T, "GRID_LIMIT", 32)
    T._PLANS.clear()
    assert not T._plan(q, q, q, dict(cfg), None, None)["fused"]


def _rotate_ref(x):
    D = x.shape[-1]
    cols = torch.arange(D, device = x.device)
    flip = (((cols * 7919 + 13) * (cols + 3)) >> 7) & 1
    x = x * (1.0 - 2.0 * flip.to(x.dtype))
    for _ in range(4):
        y = x.reshape(*x.shape[:-1], D // 2, 2)
        z = torch.stack((y[..., 0] + y[..., 1], y[..., 0] - y[..., 1]), dim = -1)
        x = z.reshape(*x.shape[:-1], D // 16, 8, 2).transpose(-1, -2).reshape(*x.shape[:-1], D)
    return x


def _fp64(q, k, v):
    return F.scaled_dot_product_attention(
        *(t.double().permute(0, 2, 1, 3) for t in (q, k, v))
    ).permute(0, 2, 1, 3)


def _cos(a, b):
    return float(F.cosine_similarity(a.double().flatten(), b.double().flatten(), 0))


@needs_rocm_kernel
@pytest.mark.parametrize("tokens", [77, 1023, 1024, 1324])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_kernel_matches_fp64_on_the_card(tokens, head_dim):
    if _rocm_config(head_dim) is None:
        pytest.skip("no config for this head dim")
    for gain, floor in ((1.0, I.MIN_COSINE), (5.0, I.MIN_SHARP_COSINE), (8.0, 0.98)):
        q, k, v = I.probe_inputs("cuda", torch.bfloat16, tokens, 3, head_dim, seed = tokens)
        q, k = q * gain, k * gain
        got = I.int8_attention(q, k, v)
        assert got.shape == q.shape and got.dtype == v.dtype
        assert bool(torch.isfinite(got).all()), gain
        ref = _fp64(q, k, v)
        assert _cos(got, ref) >= floor, (gain, _cos(got, ref))
        if gain == 1.0:
            assert float((got.double() - ref).abs().mean() / ref.abs().mean()) <= I.MAX_REL_L1


@needs_rocm_kernel
def test_strided_views_batch_and_cross_attention():
    """[B, S, H, D] views cut from a fused qkv projection, batch 2, and Sq != Sk all match fp64."""
    B, S, H, D = 2, 700, 4, 128
    qkv = torch.randn(B, S, 3, H, D, device = "cuda", dtype = torch.bfloat16) * 1.6
    q, k, v = qkv.unbind(2)
    assert not q.is_contiguous()
    got = I.int8_attention(q, k, v)
    assert _cos(got, _fp64(q, k, v)) >= I.MIN_COSINE
    got = I.int8_attention(q[:, :300], k, v)
    assert _cos(got, _fp64(q[:, :300], k, v)) >= I.MIN_COSINE


@needs_rocm_kernel
def test_quantisers_round_to_nearest_on_the_card():
    """The rounding constant must survive compilation: a backend folding (x + c) - c to x would truncate instead."""
    from core.inference import diffusion_int8_attention_triton as T

    q, k, v = I.probe_inputs("cuda", torch.bfloat16, 1000, 2, 128, seed = 3)
    cfg = _rocm_config(128)
    p = T.quantise(q, k, v, cfg, pv = "int8")
    x = _rotate_ref(q[0].float().permute(1, 0, 2))  # [H, S, D]
    amax = x.abs().amax(-1, keepdim = True).clamp_min(1e-20)
    ref = torch.round(x * (127.0 / amax)).to(torch.int8)
    got = p["qi"][:, :1000]
    diff = (got.int() - ref.int()).abs()
    assert int(diff.max()) <= 1 and float((diff > 0).float().mean()) < 1e-3


@needs_rocm_kernel
def test_op_engages_on_the_card_and_kill_switch(monkeypatch):
    dev = torch.device("cuda", torch.cuda.current_device())
    found = I.verdict(dev, torch.bfloat16, 4, 128, None, "native", timed = False)
    assert found["ok"], found
    op = I.int8_attention_op()
    q, k, v = I.probe_inputs(dev, torch.bfloat16, 1024, 4, 128, seed = 9)
    before = I.STATS["int8"]
    out = op(q, k, v)
    assert I.STATS["int8"] == before + 1
    assert _cos(out, _fp64(q, k, v)) >= I.MIN_COSINE
    dit = _fake_dit()
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "0")
    assert I.install_int8_attention(dit, device = str(dev), dtype = torch.bfloat16, force = True) == 0
    monkeypatch.setenv(I.INT8_ATTENTION_ENV, "1")
    # gfx1151 configures head dims 128 and 64, gfx1201 only 128; 96 has no config anywhere
    expected = sum(_rocm_config(d) is not None for d in (128, 128, 64, 96))
    assert expected >= 2
    assert I.install_int8_attention(dit, device = str(dev), dtype = torch.bfloat16) == expected


def test_long_sequences_take_the_long_config():
    from core.inference import diffusion_int8_attention_triton as T

    cfg = I.ROCM_KERNEL_CONFIGS["gfx1151"][128]
    assert T.select_config(cfg, int(cfg["long_keys"]) - 1) == cfg
    longer = T.select_config(cfg, int(cfg["long_keys"]))
    assert longer == {**cfg, **cfg["long"]} and longer["bm"] > cfg["bm"]
    plain = {"bm": 64, "bn": 32, "warps": 4, "stages": 1}
    assert T.select_config(plain, 10**6) == plain
    assert T._launch_options(plain) == {"num_warps": 4, "num_stages": 1}
    assert T._launch_options(dict(plain, waves_per_eu = 2))["waves_per_eu"] == 2


def test_direct_launch_passes_every_argument_in_parameter_order():
    """The arguments handed to a compiled kernel's launcher after the first call are the ones JITFunction.run binds:
    every parameter in order, constexprs from the launch keywords or their defaults, launch options left out; an
    unexpected layout means no direct launch."""
    from core.inference import diffusion_int8_attention_triton as T

    P = types.SimpleNamespace
    kernel = P(
        params = [
            P(name = "x", is_constexpr = False, default = None),
            P(name = "y", is_constexpr = False, default = None),
            P(name = "n", is_constexpr = False, default = None),
            P(name = "BM", is_constexpr = True, default = None),
            P(name = "Q", is_constexpr = True, default = 7),
        ]
    )
    compiled = P(run = 1, function = 2, packed_metadata = 3)
    got = T._launcher(kernel, compiled, ("tx", "ty"), (5,), {"BM": 64, "num_warps": 4})
    assert got == (compiled, [None, None, 5, 64, 7])
    # the cached template must not hold the first call's tensors: the plan outlives the call, and a held buffer
    # stays allocated next to the following call's (one extra set of quantised tensors per cached plan)
    import gc
    import weakref

    class Buf:
        pass

    a, b = Buf(), Buf()
    refs = (weakref.ref(a), weakref.ref(b))
    kept = T._launcher(kernel, compiled, (a, b), (5,), {"BM": 64})
    del a, b
    gc.collect()
    assert kept is not None and all(r() is None for r in refs)
    assert T._launcher(kernel, compiled, ("tx", "ty"), (5, 6), {"BM": 64}) is None
    assert T._launcher(kernel, None, ("tx", "ty"), (5,), {"BM": 64}) is None
    assert T._launcher(kernel, P(run = 1), ("tx", "ty"), (5,), {"BM": 64}) is None


def test_direct_launch_never_crosses_cards(monkeypatch):
    """The cached direct launcher belongs to the card it was compiled on: a call on another card (or with operands on
    another card than the current one) takes the regular launch, and each card gets its own cached launcher."""
    pytest.importorskip("triton")
    from core.inference import diffusion_int8_attention_triton as T

    if T.triton is None:
        pytest.skip("no Triton")
    from triton.runtime.driver import driver

    P = types.SimpleNamespace
    current = {"dev": 0}
    log = []

    class Compiled:
        def __init__(self, dev):
            self.dev, self.function, self.packed_metadata = dev, dev, None

        def run(self, *a):
            log.append(("direct", self.dev, current["dev"]))

    class Kernel:
        params = [
            P(name = "x", is_constexpr = False, default = None),
            P(name = "n", is_constexpr = False, default = None),
        ]

        def __getitem__(self, grid):
            def launch(*a, **k):
                log.append(("regular", current["dev"]))
                return Compiled(current["dev"])

            return launch

    class Buf:
        def __init__(self, dev):
            self.dev = dev

        def data_ptr(self):
            return 4096

        def get_device(self):
            return self.dev

    class Driver:
        def get_current_device(self):
            return current["dev"]

        def get_current_stream(self, dev):
            return 0

    monkeypatch.setattr(T.triton.runtime.jit, "JITFunction", Kernel)
    monkeypatch.setattr(T, "_FAST_LAUNCH", {"ok": True})
    monkeypatch.setattr(
        driver, "_active", Driver()
    )  # restored after the test, no real driver is created
    plan = {"k_grid": (1, 1, 1), "k_args": (5,), "k_meta": {}}
    kernel = Kernel()
    T._launch(
        kernel, plan, "k", (Buf(0),)
    )  # first call on card 0: regular, caches card 0's launcher
    T._launch(kernel, plan, "k", (Buf(0),))  # card 0 again: direct, card 0's kernel
    current["dev"] = 1
    T._launch(kernel, plan, "k", (Buf(1),))  # card 1: regular, never card 0's kernel
    T._launch(kernel, plan, "k", (Buf(1),))  # card 1 again: direct, card 1's kernel
    T._launch(kernel, plan, "k", (Buf(0),))  # operands on card 0 while card 1 is current: regular
    assert log == [
        ("regular", 0),
        ("direct", 0, 0),
        ("regular", 1),
        ("direct", 1, 1),
        ("regular", 1),
    ], log
    assert T._FAST_LAUNCH["ok"] is True
