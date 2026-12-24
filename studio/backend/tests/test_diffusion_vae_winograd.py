# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA Winograd conv3d route for the Wan VAE on CPU: causal_conv dispatch, kill switch, cold fallback, the race
cache, the workspace cap, the fp16 overflow bound, and the kernels themselves under the Triton interpreter."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
F = torch.nn.functional
from core.inference import diffusion_vae_fused as fused  # noqa: E402

_WINO_MOD = "core.inference.diffusion_vae_winograd"


def _fake_dispatcher(monkeypatch, fake):
    """Swap the Winograd module ``causal_conv`` imports (``from . import``: the package attribute, then sys.modules)."""
    import core.inference as pkg

    monkeypatch.setitem(sys.modules, _WINO_MOD, fake)
    monkeypatch.setattr(pkg, "diffusion_vae_winograd", fake, raising = False)


@pytest.fixture
def wino(monkeypatch):
    from core.inference import diffusion_vae_winograd as w

    monkeypatch.delenv(w.ENV, raising = False)
    monkeypatch.delenv(w.WORKSPACE_ENV, raising = False)
    w.reset()
    yield w
    w.reset()


class _RMS(torch.nn.Module):
    """Wan ``RMS_norm`` (channel-first, no bias)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = dim**0.5
        self.gamma = torch.nn.Parameter(torch.ones(dim, 1, 1, 1))
        self.bias = 0.0

    def forward(self, x):
        return F.normalize(x, dim = 1) * self.scale * self.gamma + self.bias


class _CausalConv3d(torch.nn.Conv3d):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__(cin, cout, 3, padding = 1)
        self._padding = (1, 1, 1, 1, 2, 0)
        self.padding = (0, 0, 0)


def _conv_norm(
    c = 8,
    k = 8,
    seed = 0,
):
    torch.manual_seed(seed)
    conv = _CausalConv3d(c, k).float()
    norm = _RMS(c)
    return conv, norm


def _ref_causal(
    conv,
    norm,
    x,
    cache = None,
    in_bias = None,
):
    y = x if in_bias is None else x + in_bias.view(1, -1, 1, 1, 1)
    y = F.silu(norm(y))
    front = torch.zeros_like(y[:, :, :2]) if cache is None else cache[:, :, -2:]
    p = torch.cat([front, y], dim = 2)
    return F.conv3d(p, conv.weight, None, 1, (0, 1, 1)), p


# ---------------------------------------------------------------- causal_conv dispatch


def test_causal_conv_routes_a_bound_residual_conv(monkeypatch):
    """A residual conv with a bound verdict goes through the Winograd dispatcher with the padded input; the base
    code never consults it."""
    conv, norm = _conv_norm()
    seen = []
    sentinel = object()

    def maybe_conv(c, p, bias):
        seen.append((c, tuple(p.shape), bias))
        return sentinel

    _fake_dispatcher(monkeypatch, types.SimpleNamespace(maybe_conv = maybe_conv))
    setattr(conv, "_unsloth_wino_cuda", (0, "float32", 1, 4.0))
    x = torch.randn(1, 8, 2, 6, 5)
    out, new_cache = fused.causal_conv(conv, x, None, norm = norm, act = True, with_bias = False)
    assert out is sentinel
    assert seen == [(conv, (1, 8, 4, 6, 5), None)]
    _, p = _ref_causal(conv, norm, x)
    assert torch.allclose(new_cache, p[:, :, -2:], atol = 1e-5)
    assert fused.ENGAGED.get("winograd", 0) >= 1


def test_causal_conv_falls_back_to_cudnn_when_dispatcher_declines(monkeypatch):
    conv, norm = _conv_norm()
    _fake_dispatcher(monkeypatch, types.SimpleNamespace(maybe_conv = lambda c, p, b: None))
    setattr(conv, "_unsloth_wino_cuda", (0, "float32", 1, 4.0))
    x = torch.randn(1, 8, 2, 6, 5)
    cache = torch.randn(1, 8, 2, 6, 5)
    out, _ = fused.causal_conv(conv, x, cache, norm = norm, act = True, with_bias = False)
    ref, _ = _ref_causal(conv, norm, x, cache)
    assert torch.allclose(out, ref, atol = 1e-4)


@pytest.mark.parametrize("case", ["unbound", "no_norm", "prepad", "plain_path"])
def test_causal_conv_skips_dispatcher(monkeypatch, case):
    conv, norm = _conv_norm()
    called = []
    _fake_dispatcher(monkeypatch, types.SimpleNamespace(maybe_conv = lambda *a: called.append(a)))
    if case != "unbound":
        setattr(conv, "_unsloth_wino_cuda", (0, "float32", 1, 4.0))
    if case == "prepad":
        monkeypatch.setenv(fused.PREPAD_ENV, "1")
    if case == "plain_path":
        monkeypatch.setenv(fused.CAUSAL_TAIL_ENV, "0")
    x = torch.randn(1, 8, 2, 6, 5)
    kw = {} if case == "no_norm" else {"norm": norm, "act": True}
    fused.causal_conv(conv, x, None, with_bias = False, **kw)
    if case == "plain_path":
        assert len(called) == 1  # the non-tail path dispatches too
    else:
        assert called == []


# ---------------------------------------------------------------- maybe_conv gates


def _fake_cuda(monkeypatch, wino):
    """Make a CPU tensor pass the device checks; the conv itself is replaced by a recorder."""
    monkeypatch.setattr(wino, "eligible", lambda x, w: True)
    monkeypatch.setattr(wino, "_index", lambda device: 0)
    monkeypatch.setattr(wino, "_compiling_or_capturing", lambda torch: False)
    calls = []

    def conv3d(
        x,
        weight,
        scale,
        bias = None,
        budget = None,
    ):
        calls.append(tuple(x.shape))
        return "wino-out"

    monkeypatch.setattr(wino, "conv3d", conv3d)
    return calls


class _X:
    """Stands in for a CUDA bf16 tensor (shape, device, dtype only)."""

    def __init__(self, shape = (1, 8, 4, 32, 32)):
        self.shape = shape
        self.device = types.SimpleNamespace(type = "cuda", index = 0)
        self.dtype = torch.bfloat16
        self.requires_grad = False


def _bound_conv(
    wino,
    min_hw = 64,
    bound = 4.0,
    min_d = 3,
):
    conv, _ = _conv_norm()
    conv.weight.requires_grad_(False)
    setattr(conv, wino._ATTR, (0, "bfloat16", min_hw, bound, min_d))
    return conv


def test_maybe_conv_cold_kernels_stay_on_cudnn(monkeypatch, wino):
    calls = _fake_cuda(monkeypatch, wino)
    conv = _bound_conv(wino)
    assert (
        wino.maybe_conv(conv, _X()) is None
    )  # verdict says Winograd, kernels never ran here: no JIT on a request
    assert wino.COUNTS["fallback_cold"] == 1 and calls == []
    wino._WARM.add((0, "bfloat16"))
    assert wino.maybe_conv(conv, _X()) == "wino-out"
    assert wino.COUNTS["routed"] == 1


def test_kill_switch_wins_over_verdict_and_force(monkeypatch, wino):
    calls = _fake_cuda(monkeypatch, wino)
    conv = _bound_conv(wino)
    wino._WARM.add((0, "bfloat16"))
    monkeypatch.setenv(wino.ENV, "0")
    assert wino.disabled()
    assert wino.maybe_conv(conv, _X()) is None
    assert calls == [] and wino.COUNTS["routed"] == 0
    monkeypatch.setenv(wino.ENV, "1")
    assert wino.maybe_conv(conv, _X()) == "wino-out"


def test_verdict_scope_min_hw_dtype_and_force(monkeypatch, wino):
    _fake_cuda(monkeypatch, wino)
    wino._WARM.add((0, "bfloat16"))
    conv = _bound_conv(wino, min_hw = 32 * 32)
    assert wino.maybe_conv(conv, _X((1, 8, 4, 32, 32))) == "wino-out"
    assert (
        wino.maybe_conv(conv, _X((1, 8, 4, 16, 32))) is None
    )  # below the raced size the verdict reaches
    off = _bound_conv(wino, min_hw = None)
    assert wino.maybe_conv(off, _X()) is None  # cuDNN won the race
    monkeypatch.setenv(wino.ENV, "1")
    assert (
        wino.maybe_conv(off, _X()) == "wino-out"
    )  # forced on ignores the verdict, not the warm gate
    fp16 = _X()
    fp16.dtype = torch.float16
    assert wino.maybe_conv(conv, fp16) is None  # verdict was measured for bf16


def test_input_bound_too_large_for_fp16_transform(monkeypatch, wino):
    _fake_cuda(monkeypatch, wino)
    wino._WARM.add((0, "bfloat16"))
    conv = _bound_conv(wino, bound = 1000.0)  # |B^T x B| could pass 32768
    assert wino.maybe_conv(conv, _X()) is None
    assert wino.COUNTS["fallback_shape"] == 1


def test_oom_falls_back_and_other_errors_disable(monkeypatch, wino):
    _fake_cuda(monkeypatch, wino)
    wino._WARM.add((0, "bfloat16"))
    conv = _bound_conv(wino)

    def oom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(wino, "conv3d", oom)
    assert wino.maybe_conv(conv, _X()) is None
    assert wino.COUNTS["fallback_memory"] == 1 and wino._STATE["failed"] is None

    def boom(*a, **k):
        raise RuntimeError("bad launch")

    monkeypatch.setattr(wino, "conv3d", boom)
    assert wino.maybe_conv(conv, _X()) is None
    assert wino._STATE["failed"] and wino.COUNTS["fallback_error"] == 1
    monkeypatch.setattr(wino, "conv3d", lambda *a, **k: "wino-out")
    assert wino.maybe_conv(conv, _X()) is None  # cuDNN for the rest of the process


def test_eligible_shape_gate(wino):
    w = torch.zeros(16, 8, 3, 3, 3, dtype = torch.bfloat16)
    x = torch.zeros(1, 3, 4, 4, 8, dtype = torch.bfloat16).permute(0, 4, 1, 2, 3)
    assert not wino.eligible(x, w)  # CPU tensors never route
    assert not wino.eligible(x[:, :, :2], w)  # fewer than 3 padded frames
    assert not wino.eligible(x.contiguous(), w)  # not channels-last
    assert not wino.eligible(x, w[:, :, :1])  # temporal kernel 1
    assert not wino.eligible(x.float(), w.float())  # fp32 VAE stays on cuDNN


class _CudaLike:
    """Channels-last bf16 tensor on a CUDA device, as far as eligible() looks."""

    def __init__(self, shape, strides):
        self.shape, self._strides = shape, strides
        self.dtype = torch.bfloat16
        self.device = types.SimpleNamespace(type = "cuda", index = 0)

    def dim(self):
        return len(self.shape)

    def stride(self, i):
        return self._strides[i]


def _sdk_rocm_torch(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.10.0+rocm7.2")


def test_eligible_refuses_rocm_wheels_without_version_hip(monkeypatch, wino):
    x = _CudaLike((1, 8, 4, 4, 8), (1024, 1, 256, 64, 8))
    w = _CudaLike((16, 8, 3, 3, 3), (216, 27, 9, 3, 1))
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.10.0+cu128")
    assert wino.eligible(x, w)  # the stand-in passes every other gate on a CUDA build
    _sdk_rocm_torch(monkeypatch)
    assert not wino.eligible(x, w)


def test_race_skips_rocm_wheels_without_version_hip(monkeypatch, wino):
    AutoencoderKLWan = type("AutoencoderKLWan", (), {"_unsloth_vae_fused_installed": 1})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _sdk_rocm_torch(monkeypatch)
    out = {}
    assert wino._plan_race(AutoencoderKLWan(), out) is None
    assert out["skip"] == "ROCm has its own conv3d router"


# ---------------------------------------------------------------- workspace cap ("tiling" of the transform)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 256, 10, 352, 640, 256),
        (1, 1024, 10, 176, 320, 512),
        (1, 256, 10, 1024, 1792, 256),  # 4K-class untiled decode
        (1, 1024, 4, 44, 80, 1024),
    ],
)
def test_workspace_stays_under_cap_at_any_resolution(wino, shape):
    _, c, d, h, w, k = shape
    cap = wino.workspace_bytes()
    rows, tw, th, ws = wino._plan(c, d, h, w, k, cap)
    assert ws <= cap or rows == 1
    assert rows * 4 >= 4 and rows <= th and tw == (w + 3) // 4
    # the band workspace plus the transformed filter: always well under the 1.5 GiB extra-peak bar
    assert wino.workspace_for((1, c, d, h, w), k) < int(1.5 * 2**30) - (256 << 20)


def test_workspace_env_is_clamped(monkeypatch, wino):
    monkeypatch.setenv(wino.WORKSPACE_ENV, "99999")
    assert wino.workspace_bytes() == wino._MAX_WORKSPACE_MIB << 20
    monkeypatch.setenv(wino.WORKSPACE_ENV, "1")
    assert wino.workspace_bytes() == 16 << 20
    monkeypatch.setenv(wino.WORKSPACE_ENV, "junk")
    assert wino.workspace_bytes() == wino.WORKSPACE_MIB << 20


# ---------------------------------------------------------------- fp16 overflow bound


def _transform(weight):
    g = torch.tensor(
        [[1 / 4, 0, 0], [-1 / 6, -1 / 6, -1 / 6], [-1 / 6, 1 / 6, -1 / 6], [1 / 24, 1 / 12, 1 / 6],
         [1 / 24, -1 / 12, 1 / 6], [0, 0, 1]], dtype = torch.float64,
    )  # fmt: skip
    v = torch.einsum("ui,kctij,vj->uvtck", g, weight.double(), g)  # (6, 6, 3, C, K)
    return v.reshape(36, -1, weight.shape[0])


def test_weight_scale_keeps_every_fp16_product_finite(wino):
    torch.manual_seed(0)
    c, k, bound = 64, 32, 9.0
    weight = torch.randn(k, c, 3, 3, 3) * 0.3
    s = wino.weight_scale(weight, bound).double()  # (36, K)
    v = _transform(weight) * s[:, None, :]
    b = torch.tensor(wino._B_L1, dtype = torch.float64)
    u_max = (b[:, None] * b[None, :]).reshape(36, 1, 1) * bound
    worst = (3 * c) * u_max * v.abs().amax(dim = 1, keepdim = True)
    assert float(worst.max()) <= wino._P_MAX
    assert torch.all(
        torch.log2(s) == torch.round(torch.log2(s))
    )  # powers of two: exactly undone in unpack
    assert float(v.abs().max()) < 65504


def test_act_bound_matches_rms_norm(wino):
    norm = _RMS(16)
    with torch.no_grad():
        norm.gamma.mul_(2.5)
    bound = wino.act_bound(norm)
    assert bound == pytest.approx(16**0.5 * 2.5)
    x = torch.randn(1, 16, 2, 5, 5) * 100
    x[:, 3] = 1e4  # one dominant channel reaches the bound
    with torch.no_grad():
        assert float(F.silu(norm(x)).abs().max()) <= bound + 1e-3


# ---------------------------------------------------------------- race cache


class _Store:
    def __init__(self, table = None):
        self.table = dict(table or {})
        self.puts = []

    def get(self, card, key):
        return self.table.get(key)

    def put(self, card, key, value):
        self.puts.append(key)
        self.table[key] = value
        return True


def _fake_vae(
    wino,
    monkeypatch,
    n = 2,
):
    convs = [_conv_norm(8, 8, seed = i) for i in range(n)]
    vae = types.SimpleNamespace(decoder = types.SimpleNamespace())
    monkeypatch.setattr(wino, "resblock_convs", lambda v: convs)
    plan = {}
    for i, size in enumerate(((16, 16), (32, 32))):
        shape = (8, 4, size[0], size[1], 8)
        plan[wino._skey(torch.bfloat16, *shape)] = [shape, list(convs), size[0] * size[1]]
    dev = types.SimpleNamespace(type = "cuda", index = 0)
    monkeypatch.setattr(wino, "_plan_race", lambda v, out: (dev, torch.bfloat16, "cuda:0", plan))
    monkeypatch.setattr(wino, "_index", lambda d: 0)
    return vae, convs, plan


def test_stored_verdicts_bind_at_load_and_only_warm_is_queued(monkeypatch, wino):
    vae, convs, plan = _fake_vae(wino, monkeypatch)
    keys = list(plan)
    store = _Store({keys[0]: {"winograd": True}, keys[1]: {"winograd": True}})
    monkeypatch.setattr(wino, "_store", lambda: store)
    out = wino.bind_at_load(vae, start = False)
    assert all(r["source"] == "stored" for r in out["shapes"].values())
    assert out["verdicts"] == {
        "8x8": 16 * 16 // 2
    }  # smallest size won: reaches down to half its area
    for conv, _ in convs:
        assert getattr(conv, wino._ATTR)[2] == 128
    job = wino._JOB[0]
    assert job is not None and job.left == []  # nothing to race, the warm-up only
    races = []
    monkeypatch.setattr(wino, "race_one", lambda *a, **k: races.append(a) or {})
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    monkeypatch.setattr(wino, "warm", lambda d, t: wino._WARM.add((0, "bfloat16")))
    wino.run_idle_job(job)
    assert races == [] and (0, "bfloat16") in wino._WARM and store.puts == []


def test_missing_verdicts_race_when_idle_and_persist(monkeypatch, wino):
    vae, convs, plan = _fake_vae(wino, monkeypatch)
    keys = list(plan)
    store = _Store()
    monkeypatch.setattr(wino, "_store", lambda: store)
    out = wino.bind_at_load(vae, start = False)
    assert out["queued"] and out["verdicts"] == {"8x8": None}
    results = {keys[0]: {"winograd": False, "ms": {}}, keys[1]: {"winograd": True, "ms": {}}}
    monkeypatch.setattr(
        wino, "race_one", lambda conv, norm, shape, d, t, abort = None: results[wino._skey(t, *shape)]
    )
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    monkeypatch.setattr(wino, "warm", lambda d, t: wino._WARM.add((0, "bfloat16")))
    wino.run_idle_job(wino._JOB[0])
    assert store.puts == keys
    # 16x16 lost, 32x32 won: the verdict covers 32x32 and up only
    for conv, _ in convs:
        assert getattr(conv, wino._ATTR)[2] == 32 * 32


def test_skips_and_errors_are_never_stored(monkeypatch, wino):
    vae, convs, plan = _fake_vae(wino, monkeypatch)
    store = _Store()
    monkeypatch.setattr(wino, "_store", lambda: store)
    wino.bind_at_load(vae, start = False)
    answers = iter([{"skip": "free 1 MiB < 2 MiB"}, torch.cuda.OutOfMemoryError("oom")])

    def race(*a, **k):
        r = next(answers)
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr(wino, "race_one", race)
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    monkeypatch.setattr(wino, "warm", lambda d, t: wino._WARM.add((0, "bfloat16")))
    wino.run_idle_job(wino._JOB[0])
    assert store.puts == []
    for conv, _ in convs:
        assert getattr(conv, wino._ATTR)[2] is None


def test_kill_switch_skips_load_planning(monkeypatch, wino):
    monkeypatch.setenv(wino.ENV, "0")
    conv, norm = _conv_norm()
    setattr(conv, wino._ATTR, (0, "bfloat16", 1, 4.0))
    vae = types.SimpleNamespace(decoder = types.SimpleNamespace())
    monkeypatch.setattr(wino, "resblock_convs", lambda v: [(conv, norm)])
    out = wino.bind_at_load(vae, start = False)
    assert out["skip"] == "UNSLOTH_VAE_WINOGRAD_CUDA=0" and wino._JOB[0] is None
    assert not hasattr(conv, wino._ATTR)


@pytest.mark.parametrize(
    "results, expected",
    [
        ({100: True, 400: True}, 50),
        ({100: False, 400: True}, 400),
        ({100: True, 400: False}, None),
        ({}, None),
        ({400: True}, 200),
    ],
)
def test_verdict_min_hw(wino, results, expected):
    assert wino._verdict_min_hw(results) == expected


def test_stage_shapes_follow_the_upsamplers(wino):
    diffusers = pytest.importorskip("diffusers")
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan(
        base_dim = 8, decoder_base_dim = 8, z_dim = 4, dim_mult = [1, 2, 2, 2], num_res_blocks = 1,
        temperal_downsample = [False, True, True], is_residual = True, in_channels = 12, out_channels = 12,
        patch_size = 2, scale_factor_spatial = 16,
    )  # fmt: skip
    vae._unsloth_vae_fused_installed = 1
    convs = wino.resblock_convs(vae)
    shapes = wino.stage_shapes(vae, 1280, 704, 2)
    assert len(convs) == len(shapes) > 0
    hw = sorted({(s[2], s[3]) for s in shapes.values()})
    assert hw == [(44, 80), (88, 160), (176, 320), (352, 640)]
    frames = {(s[2], s[3]): s[1] for s in shapes.values()}
    assert (
        frames[(44, 80)] == 4 and frames[(352, 640)] == 10
    )  # 2 latent frames, x4 after the two 3D upsamplers
    del diffusers


# ---------------------------------------------------------------- the kernels (Triton interpreter, CPU)


def test_kernels_match_conv3d_under_triton_interpreter(tmp_path):
    pytest.importorskip("triton")
    from core.inference import diffusion_vae_winograd as w

    if not w._triton_ok():  # below the floor the route is off (cuDNN), never a half-working kernel
        assert w.kernels() is None
        pytest.skip(f"Triton older than {w._MIN_TRITON}: route off, cuDNN only")
    script = textwrap.dedent(
        f"""
        import os, sys
        os.environ["TRITON_INTERPRET"] = "1"
        sys.path.insert(0, {str(_BACKEND)!r})
        import torch, torch.nn.functional as F
        from core.inference import diffusion_vae_winograd as w
        torch.manual_seed(0)
        worst = 0.0
        for (C, D, H, W, K, bias) in [(8, 3, 5, 7, 8, False), (16, 5, 9, 12, 8, True), (8, 4, 4, 8, 16, False)]:
            x = F.silu(torch.randn(1, D, H, W, C)).to(torch.bfloat16).permute(0, 4, 1, 2, 3)
            wt = (torch.randn(K, C, 3, 3, 3) * 0.1).to(torch.bfloat16)
            if K == 16:  # Studio keeps some VAE weights channels-last: any weight strides
                wt = wt.contiguous(memory_format = torch.channels_last_3d)
            b = (torch.randn(K) * 0.1).to(torch.bfloat16) if bias else None
            for budget in (1 << 20, 1):  # one band, then one tile row per band
                y = w.conv3d(x, wt, w.weight_scale(wt, 4.0), b, budget = budget)
                ref = F.conv3d(x.double(), wt.double(), None if b is None else b.double(), 1, (0, 1, 1))
                assert y.shape == ref.shape and y.dtype == x.dtype, (y.shape, ref.shape)
                assert y.permute(0, 2, 3, 4, 1).is_contiguous()
                worst = max(worst, float((y.double() - ref).norm() / ref.norm()))
        print("WORST", worst)
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    r = subprocess.run(
        [sys.executable, "-c", script], capture_output = True, text = True, timeout = 600, env = env
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    worst = float(r.stdout.split("WORST")[-1])
    # bf16 output rounding plus fp16 transforms (~5e-3; the Triton 3.3 interpreter reads 2.4e-2); a wrong tap, mode
    # or mask is O(1). The error size itself is pinned by the ceiling test below.
    assert worst < 5e-2


# Winograd F(4x4, 3x3) rounds the transformed input and filter to fp16 and the transforms grow the error, so it can
# never match cuDNN: the ship gate is the decoded video (worst-frame PSNR >= 45 dB, paired LPIPS 95% upper bound <=
# +0.01). This pins the per-conv error against the irreducible output rounding (the fp64 result rounded to the
# output dtype) so a regression in the transform (a coefficient, tap, mask, scale or operand precision) is caught.
# Measured under the interpreter: bf16 2.9-3.0x, fp16 15-18.5x (rel L2); B200 against real cuDNN: bf16 1.7-2.4x,
# fp16 11.5-17.3x. A 2**-7 output scale error reads 3.8x / 42x: the fp16 ceiling catches it.
_RATIO_CEILING = {"bfloat16": 4.0, "float16": 25.0}


def test_per_conv_error_stays_under_the_measured_ceiling():
    pytest.importorskip("triton")
    from core.inference import diffusion_vae_winograd as w

    if not w._triton_ok():
        assert w.kernels() is None
        pytest.skip(f"Triton older than {w._MIN_TRITON}: route off, cuDNN only")
    script = textwrap.dedent(
        f"""
        import os, sys, json
        os.environ["TRITON_INTERPRET"] = "1"
        sys.path.insert(0, {str(_BACKEND)!r})
        import torch, torch.nn.functional as F
        from core.inference import diffusion_vae_winograd as w
        torch.manual_seed(0)
        out = {{}}
        for dt in (torch.bfloat16, torch.float16):
            worst = {{"rel_l2": 0.0, "mean": 0.0, "negctl_rel_l2": 1e9}}
            for (C, D, H, W, K) in [(64, 4, 12, 16, 32), (128, 3, 9, 13, 64)]:
                x = F.silu(torch.randn(1, D, H, W, C)).to(dt).permute(0, 4, 1, 2, 3)
                wt = (torch.randn(K, C, 3, 3, 3) / (27 * C) ** 0.5).to(dt)
                y = w.conv3d(x, wt, w.weight_scale(wt, 4.0)).double()
                ref = F.conv3d(x.double(), wt.double(), None, 1, (0, 1, 1))
                rnd = ref.to(dt).double() - ref
                l2 = lambda a: float((a - ref).norm() / rnd.norm())
                worst["rel_l2"] = max(worst["rel_l2"], l2(y))
                worst["mean"] = max(worst["mean"], float((y - ref).abs().mean() / rnd.abs().mean()))
                worst["negctl_rel_l2"] = min(worst["negctl_rel_l2"], l2(y * (1 + 2 ** -7)))
            out[str(dt).replace("torch.", "")] = worst
        print("RATIOS", json.dumps(out))
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    r = subprocess.run(
        [sys.executable, "-c", script], capture_output = True, text = True, timeout = 900, env = env
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    import json

    ratios = json.loads(r.stdout.split("RATIOS", 1)[1])
    for dt, ceiling in _RATIO_CEILING.items():
        got = ratios[dt]
        assert got["rel_l2"] <= ceiling and got["mean"] <= ceiling, (dt, got)
        assert (
            got["rel_l2"] >= 1.0
        )  # never better than the output rounding itself: the measurement is live
    assert ratios["float16"]["negctl_rel_l2"] > _RATIO_CEILING["float16"]  # the bar can fail


# ---------------------------------------------------------------- review fixes (external review, 2026-12-05)


class _Launch:
    """Fake Triton kernel: records whether each launch ran inside the operand-device scope."""

    def __init__(self, log, flag):
        self.log, self.flag = log, flag

    def __getitem__(self, grid):
        return lambda *a, **k: self.log.append(self.flag["inside"])


def test_conv3d_launches_on_the_operand_card_with_fp32_accumulation(monkeypatch, wino):
    """Triton launches on the current device, not the operand's; cuBLAS may accumulate fp16 products in fp16 when
    Studio's speed tier enabled it process-wide. Both must be pinned around the whole conv."""
    import contextlib

    flag, log, accum = {"inside": False}, [], []

    @contextlib.contextmanager
    def on_card(t):
        flag["inside"] = True
        try:
            yield
        finally:
            flag["inside"] = False

    monkeypatch.setattr(wino, "_on_card", on_card, raising = False)
    fake = types.SimpleNamespace(
        _wino_weight = _Launch(log, flag),
        _wino_pack = _Launch(log, flag),
        _wino_unpack = _Launch(log, flag),
    )
    monkeypatch.setattr(wino, "kernels", lambda: fake)
    real_bmm = torch.bmm

    def bmm(a, b, *args, **kw):
        accum.append(torch.backends.cuda.matmul.allow_fp16_accumulation)
        return real_bmm(a, b, *args, **kw)

    monkeypatch.setattr(torch, "bmm", bmm)
    if not hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        pytest.skip(
            "torch < 2.7 has no fp16-accumulation switch (cuBLAS accumulates fp16 GEMMs in fp32)"
        )
    prev = torch.backends.cuda.matmul.allow_fp16_accumulation
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    try:
        x = torch.zeros(1, 3, 4, 8, 8, dtype = torch.bfloat16).permute(0, 4, 1, 2, 3)
        w = torch.zeros(8, 8, 3, 3, 3, dtype = torch.bfloat16)
        wino.conv3d(x, w, torch.ones(36, 8))
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = prev
    assert log and all(log), log
    assert accum and not any(accum), accum


def test_weight_scale_stays_finite_for_tiny_bounds_and_dead_channels(wino):
    torch.manual_seed(0)
    weight = torch.randn(8, 16, 3, 3, 3) * 0.05
    weight[0] = 0.0  # a dead output channel
    for bound in (1e-8, 1e-4, 1.0, 300.0):
        s = wino.weight_scale(weight, bound).double()
        assert torch.isfinite(s).all() and (s > 0).all(), bound
        v = _transform(weight) * s[:, None, :]
        assert (
            float(v.abs().max()) <= 16384.0
        ), bound  # the fp16 filter operand itself cannot overflow


def test_mode_strides_are_int64_in_every_kernel():
    import re

    src = (_BACKEND / "core" / "inference" / "diffusion_vae_winograd_kernels.py").read_text(
        encoding = "utf-8"
    )
    # 35 * a per-mode stride overflows int32 once a mode passes 61M elements (rows clamped to 1 on a huge width)
    assert not re.search(r"\b\d+ \* (ms|ps|vs)\b", src)
    for name in ("ms", "ps", "vs"):
        assert f"{name}64 = {name}.to(tl.int64)" in src


def test_force_mode_warms_but_never_races(monkeypatch, wino):
    monkeypatch.setenv(wino.ENV, "1")
    vae, convs, plan = _fake_vae(wino, monkeypatch)
    store = _Store()
    monkeypatch.setattr(wino, "_store", lambda: store)
    out = wino.bind_at_load(vae, start = False)
    job = wino._JOB[0]
    assert out["queued"] and job is not None and job.left == []
    assert store.puts == []


def test_partial_race_never_reaches_unmeasured_sizes(monkeypatch, wino):
    vae, convs, plan = _fake_vae(wino, monkeypatch)
    keys = list(plan)  # 16x16, then 32x32
    dev = types.SimpleNamespace(type = "cuda", index = 0)
    verdicts = wino._apply(plan, {keys[0]: {"winograd": True}}, dev, torch.bfloat16)
    assert verdicts == {(8, 8): None}  # 32x32 not measured yet (or skipped for memory): cuDNN
    verdicts = wino._apply(
        plan, {keys[0]: {"winograd": True}, keys[1]: {"winograd": True}}, dev, torch.bfloat16
    )
    assert verdicts == {(8, 8): 16 * 16 // 2}


def test_temporal_depth_below_the_raced_one_stays_on_cudnn(monkeypatch, wino):
    """Paired-frame cards race D >= 4: a one-frame call (first chunk, tiled decode) is an unraced regime."""
    _fake_cuda(monkeypatch, wino)
    wino._WARM.add((0, "bfloat16"))
    conv = _bound_conv(wino, min_hw = 1, min_d = 4)
    assert wino.maybe_conv(conv, _X((1, 8, 3, 32, 32))) is None
    assert wino.maybe_conv(conv, _X((1, 8, 4, 32, 32))) == "wino-out"


def test_compiling_never_enters_the_dispatcher(monkeypatch):
    conv, norm = _conv_norm()
    called = []
    _fake_dispatcher(monkeypatch, types.SimpleNamespace(maybe_conv = lambda *a: called.append(a)))
    setattr(conv, "_unsloth_wino_cuda", (0, "float32", 1, 4.0, 3))
    monkeypatch.setattr(fused, "_thread_compiling", lambda: True)
    fused.causal_conv(conv, torch.randn(1, 8, 2, 6, 5), None, norm = norm, act = True, with_bias = False)
    assert called == []


def test_warm_compiles_the_bias_variant_too(monkeypatch, wino):
    seen = []
    monkeypatch.setattr(
        wino, "conv3d", lambda x, w, s, bias = None, **_: seen.append(bias is not None)
    )
    monkeypatch.setattr(wino, "_index", lambda d: 0)
    wino.warm(torch.device("cpu"), torch.bfloat16)
    assert sorted(seen) == [False, True]


@pytest.mark.parametrize(
    "msg", ["Triton Error [CUDA]: out of memory", "CUBLAS_STATUS_ALLOC_FAILED when calling"]
)
def test_library_oom_text_is_a_memory_fallback(monkeypatch, wino, msg):
    _fake_cuda(monkeypatch, wino)
    wino._WARM.add((0, "bfloat16"))

    def boom(*a, **k):
        raise RuntimeError(msg)

    monkeypatch.setattr(wino, "conv3d", boom)
    assert wino.maybe_conv(_bound_conv(wino), _X()) is None
    assert wino.COUNTS["fallback_memory"] == 1 and wino._STATE["failed"] is None


def test_filter_scales_are_not_conv_attributes(wino):
    """A multi-GPU replica deep-copies the VAE: a cached scale tensor on the conv would land on the source card."""
    conv, _ = _conv_norm()
    wino._scale_for(conv, conv.weight.detach(), 4.0)
    assert not any(
        torch.is_tensor(v) or isinstance(v, tuple) for k, v in conv.__dict__.items() if "wino" in k
    )


def test_idle_job_waits_for_the_fold_race_and_holds_no_vae(monkeypatch, wino):
    from core.inference import diffusion_vae_fold_race as fold

    monkeypatch.setattr(fold, "studio_busy", lambda: False)
    monkeypatch.setattr(fold, "_JOB", [types.SimpleNamespace(left = ["x"], cancelled = False)])
    assert wino._busy()  # never two idle races timing the same card at once
    monkeypatch.setattr(fold, "_JOB", [None])
    assert not wino._busy()
    job = wino._IdleJob(None, None, "cuda:0", {}, {}, [], None)
    assert not hasattr(job, "vae")


def test_race_input_peaks_at_its_priced_size(wino):
    """race_one prices the timing input at its element size; an fp32 draw + fp32 silu copy peaked at 5x that."""
    import weakref

    from torch.utils._python_dispatch import TorchDispatchMode

    class Peak(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.live, self.peak = {}, 0

        def __torch_dispatch__(
            self,
            func,
            types_,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if torch.is_tensor(t):
                    st = t.untyped_storage()
                    ptr = st.data_ptr()
                    self.live[ptr] = weakref.ref(st, lambda _r, p = ptr: self.live.pop(p, None))
            self.peak = max(
                self.peak, sum(r().nbytes() for r in list(self.live.values()) if r() is not None)
            )
            return out

    c, d, h, w = 16, 2, 8, 8
    for dtype in (torch.bfloat16, torch.float16):
        with Peak() as pk:
            x = wino._input(c, d, h, w, "cpu", dtype, 11)
        assert x.dtype == dtype and tuple(x.shape) == (1, c, d, h, w)
        assert pk.peak == c * d * h * w * x.element_size(), (dtype, pk.peak)
        assert x.min() >= -0.2785 and x.max() > 0.5  # silu of a standard normal draw


def _idle_job_env(monkeypatch, wino, race):
    import contextlib

    monkeypatch.setattr(wino, "_index", lambda d: 0)
    monkeypatch.setattr(wino, "_device_scope", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(wino, "warm", lambda d, t: wino._WARM.add((0, "bfloat16")))
    monkeypatch.setattr(
        wino,
        "_store",
        lambda: types.SimpleNamespace(get = lambda c, k: None, put = lambda c, k, v: True),
    )
    monkeypatch.setattr(wino, "race_one", race)


def test_finished_idle_job_releases_the_vae_convs(monkeypatch, wino):
    """A finished job must not keep the loaded VAE's (conv, norm) alive through the idle-job slot."""
    import gc
    import weakref

    _idle_job_env(monkeypatch, wino, lambda *a, **k: {"winograd": False, "ms": {}})
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    monkeypatch.setattr(wino, "_apply", lambda *a, **k: {})
    conv, norm = _conv_norm()
    ref = weakref.ref(conv)
    skey = wino._skey(torch.bfloat16, 8, 4, 16, 16, 8)
    plan = {skey: [(8, 4, 16, 16, 8), [(conv, norm)], 256]}
    job = wino.queue_idle(
        torch.device("cpu"), torch.bfloat16, "cuda:0", plan, {}, [skey], start = False
    )
    del conv, norm, plan
    wino.run_idle_job(job)
    assert job.done[skey]["winograd"] is False
    del job
    gc.collect()
    assert wino._JOB[0] is None
    assert ref() is None


def test_warm_oom_is_not_a_broken_kernel(monkeypatch, wino):
    """A full card during warm-up leaves the route available for the next load (not failed for the process)."""
    _idle_job_env(monkeypatch, wino, lambda *a, **k: {"winograd": True, "ms": {}})
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)

    def oom(device, dtype):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 MiB")

    monkeypatch.setattr(wino, "warm", oom)
    wino.run_idle_job(
        wino._IdleJob(torch.device("cpu"), torch.bfloat16, "cuda:0", {}, {}, [], None)
    )
    assert wino._STATE["failed"] is None

    def broken(device, dtype):
        raise RuntimeError("PTX compile failed")

    monkeypatch.setattr(wino, "warm", broken)
    wino.run_idle_job(
        wino._IdleJob(torch.device("cpu"), torch.bfloat16, "cuda:0", {}, {}, [], None)
    )
    assert "PTX compile failed" in (wino._STATE["failed"] or "")


def test_idle_race_holds_off_a_capture_on_its_card(monkeypatch, wino):
    """While a CUDA graph records on the card, the race and warm-up launch nothing and empty_cache is not called."""
    from core.inference import diffusion_cuda_graph as cg

    raced, warmed, emptied = [], [], []
    _idle_job_env(
        monkeypatch, wino, lambda *a, **k: raced.append(1) or {"winograd": True, "ms": {}}
    )
    monkeypatch.setattr(
        wino, "warm", lambda d, t: warmed.append(1) or wino._WARM.add((0, "bfloat16"))
    )
    monkeypatch.setattr(wino, "_apply", lambda *a, **k: {})
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(cg._CAPTURE_DEPTH))
    monkeypatch.setattr(cg, "_DEVICE_DEPTH", {0: 1})
    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 1)
    skey = wino._skey(torch.bfloat16, 8, 4, 16, 16, 8)
    conv, norm = _conv_norm()
    plan = {skey: [(8, 4, 16, 16, 8), [(conv, norm)], 256]}

    def spells(n):
        left = [n]

        def wait(job):
            left[0] -= 1
            if left[0] < 0:
                job.cancelled = True
                return False
            return True

        return wait

    monkeypatch.setattr(wino, "_wait_idle", spells(3))
    job = wino._IdleJob(torch.device("cpu"), torch.bfloat16, "cuda:0", plan, {}, [skey], None)
    wino.run_idle_job(job)
    assert not warmed and not raced and not emptied  # capture recording: nothing ran
    # Warm already done, capture still recording: the shape is put back (aborted), never raced or emptied.
    wino._WARM.add((0, "bfloat16"))
    monkeypatch.setattr(wino, "_wait_idle", spells(3))
    job = wino._IdleJob(torch.device("cpu"), torch.bfloat16, "cuda:0", plan, {}, [skey], None)
    wino.run_idle_job(job)
    assert not raced and not emptied and job.aborts == 3 and job.left == [skey]
    # Capture over: it races and hands memory back.
    monkeypatch.setattr(cg, "_DEVICE_DEPTH", {})
    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 0)
    monkeypatch.setattr(wino, "_wait_idle", spells(3))
    job = wino._IdleJob(torch.device("cpu"), torch.bfloat16, "cuda:0", plan, {}, [skey], None)
    wino.run_idle_job(job)
    assert raced == [1] and emptied == [0] and not job.left


def test_video_unload_joins_the_idle_race():
    """Unload waits (bounded) for the race thread, which holds the VAE's convs until it sees the cancel."""
    src = (Path(__file__).resolve().parents[1] / "core" / "inference" / "video.py").read_text(
        encoding = "utf-8"
    )
    assert "wino.cancel_idle(timeout = 5.0)" in src


def test_verdict_key_carries_workspace_and_pairing(monkeypatch, wino):
    extra = wino._cudnn_extra()
    assert {"cudnn", "workspace_mib", "pair_frames"} <= set(extra)


# ---------------------------------------------------------------- real CUDA (runs where a GPU is visible)


_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs an NVIDIA GPU")


@_needs_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_kernels_match_fp64_conv3d(wino, dtype):
    if getattr(torch.version, "hip", None) or wino.kernels() is None:
        pytest.skip("route off here (ROCm or Triton below the floor)")
    g = torch.Generator(device = "cuda").manual_seed(0)
    for c, d, h, w, k, bias, wcl, budget in [
        (
            128,
            4,
            44,
            80,
            96,
            False,
            True,
            None,
        ),  # several channel blocks both ways, channels-last weight
        (72, 5, 30, 51, 136, True, False, 20000),  # partial tiles, many bands, partial blocks, bias
    ]:
        x = (
            F.silu(torch.randn((1, d, h, w, c), generator = g, device = "cuda"))
            .to(dtype)
            .permute(0, 4, 1, 2, 3)
        )
        wt = (torch.randn((k, c, 3, 3, 3), generator = g, device = "cuda") / (27 * c) ** 0.5).to(dtype)
        if wcl:
            wt = wt.contiguous(memory_format = torch.channels_last_3d)
        b = (torch.randn((k,), generator = g, device = "cuda") * 0.1).to(dtype) if bias else None
        y = wino.conv3d(x, wt, wino.weight_scale(wt, 4.0), b, budget = budget)
        ref = F.conv3d(x.double(), wt.double(), None if b is None else b.double(), 1, (0, 1, 1))
        assert torch.isfinite(y).all()
        assert float((y.double() - ref).norm() / ref.norm()) < 6e-3


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs two GPUs")
def test_cuda_launches_on_the_operand_card(wino):
    if wino.kernels() is None:
        pytest.skip("route off here")
    x = (
        F.silu(torch.randn((1, 4, 16, 24, 64), device = "cuda:1"))
        .to(torch.bfloat16)
        .permute(0, 4, 1, 2, 3)
    )
    wt = (torch.randn((64, 64, 3, 3, 3), device = "cuda:1") * 0.02).to(torch.bfloat16)
    with torch.cuda.device(0):
        y = wino.conv3d(x, wt, wino.weight_scale(wt, 4.0))
    ref = F.conv3d(x.double(), wt.double(), None, 1, (0, 1, 1))
    assert y.device == x.device and float((y.double() - ref).norm() / ref.norm()) < 6e-3


# ---------------------------------------------------------------- returning process: warm without the idle wait


def _stored_all(
    wino,
    monkeypatch,
    tmp_path,
    cached = True,
):
    """Every planned verdict stored (Winograd won) and, when ``cached``, an earlier process's warm-up record whose
    Triton cache files are still on disk."""
    vae, convs, plan = _fake_vae(wino, monkeypatch)
    table = {k: {"winograd": True} for k in plan}
    if cached:
        files = []
        for name in wino._KERNEL_NAMES:
            f = tmp_path / f"{name}.json"
            f.write_text("{}")
            files.append(str(f))
        table[wino._warm_key(torch.bfloat16)] = {"files": files, "triton": wino._triton_setup()}
    store = _Store(table)
    monkeypatch.setattr(wino, "_store", lambda: store)
    return vae, convs, store


def _no_idle_spell(monkeypatch, wino):
    """Back-to-back traffic: an idle spell never comes."""
    waits = []

    def wait(job):
        waits.append(job)
        return False

    monkeypatch.setattr(wino, "_wait_idle", wait)
    return waits


def _fake_warm(monkeypatch, wino):
    warms = []

    def warm(device, dtype):
        warms.append((device, dtype))
        wino._WARM.add((0, "bfloat16"))

    monkeypatch.setattr(wino, "warm", warm)
    return warms


def test_returning_process_warms_at_load_and_the_first_decode_is_winograd(
    monkeypatch, wino, tmp_path
):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    out = wino.bind_at_load(vae, start = False)
    assert out["queued"] and out["warm"] == "now: kernels cached"
    waits = _no_idle_spell(monkeypatch, wino)
    warms = _fake_warm(monkeypatch, wino)
    wino.run_idle_job(wino._JOB[0])
    assert waits == [] and len(warms) == 1 and wino.report()["fast_warms"] == 1
    assert wino.report()["warm_ms"] is not None
    calls = _fake_cuda(monkeypatch, wino)
    convs[0][0].weight.requires_grad_(False)
    assert wino.maybe_conv(convs[0][0], _X()) == "wino-out"
    assert wino.COUNTS["fallback_cold"] == 0 and wino.COUNTS["routed"] == 1 and calls
    assert store.puts == []  # nothing raced, the record was already there


def test_fresh_process_keeps_the_idle_wait(monkeypatch, wino, tmp_path):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path, cached = False)
    out = wino.bind_at_load(vae, start = False)
    assert out["queued"] and "warm" not in out
    waits = _no_idle_spell(monkeypatch, wino)
    warms = _fake_warm(monkeypatch, wino)
    wino.run_idle_job(wino._JOB[0])
    assert len(waits) == 1 and warms == []
    _fake_cuda(monkeypatch, wino)
    conv = convs[0][0]
    conv.weight.requires_grad_(False)
    assert wino.maybe_conv(conv, _X()) is None and wino.COUNTS["fallback_cold"] == 1


def test_a_cleared_triton_cache_or_a_missing_verdict_keeps_the_idle_wait(
    monkeypatch, wino, tmp_path
):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    (tmp_path / "_wino_pack.json").unlink()  # the Triton cache was cleared: a warm-up would compile
    assert not wino.bind_at_load(vae, start = False).get("warm")
    assert not wino._JOB[0].fast
    wino.reset()
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    store.table.pop(next(k for k in store.table if k.startswith("wan|")))  # a shape still to race
    out = wino.bind_at_load(vae, start = False)
    assert out["queued"] and not out.get("warm") and not wino._JOB[0].fast


def test_a_warm_up_records_its_cache_files_for_the_next_process(monkeypatch, wino, tmp_path):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path, cached = False)
    wino.bind_at_load(vae, start = False)
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    _fake_warm(monkeypatch, wino)
    cached = tmp_path / "cache_hash" / "_wino_unpack.cubin"
    cached.parent.mkdir()
    cached.write_bytes(b"x")
    compiled = types.SimpleNamespace(metadata_group = {"_wino_unpack.cubin": str(cached)})
    fn = types.SimpleNamespace(device_caches = {0: ({"key": compiled}, {}, None, None, None)})
    mod = types.SimpleNamespace(**{name: fn for name in wino._KERNEL_NAMES})
    monkeypatch.setattr(wino, "kernels", lambda: mod)
    wino.run_idle_job(wino._JOB[0])
    assert store.table[wino._warm_key(torch.bfloat16)] == {
        "files": [str(cached)],
        "triton": wino._triton_setup(),
    }
    wino.reset()
    monkeypatch.setattr(wino, "_store", lambda: store)
    assert wino.bind_at_load(vae, start = False)["warm"] == "now: kernels cached"


def test_no_record_when_a_kernel_never_ran_or_triton_has_no_file_cache(monkeypatch, wino):
    fn = types.SimpleNamespace(device_caches = {0: ({}, {}, None, None, None)})
    monkeypatch.setattr(
        wino, "kernels", lambda: types.SimpleNamespace(**{n: fn for n in wino._KERNEL_NAMES})
    )
    assert wino._kernel_files() is None
    monkeypatch.setattr(wino, "kernels", lambda: None)
    assert wino._kernel_files() is None


def test_a_capture_holds_the_cached_warm_off_then_it_waits_for_idle(monkeypatch, wino, tmp_path):
    import contextlib

    from core.inference import diffusion_cuda_graph as cg

    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    wino.bind_at_load(vae, start = False)
    monkeypatch.setattr(wino, "_POLL_S", 0.0)
    monkeypatch.setattr(wino, "_FAST_TRIES", 3)
    holds = []

    @contextlib.contextmanager
    def capturing(index):
        holds.append(index)
        yield False

    monkeypatch.setattr(cg, "hold_device_off_capture", capturing)
    waits = _no_idle_spell(monkeypatch, wino)
    warms = _fake_warm(monkeypatch, wino)
    wino.run_idle_job(wino._JOB[0])
    assert len(holds) == 3 and len(waits) == 1 and warms == []  # never warmed under a capture


def test_an_oom_in_the_cached_warm_skips_without_disabling(monkeypatch, wino, tmp_path):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    wino.bind_at_load(vae, start = False)
    _no_idle_spell(monkeypatch, wino)

    def warm(device, dtype):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(wino, "warm", warm)
    wino.run_idle_job(wino._JOB[0])
    assert wino._STATE["failed"] is None and wino.report()["skipped"] == 1 and not wino._WARM


def test_a_cancelled_cached_warm_never_runs(monkeypatch, wino, tmp_path):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    wino.bind_at_load(vae, start = False)
    job = wino._JOB[0]
    wino.cancel_idle()
    warms = _fake_warm(monkeypatch, wino)
    wino.run_idle_job(job)
    assert warms == [] and job.cancelled


def test_an_oom_in_the_cached_warm_retries_at_idle(monkeypatch, wino, tmp_path):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    wino.bind_at_load(vae, start = False)
    waits = []
    monkeypatch.setattr(wino, "_wait_idle", lambda job: waits.append(job) or True)
    calls = []

    def warm(device, dtype):
        calls.append(len(waits))
        if len(calls) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        wino._WARM.add((0, "bfloat16"))

    monkeypatch.setattr(wino, "warm", warm)
    wino.run_idle_job(wino._JOB[0])
    assert calls == [0, 1] and wino._WARM and wino.report()["skipped"] == 1


@pytest.mark.parametrize(
    "env", [{"TRITON_CACHE_DIR": "/elsewhere"}, {"TRITON_ALWAYS_COMPILE": "1"}]
)
def test_another_triton_cache_setup_keeps_the_idle_wait(monkeypatch, wino, tmp_path, env):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    out = wino.bind_at_load(vae, start = False)
    assert out["queued"] and not out.get("warm") and not wino._JOB[0].fast


def test_an_already_warm_card_queues_no_cached_warm(monkeypatch, wino, tmp_path):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    monkeypatch.setenv("UNSLOTH_VAE_WINOGRAD_CUDA", "1")
    wino._WARM.add((0, "bfloat16"))
    assert not wino.bind_at_load(vae, start = False).get("warm")


def test_warm_leaves_the_process_wide_accumulation_flag_alone(monkeypatch, wino):
    seen = []
    monkeypatch.setattr(
        wino, "conv3d", lambda x, w, s, bias = None, **k: seen.append(k.get("fp32_accum", True))
    )
    monkeypatch.setattr(wino, "_index", lambda d: 0)
    wino.warm(torch.device("cpu"), torch.bfloat16)
    assert seen == [False, False]


def test_recorded_files_are_this_cards_with_their_group_manifests(monkeypatch, wino, tmp_path):
    def compiled(name):
        return types.SimpleNamespace(metadata_group = {name: str(tmp_path / name)})

    fn = types.SimpleNamespace(
        device_caches = {
            0: ({"a": compiled("k0.json")}, {}, None, None, None),
            1: ({"b": compiled("k1.json")}, {}, None, None, None),
        }
    )
    monkeypatch.setattr(
        wino, "kernels", lambda: types.SimpleNamespace(**{n: fn for n in wino._KERNEL_NAMES})
    )
    assert wino._kernel_files(1) == [str(tmp_path / "__grp__k1.json"), str(tmp_path / "k1.json")]


def test_the_cached_warm_prepares_triton_before_the_capture_hold(monkeypatch, wino, tmp_path):
    import contextlib

    from core.inference import diffusion_cuda_graph as cg

    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    wino.bind_at_load(vae, start = False)
    order = []
    monkeypatch.setattr(wino, "_prepare_triton", lambda: order.append("prepare"))

    @contextlib.contextmanager
    def hold(index):
        order.append("hold")
        yield True

    monkeypatch.setattr(cg, "hold_device_off_capture", hold)
    _no_idle_spell(monkeypatch, wino)
    _fake_warm(monkeypatch, wino)
    wino.run_idle_job(wino._JOB[0])
    assert order[:2] == ["prepare", "hold"]


# ---------------------------------------------------------------- seeded replay: one routing per load


def _decode(wino, convs):
    """One decode: every planned conv once, its route (Winograd output or cuDNN)."""
    routes = []
    for conv, _ in convs:
        conv.weight.requires_grad_(False)
        routes.append(wino.maybe_conv(conv, _X()))
    return routes


def test_a_race_landing_between_renders_binds_from_the_next_load(monkeypatch, wino):
    """Fresh process: the first render decodes before the idle race; the race lands between renders. Every render of
    this load keeps the first decode's cuDNN routing (same seed, same frames); the next load takes the verdict."""
    vae, convs, plan = _fake_vae(wino, monkeypatch)
    store = _Store()
    monkeypatch.setattr(wino, "_store", lambda: store)
    _fake_cuda(monkeypatch, wino)
    wino.bind_at_load(vae, start = False)
    assert _decode(wino, convs) == [None, None]
    won = {"winograd": True, "ms": {}}
    monkeypatch.setattr(wino, "race_one", lambda *a, **k: dict(won))
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    monkeypatch.setattr(wino, "warm", lambda d, t: wino._WARM.add((0, "bfloat16")))
    wino.run_idle_job(wino._JOB[0])
    assert all(getattr(c, wino._ATTR)[2] is not None for c, _ in convs)  # bound, and persisted
    # a GPU host may also record the warm key (real Triton files on disk)
    assert sorted(k for k in store.puts if not k.startswith("warm|")) == sorted(plan)
    assert _decode(wino, convs) == [None, None]  # same load: the routing its first decode saw
    wino.bind_at_load(vae, start = False)  # the next load reads the stored verdicts
    assert _decode(wino, convs) == ["wino-out", "wino-out"]
    assert _decode(wino, convs) == ["wino-out", "wino-out"]


def test_a_warm_up_landing_after_the_first_decode_waits_for_the_next_load(
    monkeypatch, wino, tmp_path
):
    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path, cached = False)
    _fake_cuda(monkeypatch, wino)
    wino.bind_at_load(vae, start = False)
    assert _decode(wino, convs) == [None, None]
    wino._WARM.add((0, "bfloat16"))  # the idle warm-up lands between renders
    assert _decode(wino, convs) == [None, None]
    wino.bind_at_load(vae, start = False)
    assert _decode(wino, convs) == ["wino-out", "wino-out"]


def test_the_first_decode_waits_for_a_cached_warm_in_flight(monkeypatch, wino, tmp_path):
    """Returning process: the cached warm-up started at load is still running at the first decode; the decode waits
    for it, so it routes like every other returning process."""
    import threading

    vae, convs, store = _stored_all(wino, monkeypatch, tmp_path)
    _fake_cuda(monkeypatch, wino)
    out = wino.bind_at_load(vae, start = False)
    assert out["warm"] == "now: kernels cached" and wino._JOB[0].fast
    timer = threading.Timer(0.2, lambda: wino._WARM.add((0, "bfloat16")))
    timer.start()
    try:
        assert _decode(wino, convs) == ["wino-out", "wino-out"]
    finally:
        timer.cancel()


def test_a_conv_bound_without_a_load_keeps_live_routing(monkeypatch, wino):
    _fake_cuda(monkeypatch, wino)
    conv = _bound_conv(wino)
    assert wino.maybe_conv(conv, _X()) is None
    wino._WARM.add((0, "bfloat16"))
    assert wino.maybe_conv(conv, _X()) == "wino-out"


def test_idle_race_publishes_its_verdict_before_a_capture_can_enter(monkeypatch, wino):
    """The real ``_apply`` reads the norms' device tensors (``act_bound``): a render that starts capturing as the
    timed race ends must not see that read, nor the cache release, inside its open capture window."""
    import threading

    from core.inference import diffusion_cuda_graph as cg

    entered, release = threading.Event(), threading.Event()
    ops, threads = [], []

    def capture():
        try:
            with cg._capturing(0):
                entered.set()
                release.wait(5.0)
        except cg.CaptureRefused:
            pass

    def race(*a, **k):
        t = threading.Thread(target = capture, daemon = True)
        t.start()
        threads.append(t)
        return {"winograd": True, "ms": {}}

    _idle_job_env(monkeypatch, wino, race)
    wino._WARM.add((0, "bfloat16"))
    real_bound = wino.act_bound
    monkeypatch.setattr(
        wino, "act_bound", lambda n: ops.append(("act_bound", cg._CAPTURE_DEPTH)) or real_bound(n)
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: ops.append(("empty", cg._CAPTURE_DEPTH)))

    def put(c, k, v):
        entered.wait(2.0)  # the store write is host-only: a capture may enter by now
        return True

    monkeypatch.setattr(
        wino, "_store", lambda: types.SimpleNamespace(get = lambda c, k: None, put = put)
    )
    monkeypatch.setattr(wino, "_wait_idle", lambda job: True)
    skey = wino._skey(torch.bfloat16, 8, 4, 16, 16, 8)
    conv, norm = _conv_norm()
    plan = {skey: [(8, 4, 16, 16, 8), [(conv, norm)], 256]}
    job = wino._IdleJob(torch.device("cpu"), torch.bfloat16, "cuda:0", plan, {}, [skey], None)
    try:
        wino.run_idle_job(job)
    finally:
        release.set()
        for t in threads:
            t.join(5.0)
    assert entered.is_set() and ("act_bound", 0) in ops
    assert [o for o in ops if o[1]] == []  # no device read or release inside the capture window
    assert (
        getattr(conv, wino._ATTR)[3] is not None
    )  # the verdict was bound with its activation bound


def test_idle_cache_release_syncs_the_other_cards_and_skips_a_capture(monkeypatch, wino):
    """The idle job's empty_cache goes through the peer-synced release, and never runs while a capture records."""
    from core.inference import diffusion_cuda_graph as cg

    events = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda i = None: 1 << 20)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda i = None: events.append(("sync", i)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    wino._empty_cache_outside_capture()
    assert events == [("sync", 1), "empty"]
    events.clear()
    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 1)
    wino._empty_cache_outside_capture()
    assert events == []
