# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The MPS matmul attention route: large unmasked half-precision inference calls the prefill kernel does not take
(torch < 2.13, or a head dim it lacks) run as query-chunked matmul + softmax + matmul, which an M5 Max runs 4x faster
than the MPSGraph SDPA. Everything else (masks, causal, dropout, GQA, fp32, training, compiled code, torch 2.13+
prefill calls, small calls and every non-MPS tensor) keeps SDPA. CPU tensors stand in for MPS here."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from core import _mps_sdpa_guard as G  # noqa: E402

F = torch.nn.functional


@pytest.fixture
def as_mps(monkeypatch):
    """CPU tensors count as MPS without the prefill kernel; the matmul route engages from 4096 score elements and
    takes 2 * 3 * 16 * 64 scores per chunk, so the 100-row calls below run in 7 chunks."""
    monkeypatch.setattr(G, "_is_mps", lambda t: isinstance(t, torch.Tensor))
    monkeypatch.setattr(G, "_prefill_serves", lambda *a: False)
    monkeypatch.setattr(G, "MATMUL_MIN_ELEMENTS", 4096)
    monkeypatch.setattr(G, "MATMUL_SCORE_ELEMENTS", 2 * 3 * 16 * 64)
    monkeypatch.delenv(G.MATMUL_ENV, raising = False)
    monkeypatch.setitem(G.stats, "chunked_calls", 0)
    monkeypatch.setitem(G.stats, "matmul_calls", 0)
    monkeypatch.setattr(G, "MATMUL_HEAD_DIMS", frozenset((16, 24, 64, 128)))
    return G.guard_sdpa(F.scaled_dot_product_attention)


def _qkv(
    b = 2,
    h = 3,
    sq = 100,
    sk = 64,
    d = 16,
    std = 1.0,
    dtype = torch.bfloat16,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, h, sq, d, generator = g) * std
    k = torch.randn(b, h, sk, d, generator = g)
    v = torch.randn(b, h, sk, d, generator = g)
    return q.to(dtype), k.to(dtype), v.to(dtype)


def _ref(q, k, v, **kw):
    return F.scaled_dot_product_attention(q.double(), k.double(), v.double(), **kw)


def _err(out, ref):
    return (out.double() - ref).abs()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["bhsd", "bshd_transposed"])
def test_large_half_call_takes_the_matmul_route(as_mps, dtype, layout):
    q, k, v = _qkv(dtype = dtype)
    if (
        layout == "bshd_transposed"
    ):  # diffusers' native backend hands SDPA a [B, S, H, D] view transposed
        q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v))
    out = as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 1 and G.stats["chunked_calls"] == 0
    assert out.dtype == dtype and out.shape == q.shape
    ref = _ref(q, k, v)
    sdpa_err = _err(F.scaled_dot_product_attention(q, k, v), ref)
    err = _err(out, ref)
    # as exact as SDPA on the same half inputs
    assert err.max() <= 2 * sdpa_err.max() + 1e-3
    assert err.mean() <= 2 * sdpa_err.mean() + 1e-4


def test_custom_scale_and_value_dim(as_mps):
    q, k, _ = _qkv()
    v = torch.randn(2, 3, 64, 24, generator = torch.Generator().manual_seed(3)).to(torch.bfloat16)
    out = as_mps(q, k, v, scale = 0.3)
    assert G.stats["matmul_calls"] == 1 and out.shape == (
        2,
        3,
        100,
        24,
    )  # value dim 24 differs from qk dim 16
    assert _err(out, _ref(q, k, v, scale = 0.3)).max() < 2e-2


def test_positional_scale_is_honoured(as_mps):
    q, k, v = _qkv()
    out = as_mps(q, k, v, None, 0.0, False, 0.3)
    assert G.stats["matmul_calls"] == 1
    assert _err(out, _ref(q, k, v, scale = 0.3)).max() < 2e-2


def test_bf16_logits_are_computed_in_fp16(as_mps):
    """Peaked attention (q std 3): bf16 logits are several times off SDPA; fp16 logits keep the route near SDPA."""
    q, k, v = _qkv(std = 3.0, sq = 128, sk = 128, d = 64)
    ref = _ref(q, k, v)
    sdpa_err = _err(F.scaled_dot_product_attention(q, k, v), ref).mean()
    out = as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 1
    assert _err(out, ref).mean() <= 1.5 * sdpa_err
    scale = 1.0 / q.shape[-1] ** 0.5
    bf16_logits = (torch.matmul(q, k.transpose(-1, -2)) * scale).softmax(-1).matmul(v)
    assert _err(bf16_logits, ref).mean() > 2 * _err(out, ref).mean()


def test_bf16_values_past_the_fp16_range_stay_finite(as_mps):
    """bf16 V entries above 65504 are scaled before the fp16 cast and restored after, so the output keeps SDPA's
    finite values; V inside the range is untouched."""
    q, k, v = _qkv()
    big = v * 1e5
    ref = _ref(q, k, big)
    out = as_mps(q, k, big)
    assert G.stats["matmul_calls"] == 1
    assert bool(torch.isfinite(out).all())
    assert (_err(out, ref) / ref.abs().amax()).max() < 1e-2
    const = torch.full_like(v, 1e5)
    assert torch.equal(
        as_mps(torch.zeros_like(q), torch.zeros_like(k), const), torch.full_like(q, 1e5)
    )
    small = G.matmul_attention(q, k, v, 100)
    plain = (
        (
            torch.bmm(
                (q.reshape(6, 100, 16).half() * 0.25), k.reshape(6, 64, 16).half().transpose(1, 2)
            ).softmax(-1)
        )
        .bmm(v.reshape(6, 64, 16).half())
        .to(torch.bfloat16)
    )
    assert torch.equal(small.reshape(6, 100, 16), plain)


@pytest.mark.parametrize("ac", [torch.bfloat16, torch.float16], ids = str)
def test_autocast_does_not_change_the_route(as_mps, ac):
    """Under autocast softmax would come back fp32 and the logits in autocast's dtype; the route turns it off."""
    q, k, v = _qkv()
    plain = as_mps(q, k, v)
    with torch.autocast("cpu", dtype = ac):
        out = as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 2
    assert out.dtype == q.dtype and torch.equal(out, plain)


def test_short_queries_and_unknown_kwargs_keep_sdpa(as_mps, monkeypatch):
    """sq <= 8 is MPS's fused vector kernel; a keyword the route does not know is SDPA's to handle."""
    q, k, v = _qkv(sq = 8, sk = 4096)
    assert G.matmul_rows(q, k, v, {}) is None
    q, k, v = _qkv()
    assert G.matmul_rows(q, k, v, {"future_flag": True}) is None
    seen = []
    monkeypatch.setattr(G, "matmul_attention", lambda *a, **kw: seen.append(1))
    G.guard_sdpa(lambda *a, **kw: kw)(q, k, v, future_flag = True)
    assert not seen


def test_peaked_attention_stays_near_sdpa(as_mps):
    """q std 8: logits in the tens, the softmax near one-hot. fp16 logits stay within a few times SDPA's error."""
    q, k, v = _qkv(std = 8.0, sq = 128, sk = 128, d = 64)
    ref = _ref(q, k, v)
    sdpa_err = _err(F.scaled_dot_product_attention(q, k, v), ref)
    out = as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 1
    err = _err(out, ref)
    assert err.mean() <= 3 * sdpa_err.mean() and err.max() <= 4 * sdpa_err.max() + 1e-2


def test_the_route_never_syncs(as_mps, monkeypatch):
    """No .item() / .tolist() / bool(tensor): a host sync per call stalls the MPS queue (and every DiT block calls)."""
    q, k, v = _qkv()

    def boom(*a, **k):
        raise AssertionError("host sync")

    monkeypatch.setattr(torch.Tensor, "item", boom)
    monkeypatch.setattr(torch.Tensor, "tolist", boom)
    monkeypatch.setattr(torch.Tensor, "__bool__", boom)
    as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 1


@pytest.mark.parametrize("shape", ["vae_single_head_512", "wide_head_512", "three_dim"])
def test_vae_and_unknown_layouts_keep_sdpa(as_mps, shape):
    """The VAE mid-block attention (one head of 512, no QK norm) and [B*H, S, D] calls (heads unknown) keep SDPA."""
    if shape == "vae_single_head_512":
        q, k, v = (t[:, :1] for t in _qkv(d = 512))
    elif shape == "wide_head_512":
        q, k, v = _qkv(d = 512)
    else:
        q, k, v = (t[0] for t in _qkv())
    as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 0


def test_rows_bound_the_chunk_scores(monkeypatch):
    monkeypatch.delenv(G.MATMUL_ENV, raising = False)
    monkeypatch.setattr(G, "_compiling", lambda: False)
    q = torch.empty(1, 30, 4224, 128, dtype = torch.bfloat16)  # Z-Image at 1024 px
    rows = G.matmul_rows(q, q, q, {})
    assert rows == G.MATMUL_SCORE_ELEMENTS // (30 * 4224)
    assert 30 * rows * 4224 * 2 <= 256 * 2**20  # 256 MiB of fp16 scores per chunk (16 GB Macs)
    small = torch.empty(
        1, 24, 640, 128, dtype = torch.bfloat16
    )  # under MATMUL_MIN_ELEMENTS: SDPA keeps it
    assert G.matmul_rows(small, small, small, {}) is None


@pytest.mark.parametrize("kind", ["mask", "causal", "dropout", "gqa", "broadcast", "fp32", "grad"])
def test_calls_the_route_does_not_cover_keep_sdpa(as_mps, kind):
    q, k, v = _qkv()
    kwargs = {}
    if kind == "mask":
        kwargs["attn_mask"] = torch.ones(100, 64, dtype = torch.bool)
    elif kind == "causal":
        kwargs["is_causal"] = True
    elif kind == "dropout":
        kwargs["dropout_p"] = 0.1
    elif kind == "gqa":
        kwargs["enable_gqa"] = True
    elif kind == "broadcast":
        q = q[:1]
    elif kind == "fp32":
        q, k, v = q.float(), k.float(), v.float()
    elif kind == "grad":
        q = q.clone().requires_grad_(True)
    as_mps(q, k, v, **kwargs)
    assert G.stats["matmul_calls"] == 0


def test_prefill_kernel_and_kill_switch_keep_sdpa(as_mps, monkeypatch):
    q, k, v = _qkv()
    monkeypatch.setattr(G, "MPS_SCORE_ELEMENTS", 2 * 3 * 40 * 64)
    monkeypatch.setenv(G.MATMUL_ENV, "0")
    as_mps(q, k, v)
    assert (
        G.stats["matmul_calls"] == 0 and G.stats["chunked_calls"] == 1
    )  # the existing split still guards it
    monkeypatch.delenv(G.MATMUL_ENV)
    monkeypatch.setattr(
        G, "_prefill_serves", lambda *a: True
    )  # torch 2.13+: the fused kernel is faster
    out = as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 0
    assert torch.equal(out, F.scaled_dot_product_attention(q, k, v))


def test_compiled_calls_keep_sdpa(as_mps, monkeypatch):
    monkeypatch.setattr(G, "_compiling", lambda: True)
    q, k, v = _qkv()
    as_mps(q, k, v)
    assert G.stats["matmul_calls"] == 0


def test_cuda_rocm_and_cpu_tensors_never_take_the_route(monkeypatch):
    """Only MPS tensors are routed: CUDA, ROCm and CPU calls reach the wrapped SDPA unchanged, bit for bit."""
    monkeypatch.setattr(G, "MATMUL_MIN_ELEMENTS", 1)
    monkeypatch.setattr(G, "MPS_SCORE_ELEMENTS", 1)
    monkeypatch.delenv(G.MATMUL_ENV, raising = False)
    monkeypatch.setitem(G.stats, "matmul_calls", 0)
    monkeypatch.setitem(G.stats, "chunked_calls", 0)
    calls = []

    def fake(q, k, v, *args, **kwargs):
        calls.append(q.device.type)
        return F.scaled_dot_product_attention(q, k, v, *args, **kwargs)

    q, k, v = _qkv()
    out = G.guard_sdpa(fake)(q, k, v)
    assert calls == ["cpu"] and G.stats == {"matmul_calls": 0, "chunked_calls": 0}
    assert torch.equal(out, F.scaled_dot_product_attention(q, k, v))


def test_install_is_still_mps_image_loads_only(monkeypatch):
    """The route lives inside the MPS guard: CUDA / ROCm / CPU image loads never install it."""
    import types

    from core.inference import diffusion_attention as A

    seen = []
    monkeypatch.setattr(
        G, "install_mps_large_attention_guard", lambda log = None: seen.append(1) or True
    )
    monkeypatch.setattr(A, "guard_rocm_fused_sdpa", lambda *a, **k: None)
    monkeypatch.setattr(A, "install_rocm_contiguous_kv", lambda *a, **k: False)
    pipe = types.SimpleNamespace(transformer = None)
    for device, want in (("cuda", 0), ("cpu", 0), ("mps", 1)):
        seen.clear()
        target = types.SimpleNamespace(device = device, backend = device, torch_device = device)
        try:
            A._apply_attention_backend_impl(pipe, None, target = target)
        except Exception:  # noqa: BLE001 -- only the install call matters here
            pass
        assert len(seen) == want, device
