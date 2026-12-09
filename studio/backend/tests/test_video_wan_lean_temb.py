# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Wan block's lean stock path (per-token modulation built one row at a time) and the token-bounded fused
self-check: an 8 GB fp16 card OOMed in the stock block's [B, L, 6, D] float32 modulation at 1280x704x121."""

from __future__ import annotations


import pytest

from core.inference import video_wan_fused as wf

torch = pytest.importorskip("torch")
transformer_wan = pytest.importorskip("diffusers.models.transformers.transformer_wan")
WanTransformerBlock = transformer_wan.WanTransformerBlock


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(wf.WAN_LEAN_TEMB_ENV, raising = False)
    wf.uninstall()
    stock = WanTransformerBlock.forward
    yield
    wf.uninstall()
    assert WanTransformerBlock.forward is stock


def _block(
    dim,
    ffn,
    heads,
    dtype,
    cross_attn_norm = True,
    table_dtype = torch.float32,
):
    torch.manual_seed(0)
    blk = (
        WanTransformerBlock(
            dim, ffn, heads, "rms_norm_across_heads", cross_attn_norm = cross_attn_norm, eps = 1e-6
        )
        .to(dtype = dtype)
        .eval()
    )
    blk.scale_shift_table.data = blk.scale_shift_table.data.to(table_dtype)
    if cross_attn_norm:
        blk.norm2.float()
        with torch.no_grad():
            blk.norm2.weight.normal_(1.0, 0.1)
            blk.norm2.bias.normal_(0.0, 0.1)
    return blk


def _inputs(
    blk,
    B,
    L,
    D,
    dtype,
    per_token = True,
):
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(B, L, D, generator = g) * 8).to(dtype)
    enc = torch.randn(B, 16, D, generator = g).to(dtype)
    temb = (torch.randn(*((B, L, 6, D) if per_token else (B, 6, D)), generator = g) * 0.5).to(dtype)
    freqs = torch.randn(1, L, 1, D // blk.attn1.heads, generator = g)
    return x, enc, temb, (freqs.cos(), freqs.sin())


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("cross_attn_norm", [True, False], ids = ["norm2_affine", "norm2_identity"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("table_dtype", ["float32", "activation"])
def test_lean_block_is_bit_identical_to_stock(dtype, cross_attn_norm, batch, table_dtype):
    dt = getattr(torch, dtype)
    blk = _block(
        64, 128, 4, dt, cross_attn_norm, dt if table_dtype == "activation" else torch.float32
    )
    x, enc, temb, rot = _inputs(blk, batch, 40, 64, dt)
    x[0, :3, :5] = 300.0
    try:
        with torch.no_grad():
            want = WanTransformerBlock.forward(blk, x, enc, temb, rot)
    except RuntimeError as exc:  # an old CPU build without half kernels
        pytest.skip(f"stock block does not run in {dtype} on this CPU build: {exc}")
    with torch.no_grad():
        got = wf._lean_block(blk, x, enc, temb, rot)
    assert got.dtype == want.dtype and torch.equal(want, got)


def test_lean_block_matches_stock_under_autograd():
    blk = _block(32, 64, 2, torch.float32)
    x, enc, temb, rot = _inputs(blk, 1, 12, 32, torch.float32)
    want = WanTransformerBlock.forward(blk, x, enc, temb, rot)
    got = wf._lean_block(blk, x, enc, temb, rot)
    assert torch.equal(want, got)
    (gw,) = torch.autograd.grad(want.sum(), blk.scale_shift_table)
    (gg,) = torch.autograd.grad(got.sum(), blk.scale_shift_table)
    assert torch.allclose(gw, gg, rtol = 1e-5, atol = 1e-6)


def test_lean_only_for_per_token_modulation(monkeypatch):
    blk = _block(32, 64, 2, torch.float32)
    _, _, temb4, _ = _inputs(blk, 1, 8, 32, torch.float32)
    _, _, temb3, _ = _inputs(blk, 1, 8, 32, torch.float32, per_token = False)
    assert wf._lean_ok(blk, temb4) is True
    assert wf._lean_ok(blk, temb3) is False
    for value in ("0", "off", "false"):
        monkeypatch.setenv(wf.WAN_LEAN_TEMB_ENV, value)
        assert wf._lean_ok(blk, temb4) is False


def _fake_wrapper(
    monkeypatch,
    *,
    eligible,
    verdict = True,
):
    monkeypatch.setattr(wf, "_kernels", lambda: {"modnorm": None})
    monkeypatch.setattr(wf, "_eligible", lambda *args: eligible)
    monkeypatch.setattr(wf, "_COUNTS", {"fused": 0, "stock": 0})
    monkeypatch.setattr(wf, "_LEAN_COUNTS", {"lean": 0})
    monkeypatch.setattr(wf, "_verify", lambda *args: verdict)
    calls = []

    def stock(blk, x, *args):
        calls.append("stock")
        return WanTransformerBlock.forward(blk, x, *args)

    return wf._make_forward(stock), calls


@pytest.mark.parametrize("why", ["ineligible", "self_check_mismatch"])
def test_stock_fallback_runs_lean_for_per_token_modulation(monkeypatch, why):
    forward, calls = _fake_wrapper(
        monkeypatch, eligible = why != "ineligible", verdict = why == "ineligible"
    )
    blk = _block(32, 64, 2, torch.float32)
    x, enc, temb, rot = _inputs(blk, 2, 10, 32, torch.float32)
    with torch.no_grad():
        want = WanTransformerBlock.forward(blk, x, enc, temb, rot)
        got = forward(blk, x, enc, temb, rot)
    assert torch.equal(want, got)
    assert calls == [] and wf.lean_count() == 1 and wf.counts()["stock"] == 1


def test_stock_fallback_keeps_stock_for_per_sample_modulation(monkeypatch):
    forward, calls = _fake_wrapper(monkeypatch, eligible = False)
    blk = _block(32, 64, 2, torch.float32)
    x, enc, temb, rot = _inputs(blk, 1, 10, 32, torch.float32, per_token = False)
    with torch.no_grad():
        forward(blk, x, enc, temb, rot)
    assert calls == ["stock"] and wf.lean_count() == 0


def test_lean_kill_switch_keeps_the_stock_call(monkeypatch):
    monkeypatch.setenv(wf.WAN_LEAN_TEMB_ENV, "0")
    forward, calls = _fake_wrapper(monkeypatch, eligible = False)
    blk = _block(32, 64, 2, torch.float32)
    x, enc, temb, rot = _inputs(blk, 1, 10, 32, torch.float32)
    with torch.no_grad():
        forward(blk, x, enc, temb, rot)
    assert calls == ["stock"] and wf.lean_count() == 0


def test_self_check_runs_on_a_bounded_token_slice(monkeypatch):
    """The fused-vs-stock check of a long call sees its first _VERIFY_TOKENS tokens only, every per-token input
    sliced alike and contiguous; a short call is checked whole."""
    monkeypatch.setattr(wf, "_VERIFY_TOKENS", 16)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    seen = []

    def record(tag):
        def run(blk, x, enc, temb, rot):
            seen.append(
                (
                    tag,
                    x.shape[1],
                    temb.shape[1],
                    rot[0].shape[1],
                    x.is_contiguous(),
                    temb.is_contiguous(),
                )
            )
            return x.clone()

        return run

    monkeypatch.setattr(wf, "_fused_forward", record("fused"))
    blk = _block(32, 64, 2, torch.float32)
    x, enc, temb, rot = _inputs(blk, 2, 50, 32, torch.float32)
    assert wf._verify(blk, (x, enc, temb, rot), record("stock")) is True
    assert seen == [("stock", 16, 16, 16, True, True), ("fused", 16, 16, 16, True, True)]
    seen.clear()
    x, enc, temb, rot = _inputs(blk, 1, 12, 32, torch.float32)
    assert wf._verify(blk, (x, enc, temb, rot), record("stock")) is True
    assert [s[1] for s in seen] == [12, 12]


def test_self_check_slice_keeps_the_rows_it_compares():
    x = torch.arange(2 * 40 * 4, dtype = torch.float32).reshape(2, 40, 4)
    temb = torch.arange(2 * 40 * 6 * 4, dtype = torch.float32).reshape(2, 40, 6, 4)
    cos = torch.arange(40 * 2, dtype = torch.float32).reshape(1, 40, 1, 2)
    enc = torch.zeros(2, 3, 4)
    old = wf._VERIFY_TOKENS
    try:
        wf._VERIFY_TOKENS = 8
        xs, es, ts, (cs, ss) = wf._verify_slice((x, enc, temb, (cos, cos)))
    finally:
        wf._VERIFY_TOKENS = old
    assert (
        torch.equal(xs, x[:, :8]) and torch.equal(ts, temb[:, :8]) and torch.equal(cs, cos[:, :8])
    )
    assert es is enc
    # a rotary the slice cannot follow keeps the whole call
    assert wf._verify_slice((x, enc, temb, (cos[:, :5], cos)))[0] is x


def test_verify_tokens_keeps_the_row_divisibility_class():
    assert wf._VERIFY_TOKENS % 16 == 0


class _LargestFloat32(torch.utils._python_dispatch.TorchDispatchMode):
    """Largest float32 tensor any op allocates under the mode (numel)."""

    def __init__(self):
        super().__init__()
        self.largest = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.dtype is torch.float32:
                self.largest = max(self.largest, t.numel())
        return out


def test_lean_block_never_builds_the_six_row_float32_modulation():
    """The C8 OOM: stock builds [B, L, 6, D] float32 (twice: temb.float() and the sum); lean at most [B, L, D]."""
    B, L, D = 1, 64, 32
    blk = _block(D, 2 * D, 2, torch.bfloat16)
    x, enc, temb, rot = _inputs(blk, B, L, D, torch.bfloat16)
    with torch.no_grad():
        with _LargestFloat32() as stock_mode:
            WanTransformerBlock.forward(blk, x, enc, temb, rot)
        with _LargestFloat32() as lean_mode:
            wf._lean_block(blk, x, enc, temb, rot)
    assert stock_mode.largest == B * L * 6 * D
    assert lean_mode.largest <= B * L * D
