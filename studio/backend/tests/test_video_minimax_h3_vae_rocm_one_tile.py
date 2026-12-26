# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video decode on Strix Halo: one tile per call, late bias, INT8 attention; Windows needs padded weights."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import diffusion_int8_attention as IA  # noqa: E402
from core.inference import video_minimax_h3_vae as H  # noqa: E402
from test_video_minimax_h3_vae_swiglu_int8 import _FakeBlock  # noqa: E402

LATE_BIAS_ENV = "UNSLOTH_H3_VAE_LATE_BIAS"
INT8_ATTENTION_ENV = "UNSLOTH_H3_VAE_INT8_ATTENTION"
NEW = {"late_bias", "int8_attention"}


@pytest.fixture
def card(monkeypatch):
    """``card(arch)``: a ROCm card of that arch with 90 GB free, on Linux; ``card(None)``: an NVIDIA card."""
    for name in (
        LATE_BIAS_ENV,
        INT8_ATTENTION_ENV,
        H.H3_VAE_INT8_ENV,
        H.H3_VAE_TILE_BATCH_ENV,
        H.H3_VAE_FAST_ENV,
        IA.INT8_ATTENTION_ENV,
    ):
        monkeypatch.delenv(name, raising = False)

    def make(arch, platform = "linux"):
        from core.inference import diffusion_memory, rocm_bf16, rocm_card_room

        # H's own sys: the real one also steers pathlib and subprocess
        monkeypatch.setattr(H, "sys", types.SimpleNamespace(platform = platform))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: arch is not None)
        monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _i: arch or "")
        monkeypatch.setattr(rocm_card_room, "mem_get_info", lambda _d: (90 << 30, 96 << 30))
        monkeypatch.setattr(diffusion_memory, "user_budget_reserve_bytes", lambda *_a: 0)

    return make


def _latent():
    device = types.SimpleNamespace(type = "cuda", index = 0)
    return types.SimpleNamespace(is_cuda = True, device = device, shape = (1, 24, 7, 16, 16))


@pytest.mark.parametrize("arch, tiles", [("gfx1151", 1), ("gfx1100", 4), ("gfx1201", 4), (None, 4)])
def test_only_strix_halo_decodes_one_tile_per_call(card, arch, tiles):
    card(arch)
    assert H._tile_batch_size(_latent()) == tiles


def test_the_tile_switch_still_wins_on_strix_halo(card, monkeypatch):
    card("gfx1151")
    monkeypatch.setenv(H.H3_VAE_TILE_BATCH_ENV, "3")
    assert H._tile_batch_size(_latent()) == 3


class AutoencoderKLMiniMaxH3(torch.nn.Module):
    def __init__(self, dtype = torch.bfloat16):
        super().__init__()
        torch.manual_seed(3)
        self.decoder = torch.nn.Module()
        self.decoder.transformer_blocks = torch.nn.ModuleList(
            [_FakeBlock(256).to(dtype) for _ in range(3)]
        )


def _apply(
    monkeypatch,
    speed_mode = "default",
    ok = True,
    padded = False,
    int8_policy = None,
):
    monkeypatch.setattr(H, "cuda_fast_path_available", lambda vae = None: True)
    for name in ("_install_encoder", "_install_decoder", "_install_tile_batch"):
        monkeypatch.setattr(H, name, lambda vae, *a, **k: True)
    monkeypatch.setattr(H, "_install_int8_decoder", lambda vae, *a, **k: 0)
    checks = []
    monkeypatch.setattr(
        IA, "verdict", lambda *a, **k: checks.append((a[1:], k.get("timed"))) or {"ok": ok}
    )
    vae = AutoencoderKLMiniMaxH3()
    if padded:
        for lin in (m for m in vae.modules() if type(m) is torch.nn.Linear):
            lin.weight.data = torch.nn.functional.pad(lin.weight.data, (0, 64))[:, :-64]
    got = H.apply_h3_vae_speedups(
        vae, speed_mode = speed_mode, workflow = "t2va", int8_policy = int8_policy
    )
    return vae.decoder, set(got) & NEW, checks


def test_strix_halo_engages_both_levers(card, monkeypatch):
    card("gfx1151")
    decoder, got, checks = _apply(monkeypatch)
    assert got == NEW
    assert decoder._unsloth_late_bias and decoder._unsloth_int8_attention
    assert checks == [((torch.bfloat16, 4, 64), False)]


def test_unpadded_weights_keep_the_decode_on_windows(card, monkeypatch):
    card("gfx1151", "win32")
    decoder, got, checks = _apply(monkeypatch)
    assert not got and not checks
    assert H._tile_batch_size(_latent(), decoder) == 4
    assert not hasattr(decoder, "_unsloth_late_bias")
    assert not hasattr(decoder, "_unsloth_int8_attention")
    seen, linear = [], torch.nn.functional.linear
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda x, w, b = None: seen.append(b is not None) or linear(x, w, b),
    )
    _stack(decoder.float())
    assert seen == [True] * 18  # every multiply adds its own bias
    monkeypatch.setenv(LATE_BIAS_ENV, "1")
    monkeypatch.setenv(INT8_ATTENTION_ENV, "1")
    assert _apply(monkeypatch)[1] == NEW


def test_padded_weights_bring_one_tile_and_late_bias_to_windows(card, monkeypatch):
    card("gfx1151", "win32")
    decoder, got, checks = _apply(monkeypatch, padded = True)
    assert (
        got == {"late_bias"} and not checks
    )  # INT8 attention gains nothing there and its check delays the load
    assert decoder._unsloth_late_bias and not hasattr(decoder, "_unsloth_int8_attention")
    assert H._tile_batch_size(_latent(), decoder) == 1
    monkeypatch.setenv(LATE_BIAS_ENV, "0")
    assert not _apply(monkeypatch, padded = True)[1]
    monkeypatch.setenv(INT8_ATTENTION_ENV, "1")
    assert _apply(monkeypatch, padded = True)[1] == {"int8_attention"}


@pytest.mark.parametrize(
    "arch, platform", [("gfx1100", "win32"), (None, "win32"), ("gfx1151", "darwin")]
)
def test_padded_weights_change_nothing_elsewhere(card, monkeypatch, arch, platform):
    card(arch, platform)
    decoder, got, checks = _apply(monkeypatch, padded = True)
    assert not got and not checks
    assert H._tile_batch_size(_latent(), decoder) == 4


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201", None])
def test_other_cards_keep_their_decode(card, monkeypatch, arch):
    card(arch)
    decoder, got, checks = _apply(monkeypatch)
    assert not got and not checks
    assert not hasattr(decoder, "_unsloth_late_bias")
    assert not hasattr(decoder, "_unsloth_int8_attention")


@pytest.mark.parametrize("arch", ["gfx1201", None])
def test_the_switches_turn_the_levers_on_for_other_cards(card, monkeypatch, arch):
    card(arch)
    monkeypatch.setenv(LATE_BIAS_ENV, "1")
    assert _apply(monkeypatch)[1] == {"late_bias"}
    monkeypatch.setenv(INT8_ATTENTION_ENV, "1")
    assert _apply(monkeypatch)[1] == NEW


@pytest.mark.parametrize(
    "env, value, left",
    [
        (LATE_BIAS_ENV, "0", {"int8_attention"}),
        (INT8_ATTENTION_ENV, "0", {"late_bias"}),
        ("UNSLOTH_H3_VAE_INT8", "0", {"late_bias"}),
        (IA.INT8_ATTENTION_ENV, "0", {"late_bias"}),
    ],
)
def test_each_switch_turns_off_its_own_lever(card, monkeypatch, env, value, left):
    card("gfx1151")
    monkeypatch.setenv(env, value)
    assert _apply(monkeypatch)[1] == left


@pytest.mark.parametrize(
    "choice, env, left",
    [
        ("off", None, {"late_bias"}),
        ("off", "1", {"late_bias"}),
        ("auto", None, NEW),
        ("auto", "0", {"late_bias"}),
        ("on", "0", NEW),
    ],
)
def test_the_int8_attention_choice_of_the_load_reaches_the_decoder(
    card, monkeypatch, choice, env, left
):
    card("gfx1151")
    if env is not None:
        monkeypatch.setenv(IA.INT8_ATTENTION_ENV, env)
    assert _apply(monkeypatch, int8_policy = IA.resolve_policy(choice))[1] == left


def test_the_h3_load_passes_its_int8_attention_choice():
    import ast

    source = Path(H.__file__).with_name("video.py").read_text(encoding = "utf-8")
    (call,) = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "apply_h3_vae_speedups"
    ]
    passed = {k.arg: getattr(k.value, "id", None) for k in call.keywords}
    assert passed["int8_policy"] == "int8_policy"


def test_the_eager_tier_and_a_failed_check_keep_16_bit_attention(card, monkeypatch):
    card("gfx1151")
    assert _apply(monkeypatch, speed_mode = "eager")[1] == {"late_bias"}
    assert _apply(monkeypatch, ok = False)[1] == {"late_bias"}


def _stack(decoder, dtype = torch.float32):
    torch.manual_seed(5)
    hidden = torch.randn(1, 40, 256, dtype = dtype)
    angles = torch.rand(1, 40, 48) * 6.28
    with torch.no_grad():
        return H._fast_block_stack(
            decoder, hidden, angles.cos().to(dtype), angles.sin().to(dtype), dtype
        )


def test_late_bias_gives_the_same_blocks_and_no_multiply_adds_one(monkeypatch):
    decoder = AutoencoderKLMiniMaxH3(torch.float32).decoder
    want = _stack(decoder)
    linear, seen = torch.nn.functional.linear, []
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda x, w, b = None: seen.append(b is not None) or linear(x, w, b),
    )
    decoder._unsloth_late_bias = True
    got = _stack(decoder)
    assert seen == [False] * 18  # 3 blocks x (q, k, v, out, two of the feed-forward)
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)


def test_a_hooked_linear_adds_its_own_bias():
    decoder = AutoencoderKLMiniMaxH3(torch.float32).decoder
    want = _stack(decoder)
    decoder._unsloth_late_bias = True
    ran = []
    block = decoder.transformer_blocks[1]
    block.attn.to_q.register_forward_pre_hook(lambda *_a: ran.append("hook"))
    down, own = block.ff.net[2], block.ff.net[2].forward
    down.forward = lambda x: ran.append("wrapped") or own(x)
    got = _stack(decoder)
    assert ran == ["hook", "wrapped"]
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)


def test_int8_attention_takes_every_block(monkeypatch):
    decoder = AutoencoderKLMiniMaxH3(torch.float32).decoder
    want = _stack(decoder)
    shapes = []

    def attention(q, k, v):
        shapes.append(tuple(q.shape))
        return IA.reference_attention(q, k, v)

    monkeypatch.setattr(IA, "int8_attention_impl", attention)
    decoder._unsloth_int8_attention = True
    got = _stack(decoder)
    assert shapes == [(1, 40, 4, 64)] * 3
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)


needs_card = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")


@needs_card
def test_the_kernels_add_the_bias_on_a_card():
    torch.manual_seed(0)
    dtype, heads = torch.bfloat16, 4
    x = torch.randn(2, 100, 256, device = "cuda", dtype = dtype)
    b = torch.randn(256, device = "cuda", dtype = dtype)
    full = x.float() + b.float()
    angles = (torch.rand(200, 24, device = "cuda") * 6.28).tile(2)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    got = x.clone()
    H._qk_norm_rope_(got, cos, sin, heads, 1e-5, b)
    want = H.qk_norm_rope_reference(full, cos, sin, heads, 1e-5)
    torch.testing.assert_close(got.float(), want.float(), rtol = 2e-2, atol = 2e-2)
    hidden, gate = full.chunk(2, dim = -1)
    want = hidden * torch.nn.functional.silu(gate)
    torch.testing.assert_close(H._swiglu(x, b).float(), want, rtol = 2e-2, atol = 2e-2)
    norm = torch.nn.RMSNorm(256, eps = 1e-5).cuda()
    h, scale = torch.randn(2, 100, 256, device = "cuda"), torch.randn(256, device = "cuda")
    want_h = h + full * scale
    with torch.no_grad():
        got_n = H._add_rmsnorm(h, x, scale, norm, dtype, b)
        torch.testing.assert_close(h, want_h, rtol = 1e-5, atol = 1e-5)
        torch.testing.assert_close(got_n.float(), norm(want_h), rtol = 1e-2, atol = 1e-2)


def test_this_suite_imports_its_own_tree():
    backend = Path(__file__).resolve().parents[1]
    assert Path(H.__file__).resolve().is_relative_to(backend), H.__file__
