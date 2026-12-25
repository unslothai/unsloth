# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video on a Ryzen AI Max: Auto INT8 attention also serves the reference model, and clips
of any length. CPU only: the attention block of ``_load_h3_modular_pipeline`` runs as written in video.py, and the strided
processors of a tiny real H3 transformer get calls of real clip lengths with both kernels faked."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest

for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
pytest.importorskip("accelerate")

import test_h3_int8_exact_start as E  # noqa: E402
import test_h3_video_blackwell_strided as S  # noqa: E402

from core.inference import diffusion_int8_attention as I8  # noqa: E402
from core.inference import video as V  # noqa: E402
from core.inference import video_minimax_h3_attn as A  # noqa: E402

REFERENCE_ENV = "UNSLOTH_H3_VIDEO_ROCM_INT8_REFERENCE"
# Rows of clips with 124 frames. 864x480: without a reference, with one picture (both read from a real clip) and with five.
# Over the old limit: 960x544 with one picture, 1344x768, 864x480 with one 5 s reference video.
SHORT, LONG = (15_431, 16_240, 19_480), (20_324, 37_727, 58_815)


def _load(monkeypatch, component):
    """The load's attention block on a Radeon card without a picked attention: what INT8 is offered to."""
    offered = []
    monkeypatch.setattr(
        A,
        "install_gfx1151_video_auto",
        lambda transformer, *a, **kw: offered.append((transformer, kw)) or 50,
    )
    pipe = types.SimpleNamespace(
        transformer = object(),
        transformer_ref = object(),
        scheduler = types.SimpleNamespace(_step_index = None),
    )
    policy = I8.resolve_policy(None)
    gate = A.H3Int8Gate(forced = False, auto = True, reason = None, exact_steps = 2)
    ns = dict(
        __name__ = V.__name__,
        __package__ = V.__package__,
        types = types,
        apply_attention_backend = lambda *a, **kw: None,
        speed_view = pipe,
        h3_attn_backend = None,
        logger = logging.getLogger(__name__),
        h3_probe_target = None,
        int8_attention = I8,
        h3_policy = policy,
        h3_fallback = None,
        pipe = pipe,
        denoiser_component = component,
        effective_speed = V.SPEED_DEFAULT,
        SPEED_OFF = V.SPEED_OFF,
        STRIDED_ATTN_ENV = A.STRIDED_ATTN_ENV,
        _enabled = A._enabled,
        strided_install_backend = A.strided_install_backend,
        h3_attn_levers = (),
        h3_int8_gate = gate,
        int8_forced = gate.forced,
        int8_auto = gate.auto,
        h3_torch_device = "cuda:0",
        denoiser_pinned = True,
        denoiser_streamed = False,
        dtype = torch.bfloat16,
        device = "cuda",
    )
    exec(compile(S._block_source(), "video.py:h3_attention_block", "exec"), ns)
    return pipe, offered, ns["h3_int8_modules"]


@pytest.mark.parametrize("component", ["transformer", "transformer_ref"])
def test_the_load_offers_int8_to_the_model_it_renders_with(monkeypatch, component):
    pipe, offered, modules = _load(monkeypatch, component)
    assert [(m, kw["resident"], kw.get("component")) for m, kw in offered] == [
        (getattr(pipe, component), True, component)
    ]
    assert modules == 50


# (platform, arch, switch) -> whether the reference model takes INT8
CARDS = [
    ("linux", "gfx1151", None, True),
    ("linux", "gfx1151", "0", False),
    ("linux", "gfx1201", None, False),
    ("win32", "gfx1151", None, False),
]


def _card(monkeypatch, platform, arch, switch):
    model, install, saved, _ = E._gfx1151_video_load(monkeypatch, {"native": 100.0, "int8": 52.0})
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(I8, "_gfx_arch", lambda index: arch)
    monkeypatch.setenv(A.SHARED_QKV_ENV, "0")  # the stand-in projections have no kernel to share
    if platform == "win32":
        monkeypatch.setenv(A.GFX1151_WIN_RACE_ENV, "1")
    if switch is None:
        monkeypatch.delenv(REFERENCE_ENV, raising = False)
    else:
        monkeypatch.setenv(REFERENCE_ENV, switch)
    return install, saved


@pytest.mark.parametrize("platform, arch, switch, takes", CARDS)
def test_only_the_measured_card_gives_the_reference_model_int8(
    monkeypatch, platform, arch, switch, takes
):
    install, saved = _card(monkeypatch, platform, arch, switch)
    assert install(component = "transformer_ref") == (50 if takes else 0)
    if not takes:
        assert all(m.processor is old for m, old in saved.items())
        assert install(component = "transformer") == 50


def _installed(
    monkeypatch,
    *card,
    component = "transformer_ref",
):
    """One attention module after the real install, on the tiny model's own sizes, and its
    processor from before; both kernels are recorded."""
    install, saved = _card(monkeypatch, *card)
    attn, stock = next(iter(saved.items()))
    assert install(component = component) == 50
    attn.heads, attn.head_dim = attn.to_q.out_features // 32, 32
    attn.processor._unsloth_int8 = True
    attn.processor._unsloth_int8_min_tokens = 15000
    ran = []
    monkeypatch.setattr(
        I8, "int8_attention_call", lambda q, k, v, *a: ran.append(("int8", q.shape[1])) or v
    )
    base = sys.modules[type(attn.processor).__mro__[1].__module__]
    monkeypatch.setattr(
        base,
        "dispatch_attention_fn",
        lambda q, k, v, *a, **kw: ran.append(("16-bit", q.shape[1])) or q + 2 * k + 3 * v,
    )

    def call(
        rows,
        batch = 1,
        processor = None,
    ):
        ran.clear()
        gen = torch.Generator().manual_seed(rows)
        hidden = torch.randn(batch, rows, attn.to_q.in_features, generator = gen)
        with torch.no_grad():
            out = (processor or attn.processor)(attn, hidden)
        ((kernel, seen),) = ran
        assert seen == rows
        return kernel, out

    return call, stock


def test_clips_of_any_length_run_int8(monkeypatch):
    call, _ = _installed(monkeypatch, "linux", "gfx1151", None)
    assert [call(rows)[0] for rows in (*SHORT, 20_001, *LONG)] == ["int8"] * 7
    # below the size the comparison was made for, and two clips at once: as before
    assert call(14_000)[0] == "16-bit" and call(15_431, batch = 2)[0] == "16-bit"


@pytest.mark.parametrize("rows", LONG)
def test_the_switch_brings_the_row_limit_back(monkeypatch, rows):
    monkeypatch.setenv(A.LONG_VIDEO_ENV, "0")
    call, stock = _installed(monkeypatch, "linux", "gfx1151", None)
    assert call(20_000)[0] == "int8"
    (now, new), (before, old) = call(rows), call(rows, processor = stock)
    assert now == before == "16-bit" and torch.equal(new, old)


@pytest.mark.parametrize("platform, arch", [("linux", "gfx1201"), ("win32", "gfx1151")])
def test_unmeasured_cards_keep_the_row_limit(monkeypatch, platform, arch):
    call, _ = _installed(monkeypatch, platform, arch, None, component = "transformer")
    assert [call(rows)[0] for rows in (15_431, 20_000, 20_001, *LONG)] == ["int8"] * 2 + [
        "16-bit"
    ] * 4


@pytest.mark.parametrize("rows", (*SHORT[1:], *LONG))
def test_the_first_two_steps_of_a_clip_stay_16_bit(monkeypatch, rows):
    ran = []
    monkeypatch.setattr(A, "_capturing_on", lambda device: False)
    monkeypatch.setattr(
        A, "_exact_attention", lambda q, k, v, kernel: ran.append("16-bit") or v.clone()
    )
    monkeypatch.setattr(
        I8, "int8_attention_impl", lambda q, k, v, fallback: ran.append("int8") or v.clone()
    )
    pipe = E._Pipe()
    model = E._tiny_model()
    blocks = torch.nn.ModuleList([b.attn for b in model.transformer_blocks])
    A.install_strided_attention(blocks, qk_rope = False, shared_qkv = False, stock_dispatch = True)
    for m in blocks:
        m.processor._unsloth_int8 = True
        m.processor._unsloth_gfx1151_video = True
    assert A.install_int8_exact_start(model, pipe, 2) == 2
    state = model.__dict__[A._EXACT_HOOK_ATTR]
    hidden = torch.zeros(1, rows, blocks[0].to_q.in_features)
    for index in (None, 1, 2, 3):
        pipe.scheduler._step_index = index
        A.int8_exact_start_tick_impl(state["flag"], state["key"])
        with torch.no_grad():
            blocks[0](hidden, None)
    assert ran == ["16-bit", "16-bit", "int8", "int8"]
