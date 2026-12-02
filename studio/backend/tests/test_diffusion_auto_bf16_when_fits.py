# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto keeps bf16 where it fits and the quantised path measured slower.

Denoiser: on a B200 (sm_100, exactly) FLUX.3 klein and MiniMax-H3-Image stay bf16 while the bf16 model is resident
(B200 images/min: FLUX.3 int8 70.0 vs bf16 80.3, H3-Image int8 21.6 vs bf16 36.4); Qwen-Image-2.1, sm_103 and every
other card keep their order, and explicit picks always win.

Text encoder: every family whose automatic encoder is int8 keeps the bf16 encoder when the card proves room for it,
H3-Image's 32B conditioner on its own planner and LTX-2.5's Gemma 4 on the video plan; the kill switch and explicit
picks win."""

from __future__ import annotations

import types

import pytest

from core.inference import diffusion_precision as prec
from core.inference import diffusion_transformer_quant as tq
from core.inference.diffusion_memory import OFFLOAD_GROUP, OFFLOAD_NONE

B200, B300, SM120, A100 = (10, 0), (10, 3), (12, 0), (8, 0)


@pytest.fixture(autouse = True)
def _no_kill_switch(monkeypatch):
    monkeypatch.delenv(prec.TE_BF16_AUTO_ENV, raising = False)


# ---- denoiser: the (family, capability) table ------------------------------------------------------------------


@pytest.mark.parametrize(
    "family, cap, kept",
    [
        ("flux.3-klein", B200, True),
        ("minimax-h3-image", B200, True),
        ("flux.3-klein", B300, False),
        ("minimax-h3-image", B300, False),
        ("flux.3-klein", SM120, False),
        ("minimax-h3-image", SM120, False),
        ("flux.3-klein", A100, False),
        ("minimax-h3-image", (9, 0), False),
        # int8 wins on a B200 here (1.46 vs 1.70 s per image).
        ("qwen-image-2.1", B200, False),
        ("flux.3-klein-base", B200, False),
        ("flux.3-klein", None, False),
    ],
)
def test_capability_table(family, cap, kept):
    reason = tq.auto_bf16_when_resident_cap_reason(family, cap)
    assert (reason is not None) is kept
    if kept:
        assert "measured slower" in reason


def test_family_wide_reason_is_unchanged():
    # The family-wide lookup keeps its one-argument form and knows nothing of the capability rows.
    assert tq.auto_bf16_when_resident_reason("lumina-2") is not None
    assert tq.auto_bf16_when_resident_reason("flux.3-klein") is None
    assert tq.auto_bf16_when_resident_cap_reason("lumina-2", SM120) is None


def _family(name):
    from core.inference.diffusion_families import _FAMILIES
    return next(f for f in _FAMILIES if f.name == name)


def _target(
    monkeypatch,
    cap,
    backend = "cuda",
):
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: cap)
    return types.SimpleNamespace(backend = backend, device = "cuda", ordinal = None)


def _resident_plan(
    required = 30_000,
    budget = 170_000,
    policy = OFFLOAD_NONE,
):
    return types.SimpleNamespace(
        offload_policy = policy,
        estimates = {"resident_required_mib": required, "safe_device_budget_mib": budget},
    )


@pytest.mark.parametrize(
    "cap, backend, kept",
    [
        (B200, "cuda", True),
        (B300, "cuda", False),
        (SM120, "cuda", False),
        (A100, "cuda", False),
        # A ROCm target's capability is a gfx version: never read as sm_100.
        (B200, "rocm", False),
    ],
)
def test_flux3_klein_auto_keeps_bf16_only_on_sm100(monkeypatch, cap, backend, kept):
    from core.inference import diffusion as d

    fam = _family("flux.3-klein")
    target = _target(monkeypatch, cap, backend)
    reason = d._auto_keeps_bf16_reason(fam, "pipeline", None, target)
    assert (reason is not None) is kept
    eager = d._auto_quant_eager_reason(fam, _resident_plan(), None, "pipeline", None, target)
    assert (eager is not None) is kept
    if kept:
        assert "measured slower" in eager
    # No target (the historical call): the ladder decides, as before.
    assert d._auto_keeps_bf16_reason(fam, "pipeline", None) is None


def test_flux3_klein_sm100_keeps_int8_when_bf16_does_not_fit(monkeypatch):
    from core.inference import diffusion as d

    fam = _family("flux.3-klein")
    target = _target(monkeypatch, B200)
    offloads = _resident_plan(policy = OFFLOAD_GROUP)
    too_big = _resident_plan(required = 200_000, budget = 170_000)
    for plan in (offloads, too_big):
        assert d._auto_quant_eager_reason(fam, plan, None, "pipeline", None, target) is None


def test_qwen_image_21_keeps_its_int8_pick_on_sm100(monkeypatch):
    from core.inference import diffusion as d

    fam = _family("qwen-image-2.1")
    target = _target(monkeypatch, B200)
    assert d._auto_quant_eager_reason(fam, _resident_plan(), None, "pipeline", None, target) is None


def test_sm100_ladder_itself_is_unchanged():
    # The table only gates AUTO when bf16 fits; the ladder (offload fallback, explicit picks) keeps int8 first.
    assert tq._auto_scheme_order("flux.3-klein", "cuda", B200)[0] == tq.TQ_INT8
    assert tq._auto_scheme_order("flux.3-klein", "cuda", B300)[0] == tq.TQ_FP8


# ---- denoiser: MiniMax-H3-Image's own resolver ---------------------------------------------------------------


@pytest.fixture
def h3i(monkeypatch):
    pytest.importorskip("torchao")
    import torch

    import core._torchao_stub as stub
    from core.inference import diffusion_minimax_h3_image as h3i

    monkeypatch.setattr(stub, "torch_is_rocm", lambda: False)
    monkeypatch.delenv(h3i.VRAM_BUDGET_ENV, raising = False)
    monkeypatch.delenv(h3i.HOST_BUDGET_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return h3i


def _card(
    monkeypatch,
    cap,
    total_gb = None,
):
    import torch
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: cap)
    if total_gb is not None:
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda dev = None: (int(total_gb * 1e9), int(total_gb * 1e9))
        )


@pytest.mark.parametrize(
    "cap, expected", [(B200, None), (B300, "int8"), (SM120, "int8"), (A100, "int8")]
)
def test_h3_image_auto_dit(h3i, monkeypatch, cap, expected):
    _card(monkeypatch, cap)
    te = h3i.te_gb_for("int8")
    got, reason = h3i.resolve_dit_scheme(
        None, device = "cuda", vram_gb = 190.0, host_gb = 512.0, te_gb = te
    )
    assert got == expected, reason
    if expected is None:
        assert "measured slower" in reason


def test_h3_image_sm100_keeps_int8_where_bf16_would_not_stay(h3i, monkeypatch):
    _card(monkeypatch, B200)
    # The existing fit rule: bf16 only while the DiT stays on the card (an encoder may stream past it).
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 40.0)[0] == "int8"
    te = h3i.te_gb_for(None)
    assert (
        h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 47.0, host_gb = 512.0, te_gb = te)[0]
        == "int8"
    )
    assert (
        h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 80.0, host_gb = 512.0, te_gb = te)[0]
        is None
    )


def test_h3_image_sm100_explicit_picks_win(h3i, monkeypatch):
    _card(monkeypatch, B200)
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 190.0)[0] == "int8"
    assert h3i.resolve_dit_scheme("fp8", device = "cuda", vram_gb = 190.0)[0] == "fp8"
    assert h3i.resolve_dit_scheme("bf16", device = "cuda", vram_gb = 190.0)[0] is None


# ---- text encoder: every int8-auto family -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "family",
    [
        "qwen-image",
        "qwen-image-2.1",
        "flux.3-klein",
        "flux.3-klein-base",
        "krea-2",
        "qwen-image-edit",
    ],
)
def test_te_bf16_auto_wanted_for_every_int8_auto_family(family):
    fam = _family(family)
    assert prec.normalize_te_quant(fam.te_quant_auto) == prec.TE_QUANT_INT8
    assert prec.te_bf16_auto_wanted(None, family, fam.te_quant_auto, "pipeline") is True
    assert prec.te_bf16_auto_wanted("auto", family, fam.te_quant_auto, "pipeline") is True
    for explicit in ("none", "off", "int8", "fp8"):
        assert prec.te_bf16_auto_wanted(explicit, family, fam.te_quant_auto, "pipeline") is False
    assert prec.te_bf16_auto_wanted(None, family, fam.te_quant_auto, "gguf") is False


def test_te_bf16_auto_never_overrides_a_non_int8_default():
    assert prec.te_bf16_auto_wanted(None, "flux.1-kontext", "fp8", "pipeline") is False
    assert prec.te_bf16_auto_wanted(None, "flux.2-klein", None, "pipeline") is False


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_te_kill_switch_covers_the_new_families(monkeypatch, value):
    monkeypatch.setenv(prec.TE_BF16_AUTO_ENV, value)
    for family in ("flux.3-klein", "qwen-image-2.1", "krea-2"):
        assert prec.te_bf16_auto_wanted(None, family, "int8", "pipeline") is False


# ---- text encoder: H3-Image's 32B conditioner ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "cap, total_gb, expected",
    [
        # B200: bf16 DiT 40.3 + bf16 conditioner 51.5 + VAE + working set ~98.6 GB, +10% margin.
        (B200, 191.5, True),
        (B300, 288.0, True),
        # H100 / A100 80 GB: even the int8 DiT beside the bf16 conditioner leaves less than the margin.
        ((9, 0), 85.5, False),
        (A100, 85.1, False),
        # RTX PRO 6000 96 GB: int8 DiT 21.9 + conditioner 51.5 + ~6.8 = 80.2 GB, +8.0 margin.
        (SM120, 101.9, True),
        (SM120, 50.0, False),
        ((8, 9), 24.0, False),
    ],
)
def test_h3_image_te_bf16_auto_by_card(h3i, monkeypatch, cap, total_gb, expected):
    _card(monkeypatch, cap, total_gb)
    fits, why = h3i.planned_te_bf16_auto(None, "cuda", None)
    assert fits is expected, why


def test_h3_image_te_bf16_auto_explicit_and_kill_switch(h3i, monkeypatch):
    _card(monkeypatch, B200, 191.5)
    assert h3i.planned_te_bf16_auto(None, "cuda", "auto")[0] is True
    for explicit in ("int8", "none", "bf16"):
        assert h3i.planned_te_bf16_auto(None, "cuda", explicit)[0] is False
    assert h3i.planned_te_bf16_auto(None, "cpu", None)[0] is False
    monkeypatch.setenv(prec.TE_BF16_AUTO_ENV, "0")
    assert h3i.planned_te_bf16_auto(None, "cuda", None)[0] is False


def test_h3_image_te_fit_edge(h3i):
    need = h3i.dit_gb_for(None) + h3i.te_gb_for(None) + h3i.H3_IMAGE_VAE_GB
    need += h3i.activation_gb(2048, 2048) + 1.5
    assert h3i.te_bf16_fits(need * 1.11, h3i.dit_gb_for(None))[0] is True
    assert h3i.te_bf16_fits(need * 1.05, h3i.dit_gb_for(None))[0] is False
    assert h3i.te_bf16_fits(None, h3i.dit_gb_for(None))[0] is False


# ---- text encoder: LTX-2.5's Gemma 4 on the video plan --------------------------------------------------------------


def _video_plan(
    required,
    budget,
    *,
    policy = OFFLOAD_NONE,
    stream = False,
):
    return types.SimpleNamespace(
        offload_policy = policy,
        stream_text_encoders = stream,
        secondary_ordinal = None,
        device_memory = types.SimpleNamespace(memory_kind = "discrete_vram"),
        estimates = {"resident_required_mib": required, "safe_device_budget_mib": budget},
    )


def _video_family(name):
    from core.inference.video_families import _FAMILIES
    return next(f for f in _FAMILIES if f.name == name)


@pytest.fixture
def ltx(monkeypatch):
    from core.inference import video
    from core.inference import video_ltx25

    monkeypatch.delenv(video_ltx25.LTX25_TE_QUANT_ENV, raising = False)
    card = {"plan": None, "seen": []}

    def seed_plan(fam, **kwargs):
        card["seen"].append(kwargs)
        return card["plan"]

    monkeypatch.setattr(video, "_video_seed_plan", seed_plan)
    monkeypatch.setattr(
        video,
        "resolve_diffusion_device_target",
        lambda *a, **k: types.SimpleNamespace(device = "cuda", ordinal = None, backend = "cuda"),
    )
    backend = object.__new__(video.VideoBackend)
    backend._state = None
    fam = _video_family("ltx-2.5")

    def ask(
        request = None,
        *,
        plan,
        speed_mode = None,
        family = fam,
        kind = "pipeline",
    ):
        card["plan"] = plan
        return backend._ltx25_te_bf16_auto(
            family, kind, "Lightricks/LTX-2.5", request, speed_mode = speed_mode
        )

    ask.seen = card["seen"]
    return ask


def test_ltx25_keeps_bf16_gemma_when_it_fits(ltx):
    assert ltx(plan = _video_plan(60_000, 170_000)) is True
    # Priced with the bf16 encoder and the bf16 DiT.
    assert ltx.seen[-1]["text_encoder_quant"] == "none"
    assert ltx.seen[-1]["scheme"] is None
    assert ltx("auto", plan = _video_plan(60_000, 170_000)) is True


@pytest.mark.parametrize(
    "plan",
    [
        None,
        _video_plan(60_000, 64_000),
        _video_plan(60_000, 170_000, policy = OFFLOAD_GROUP),
        _video_plan(60_000, 170_000, stream = True),
    ],
)
def test_ltx25_keeps_int8_gemma_without_proven_room(ltx, plan):
    assert ltx(plan = plan) is False


def test_ltx25_explicit_speed_off_and_kill_switch_win(ltx, monkeypatch):
    roomy = _video_plan(60_000, 170_000)
    for explicit in ("int8", "none", "off"):
        assert ltx(explicit, plan = roomy) is False
    assert ltx(plan = roomy, speed_mode = "off") is False
    assert ltx(plan = roomy, kind = "gguf") is False
    monkeypatch.setenv(prec.TE_BF16_AUTO_ENV, "0")
    assert ltx(plan = roomy) is False


def test_ltx25_rule_is_ltx25_only(ltx):
    assert ltx(plan = _video_plan(60_000, 170_000), family = _video_family("ltx-2")) is False


# ---- the download plan stages the encoder the load opens ----------------------------------------------------------


class _PlannedTe(Exception):
    pass


def _planned_te(monkeypatch, repo, room):
    from core.inference import diffusion as dmod

    b = object.__new__(dmod.DiffusionBackend)
    for name in ("flux2_pick_mismatch", "flux3_pick_mismatch", "speech_pick_refusal"):
        monkeypatch.setattr(dmod, name, lambda *_a, **_k: None)
    monkeypatch.setattr(b, "_comfy_text_encoders", lambda *_a, **_k: None, raising = False)
    monkeypatch.setattr(b, "_te_bf16_auto_room", lambda *_a, **_k: room, raising = False)
    monkeypatch.setattr(b, "_h3_image_te_bf16_auto", lambda *_a, **_k: room, raising = False)

    def planned(*args, **_k):
        raise _PlannedTe(args)

    monkeypatch.setattr(b, "_te_prequant_plan_files", planned, raising = False)
    monkeypatch.setattr(b, "_h3_image_te_plan_files", planned, raising = False)
    with pytest.raises(_PlannedTe) as seen:
        b.download_plan(repo, memory_verdict = False)
    return seen.value.args[0]


@pytest.mark.parametrize("family", ["flux.3-klein", "qwen-image-2.1", "krea-2"])
@pytest.mark.parametrize("room, expected", [(True, None), (False, "int8")])
def test_download_plan_stages_bf16_encoder_on_room(monkeypatch, family, room, expected):
    # _te_prequant_plan_files(fam, te_quant, ...): None stages the dense encoder, "int8" the hosted file.
    args = _planned_te(monkeypatch, _family(family).base_repo, room)
    assert args[1] == expected


@pytest.mark.parametrize("room, expected", [(True, "none"), (False, None)])
def test_h3_image_download_plan_stages_bf16_conditioner_on_room(monkeypatch, room, expected):
    # _h3_image_te_plan_files(request, ...): "none" stages the released conditioner, unset the hosted int8 one.
    from core.inference.diffusion_minimax_h3_image import H3_IMAGE_BASE_REPO
    assert _planned_te(monkeypatch, H3_IMAGE_BASE_REPO, room)[0] == expected
