# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    assert tq._auto_scheme_order("flux.3-klein", "cuda", B200)[0] == tq.TQ_INT8
    assert tq._auto_scheme_order("flux.3-klein", "cuda", B300)[0] == tq.TQ_FP8


@pytest.fixture
def h3i(monkeypatch):
    pytest.importorskip("torchao")
    import torch

    import core._torchao_stub as stub
    from core.inference import diffusion_minimax_h3_image as h3i

    monkeypatch.setattr(stub, "torch_is_rocm", lambda: False)
    monkeypatch.delenv(h3i.VRAM_BUDGET_ENV, raising = False)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "512")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return h3i


def _card(
    monkeypatch,
    cap,
    total_gb = None,
    integrated = False,
):
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: cap)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev = None: types.SimpleNamespace(integrated = integrated),
    )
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


@pytest.mark.parametrize(
    "cap, total_gb, expected",
    [
        (B200, 191.5, True),
        (B300, 288.0, True),
        # H100 / A100 80 GB: even the int8 DiT leaves no room for the bf16 conditioner.
        ((9, 0), 85.5, False),
        (A100, 85.1, False),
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


def test_h3_image_te_bf16_auto_needs_host_room(h3i, monkeypatch):
    _card(monkeypatch, B200, 191.5)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "40")
    fits, why = h3i.planned_te_bf16_auto(None, "cuda", None)
    assert fits is False and "system memory" in why
    te = h3i.te_gb_for(None)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, str(te + 2.0))
    fits, why = h3i.planned_te_bf16_auto(None, "cuda", None)
    assert fits is False and "per prompt" in why
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "400")
    assert h3i.planned_te_bf16_auto(None, "cuda", None)[0] is True


def test_h3_image_te_fit_edge(h3i):
    need = h3i.dit_gb_for(None) + h3i.te_gb_for(None) + h3i.H3_IMAGE_VAE_GB
    need += h3i.activation_gb(2048, 2048) + 1.5
    assert h3i.te_bf16_fits(need * 1.11, h3i.dit_gb_for(None))[0] is True
    assert h3i.te_bf16_fits(need * 1.05, h3i.dit_gb_for(None))[0] is False
    assert h3i.te_bf16_fits(None, h3i.dit_gb_for(None))[0] is False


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
    args = _planned_te(monkeypatch, _family(family).base_repo, room)
    assert args[1] == expected


@pytest.mark.parametrize("room, expected", [(True, "none"), (False, None)])
def test_h3_image_download_plan_stages_bf16_conditioner_on_room(monkeypatch, room, expected):
    from core.inference.diffusion_minimax_h3_image import H3_IMAGE_BASE_REPO
    assert _planned_te(monkeypatch, H3_IMAGE_BASE_REPO, room)[0] == expected


@pytest.mark.parametrize("probe, expected", [(True, "none"), (False, None)])
def test_ltx25_download_plan_honours_the_probe_gate(monkeypatch, probe, expected):
    from core.inference import video

    calls = []
    b = object.__new__(video.VideoBackend)
    b._state = None
    monkeypatch.setattr(
        b, "_ltx25_te_bf16_auto", lambda *a, **k: calls.append(a) or True, raising = False
    )

    def planned(fam, te, **_k):
        raise _PlannedTe(te)

    monkeypatch.setattr(video, "video_te_quant_request", planned)
    with pytest.raises(_PlannedTe) as seen:
        b.download_plan(
            _video_family("ltx-2.5").base_repo, family_override = "ltx-2.5", allow_device_probe = probe
        )
    assert seen.value.args[0] == expected
    assert bool(calls) is probe


def test_h3_image_cache_only_without_dense_dit_keeps_hosted_int8(h3i, monkeypatch):
    _card(monkeypatch, B200)
    kw = dict(device = "cuda", vram_gb = 190.0, host_gb = 512.0, te_gb = h3i.te_gb_for("int8"))
    assert h3i.resolve_dit_scheme(None, **kw)[0] is None
    assert h3i.resolve_dit_scheme(None, measured_bf16 = False, **kw)[0] == "int8"


def test_dense_dit_cached(h3i, tmp_path):
    import json

    tdir = tmp_path / "transformer"
    tdir.mkdir()
    (tdir / "config.json").write_text("{}")
    (tdir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}})
    )
    assert h3i.dense_dit_cached(tmp_path) is False
    (tdir / "s1.safetensors").write_bytes(b"")
    (tdir / "s2.safetensors").write_bytes(b"")
    assert h3i.dense_dit_cached(tmp_path) is False
    (tmp_path / h3i.PDD_HEADS_FILE).write_bytes(b"")
    assert h3i.dense_dit_cached(tmp_path) is True


# Platform matrix (spoofed devices, CPU only).
GFX1151, GFX1030, GFX942 = (11, 5), (10, 3), (9, 4)


@pytest.mark.parametrize("cap", [B200, B300, GFX1151, GFX1030, GFX942, (10, 0)])
def test_sm100_denoiser_rule_never_matches_a_rocm_target(monkeypatch, cap):
    from core.inference import diffusion as d
    for name in ("flux.3-klein", "minimax-h3-image"):
        target = _target(monkeypatch, cap, "rocm")
        assert d._auto_keeps_bf16_reason(_family(name), "pipeline", None, target) is None
        assert (
            d._auto_quant_eager_reason(
                _family(name), _resident_plan(), None, "pipeline", None, target
            )
            is None
        )


@pytest.mark.parametrize("family", ["flux.3-klein", "minimax-h3-image"])
def test_sm100_denoiser_rule_skips_sm103(family):
    assert tq.auto_bf16_when_resident_cap_reason(family, B300) is None
    assert B300 == (10, 3)


@pytest.mark.parametrize("cap", [(10, 0), GFX1151])
def test_h3_image_resolver_on_rocm_takes_the_fit_path(h3i, monkeypatch, cap):
    import core._torchao_stub as stub

    _card(monkeypatch, cap)
    monkeypatch.setattr(stub, "torch_is_rocm", lambda: True)
    kw = dict(device = "cuda", vram_gb = 190.0, host_gb = 512.0, te_gb = h3i.te_gb_for("int8"))
    got, reason = h3i.resolve_dit_scheme(None, **kw)
    assert "measured slower" not in reason
    assert (got, reason) == h3i._auto_scheme_by_fit(190.0, 2048, 2048, 512.0, kw["te_gb"], 1)


@pytest.mark.parametrize("kind", ["unified_memory", "system_memory", "unknown", None])
def test_te_bf16_auto_fits_refuses_non_discrete_memory(kind):
    plan = types.SimpleNamespace(
        offload_policy = OFFLOAD_NONE,
        stream_text_encoders = False,
        secondary_ordinal = None,
        device_memory = types.SimpleNamespace(memory_kind = kind),
        estimates = {"resident_required_mib": 1_000, "safe_device_budget_mib": 10_000_000},
    )
    fits, why = prec.te_bf16_auto_fits(plan)
    assert fits is False and "memory kind" in why


def test_h3_image_te_bf16_auto_refuses_unified_memory(h3i, monkeypatch):
    # gfx1151 / Jetson: free VRAM can read as the whole RAM pool, so a VRAM fit proves nothing.
    _card(monkeypatch, GFX1151, 512.0, integrated = True)
    fits, why = h3i.planned_te_bf16_auto(None, "cuda", None)
    assert fits is False and "unified" in why
    _card(monkeypatch, GFX942, 191.5, integrated = False)
    assert h3i.planned_te_bf16_auto(None, "cuda", None)[0] is True


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_h3_image_te_bf16_auto_off_cuda(h3i, device):
    assert h3i.planned_te_bf16_auto(None, device, None)[0] is False


@pytest.mark.parametrize("device, kind", [("mps", "unified_memory"), ("cpu", "system_memory")])
def test_te_bf16_auto_room_on_mps_and_cpu_keeps_int8(monkeypatch, device, kind):
    from core.inference import diffusion as d

    b = object.__new__(d.DiffusionBackend)
    monkeypatch.setattr(b, "_pipeline_planned_denoiser_scheme", lambda *a, **k: None, raising = False)
    monkeypatch.setattr(
        b,
        "_target_for_ordinal",
        lambda *a, **k: types.SimpleNamespace(device = device, backend = device, ordinal = None),
        raising = False,
    )
    monkeypatch.setattr(
        d,
        "snapshot_device_memory",
        lambda target: d.DeviceMemory(device, device, kind, 10_000_000, 10_000_000),
    )
    huge = types.SimpleNamespace(
        offload_policy = OFFLOAD_NONE,
        stream_text_encoders = False,
        secondary_ordinal = None,
        device_memory = types.SimpleNamespace(memory_kind = kind),
        estimates = {"resident_required_mib": 1_000, "safe_device_budget_mib": 10_000_000},
    )
    monkeypatch.setattr(b, "_bf16_table_plan", lambda *a, **k: huge, raising = False)
    monkeypatch.setattr(b, "_seeded_pipeline_plan", lambda *a, **k: huge, raising = False)
    fam = _family("flux.3-klein")
    kwargs = {"repo_id": fam.base_repo, "hf_token": None}
    assert b._te_bf16_auto_room(fam, fam.base_repo, "pipeline", kwargs) is False


def test_te_bf16_auto_needs_a_fetchable_hub(monkeypatch):
    from huggingface_hub import constants

    from core.inference import diffusion_prequant

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert prec.te_bf16_auto_can_fetch(False) is True
    assert prec.te_bf16_auto_can_fetch(True) is False
    token = diffusion_prequant._LOCAL_FILES_ONLY.set(True)
    try:
        assert prec.te_bf16_auto_can_fetch(False) is False
    finally:
        diffusion_prequant._LOCAL_FILES_ONLY.reset(token)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert prec.te_bf16_auto_can_fetch(False) is False


@pytest.mark.parametrize(
    "cap, backend, requested, yields",
    [
        (B200, "cuda", None, True),
        (B200, "cuda", "auto", True),
        (B200, "cuda", "int8", False),
        (B300, "cuda", None, False),
        (SM120, "cuda", None, False),
        (B200, "rocm", None, False),
        (GFX1151, "rocm", None, False),
    ],
)
def test_ltx25_auto_int8_yields_to_resident_bf16_only_on_sm100(
    monkeypatch, cap, backend, requested, yields
):
    from core.inference import video

    fam = _video_family("ltx-2.5")
    assert "int8" in fam.profile.auto_prequant_when_resident
    target = _target(monkeypatch, cap, backend)
    assert video._auto_seed_yields_to_resident_bf16("int8", requested, fam, target) is yields
    assert video._auto_seed_yields_to_resident_bf16("int8", requested, fam) is False


def test_ltx25_sm100_row():
    assert tq.auto_bf16_when_resident_cap_reason("ltx-2.5", B200) is not None
    assert tq.auto_bf16_when_resident_cap_reason("ltx-2.5", B300) is None
    assert tq.auto_bf16_when_resident_cap_reason("ltx-2", B200) is None
