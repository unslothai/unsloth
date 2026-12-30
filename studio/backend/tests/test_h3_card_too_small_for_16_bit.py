# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 in 16 bits on a card that can never draw with it: refused before the download, the loaded model stays."""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import core.inference.video as v  # noqa: E402
from core.inference import diffusion_prequant, gpu_arbiter, video_lora  # noqa: E402
from core.inference import video_minimax_h3 as h3  # noqa: E402
from core.inference.diffusion_memory import DeviceMemory  # noqa: E402
from core.inference.video_minimax_h3_te import h3_te_read_layers_gb  # noqa: E402
from .test_h3_video_preload_host_ram import _target, H3, host  # noqa: E402, F401 -- fixture
from .test_video_routes import (  # noqa: E402, F401 -- fixtures
    _healthy_diffusers,
    client,
)

CARDS = {8: 8188, 24: 24576, 32: 32607, 48: 49140, 80: 81559}


@pytest.fixture
def card(host, monkeypatch):  # noqa: F811
    host(total_gb = 134, available_gb = 128)
    monkeypatch.setattr(diffusion_prequant, "torchao_group_offload_supported", lambda: True)
    monkeypatch.setattr(
        diffusion_prequant, "restricted_prequant_load_supported", lambda *a, **k: True
    )
    monkeypatch.setattr(v, "video_family_prequant_available", lambda fam, scheme, **k: True)
    monkeypatch.setattr(v, "_h3_video_rdna_auto_reason", lambda *a, **k: None)
    monkeypatch.setattr(v, "_assert_video_precision_for_target", lambda *a, **k: None)

    def _set(gb, kind = "discrete_vram"):
        total = CARDS.get(gb, gb and gb * 1024)
        memory = DeviceMemory("cuda", "cuda", kind, total and total - 700, total)
        monkeypatch.setattr(v, "snapshot_device_memory", lambda _target: memory)

    _set(24)
    return _set


def _ask(
    repo = H3.base_repo,
    model_kind = "pipeline",
    **request,
):
    try:
        v.assert_video_precision_available(
            H3, model_kind = model_kind, checkpoint_repo = repo, **request
        )
    except RuntimeError as exc:
        return str(exc)
    return None


SPEED, DIT, TE = (
    {"speed_mode": "off"},
    {"transformer_quant": "none"},
    {"text_encoder_quant": "none"},
)


@pytest.mark.parametrize(
    "request_, who, fix",
    [
        (
            SPEED,
            "Speed Off needs the full 16-bit model",
            "To keep Speed Off, set Precision to INT8.",
        ),
        (DIT, "Precision Off needs the full 16-bit model", "Set Precision to Auto."),
        (
            {**DIT, **SPEED},
            "Speed Off needs the full 16-bit model",
            "To keep Speed Off, set Precision to INT8.",
        ),
        (
            TE,
            "Text encoder precision Dense needs the full 16-bit text encoder",
            "Set Text encoder precision to Default.",
        ),
        (
            {**DIT, **TE},
            "Precision Off and Text encoder precision Dense need the full 16-bit model",
            "Set Precision to Auto and set Text encoder precision to Default.",
        ),
        (
            {"text_encoder_quant": "fp8"},
            "this Text encoder precision setting needs the full 16-bit text encoder",
            "Set Text encoder precision to Default.",
        ),
    ],
)
@pytest.mark.parametrize("gb", [8, 24, 32, 48])
def test_the_message_names_the_setting_and_what_works(card, gb, request_, who, fix):
    card(gb)
    said = _ask(**request_)
    assert who in said and said.endswith(fix) and f"this card has {gb} GB" in said


@pytest.mark.parametrize(
    "request_",
    [
        {},
        {"transformer_quant": "int8", "speed_mode": "off"},
        {"transformer_quant": "fp8"},
        {"text_encoder_quant": "int8"},
        {"speed_mode": "max"},
    ],
)
def test_quantised_loads_pass(card, request_):
    assert _ask(**request_) is None


def test_only_a_known_card_of_its_own_memory_that_is_too_small_when_empty_is_refused(card):
    card(80)
    assert not any(_ask(**r) for r in (SPEED, DIT, TE, {**DIT, **TE}))
    for gb, kind in ((None, "discrete_vram"), (24, "unified_memory")):
        card(gb, kind)
        assert v._h3_card_shortfall(H3, _target(), model_kind = "pipeline", **_NONE, **SPEED) is None


_NONE = {"transformer_quant": None, "text_encoder_quant": None}


@pytest.mark.parametrize("te_dense", [False, True])
@pytest.mark.parametrize("dit_dense", [False, True])
def test_generate_refuses_every_clip_of_a_refused_load(dit_dense, te_dense):
    """The price of the check is the least that Generate asks for, over every size, length and placement."""
    te_gb = v.h3_te_resident_gb(
        None if te_dense else "int8",
        bf16_gb = h3_te_read_layers_gb(h3.H3_TEXT_ENCODER_BF16_GB),
    )
    dit_gb = v.h3_transformer_resident_gb(None if dit_dense else "int8")
    least = h3.estimate_h3_diffusers_vram_gb(
        0,
        0,
        0,
        text_encoder_gb = te_gb,
        transformer_gb = dit_gb,
        transformer_streamed = not dit_dense,
        text_encoder_streamed = not te_dense,
    )
    if not (dit_dense or te_dense):
        assert least < 10
        return
    asked = [
        h3.estimate_h3_diffusers_vram_gb(
            width,
            height,
            v.snap_num_frames(H3, round(seconds * H3.default_fps)),
            text_encoder_gb = te_gb,
            transformer_gb = dit_gb,
            transformer_pinned = pinned,
            transformer_streamed = not pinned and not dit_dense,
            text_encoder_streamed = streamed,
            vae_gb = 0.0,
        )
        for width, height in H3.resolution_presets
        for seconds in H3.duration_presets
        for pinned in (False, True)
        # A dense encoder streams only beside a dense denoiser.
        for streamed in ((False, True) if dit_dense else (False,))
    ]
    assert min(asked) >= least > 48 * 1.0737


def test_a_file_whose_name_does_not_say_how_it_is_stored_is_left_to_the_load(card):
    ask = lambda **r: _ask("a/b", "single_file", checkpoint_filename = "h3.safetensors", **r)  # noqa: E731
    assert ask() is None and ask(**SPEED) is None
    assert "Precision Off" in ask(**DIT) and "Text encoder precision Dense" in ask(**TE)


def test_without_the_int8_reader_the_advice_is_the_gguf(card, monkeypatch):
    monkeypatch.setattr(
        diffusion_prequant, "restricted_prequant_load_supported", lambda *a, **k: False
    )
    said = _ask(**SPEED)
    assert "Speed Off needs" in said and said.endswith("Choose a MiniMax-H3 GGUF.")


def test_a_precision_without_a_hosted_file_is_sent_to_auto(card, monkeypatch):
    monkeypatch.setattr(
        v, "video_family_prequant_available", lambda fam, scheme, **k: scheme == "int8"
    )
    said = _ask(transformer_quant = "mxfp8")
    assert "this Precision setting needs the full 16-bit model" in said
    assert said.endswith("Set Precision to Auto.")


def test_a_derivative_that_runs_only_in_16_bits_is_sent_to_the_gguf(card):
    said = _ask("someone/MiniMax-H3-tuned")
    assert "this load needs the full 16-bit model" in said
    assert said.endswith("Choose a MiniMax-H3 GGUF.")


@pytest.mark.parametrize("request_", [SPEED, DIT, TE])
def test_plan_and_load_answer_409_and_the_loaded_model_stays(card, client, monkeypatch, request_):  # noqa: F811
    evicted = []
    for owner in (gpu_arbiter.CHAT, gpu_arbiter.DIFFUSION, gpu_arbiter.VIDEO):
        monkeypatch.setitem(gpu_arbiter._EVICTORS, owner, lambda owner = owner: evicted.append(owner))
    backend = v.get_video_backend()
    monkeypatch.setattr(backend, "validate_load_request", lambda *a, **k: H3)
    began = []
    monkeypatch.setattr(backend, "begin_load", lambda *a, **k: began.append(k), raising = False)
    monkeypatch.setattr(backend, "download_plan", lambda *a, **k: began.append(k), raising = False)
    body = {"model_path": "MiniMaxAI/MiniMax-H3", "model_kind": "pipeline", **request_}
    for route in ("download-plan", "load"):
        reply = client.post(f"/api/inference/video/{route}", json = body)
        assert reply.status_code == 409, reply.text
        assert "does not fit this card at any video size" in reply.json()["detail"]
    assert not began and not evicted


def test_begin_load_refuses_before_its_worker(card, monkeypatch):
    monkeypatch.setattr(v, "auto_cuda_ordinal_for_load", lambda *a, **k: None)
    monkeypatch.setattr(v, "refuse_without_guardrail_access", lambda *a, **k: None)
    monkeypatch.setattr(v, "_ensure_mp4_encoder_available", lambda: None)
    began = []
    monkeypatch.setattr(v.VideoBackend, "_run_load", lambda *a, **k: began.append(k))
    with pytest.raises(RuntimeError, match = "To keep Speed Off, set Precision to INT8"):
        v.VideoBackend().begin_load(H3.base_repo, model_kind = "pipeline", speed_mode = "off")
    assert not began


class _Planned(Exception):
    pass


@pytest.mark.parametrize("unread", [False, True])
def test_a_lora_that_needs_the_16_bit_model_is_refused_in_the_plan(card, monkeypatch, unread):
    """Unread: the plan does not know the LoRA, so it refuses nothing."""
    from core.inference import diffusion_lora, hub_reachability

    monkeypatch.setattr(hub_reachability, "offline_mode", lambda: False)

    def hit(*a, **k):
        if unread:
            raise OSError("no answer")
        return "blocks.0.adaln_proj"

    monkeypatch.setattr(video_lora, "_hub_curve_replaced_target", hit)
    monkeypatch.setattr(video_lora, "resolve", hit)
    monkeypatch.setattr(diffusion_lora, "lora_refusal", lambda _exc: None)
    monkeypatch.setattr(video_lora, "load_refusal", lambda *a, **k: None)
    monkeypatch.setattr(video_lora, "refuse_unusable_loras", lambda *a, **k: None)
    monkeypatch.setattr(v, "_detect_load_family", lambda *a, **k: H3)
    monkeypatch.setattr(v, "_assert_pick_is_not_speech", lambda *a, **k: None)
    said = []
    real = v._h3_refuse_host_short_load

    def check(*a, **k):
        try:
            real(*a, **k)
        except RuntimeError as exc:
            said.append(str(exc))
        raise _Planned

    monkeypatch.setattr(v, "_h3_refuse_host_short_load", check)
    with pytest.raises(_Planned):
        v.VideoBackend().download_plan(
            H3.base_repo, model_kind = "pipeline", loras = [{"id": "some/repo", "weight": 1}]
        )
    if unread:
        assert not said
    else:
        assert "this LoRA needs the full 16-bit model" in said[0]
        assert said[0].endswith("Take it out.")
