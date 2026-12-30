# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

pytest.importorskip("torch")

from core.inference import diffusion_lora  # noqa: E402
from core.inference import video as vid  # noqa: E402
from core.inference import video_lora  # noqa: E402
from core.inference import video_minimax_h3_sampling as VS  # noqa: E402
from core.inference import video_minimax_h3_turbo as turbo  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402

H3 = detect_video_family("", override = "minimax-h3")
FOUR = "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
EIGHT = "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors"
SPEC = f"lightx2v/Minimax-h3-Turbo:{FOUR}"


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(turbo.H3_TURBO_RECIPE_ENV, raising = False)
    monkeypatch.delenv(VS.H3_SAMPLER_ENV, raising = False)


def _pipe(*loras):
    pipe = types.SimpleNamespace()
    active = [(i, f, w) for i, f, w in loras if w]
    video_lora.mark_baked(
        pipe,
        tuple((f"lora_{n}", f"/cache/{f}", w) for n, (_i, f, w) in enumerate(active)),
        [(i, w) for i, _f, w in loras],
    )
    return pipe


def _defaults_of(pipe):
    state = types.SimpleNamespace(
        family = H3,
        pipe = pipe,
        variant_id = None,
        gguf_filename = None,
        display_repo_id = None,
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = "MiniMaxAI/MiniMax-H3",
    )
    shift = vid.VideoBackend._resolve_flow_shifts(H3, "diffusers", None, None, pipe = pipe)
    return vid._generation_defaults(state)[0], *shift


@pytest.mark.parametrize(
    "name, steps, shift",
    [
        ("minimax_h3_fl2v_turbo_4step_v0.1", 4, None),
        ("minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16", 4, 6.0),
        ("minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16", 4, 6.0),
        ("minimax_h3_fl2v_turbo_8step_v1.0_bf16", 8, None),
        ("minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16", 8, 6.0),
        ("minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16", 8, None),
        ("minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16", 4, 6.0),
        ("minimax_h3_ref2v_turbo_4step_v0.1_bf16", 4, None),
        ("minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16", 4, None),
        ("minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16", 8, None),
        ("minimax_h3_lightx2v_fl2v_turbo_4step_alpha8_v1.2_768p_bf16", 4, 6.0),
        ("minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32", 8, None),
        ("minimax_h3_fl2v_lightx2v_turbo_4step_v1.0_768p_resized_avg_rank_31_bf16", 4, 6.0),
        ("pika_h3_flex_turbo_4step_fl2va_lite_r32", 4, 6.0),
        ("pika_h3_flex_turbo_8step_hd_ref2va", 8, None),
        ("minimax_h3_turbo_v4_step600_ema", 8, None),
        ("minimax_h3_turbo_4step_ema_ckpt850", 4, None),
        ("TaoMate-H3-FL2VA-3Step-ComfyUI-BF16", 3, None),
        ("minimax_h3_fastvideo_vsa_datafree_1300step_4step", 4, None),
        ("my_turbo_4step_768p", 4, None),
        ("my-turbo-8-step", 8, None),
    ],
)
def test_the_recipe_a_file_name_states(name, steps, shift):
    assert turbo.recipe_of_name(name + ".safetensors") == (steps, shift)


@pytest.mark.parametrize(
    "name",
    [
        "h3-realism-people-t2v-i2v-r2v",
        "my_style_step600",
        "my_style_1000steps",
        "my_style_20step",
        "my_style_step_4",
        "my-style-v2-step2500",
        "my-style-epoch-3-step-120",
        "my-style-v1.4-steps",
        "my-style-v1.4step",
        "dance_3_steps",
        "minimax_h3_character_swap_v1.0",
        "pytorch_lora_weights",
    ],
)
def test_other_loras_state_none(name):
    assert turbo.recipe_of_name(name + ".safetensors") is None


def test_the_lora_sets_steps_shift_and_sampler_and_takes_them_back():
    assert _defaults_of(_pipe()) == (20, 12.0, 3.0)
    assert _defaults_of(_pipe((SPEC, FOUR, 1.0))) == (4, 6.0, 3.0)
    assert _defaults_of(_pipe((SPEC, FOUR, 0.0))) == (20, 12.0, 3.0)
    assert _defaults_of(_pipe(("a/style", "style.safetensors", 1.0), (SPEC, FOUR, 0.8)))[0] == 4
    assert _defaults_of(_pipe(("a/style", "style.safetensors", 1.0))) == (20, 12.0, 3.0)
    assert _defaults_of(_pipe(("x/minimax-h3-4step-lora", "lora.safetensors", 1.0)))[0] == 4


def test_the_page_is_told_when_the_steps_are_those_of_a_lora(monkeypatch):
    fam_5b = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    speed = next(e for e in diffusion_lora._CURATED if "TI2V 5B Turbo" in e.display_name)
    # An uncurated 4-step LoRA sets the steps of MiniMax-H3 by its file name.
    named = ("x/lora", "minimax_h3_turbo_4step_ema.safetensors")
    style = ("a/style", "style.safetensors")
    for fam, fast in ((H3, (SPEC, FOUR)), (H3, named), (fam_5b, (speed.id, speed.weight_name))):
        assert vid._defaults_from_lora(fam, _pipe((*fast, 0.8)))
        assert vid._defaults_from_lora(fam, _pipe((*style, 1.0), (*fast, 1.0)))
        assert not vid._defaults_from_lora(fam, _pipe((*style, 1.0), (*fast, 0.0)))
        assert not vid._defaults_from_lora(fam, _pipe((*style, 1.0)))
        assert not vid._defaults_from_lora(fam, _pipe())
        assert not vid._defaults_from_lora(fam, None)
    monkeypatch.setenv(turbo.H3_TURBO_RECIPE_ENV, "0")
    assert not vid._defaults_from_lora(H3, _pipe((SPEC, FOUR, 1.0)))


def test_what_the_request_says_wins():
    pipe = _pipe((SPEC, FOUR, 1.0))
    assert vid.VideoBackend._resolve_flow_shifts(H3, "diffusers", 9.0, None, pipe = pipe)[0] == 9.0
    state = types.SimpleNamespace(
        family = H3,
        pipe = pipe,
        variant_id = None,
        gguf_filename = None,
        display_repo_id = None,
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = None,
    )
    assert vid._resolved_steps_guidance(state, 6, None)[0] == 6


def test_the_switch_and_the_sampler_setting(monkeypatch):
    assert VS.h3_sampler(False, turbo = True) == VS.H3_SAMPLER_EULER
    assert VS.h3_sampler(False) == VS.H3_SAMPLER_RES_MULTISTEP
    monkeypatch.setenv(VS.H3_SAMPLER_ENV, "res_multistep")
    assert VS.h3_sampler(False, turbo = True) == VS.H3_SAMPLER_RES_MULTISTEP
    assert VS.h3_sampler(True, turbo = True) == VS.H3_SAMPLER_EULER
    monkeypatch.setenv(turbo.H3_TURBO_RECIPE_ENV, "0")
    assert _defaults_of(_pipe((SPEC, FOUR, 1.0))) == (20, 12.0, 3.0)


@pytest.mark.parametrize("weight, sampler", [(1.0, "euler"), (0.0, "res_multistep")])
def test_a_render_with_the_lora_runs_euler(weight, sampler):
    schedulers = pytest.importorskip("diffusers.schedulers.scheduling_minimax_h3")
    pipe = _pipe((SPEC, FOUR, weight))
    pipe._blocks = None
    pipe.scheduler = schedulers.MiniMaxH3Scheduler()
    pipe.audio_scheduler = schedulers.MiniMaxH3Scheduler()
    assert VS.install_h3_reference_recipe(pipe)["sampler"] == sampler


def test_a_pdd_denoiser_keeps_its_own_schedule(monkeypatch):
    from core.inference import video_minimax_h3_pdd as pdd

    monkeypatch.setattr(pdd, "pipe_h3_pdd_heads", lambda _pipe: 8)
    assert turbo.h3_turbo_recipe(_pipe((SPEC, FOUR, 1.0))) is None
    assert _defaults_of(_pipe((SPEC, FOUR, 1.0))) == (pdd.H3_PDD_DEFAULT_STEPS, 12.0, 3.0)


def test_steps_and_shift_come_from_the_same_lora():
    eight = next(e for e in diffusion_lora._CURATED if e.weight_name == EIGHT)
    pipe = _pipe(("x/turbo", "minimax_h3_turbo_4step_ema.safetensors", 1.0), (eight.id, EIGHT, 1.0))
    assert _defaults_of(pipe) == (4, 12.0, 3.0)


def test_the_catalog_offers_both_and_their_files_carry_the_same_recipe():
    offered = [e for e in diffusion_lora._CURATED if "minimax-h3" in e.families]
    assert [e.recommended_steps for e in offered] == [4, 8]
    for entry in offered:
        assert turbo.recipe_of_name(entry.weight_name) == (entry.recommended_steps, 6.0)
        assert not entry.recommended_scheduler  # else its strength could not change in place


def test_a_queued_clip_keys_on_the_shift_it_will_run_with():
    from routes import video as routes

    assert routes._queued_batch_shifts(H3, None, None, None, {"flow_shift": 6.0})[1:] == (6.0, 3.0)
    assert routes._queued_batch_shifts(H3, None, None, None)[1:] == (12.0, 3.0)
    assert routes._queued_batch_shifts(H3, None, 9.0, None, {"flow_shift": 6.0})[1] == 9.0
