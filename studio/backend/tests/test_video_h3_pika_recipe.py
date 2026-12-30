# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import video as vid  # noqa: E402
from core.inference import video_lora  # noqa: E402
from core.inference import video_minimax_h3_sampling as VS  # noqa: E402
from core.inference import video_minimax_h3_turbo as turbo  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402

H3 = detect_video_family("", override = "minimax-h3")
REPO = "Pika-Labs/Pika-H3-Flex"
COMFY = "pika_h3_flex_fl2va_comfy_bf16.safetensors"
FAST = "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
KNOTS = [1000, 750, 500, 250, 100, 40, 0]
SAMPLING = {"knots": KNOTS, "video_shift": 12.0, "audio_shift": 3.0, "method": "renoise"}


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(turbo.H3_TURBO_RECIPE_ENV, raising = False)
    monkeypatch.delenv(VS.H3_SAMPLER_ENV, raising = False)


def _pipe(*loras):
    pipe = types.SimpleNamespace(_blocks = None)
    active = [(i, p, w) for i, p, w in loras if w]
    video_lora.mark_baked(
        pipe,
        tuple((f"lora_{n}", str(p), w) for n, (_i, p, w) in enumerate(active)),
        [(i, w) for i, _p, w in loras],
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
    shifts = vid.VideoBackend._resolve_flow_shifts(H3, "diffusers", None, None, pipe = pipe)
    return vid._generation_defaults(state)[0], *shifts


def _adapter(tmp_path, sampling = None):
    if sampling is not None:
        (tmp_path / "manifest.json").write_text(json.dumps({"sampling": sampling}))
    return tmp_path / "adapter.safetensors"


@pytest.mark.parametrize(
    "spec, file",
    [
        (REPO, "/cache/fl2va/adapter.safetensors"),
        (f"{REPO}:ref2va/adapter.safetensors", "/cache/ref2va/adapter.safetensors"),
        (f"{REPO}:comfy/loras/{COMFY}", f"/cache/comfy/loras/{COMFY}"),
        ("pika_h3_flex_ref2va_comfy_bf16", "/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors"),
    ],
)
def test_pika_brings_its_six_steps_and_takes_them_back(spec, file):
    assert _defaults_of(_pipe((spec, file, 1.0))) == (6, 12.0, 3.0)
    assert _defaults_of(_pipe((spec, file, 0.0))) == (20, 12.0, 3.0)
    assert turbo.h3_turbo_recipe(_pipe((spec, file, 0.5))).knots == tuple(k / 1000 for k in KNOTS)


def test_a_faster_lora_on_top_keeps_its_own_steps():
    pipe = _pipe((REPO, "/c/fl2va/adapter.safetensors", 0.5), ("a/b", f"/c/{FAST}", 1.0))
    assert _defaults_of(pipe) == (4, 6.0, 3.0)
    merged = "pika_h3_flex_turbo_4step_ref2va.safetensors"
    pipe = _pipe((f"Pika-Labs/Pika-H3-Flex-Turbo-LoRA:{merged}", f"/c/{merged}", 1.0))
    assert _defaults_of(pipe) == (4, 12.0, 3.0)
    assert turbo.h3_turbo_recipe(pipe) == (4, None)


def test_the_manifest_beside_the_adapter_decides(tmp_path):
    other = dict(SAMPLING, knots = [1000, 600, 200, 0], video_shift = 9)
    path = _adapter(tmp_path, other)
    assert turbo.h3_turbo_recipe(_pipe(("x/other", path, 1.0))) == ((1.0, 0.6, 0.2, 0.0), 9.0)
    assert _defaults_of(_pipe(("x/other", path, 1.0))) == (3, 9.0, 3.0)
    assert _defaults_of(_pipe(("x/other", tmp_path / "style.safetensors", 1.0)))[0] == 20


@pytest.mark.parametrize(
    "change",
    [
        {"method": "euler"},
        {"knots": [1000, 500, 500, 0]},
        {"knots": [1000, 500]},
        {"knots": [500, 0]},
        {"knots": [1000, None, 0]},
        {"knots": list(range(1000, -1, -10))},
        {"knots": "1000"},
        {"video_shift": 0},
        {"video_shift": float("nan")},
        {"video_shift": None},
        {"audio_shift": 5.0},
    ],
)
def test_an_odd_manifest_is_left_alone(tmp_path, change):
    path = _adapter(tmp_path, {**SAMPLING, **change})
    assert turbo.h3_turbo_recipe(_pipe(("x/other", path, 1.0))) is None


@pytest.mark.parametrize(
    "text", ["", "[]", "{", "[" * 100000, '{"sampling": 1}', " " * 70000 + "{}"]
)
def test_a_broken_manifest_is_left_alone(tmp_path, text):
    path = _adapter(tmp_path)
    (tmp_path / "manifest.json").write_text(text)
    assert turbo.h3_turbo_recipe(_pipe(("x/other", path, 1.0))) is None


def test_the_grid_is_the_makers():
    for shift in (12.0, 3.0):
        base = torch.tensor(KNOTS, dtype = torch.float64) / 1000
        makers = (shift * base / (1 + (shift - 1) * base)).float()
        knots = tuple(k / 1000 for k in KNOTS)
        assert torch.equal(VS.h3_knot_sigmas(knots, 6, shift), makers)
        assert torch.equal(VS.h3_knot_sigmas(knots, 3, shift), makers[::2])
        twelve = VS.h3_knot_sigmas(knots, 12, shift)
        assert torch.equal(twelve[::2], makers) and bool((twelve[1:] < twelve[:-1]).all())


def _scheduled(
    monkeypatch = None,
    weight = 1.0,
    seed = 7,
):
    schedulers = pytest.importorskip("diffusers.schedulers.scheduling_minimax_h3")
    pipe = _pipe((REPO, "/c/fl2va/adapter.safetensors", weight))
    pipe.scheduler = schedulers.MiniMaxH3Scheduler(shift = 12.0)
    pipe.audio_scheduler = schedulers.MiniMaxH3Scheduler(shift = 3.0)
    report = VS.install_h3_reference_recipe(pipe)
    pipe.scheduler.__dict__["_studio"]["seed"] = seed
    return pipe, report


def _run(pipe, steps = 6):
    pipe.scheduler.set_timesteps(steps + 1)
    pipe.audio_scheduler.set_timesteps(steps + 1)
    g = torch.Generator().manual_seed(1)
    x, a = torch.randn(12, 96, generator = g), torch.randn(10, 32, generator = g)
    trail = []
    for t, ta in zip(pipe.scheduler.timesteps, pipe.audio_scheduler.timesteps):
        v, va = torch.randn(12, 96, generator = g), torch.randn(10, 32, generator = g)
        nx = pipe.scheduler.step(v, t, x, return_dict = False)[0]
        na = pipe.audio_scheduler.step(va, ta, a, return_dict = False)[0]
        trail.append((x, v, nx, a, va, na))
        x, a = nx, na
    return trail


def test_each_step_noises_the_clean_guess_again():
    pipe, report = _scheduled()
    assert report["sampler"] == "renoise"
    trail = _run(pipe)
    assert len(trail) == 6
    noise = torch.Generator().manual_seed(8)
    sv, sa = pipe.scheduler.sigmas, pipe.audio_scheduler.sigmas
    for i, (x, v, nx, a, va, na) in enumerate(trail):
        clean, clean_a = x + sv[i] * v, a + sa[i] * va
        if i == 5:
            assert torch.allclose(nx, clean) and torch.allclose(na, clean_a)
            break
        fresh = torch.randn(x.shape, generator = noise)
        fresh_a = torch.randn(a.shape, generator = noise)
        assert torch.allclose(nx, (1 - sv[i + 1]) * clean + sv[i + 1] * fresh, atol = 1e-5)
        assert torch.allclose(na, (1 - sa[i + 1]) * clean_a + sa[i + 1] * fresh_a, atol = 1e-5)


def test_a_seed_gives_the_same_clip_again_and_another_seed_another():
    first, again = (_run(_scheduled()[0])[-1] for _ in range(2))
    assert torch.equal(first[2], again[2]) and torch.equal(first[5], again[5])
    pipe = _scheduled()[0]
    _run(pipe)
    assert torch.equal(_run(pipe)[-1][2], first[2])
    assert not torch.equal(_run(_scheduled(seed = 9)[0])[-1][2], first[2])


def test_the_clip_seed_reaches_the_noise():
    before = pytest.importorskip("diffusers.modular_pipelines.minimax_h3.before_denoise")
    pipe, _report = _scheduled(seed = None)
    step = VS._prepare_latents_class(before.MiniMaxH3PrepareLatentsStep)()
    state = {"generator": torch.Generator("cpu").manual_seed(41), "latents": 1}
    with pytest.raises(Exception):
        step(types.SimpleNamespace(scheduler = pipe.scheduler), state)
    assert pipe.scheduler.__dict__["_studio"]["seed"] == 41


def test_without_the_lora_or_with_a_chosen_sampler_nothing_is_noised_again(monkeypatch):
    assert _scheduled(weight = 0.0)[1]["sampler"] == "res_multistep"
    monkeypatch.setenv(VS.H3_SAMPLER_ENV, "euler")
    assert _scheduled()[1]["sampler"] == "euler"
    monkeypatch.delenv(VS.H3_SAMPLER_ENV)
    monkeypatch.setenv(turbo.H3_TURBO_RECIPE_ENV, "0")
    assert _scheduled()[1]["sampler"] == "res_multistep"


def test_typed_values_win():
    pipe = _pipe((REPO, "/c/fl2va/adapter.safetensors", 1.0))
    state = types.SimpleNamespace(
        family = H3,
        pipe = pipe,
        variant_id = None,
        gguf_filename = None,
        display_repo_id = None,
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = None,
    )
    assert vid._resolved_steps_guidance(state, 9, None)[0] == 9
    assert vid.VideoBackend._resolve_flow_shifts(H3, "diffusers", 5.0, 2.0, pipe = pipe) == (5.0, 2.0)


@pytest.mark.parametrize(
    "repo", [REPO, "someone/Pika-H3-Flex", "/models/pika_h3_flex/", f"{REPO}-Turbo-LoRA"]
)
def test_the_add_on_is_no_model_and_the_refusal_says_where_it_goes(repo):
    with pytest.raises(ValueError, match = "add this repo under LoRAs"):
        vid.VideoBackend().validate_load_request(repo)


@pytest.mark.parametrize("repo", ["someone/pika-h3-flex-merged-MiniMax-H3", "MiniMaxAI/MiniMax-H3"])
def test_other_names_stay_models(repo):
    from core.inference.video_families import unsupported_video_checkpoint_reason
    assert unsupported_video_checkpoint_reason(repo) is None


def test_the_native_engine_refuses_the_lora_in_words():
    assert "Load the base repo" in video_lora.load_refusal(H3, "gguf", None, [(REPO, 1.0)])
