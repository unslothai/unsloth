# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image batching recheck: verdict card, measured load, and seeded sizes through OOM backoff and the race."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

from core.inference import diffusion_batch_quality as quality

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_image_concurrency import studio  # noqa: E402,F401  (fixture)

G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
L4 = "NVIDIA L4"


def _two_cards(monkeypatch):
    monkeypatch.setattr(quality, "_DEVICE_CLASS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: [G4, L4][int(i)])


def _pipe(devices, execution = None):
    params = [types.SimpleNamespace(device = torch.device(d)) for d in devices]
    return types.SimpleNamespace(
        transformer = types.SimpleNamespace(parameters = lambda: iter(params)),
        _execution_device = execution,
    )


def test_a_host_first_weight_does_not_pick_the_current_card(monkeypatch):
    _two_cards(monkeypatch)
    assert quality.pipe_device_class(_pipe(["cpu", "cuda:1"])) == L4


def test_a_streamed_denoiser_reads_its_execution_device(monkeypatch):
    _two_cards(monkeypatch)
    assert quality.pipe_device_class(_pipe(["cpu", "cpu"], torch.device("cuda:1"))) == L4
    # Nothing on CUDA and no execution device: the current card, as before.
    assert quality.pipe_device_class(_pipe(["cpu"])) == G4


def _state(
    family,
    card,
    *,
    quant = None,
    memory_mode = "auto",
    gguf = None,
):
    return types.SimpleNamespace(
        family = types.SimpleNamespace(name = family),
        device_name = card,
        transformer_quant = quant,
        memory_mode = memory_mode,
        gguf_filename = gguf,
        pipe = None,
    )


@pytest.fixture
def no_local_verdicts(monkeypatch, tmp_path):
    monkeypatch.setattr(quality, "_file", lambda: tmp_path / quality.FILE_NAME)


def test_the_anima_bf16_verdict_does_not_admit_streamed_int8(no_local_verdicts):
    measured = _state("anima", G4)
    assert quality.quality_ok(measured, "eager") and quality.any_quality_ok(measured)
    for other in (
        _state("anima", G4, quant = "int8", memory_mode = "low_vram"),
        _state("anima", G4, quant = "int8"),
        _state("anima", G4, memory_mode = "low_vram"),
    ):
        assert not quality.quality_ok(other, "eager")
        assert not quality.any_quality_ok(other)
        held = quality.gate({"promoted": True, "path": "eager"}, other)
        assert held["promoted"] is False and "no G2c verdict" in held["quality_gate"]


@pytest.mark.parametrize(
    "family, card, path, quant, memory_mode",
    [
        ("flux.3-klein", G4, "eager", "int8", "low_vram"),
        ("flux.3-klein", G4, "graph", "int8", "low_vram"),
        ("flux.3-klein", "NVIDIA A100-SXM4-40GB", "eager", "int8", "auto"),
        ("flux.3-klein", L4, "eager", "int8", "auto"),
        ("anima", "NVIDIA A100-SXM4-40GB", "eager", None, "auto"),
        ("anima", G4, "graph", None, "auto"),
        ("sdxl", L4, "eager", None, "low_vram"),
    ],
)
def test_each_shipped_verdict_still_admits_the_load_it_was_measured_on(
    no_local_verdicts, family, card, path, quant, memory_mode
):
    measured = _state(family, card, quant = quant, memory_mode = memory_mode)
    assert quality.quality_ok(measured, path)
    flipped = _state(family, card, quant = None if quant else "int8", memory_mode = memory_mode)
    assert not quality.quality_ok(flipped, path)


def test_the_sdxl_seeded_allowance_holds_only_for_its_load(no_local_verdicts):
    assert quality.seeded_quality_ok(_state("sdxl", L4, memory_mode = "low_vram"), "eager")
    assert not quality.seeded_quality_ok(_state("sdxl", L4, memory_mode = "auto"), "eager")
    assert not quality.seeded_quality_ok(
        _state("sdxl", L4, quant = "fp8", memory_mode = "low_vram"), "eager"
    )


def test_the_sdxl_seeded_allowance_holds_only_at_its_measured_size(no_local_verdicts, monkeypatch):
    from core.inference import diffusion as D
    from core.inference import diffusion_batch_race

    state = _state("sdxl", L4, memory_mode = "low_vram")
    # A promoted, neighbour-exact (not bit-exact) race win at every size: only size 2 has a seeded verdict.
    monkeypatch.setattr(diffusion_batch_race, "seeded_join_ok", lambda verdict: False)
    won = {"promoted": True, "neighbour_exact": True, "path": "eager"}
    monkeypatch.setattr(D, "_measured_sizes", lambda *a, **k: {2: won, 3: won, 4: won})
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    backend._state = state
    monkeypatch.setattr(backend, "coalesce_batch_sizes", lambda *a, **k: frozenset({2, 3, 4}))
    assert backend.coalesce_seeded_sizes(1024, 1024, None, 1) == frozenset({2})
    assert not backend.coalesce_seeded_ok(1024, 1024, None, 1)
    monkeypatch.setattr(backend, "coalesce_batch_sizes", lambda *a, **k: frozenset({2}))
    assert backend.coalesce_seeded_ok(1024, 1024, None, 1)
    assert quality.seeded_quality_ok(state, "eager", 2)
    assert not quality.seeded_quality_ok(state, "eager", 3)
    assert not quality.seeded_quality_ok(state, "eager", 4)


def test_anima_row_fusion_reads_the_serving_load(monkeypatch, no_local_verdicts):
    from core.inference import diffusion_minimax_h3_image_batch_race as h3_race

    monkeypatch.setattr(quality, "pipe_device_class", lambda pipe: G4)
    denoiser = object()
    pipe = types.SimpleNamespace(transformer = denoiser)
    backend = types.SimpleNamespace(_state = None)
    monkeypatch.setattr(h3_race, "_BACKENDS", [backend])
    backend._state = types.SimpleNamespace(
        pipe = pipe, transformer_quant = None, memory_mode = "auto", gguf_filename = None
    )
    assert quality.family_card_ok("anima", pipe)
    assert quality.family_card_ok("anima", types.SimpleNamespace(transformer = denoiser))
    backend._state.transformer_quant = "int8"
    assert not quality.family_card_ok("anima", pipe)
    # A pipe no loaded state holds cannot prove its load.
    assert not quality.family_card_ok("anima", types.SimpleNamespace(transformer = object()))


def _h3_state(**over):
    pipe = types.SimpleNamespace(transformer = None)
    base = dict(
        family = types.SimpleNamespace(name = "minimax-h3-image"),
        pipe = pipe,
        repo_id = "MiniMaxAI/H3-Image",
        transformer_quant = "int8",
        text_encoder_quant = "int8",
        int8_policy = None,
        offload_policy = "none",
        cuda_graphs = (),
        speed_optims = (),
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def test_the_race_key_separates_baked_loras_encoder_precision_and_int8_attention():
    from core.inference import diffusion_batch_race as race
    from core.inference.diffusion_int8_attention import Int8Policy

    state = _h3_state()
    key = race.load_key(state)
    assert race.load_key(_h3_state()) == key
    assert race.load_key(_h3_state(text_encoder_quant = None)) != key
    assert race.load_key(_h3_state(int8_policy = Int8Policy(request = "off"))) != key
    assert race.load_key(_h3_state(int8_policy = Int8Policy(request = "on"))) != race.load_key(
        _h3_state(int8_policy = Int8Policy(request = "off"))
    )
    baked = _h3_state()
    baked.pipe._unsloth_loras = (("adapted", "adapted.safetensors", 0.8),)
    baked.pipe._unsloth_loras_baked = True
    assert race.load_key(baked) != key


def test_an_h3_verdict_never_serves_a_load_with_active_adapters(monkeypatch):
    from core.inference import diffusion_minimax_h3_image_batch_race as h3r

    state = _h3_state()
    serving = {"promoted": True, "engaged": True, "rows_exact": True, "solo_exact": True}
    monkeypatch.setattr(h3r, "state_of", lambda pipe: state)
    monkeypatch.setattr(h3r, "lookup", lambda *a: dict(serving))
    assert h3r.measured_size(state.pipe, 1024, 1024, 20, 3) == 3
    state.pipe._unsloth_loras = (("adapted", "adapted.safetensors", 0.8),)
    assert h3r.measured_size(state.pipe, 1024, 1024, 20, 3) is None
    # Attached at zero weight: no adapter runs, the adapter-free verdict holds.
    state.pipe._unsloth_loras = (("adapted", "adapted.safetensors", 0.0),)
    assert h3r.measured_size(state.pipe, 1024, 1024, 20, 3) == 3


# ------------------------------------------------------------------ seeded rows through OOM backoff and the race


def _backend_tests():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_diffusion_backend as backend_tests

    return backend_tests


@pytest.fixture
def zimage(monkeypatch, tmp_path, safe_torch_swap):
    """A loaded fake Z-Image backend whose pipe OOMs above two images in one forward."""
    from contextlib import contextmanager

    tests = _backend_tests()
    with contextmanager(tests.fake_runtime.__wrapped__)(monkeypatch, safe_torch_swap):
        backend = tests._load_zimage_backend(tmp_path)
        pipe = tests._CountingPipe(max_images = 2)
        object.__setattr__(backend._state, "pipe", pipe)
        from core.inference import diffusion

        monkeypatch.setattr(diffusion, "_record_peak_probe", lambda *a, **k: None)
        yield backend, pipe, tests


def test_a_seeded_cohort_is_never_split_by_the_engine_into_an_unadmitted_size(zimage):
    import asyncio

    from core.inference import image_request_batching as batching

    backend, pipe, _ = zimage

    async def run():
        loop = asyncio.get_running_loop()
        group = [
            batching._Member(prompt, [seed], loop.create_future(), seeded = seed == 42)
            for seed, prompt in ((42, "seeded"), (43, "other"), (44, "third"))
        ]

        async def render(
            prompts,
            seeds,
            owners = None,
        ):
            return backend.generate(
                prompt = prompts[0], prompts = prompts, seeds = seeds, batch_size = len(seeds)
            )

        from core.inference.diffusion_batched import is_oom_error

        return await batching._render_group(
            group, render, lambda exc: False, is_oom_error, None, seeded_fits = {3}.__contains__
        )

    parts = asyncio.run(run())
    # Halves (2 + 1) of the OOM at 3 are not seeded sizes, so every row renders alone.
    assert pipe.batch_attempts == [3]
    assert parts == {}


def test_an_unseeded_cohort_keeps_the_engines_oom_backoff(zimage):
    backend, pipe, _ = zimage
    out = backend.generate(prompt = "p", prompts = ["a", "b", "c"], seeds = [1, 2, 3], batch_size = 3)
    assert pipe.batch_attempts == [3, 2, 1]
    assert out["seeds"] == [1, 2, 3]


def test_the_race_does_not_promote_a_size_the_engine_had_to_split(zimage, monkeypatch):
    from core.inference import diffusion_batch_race as race

    backend, pipe, tests = zimage
    clock = [0.0]
    original = tests._CountingPipe.__call__

    def timed(
        self,
        *,
        prompt = None,
        **kwargs,
    ):
        rows = kwargs.get("num_images_per_prompt", 1) * (
            len(prompt) if isinstance(prompt, list) else 1
        )
        clock[0] += {1: 1.0, 2: 1.2, 3: 0.01}[rows]
        return original(self, prompt = prompt, **kwargs)

    recorded = []
    monkeypatch.setattr(tests._CountingPipe, "__call__", timed)
    monkeypatch.setattr(race, "record", lambda *a, **k: recorded.append(a) or True)
    verdict = race.run_race(
        backend.generate,
        backend._state,
        idle = lambda: True,
        width = 512,
        height = 512,
        steps = 4,
        sizes = (3,),
        repeats = 3,
        clock = lambda: clock[0],
    )["sizes"]["3"]
    assert verdict["promoted"] is False and "out of memory" in verdict["failed"]
    assert verdict["persisted"] is False and recorded == []
    assert 2 not in pipe.batch_attempts


def test_a_seeded_request_with_a_sampler_override_renders_alone(studio):
    from test_image_concurrency import _create, _post_while_rendering

    app, backend, _saved = studio
    backend.coalesce_seeded_sizes = lambda w, h, g, images, steps = None, layout = None: frozenset({2})
    stock = backend.generate

    def generate(
        *,
        prompt,
        sampler = None,
        schedule_type = None,
        **kwargs,
    ):
        return stock(prompt = prompt, sampler = sampler, schedule_type = schedule_type, **kwargs)

    backend.generate = generate

    def run(**override):
        backend.calls.clear()
        posts = [
            ("/api/inference/images/generate", "alice", _create("alice prompt", **override)),
            ("/api/inference/images/generate", "bob", _create("bob prompt", seed = 22, **override)),
        ]
        responses = _post_while_rendering(app, backend, posts, 2 if not override else 1)
        assert all(r.status_code == 200 for r in responses), [r.text for r in responses]
        [bob] = [c for c in backend.calls if 22 in (c["seeds"] or [c["seed"]])]
        return bob

    # The race's own default sampler: the seeded verdict applies and bob joins at size 2.
    assert run()["prompts"] == ["alice prompt", "bob prompt"]
    for override in ({"sampler": "euler"}, {"schedule_type": "karras"}):
        assert run(**override)["prompts"] is None, override
