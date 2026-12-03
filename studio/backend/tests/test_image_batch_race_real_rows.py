# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The batch race's batched arm must really run k rows in one call.

Resident Qwen-Image-2.1 splits a call into runs of equal prompt token length (text_length_runs), so race prompts of
different lengths ran as k one-row calls and the "batched" arm timed serial work. The race now picks prompts of one
layout, and a batched call the family still splits leaves the size untested (nothing stored)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from core.inference import diffusion_batch_quality as quality
from core.inference import diffusion_batch_race as race
from core.inference import diffusion_batch_trace as trace
from core.inference import diffusion_qwenimage21 as q21

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_image_batch_infra import _Image  # noqa: E402

STEPS = 3


class _QwenPipe:
    """A resident Qwen-Image-2.1 pipe as text_length_runs sees it: the class name, a template and a tokenizer."""

    prompt_template_t2i = "<sys> {} <end>"

    def __init__(self, tokenizer = None):
        self.transformer = type(q21._CLASS, (), {})()
        if tokenizer is not None:
            self.tokenizer = tokenizer

    @staticmethod
    def tokenizer(text):
        return {"input_ids": text.split()}


@pytest.fixture(autouse = True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(quality, "_file", lambda: tmp_path / quality.FILE_NAME)
    monkeypatch.setattr(quality, "SHIPPED", {})
    monkeypatch.delenv(q21.MIXED_BATCH_ENV, raising = False)
    trace.reset()
    yield
    trace.reset()


def _engine_generate(pipe, *, split = None):
    """generate() as the engine runs it: the call splits by text_length_runs (``split`` overrides), each run is one
    pipe call (batch_trace) whose denoiser sees the run's rows at every step."""
    clock = {"t": 0.0}
    denoiser_rows: list = []
    batched_calls: list = []

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        batch_size = 1,
        **kwargs,
    ):
        jobs = list(zip(prompts, seeds)) if prompts else [(prompt, seed)]
        runs = split(jobs) if split is not None else q21.text_length_runs(pipe, jobs)
        steps_rows = []
        for run in runs:
            with trace.denoiser_calls(pipe, len(run)):
                for _ in range(STEPS):
                    denoiser_rows.append(len(run))
                    steps_rows.append(len(run))
            # A one-row call costs 1; k rows in one call cost 1 + 0.3 (k - 1).
            clock["t"] += 1.0 + 0.3 * (len(run) - 1)
        if prompts:
            batched_calls.append((len(jobs), steps_rows))
        return {"images": [_Image(hash(job)) for job in jobs]}

    return generate, clock, batched_calls


def _state(pipe):
    return types.SimpleNamespace(pipe = pipe, cuda_graphs = ())


def _race(generate, clock, state, **kw):
    kw.setdefault("persist", False)
    return race.run_race(
        generate,
        state,
        idle = lambda: True,
        width = 512,
        height = 512,
        repeats = 3,
        clock = lambda: clock["t"],
        **kw,
    )


def test_the_default_race_prompts_split_on_resident_qwen():
    """The fixture the bug came from: the first four race prompts differ in token length, so they split."""
    pipe = _QwenPipe()
    jobs = [(p, i) for i, p in enumerate(race.RACE_PROMPTS[:4])]
    assert [len(run) for run in q21.text_length_runs(pipe, jobs)] == [1, 1, 1, 1]


@pytest.mark.parametrize("size", [2, 3, 4])
def test_the_batched_arm_runs_one_k_row_denoiser_call_per_step_on_resident_qwen(size):
    pipe = _QwenPipe()
    generate, clock, batched_calls = _engine_generate(pipe)
    report = _race(generate, clock, _state(pipe), sizes = (size,))
    verdict = report["sizes"][str(size)]
    assert batched_calls, "the race ran no batched call"
    for rows, steps_rows in batched_calls:
        assert rows == size
        assert (
            steps_rows == [size] * STEPS
        ), f"one {size}-row denoiser call per step, got {steps_rows}"
    assert verdict.get("rows_per_call") == size
    assert verdict["promoted"] is True, verdict.get("reason")
    assert verdict.get("rows_exact") is True and verdict.get("neighbour_exact") is True


def test_race_prompts_share_one_layout_in_every_role():
    pipe = _QwenPipe()
    for size in (2, 3, 4, 5):
        picked = race.race_prompts(_state(pipe), size)
        assert picked is not None
        prompts, neighbours, held = picked
        assert len(prompts) == size and len(neighbours) == size - 1 and held
        keys = {q21.layout_key(pipe, p, size) for p in (*prompts, *neighbours, *held)}
        assert len(keys) == 1 and None not in keys
        assert not set(held) & (set(prompts) | set(neighbours)), "held-out prompts stay unseen"
        assert len(set(prompts) | set(neighbours)) == 2 * size - 1


def test_a_family_that_never_splits_keeps_the_default_prompts():
    plain = types.SimpleNamespace(transformer = object())
    for size in (2, 3, 4, race.MAX_RACE_SIZE):
        prompts, neighbours, held = race.race_prompts(_state(plain), size)
        assert prompts == list(race.RACE_PROMPTS[:size])
        assert neighbours == list(race.NEIGHBOUR_PROMPTS[: size - 1])
        assert held == list(race.HELD_OUT_PROMPTS)
    assert race.race_prompts(types.SimpleNamespace(cuda_graphs = ()), 4)[0] == list(
        race.RACE_PROMPTS[:4]
    )


def test_mixed_lengths_batched_by_the_load_keep_the_default_prompts(monkeypatch):
    monkeypatch.setenv(q21.MIXED_BATCH_ENV, "1")
    monkeypatch.setattr(q21, "row_layout_supported", lambda pipe: True)
    prompts, _, _ = race.race_prompts(_state(_QwenPipe()), 4)
    assert prompts == list(race.RACE_PROMPTS[:4])


def test_no_shared_layout_skips_the_size_and_stores_nothing(monkeypatch):
    stored: list = []
    monkeypatch.setattr(race, "record", lambda *a, **k: stored.append(a) or True)
    # Every prompt its own length: no two rows can share a call.
    pipe = _QwenPipe(tokenizer = lambda text: {"input_ids": list(text)})
    generate, clock, batched_calls = _engine_generate(pipe)
    report = _race(generate, clock, _state(pipe), sizes = (4,), persist = True)
    verdict = report["sizes"]["4"]
    assert "skipped" in verdict and not verdict.get("promoted")
    assert not batched_calls and not stored


def test_a_batched_call_the_engine_still_splits_is_untested_and_not_stored(monkeypatch):
    stored: list = []
    monkeypatch.setattr(race, "record", lambda *a, **k: stored.append(a) or True)
    pipe = _QwenPipe()
    generate, clock, _ = _engine_generate(pipe, split = lambda jobs: [[job] for job in jobs])
    report = _race(generate, clock, _state(pipe), sizes = (3,), persist = True)
    verdict = report["sizes"]["3"]
    assert verdict["promoted"] is False and verdict["persisted"] is False
    assert "untested" in verdict and verdict["pipe_rows"] == {"1": 3}
    assert not stored


def test_a_generate_that_records_no_pipe_call_is_judged_as_before(monkeypatch):
    """Families whose generate does not report pipe calls keep today's race (no claim either way)."""
    clock = {"t": 0.0}

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        jobs = list(zip(prompts, seeds)) if prompts else [(prompt, seed)]
        clock["t"] += 1.0 + 0.3 * (len(jobs) - 1)
        return {"images": [_Image(hash(job)) for job in jobs]}

    verdict = _race(generate, clock, types.SimpleNamespace(cuda_graphs = ()), sizes = (2,))["sizes"][
        "2"
    ]
    assert verdict["promoted"] is True and "rows_per_call" not in verdict


def test_an_on_device_pass_from_before_the_row_check_is_ignored(monkeypatch):
    monkeypatch.setenv(quality.ON_DEVICE_ENV, "1")
    scores = [{"psnr": quality.PSNR_CAP, "max_abs": 0}] * quality.MIN_PAIRS
    fresh = quality.on_device_verdict(scores, size = 4, path = "eager")
    assert fresh["verdict"] == "PASS" and fresh["version"] == quality.ON_DEVICE_VERSION
    old = {k: v for k, v in fresh.items() if k != "version"}
    quality.record("qwen-image-2.1", "NVIDIA L4", "eager", old)
    assert quality.lookup("qwen-image-2.1", "NVIDIA L4", "eager") is None
    quality.record("qwen-image-2.1", "NVIDIA L4", "eager", fresh)
    assert quality.lookup("qwen-image-2.1", "NVIDIA L4", "eager")["version"] == fresh["version"]


def test_race_verdicts_are_keyed_on_this_source():
    """Verdicts raced before this change (split rows) live under another source digest: none is reused."""
    assert "diffusion_batch_race.py" in race._store().sources
