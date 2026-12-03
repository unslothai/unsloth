# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The batch race must encode its prompts the way a live batch of new prompts does.

With the per-row prompt cache, the race's solo renders stored each prompt's encode, so the batched arm reused them
and its rows came out bit-exact; a live batch of new prompts runs one batched encode, which is not bit-exact against
a solo encode on GPU. The race now bypasses the prompt cache."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from core.inference import diffusion_batch_quality as quality  # noqa: E402
from core.inference import diffusion_batch_race as race  # noqa: E402
from core.inference import diffusion_batch_trace as trace  # noqa: E402
from core.inference import diffusion_prompt_cache as prompt_cache  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_prompt_cache_rows import _klein  # noqa: E402
from test_image_batch_infra import _Image  # noqa: E402


@pytest.fixture(autouse = True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(quality, "_file", lambda: tmp_path / quality.FILE_NAME)
    monkeypatch.setattr(quality, "SHIPPED", {})
    for var in ("UNSLOTH_DIFFUSION_PROMPT_CACHE", "UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS"):
        monkeypatch.delenv(var, raising = False)
    trace.reset()
    yield
    trace.reset()


def _klein_generate():
    """generate() on a tiny real Flux2KleinPipeline.encode_prompt behind the prompt cache. A multi-row encode drifts
    by a small epsilon, as GPU kernels tile a batch differently; each image is a digest of its row's embedding."""
    pipe, run = _klein()
    assert prompt_cache.install(pipe, identity = {"family": "t"})
    encoder_rows: list = []

    def drift(_module, args, output):
        rows = int(args[0].shape[0])
        encoder_rows.append(rows)
        return output + 1e-3 if rows > 1 else output

    pipe.text_encoder.get_input_embeddings().register_forward_hook(drift)
    clock = {"t": 0.0}

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **_,
    ):
        jobs = list(zip(prompts, seeds)) if prompts else [(prompt, seed)]
        with torch.no_grad(), trace.denoiser_calls(pipe, len(jobs)):
            embeds, _ = run([p for p, _ in jobs] if prompts else prompt)
        clock["t"] += 1.0 + 0.3 * (len(jobs) - 1)
        images = [_Image(hash((embeds[i].numpy().tobytes(), s))) for i, (_, s) in enumerate(jobs)]
        return {"images": images}

    return pipe, generate, clock, encoder_rows


@pytest.mark.parametrize("size", [2, 3])
def test_the_batched_arm_encodes_its_rows_as_one_batch(size):
    pipe, generate, clock, encoder_rows = _klein_generate()
    report = race.run_race(
        generate,
        types.SimpleNamespace(pipe = pipe, cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        repeats = 3,
        clock = lambda: clock["t"],
        sizes = (size,),
        persist = False,
    )
    verdict = report["sizes"][str(size)]
    assert (
        size in encoder_rows
    ), f"the text encoder never saw a {size}-row batch: {sorted(set(encoder_rows))}"
    # Batched rows come from a batched encode, so they cannot equal the solo renders.
    assert verdict.get("rows_exact") is False and verdict.get("b_exact") is False
    assert verdict.get("neighbour_exact") is True
    assert prompt_cache.cache_for(pipe).describe()["entries"] == 0, "the race stored nothing"


def test_renders_outside_the_race_still_use_the_cache():
    pipe, generate, _, encoder_rows = _klein_generate()
    generate(prompt = "a red fox", seed = 1)
    generate(prompt = "a red fox", seed = 2)
    assert encoder_rows == [1]
    with prompt_cache.fresh_encodes():
        generate(prompt = "a red fox", seed = 3)
    assert encoder_rows == [1, 1]
    assert not prompt_cache.fresh_only()


def test_prompt_cache_changes_drop_stored_race_verdicts():
    assert "diffusion_prompt_cache.py" in race._store().sources
