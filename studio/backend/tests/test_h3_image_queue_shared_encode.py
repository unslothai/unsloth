# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The image queue's waiting prompts are read in the MiniMax-H3-Image render's pass over the text encoder. The queue, the
routes, the engine and a tiny random MiniMax-H3-Image are real."""

from __future__ import annotations

import asyncio
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import httpx
import pytest

pytest.importorskip("diffusers")
pytest.importorskip("torch")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

import routes.inference as inference_routes  # noqa: E402
from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_engine_router as engine_router  # noqa: E402
from core.inference import h3_image_prompt_enhancer as h3pe  # noqa: E402
from core.inference import image_queue  # noqa: E402
from core.inference.diffusion_families import load_identity  # noqa: E402
from models.inference import DiffusionGenerateRequest  # noqa: E402
from test_h3_image_shared_encode import PROMPTS, backend, pipe  # noqa: E402,F401  (fixtures)
from test_image_concurrency import _until, studio  # noqa: E402,F401  (fixture)

QUEUE = "/api/inference/images/queue"


def _job(
    prompt,
    family = "minimax-h3-image",
    load = None,
    **fields,
):
    return types.SimpleNamespace(
        load = load or (load_identity("r/h3", "r/h3", family), None),
        request = DiffusionGenerateRequest(prompt = prompt, **fields),
    )


@pytest.fixture
def line(monkeypatch):
    """Jobs that wait in the queue while r/h3 is loaded; returns the list the render's thread reads."""
    jobs = []
    status = {"loaded": True, "repo_id": "r/h3", "base_repo": "r/h3", "family": "minimax-h3-image"}
    engine = types.SimpleNamespace(status = lambda: status)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    inference_routes._get_image_queue()
    queue = types.SimpleNamespace(waiting = lambda: list(jobs))
    monkeypatch.setattr(inference_routes, "_image_queue", queue)
    monkeypatch.setattr(h3pe, "model_path", lambda: None)
    return jobs


def _body(prompt, seed):
    return {
        "prompt": prompt,
        "width": 256,
        "height": 256,
        "steps": 2,
        "guidance": 1.0,
        "seed": seed,
    }


@pytest.fixture
def page(monkeypatch, studio, backend, pipe):  # noqa: F811
    """``run(prompts, cancel)``: queue the prompts while the first one renders, before its encode; the pictures by prompt."""
    from core.inference import diffusion_prompt_cache as prompt_cache

    app, _fake, saved = studio
    monkeypatch.setattr(D, "get_diffusion_backend", lambda: backend)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    monkeypatch.setattr(h3pe, "model_path", lambda: None)
    render = type(pipe)._render_setup
    started, full = threading.Event(), threading.Event()

    def setup(self, *args, **kwargs):
        started.set()
        assert full.wait(60)
        return render(self, *args, **kwargs)

    monkeypatch.setattr(type(pipe), "_render_setup", setup)

    def run(prompts, cancel = None):
        started.clear()
        full.clear()
        saved.clear()
        prompt_cache.cache_for(pipe).clear()
        pipe.uploads[0] = 0

        async def queue():
            transport = httpx.ASGITransport(app = app)
            async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as web:
                ids = {}
                for seed, prompt in enumerate(prompts):
                    response = await web.post(QUEUE, json = _body(prompt, seed))
                    assert response.status_code == 200, response.text
                    ids[prompt] = response.json()["id"]
                    if not seed:
                        await _until(started.is_set, 60)
                if cancel is not None:
                    assert (await web.post(f"{QUEUE}/{ids[cancel]}/cancel")).status_code == 200
                full.set()
                for _ in range(6000):
                    jobs = (await web.get(QUEUE)).json()["jobs"]
                    if all(job["status"] in image_queue.FINISHED for job in jobs):
                        return {job["prompt"]: job["status"] for job in jobs}
                    await asyncio.sleep(0.01)
                raise AssertionError(jobs)

        states = asyncio.run(queue())
        return states, {record["prompt"]: record["image"].tobytes() for record in saved}

    return run


def test_queued_pictures_share_one_pass_over_the_encoder(page, pipe, monkeypatch):  # noqa: F811
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SHARED_ENCODE", "0")
    states, alone = page(PROMPTS)
    assert set(states.values()) == {"done"} and pipe.uploads[0] == 3
    monkeypatch.delenv("UNSLOTH_H3_IMAGE_SHARED_ENCODE")
    states, together = page(PROMPTS)
    assert set(states.values()) == {"done"} and len(together) == 3
    assert together == alone
    assert pipe.uploads[0] == 1, "the queued prompts are read in the first picture's pass"


def test_a_job_taken_off_the_queue_is_not_read(page, pipe):  # noqa: F811
    states, pictures = page(PROMPTS, cancel = PROMPTS[1])
    assert states[PROMPTS[1]] == "cancelled" and len(pictures) == 2
    assert pipe.uploads[0] == 1
    assert not pipe.encode_prompt.is_cached(PROMPTS[1], [])


def test_a_job_taken_off_the_queue_during_the_pass_is_not_kept(backend, pipe, line):  # noqa: F811
    line += [_job(PROMPTS[1]), _job(PROMPTS[2])]
    layer = pipe.text_encoder.model.language_model.layers[9]
    handle = layer.register_forward_hook(lambda *_: line.__delitem__(slice(1, None)))
    try:
        pipe.encode_prompt(PROMPTS[0], [])
    finally:
        handle.remove()
    assert pipe.encode_prompt.is_cached(PROMPTS[1], [])
    assert not pipe.encode_prompt.is_cached(PROMPTS[2], [])


def test_another_accounts_prompts_are_read_in_turn_and_never_logged(
    backend,  # noqa: F811
    pipe,  # noqa: F811
    line,
    monkeypatch,
):
    """The real queue: 9 pictures of one account, then one of another, which runs second."""
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    monkeypatch.setattr(shared, "logger", log := mock.Mock())
    mine = [f"mine {i}" for i in range(9)]

    async def fill():
        queue = image_queue.ImageGenerationQueue(lambda job: asyncio.sleep(60))
        monkeypatch.setattr(inference_routes, "_image_queue", queue)
        load = _job("x").load
        for account, prompts in (("first", mine), ("second", ["a private prompt"])):
            for prompt in prompts:
                request = DiffusionGenerateRequest(prompt = prompt)
                queue.enqueue(types.SimpleNamespace(account_id = account), request, load)
        await asyncio.sleep(0)
        # as a render does: on its own thread, while the queue lives on the loop
        await asyncio.to_thread(pipe.encode_prompt, mine[0], [])
        queue._worker.cancel()

    asyncio.run(fill())
    read = [p for p in [*mine, "a private prompt"] if pipe.encode_prompt.is_cached(p, [])]
    assert "a private prompt" in read and mine[7] not in read
    assert len(read) == 1 + shared.MAX_PROMPTS
    assert [call.args[1:] for call in log.info.call_args_list] == [(shared.MAX_PROMPTS,)]
    assert "private" not in str(log.mock_calls) and "mine" not in str(log.mock_calls)


def test_only_prompts_the_encoder_will_see_as_typed(line, monkeypatch):
    line += [
        _job("a picture"),
        _job("another model", family = "z-image"),
        _job(
            "another checkpoint", load = (load_identity("r/other", "r/h3", "minimax-h3-image"), None)
        ),
        _job("an edit", reference_images = ["QUJD"]),
        _job("a changed picture", init_image = "QUJD"),
        _job("not rewritten", enhance_prompt = False),
        _job("x", prompts = ["one", "two"], batch_size = 2),
    ]
    typed = ["a picture", "not rewritten", "one", "two"]
    assert inference_routes._queued_h3_image_prompts() == typed
    # with the prompt enhancer on this PC, the typed prompt is not the one that gets encoded
    monkeypatch.setattr(h3pe, "model_path", lambda: "/enhancer.gguf")
    assert inference_routes._queued_h3_image_prompts() == ["not rewritten"]


def test_a_queue_that_cannot_be_read_leaves_the_render_alone(backend, pipe, monkeypatch):  # noqa: F811
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    def broken():
        raise RuntimeError("no queue")

    monkeypatch.setattr(shared, "_queued", broken)
    with shared.waiting(threading.Event(), (PROMPTS[1],)):
        pipe.encode_prompt(PROMPTS[0], [])
    assert pipe.encode_prompt.is_cached(PROMPTS[1], [])
