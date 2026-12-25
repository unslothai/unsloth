# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One person's image queue on two cards: two queued pictures render at once, one whole picture per card. The queue, the
routes, the engine and a tiny random Z-Image pipeline are real; both "cards" are the CPU."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
from pathlib import Path

import httpx
import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_z_image")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

import routes.inference as inference_routes  # noqa: E402
from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_engine_router as engine_router  # noqa: E402
from core.inference import image_queue  # noqa: E402
from test_diffusion_zimage_rows_pairs import (  # noqa: E402,F401  (fixtures)
    STEPS,
    _backend,
    _clean,
    _is_solo_render,
)
from test_image_concurrency import _create, _until, studio  # noqa: E402,F401  (fixture)

QUEUE = "/api/inference/images/queue"
PROMPTS = ("a lighthouse", "a red fox", "a secret cat at night", "blue sky", "a green kite")


def _queue_run(
    monkeypatch,
    studio,  # noqa: F811
    bodies,
    *,
    two_cards = True,
    during_pair = None,
    fails = None,
):
    """Queue ``bodies`` while the first one renders. Returns the prompts of every engine call, the finished jobs, the
    saved pictures and the most jobs seen running at once."""
    app, _fake, saved = studio
    engine, pipe, router = _backend(monkeypatch, two_cards = two_cards)
    engine.status = lambda: {
        "loaded": True,
        "repo_id": "r/z",
        "family": "z-image",
        "base_repo": "r/z",
    }
    monkeypatch.setattr(D, "get_diffusion_backend", lambda: engine)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    # nobody else from the tests before this one
    monkeypatch.setattr(inference_routes, "_image_accounts_seen", {})
    calls, at_once = [], []
    started, release = threading.Event(), threading.Event()
    generate = engine.generate

    def spy(**kwargs):
        calls.append(kwargs.get("prompts") or [kwargs["prompt"]])
        if len(calls) == 1:
            started.set()
            assert release.wait(60)
        queue = inference_routes._image_queue
        at_once.append(sum(job.status == image_queue.RUNNING for job in queue._jobs))
        if fails in calls[-1]:
            raise RuntimeError("this prompt breaks the render")
        return generate(**kwargs)

    monkeypatch.setattr(engine, "generate", spy)
    ids: dict[str, str] = {}
    if during_pair is not None:
        run_pair = router.run_pair

        def pair(*args, **kwargs):
            if router.stats["pairs_parallel"] == 0:
                queue = inference_routes._image_queue
                if during_pair == "page stop":
                    assert engine.cancel_generate()
                else:
                    job = next(j for j in queue._jobs if j.request.prompt == during_pair)
                    queue.loop.call_soon_threadsafe(queue.cancel, job.account_id, job.id)
                    assert _spin(job.ticket.cancelled)
            return run_pair(*args, **kwargs)

        monkeypatch.setattr(router, "run_pair", pair)

    async def run():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            for index, body in enumerate(bodies):
                response = await client.post(QUEUE, json = body)
                assert response.status_code == 200, response.text
                ids[body["prompt"]] = response.json()["id"]
                if index == 0:
                    await _until(started.is_set, 60)
            release.set()

            async def jobs():
                return (await client.get(QUEUE)).json()["jobs"]

            for _ in range(6000):
                listed = await jobs()
                if all(job["status"] in image_queue.FINISHED for job in listed):
                    return {job["prompt"]: job for job in listed}
                await asyncio.sleep(0.01)
            raise AssertionError(listed)

    jobs = asyncio.run(run())
    return calls, jobs, {record["prompt"]: record for record in saved}, max(at_once), router


def _spin(predicate, seconds = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def _body(
    prompt,
    seed = 7,
    **extra,
):
    # What the Images page sends when no seed is picked.
    return {**_create(prompt, steps = STEPS), "seed": seed, "seed_is_random": True, **extra}


def test_one_persons_queued_pictures_render_two_at_a_time(monkeypatch, studio):  # noqa: F811
    bodies = [_body(prompt, seed) for seed, prompt in enumerate(PROMPTS)]
    calls, jobs, saved, at_once, router = _queue_run(monkeypatch, studio, bodies)
    assert calls == [[PROMPTS[0]], list(PROMPTS[1:3]), list(PROMPTS[3:5])]
    assert at_once == 2 and router.stats["pairs_parallel"] == 2 * STEPS
    assert {job["status"] for job in jobs.values()} == {"done"}
    for seed, prompt in enumerate(PROMPTS):
        assert saved[prompt]["seed"] == jobs[prompt]["seed_used"] == seed
        assert jobs[prompt]["image_ids"] == [saved[prompt]["id"]]
    for prompt in PROMPTS[1:]:
        _is_solo_render(monkeypatch, saved[prompt])


def test_the_gallery_keeps_the_queue_order(monkeypatch, studio):  # noqa: F811
    from core.inference import image_gallery

    save_many = image_gallery.save_many

    def slow_first(items):
        items = list(items)
        if items[0][1]["prompt"] == PROMPTS[1]:
            time.sleep(0.5)
        return save_many(items)

    monkeypatch.setattr(image_gallery, "save_many", slow_first)
    bodies = [_body(prompt) for prompt in PROMPTS[:3]]
    calls, _jobs, saved, _at_once, _router = _queue_run(monkeypatch, studio, bodies)
    assert calls[1] == list(PROMPTS[1:3])
    assert list(saved) == list(PROMPTS[:3])


@pytest.mark.parametrize("bad, good", [(1, 2), (2, 1)])
def test_a_job_that_fails_does_not_take_the_other_with_it(monkeypatch, studio, bad, good):  # noqa: F811
    bodies = [_body(prompt) for prompt in PROMPTS[:3]]
    calls, jobs, saved, _at_once, _router = _queue_run(
        monkeypatch, studio, bodies, fails = PROMPTS[bad]
    )
    # the shared call fails, then each job has its own call
    assert calls[1] == list(PROMPTS[1:3]) and sorted(calls[2:]) == sorted(
        [[p] for p in PROMPTS[1:3]]
    )
    assert jobs[PROMPTS[bad]]["status"] == "failed" and PROMPTS[bad] not in saved
    assert jobs[PROMPTS[good]]["status"] == "done" and PROMPTS[good] in saved


@pytest.mark.parametrize("stopped, other", [(1, 2), (2, 1)])
def test_a_stop_ends_one_job_of_the_pair_and_keeps_the_other(
    monkeypatch,
    studio,  # noqa: F811
    stopped,
    other,
):
    bodies = [_body(prompt) for prompt in PROMPTS[:3]]
    calls, jobs, saved, _at_once, _router = _queue_run(
        monkeypatch, studio, bodies, during_pair = PROMPTS[stopped]
    )
    assert calls[1] == list(PROMPTS[1:3])
    assert jobs[PROMPTS[stopped]]["status"] == "cancelled" and PROMPTS[stopped] not in saved
    assert jobs[PROMPTS[other]]["status"] == "done" and PROMPTS[other] in saved
    # The first job runs the shared call: its Stop ends the call and the other picture starts again, alone.
    assert calls[2:] == ([[PROMPTS[other]]] if stopped == 1 else [])


def test_a_page_stop_ends_the_running_picture_and_keeps_the_other_job(monkeypatch, studio):  # noqa: F811
    bodies = [_body(prompt) for prompt in PROMPTS[:3]]
    calls, jobs, saved, _at_once, _router = _queue_run(
        monkeypatch, studio, bodies, during_pair = "page stop"
    )
    assert calls[1:] == [list(PROMPTS[1:3]), [PROMPTS[2]]]
    assert jobs[PROMPTS[1]]["status"] == "cancelled" and PROMPTS[1] not in saved
    assert jobs[PROMPTS[2]]["status"] == "done" and PROMPTS[2] in saved


@pytest.mark.parametrize(
    "case", ["switch off", "one card", "other size", "picked seed", "two pictures"]
)
def test_everything_else_stays_one_at_a_time(monkeypatch, studio, case):  # noqa: F811
    second = {
        "other size": {"width": 320},
        "picked seed": {"seed_is_random": False},
        "two pictures": {"batch_size": 2},
    }.get(case, {})
    if case == "switch off":
        monkeypatch.setenv("UNSLOTH_IMAGE_QUEUE_PAIRS", "0")
    bodies = [_body(PROMPTS[0]), _body(PROMPTS[1]), _body(PROMPTS[2], **second)]
    calls, jobs, _saved, at_once, _router = _queue_run(
        monkeypatch, studio, bodies, two_cards = case != "one card"
    )
    assert calls == [[prompt] for prompt in PROMPTS[:3]] and at_once == 1
    assert {job["status"] for job in jobs.values()} == {"done"}


@pytest.mark.parametrize(
    "case, pairs",
    [
        ("typed prompts", True),
        ("captions are written first", False),
        ("captions turned off", True),
        ("other prompt length", False),
        ("model swapped in between", False),
        ("another account's job", False),
        ("another account has Studio open", False),
        ("another account left", True),
    ],
)
def test_two_klein_jobs_pair_only_when_they_can_share_a_call(monkeypatch, case, pairs):
    from core.inference import flux3_prompt_upsampler as pup
    from core.inference.diffusion_families import load_identity
    from models.inference import DiffusionGenerateRequest

    backend = types.SimpleNamespace(
        coalesce_plan = lambda prompt, loras: (
            ("flux3 window", 160 if case == "other prompt length" and prompt == "b" else 80),
            False,
        ),
        coalesce_batch_sizes = lambda width, height, guidance = None, steps = None: frozenset({2}),
    )
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    written = case.startswith("captions")
    monkeypatch.setattr(pup, "model_path", lambda: "pup.gguf" if written else None)
    extra = {"enhance_prompt": False} if case == "captions turned off" else {}

    def job(
        prompt,
        account = "owner",
        repo = "r/k",
    ):
        return types.SimpleNamespace(
            request = DiffusionGenerateRequest(prompt = prompt, **extra),
            load = (load_identity(repo, repo, "flux.3-klein"), None),
            account_id = account,
        )

    second = job(
        "b",
        account = "other" if case == "another account's job" else "owner",
        repo = "r/other" if case == "model swapped in between" else "r/k",
    )

    here = {"another account has Studio open": 60, "another account left": 3600}
    seen = {"owner": time.monotonic()}
    if case in here:
        seen["other"] = time.monotonic() - here[case]
    monkeypatch.setattr(inference_routes, "_image_accounts_seen", seen)

    async def ask():
        return await inference_routes._pair_queued_image_jobs(job("a"), second)

    assert (asyncio.run(ask()) is not None) is pairs


def test_a_removed_account_no_longer_counts_as_present(monkeypatch):
    seen = {"owner": time.monotonic(), "other": time.monotonic()}
    monkeypatch.setattr(inference_routes, "_image_accounts_seen", seen)
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    assert inference_routes._another_account_present("owner")
    inference_routes.retire_account_image_jobs("other")
    assert not inference_routes._another_account_present("owner")


@pytest.mark.parametrize("fails_first", [True, False])
def test_a_job_that_ends_before_it_joins_frees_the_other_at_once(fails_first):
    from core.inference.image_request_batching import PAIR_WAIT_S, Pair
    async def scenario():
        first, second = object(), object()
        pair = Pair(first)
        failed, other = (first, second) if fails_first else (second, first)

        async def go():
            await pair.join(other)
            await pair.wait()
            await pair.turn_to_save(other)

        waiting = asyncio.create_task(go())
        await asyncio.sleep(0)
        assert not waiting.done()
        pair.ended(failed)
        await asyncio.wait_for(waiting, PAIR_WAIT_S / 4)

    asyncio.run(scenario())


OWNER = types.SimpleNamespace(account_id = "owner")


async def _behind_a_run():
    return True


@pytest.mark.parametrize("behind", [False, True])
def test_the_first_picture_on_an_idle_engine_is_never_part_of_a_pair(behind):
    async def scenario():
        ran = []

        async def runner(job):
            ran.append((job.request.prompt, job.pair))
            return []

        async def wait_idle():
            return behind and not ran

        async def pairs(first, second):
            return "pair"

        queue = image_queue.ImageGenerationQueue(runner, wait_idle, pairs)
        for prompt in "abcd":  # all four wait before the first one starts
            queue.enqueue(OWNER, types.SimpleNamespace(prompt = prompt))
        await queue._worker
        assert [pair for _, pair in ran] == (
            ["pair"] * 4 if behind else [None, "pair", "pair", None]
        )
        assert [prompt for prompt, _ in ran] == list("abcd")

    asyncio.run(scenario())


def test_a_job_stopped_or_moved_during_the_pair_check_is_asked_again():
    async def scenario():
        ran, asked = [], []

        async def runner(job):
            ran.append((job.request.prompt, job.pair))
            await asyncio.sleep(0)
            return []

        async def pairs(first, second):
            asked.append((first.request.prompt, second.request.prompt))
            if len(asked) == 1:
                queue.cancel("owner", first.id)
            return "pair"

        queue = image_queue.ImageGenerationQueue(runner, _behind_a_run, pairs)
        for prompt in "abc":
            queue.enqueue(OWNER, types.SimpleNamespace(prompt = prompt))
        await queue._worker
        assert asked == [("a", "b"), ("b", "c")]
        assert ran == [("b", "pair"), ("c", "pair")]

    asyncio.run(scenario())


def test_a_failed_pair_check_and_a_failed_job_do_not_stop_the_queue():
    async def scenario():
        async def runner(job):
            if job.request.prompt == "b":
                raise RuntimeError("no")
            return [job.request.prompt]

        async def pairs(first, second):
            if first.request.prompt == "a":
                raise RuntimeError("no answer")
            return "pair"

        queue = image_queue.ImageGenerationQueue(runner, _behind_a_run, pairs)
        for prompt in "abc":
            queue.enqueue(OWNER, types.SimpleNamespace(prompt = prompt))
        await queue._worker
        assert {j.request.prompt: j.status for j in queue.jobs("owner")} == {
            "a": "done",
            "b": "failed",
            "c": "done",
        }

    asyncio.run(scenario())
