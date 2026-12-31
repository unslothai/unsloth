# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image generation queue: run order, reorder, cancel and clear, with the generator replaced by a gated fake."""

from __future__ import annotations

import asyncio
import types

import pytest

from core.inference import image_queue
from core.inference.image_queue import ImageGenerationQueue, JobCancelled

OWNER = types.SimpleNamespace(account_id = "owner")
OTHER = types.SimpleNamespace(account_id = "other")


class _GatedRunner:
    """Each job runs until the test releases it, so the queue can be edited mid-run."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.outcomes: dict[str, Exception] = {}

    def gate(self, prompt: str) -> asyncio.Event:
        return self.gates.setdefault(prompt, asyncio.Event())

    async def __call__(self, job) -> list[str]:
        prompt = job.request.prompt
        self.started.append(prompt)
        await self.gate(prompt).wait()
        if prompt in self.outcomes:
            raise self.outcomes[prompt]
        return [f"img-{prompt}"]


def _request(prompt: str):
    return types.SimpleNamespace(prompt = prompt)


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


def _statuses(queue, account = OWNER):
    return {job.request.prompt: job.status for job in queue.jobs(account.account_id)}


def test_jobs_run_one_at_a_time_in_order():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        for prompt in ("a", "b", "c"):
            queue.enqueue(OWNER, _request(prompt))
        await _settle()
        assert runner.started == ["a"]
        assert _statuses(queue) == {"a": "running", "b": "queued", "c": "queued"}
        for prompt in ("a", "b", "c"):
            runner.gate(prompt).set()
            await _settle()
        assert runner.started == ["a", "b", "c"]
        assert _statuses(queue) == {"a": "done", "b": "done", "c": "done"}
        assert [job.image_ids for job in queue.jobs("owner")] == [["img-a"], ["img-b"], ["img-c"]]

    asyncio.run(scenario())


def test_reorder_and_cancel_change_what_runs_next():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        jobs = {p: queue.enqueue(OWNER, _request(p)) for p in ("a", "b", "c", "d")}
        await _settle()
        queue.move("owner", jobs["d"].id, 0)
        assert [queue.position(jobs[p]) for p in ("d", "b", "c")] == [0, 1, 2]
        assert queue.cancel("owner", jobs["b"].id).status == "cancelled"
        for prompt in ("a", "d", "c"):
            runner.gate(prompt).set()
            await _settle()
        assert runner.started == ["a", "d", "c"]
        assert _statuses(queue) == {"a": "done", "b": "cancelled", "c": "done", "d": "done"}

    asyncio.run(scenario())


def test_move_clamps_and_refuses_a_running_job():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        a, b, c = (queue.enqueue(OWNER, _request(p)) for p in ("a", "b", "c"))
        await _settle()
        assert queue.move("owner", a.id, 0) is None
        queue.move("owner", b.id, 99)
        assert [queue.position(j) for j in (c, b)] == [0, 1]
        for gate in ("a", "b", "c"):
            runner.gate(gate).set()
        await _settle()

    asyncio.run(scenario())


def test_cancelling_the_running_job_only_flags_it_and_the_queue_moves_on():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        a = queue.enqueue(OWNER, _request("a"))
        queue.enqueue(OWNER, _request("b"))
        await _settle()
        assert queue.cancel("owner", a.id).status == "running"
        assert a.cancel_requested
        # The engine's stop surfaces as the run raising.
        runner.outcomes["a"] = RuntimeError("Generation cancelled.")
        runner.gate("a").set()
        await _settle()
        assert _statuses(queue) == {"a": "cancelled", "b": "running"}
        runner.gate("b").set()
        await _settle()

    asyncio.run(scenario())


def test_a_failed_job_records_its_error_and_the_next_one_still_runs():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        a = queue.enqueue(OWNER, _request("a"))
        queue.enqueue(OWNER, _request("b"))
        runner.outcomes["a"] = RuntimeError("out of memory")
        runner.outcomes["b"] = JobCancelled()
        runner.gate("a").set()
        runner.gate("b").set()
        await _settle()
        assert a.status == "failed" and a.error == "out of memory"
        assert _statuses(queue)["b"] == "cancelled"

    asyncio.run(scenario())


def test_accounts_see_and_edit_only_their_own_jobs():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        mine = queue.enqueue(OWNER, _request("a"))
        theirs = queue.enqueue(OTHER, _request("b"))
        await _settle()
        assert [j.id for j in queue.jobs("owner")] == [mine.id]
        assert queue.cancel("owner", theirs.id) is None
        assert queue.move("owner", theirs.id, 0) is None
        assert queue.clear("owner") == 0  # its only job is running
        assert theirs.status == "queued"
        runner.gate("a").set()
        runner.gate("b").set()
        await _settle()

    asyncio.run(scenario())


def test_clear_keeps_the_running_job_and_drops_the_rest():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        a = queue.enqueue(OWNER, _request("a"))
        queue.enqueue(OWNER, _request("b"))
        queue.enqueue(OWNER, _request("c"))
        await _settle()
        assert queue.clear("owner") == 2
        assert queue.jobs("owner") == [a]
        runner.gate("a").set()
        await _settle()
        assert runner.started == ["a"]

    asyncio.run(scenario())


def test_the_worker_waits_for_a_direct_run_before_starting(monkeypatch):
    async def scenario():
        runner = _GatedRunner()
        idle = asyncio.Event()

        async def wait_idle():
            await idle.wait()

        queue = ImageGenerationQueue(runner, wait_idle)
        a = queue.enqueue(OWNER, _request("a"))
        await _settle()
        assert runner.started == [] and a.status == "queued"
        idle.set()
        runner.gate("a").set()
        await _settle()
        assert a.status == "done"

    asyncio.run(scenario())


def test_queue_is_capped_and_finished_history_trimmed(monkeypatch):
    monkeypatch.setattr(image_queue, "MAX_QUEUED_PER_ACCOUNT", 2)
    monkeypatch.setattr(image_queue, "MAX_FINISHED_PER_ACCOUNT", 1)

    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        queue.enqueue(OWNER, _request("a"))
        await _settle()
        queue.enqueue(OWNER, _request("b"))
        queue.enqueue(OWNER, _request("c"))
        with pytest.raises(image_queue.QueueFull):
            queue.enqueue(OWNER, _request("d"))
        for gate in ("a", "b", "c"):
            runner.gate(gate).set()
        await _settle()
        assert [j.request.prompt for j in queue.jobs("owner")] == ["c"]

    asyncio.run(scenario())


def test_retire_cancels_waiting_jobs_and_stops_the_running_render():
    async def scenario():
        started = asyncio.Event()

        async def runner(job):
            started.set()
            while not job.ticket.cancelled():
                await asyncio.sleep(0.01)
            raise JobCancelled()

        queue = ImageGenerationQueue(runner)
        running = queue.enqueue(OWNER, _request("running"))
        waiting = queue.enqueue(OWNER, _request("waiting"))
        other = queue.enqueue(OTHER, _request("other"))
        await asyncio.wait_for(started.wait(), 5)
        queue.retire("owner")
        assert waiting.status == image_queue.CANCELLED and other.status == image_queue.QUEUED
        for _ in range(200):
            if running.status == image_queue.CANCELLED:
                break
            await asyncio.sleep(0.01)
        assert running.status == image_queue.CANCELLED
        assert queue.loop is asyncio.get_running_loop()

    asyncio.run(scenario())


def _run_through(queue, runner, prompts):
    async def finish():
        for _ in range(len(prompts)):
            await _settle()
            for gate in [runner.gate(p) for p in runner.started]:
                gate.set()
        await _settle()

    return finish()


def test_one_accounts_long_queue_does_not_hold_back_another_accounts_picture():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        mine = [f"a{i}" for i in range(100)]
        for prompt in mine:
            queue.enqueue(OWNER, _request(prompt))
        await _settle()
        assert runner.started == ["a0"]
        queue.enqueue(OTHER, _request("b0"))
        queue.enqueue(OTHER, _request("b1"))
        await _run_through(queue, runner, [*mine, "b0", "b1"])
        assert runner.started.index("b0") <= 2 and runner.started.index("b1") <= 4
        assert [p for p in runner.started if p.startswith("a")] == mine
        assert [p for p in runner.started if p.startswith("b")] == ["b0", "b1"]

    asyncio.run(scenario())


def test_a_reorder_holds_while_accounts_take_turns():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        jobs = {p: queue.enqueue(OWNER, _request(p)) for p in ("a0", "a1", "a2", "a3")}
        await _settle()
        queue.enqueue(OTHER, _request("b0"))
        queue.move("owner", jobs["a3"].id, 0)
        assert [queue.position(jobs[p]) for p in ("a3", "a1", "a2")] == [0, 1, 2]
        await _run_through(queue, runner, ["a0", "a1", "a2", "a3", "b0"])
        assert [p for p in runner.started if p.startswith("a")] == ["a0", "a3", "a1", "a2"]
        assert runner.started.index("b0") <= 2

    asyncio.run(scenario())


def test_an_account_that_comes_back_does_not_pass_one_that_waits():
    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        for prompt in ("a0", "a1", "a2"):
            queue.enqueue(OWNER, _request(prompt))
        await _settle()
        for prompt in ("b0", "b1", "b2"):
            queue.enqueue(OTHER, _request(prompt))
        await _run_through(queue, runner, [""] * 6)
        # never two pictures of one account in a row while the other one waits
        turns = [p[0] for p in runner.started[1:]]
        assert all(x != y for x, y in zip(turns, turns[1:-1])), runner.started

    asyncio.run(scenario())


def test_the_switch_restores_one_order_for_all_accounts(monkeypatch):
    monkeypatch.setenv(image_queue.TURNS_ENV, "0")

    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        for prompt in ("a0", "a1", "a2"):
            queue.enqueue(OWNER, _request(prompt))
        await _settle()
        queue.enqueue(OTHER, _request("b0"))
        await _run_through(queue, runner, ["a0", "a1", "a2", "b0"])
        assert runner.started == ["a0", "a1", "a2", "b0"]

    asyncio.run(scenario())


UPLOADS = {
    "init_image": "canvas",
    "mask_image": "mask",
    "source_image": "original",
    "reference_images": ["other"],
    "localized_edit": {"mode": "paint", "image": "layer"},
    "controlnet": {"id": "lines", "image": "map"},
}


@pytest.mark.parametrize("ends", ["done", "failed", "stopped", "never ran"])
def test_a_finished_job_keeps_its_settings_but_not_the_uploaded_pictures(ends):
    from models.inference import DiffusionGenerateRequest

    request = DiffusionGenerateRequest(prompt = "p", saved_prompt = "shown", width = 640, **UPLOADS)
    whole = request.model_copy()

    async def scenario():
        runner = _GatedRunner()
        queue = ImageGenerationQueue(runner)
        if ends == "never ran":
            queue.enqueue(OWNER, _request("before"))
        job = queue.enqueue(OWNER, request)
        await _settle()
        assert job.request is request
        if ends == "never ran":
            queue.cancel("owner", job.id)
        else:
            if ends == "failed":
                runner.outcomes["p"] = RuntimeError("no")
            if ends == "stopped":
                runner.outcomes["p"] = JobCancelled()
            runner.gate("p").set()
            await _settle()
        kept = queue.get("owner", job.id)
        assert kept is job and kept.status in image_queue.FINISHED
        assert all(getattr(kept.request, name) is None for name in UPLOADS)
        assert (kept.request.prompt, kept.request.saved_prompt) == ("p", "shown")
        assert kept.request.width == 640 and "steps" not in kept.request.model_fields_set
        assert request == whole  # a thread that still draws from it loses nothing
        queue.clear("owner")

    asyncio.run(scenario())


def test_every_field_that_can_hold_a_picture_is_dropped():
    from models.inference import DiffusionGenerateRequest

    schema = DiffusionGenerateRequest.model_json_schema()

    def holds_a_picture(node) -> bool:
        if isinstance(node, list):
            return any(map(holds_a_picture, node))
        if not isinstance(node, dict):
            return False
        if node.get("maxLength", 0) >= 1 << 20 or "base64" in str(node.get("description")).lower():
            return True
        ref = node.get("$ref")
        if ref and holds_a_picture(schema["$defs"][ref.rsplit("/", 1)[1]]):
            return True
        return any(holds_a_picture(value) for value in node.values())

    fields = {name for name, node in schema["properties"].items() if holds_a_picture(node)}
    assert fields == set(image_queue._UPLOADED) == set(UPLOADS)
