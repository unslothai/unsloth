# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Foreign-account unload and GPU eviction guards see riders sharing a running image batch."""

from __future__ import annotations

import asyncio
import threading
import types

import httpx
import pytest
from fastapi import FastAPI

import core.inference.diffusion as diffusion_module
import core.inference.diffusion_engine_router as engine_router
import core.inference.gpu_arbiter as gpu_arbiter
import core.inference.gpu_residency as gpu_residency
import core.inference.image_gallery as gallery_module
from auth import policy
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import image_request_batching as batching
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG, DIFFUSION_NOT_LOADED_MSG
from core.inference.generation_ticket import bind_generation_cancel
from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
from hub.services.models import account_access
from routes.inference import router, studio_router
from state import active_generations
from utils.account_context import (
    ROLE_OWNER,
    AccountContext,
    bind_account,
    current_account_id,
    reset_account,
    run_as,
)
from utils.api_errors import install_api_error_handlers

OWNER_ACCT = AccountContext("owner", "owner", ROLE_OWNER)
ALICE_ACCT = AccountContext("a" * 32, "alice")
BOB_ACCT = AccountContext("b" * 32, "bob")
ACCOUNTS = {
    "owner": OWNER_ACCT,
    "alice": ALICE_ACCT,
    "bob": BOB_ACCT,
}


def _accounts_middleware(app):
    async def asgi(scope, receive, send):
        header = dict(scope.get("headers") or ()).get(b"x-test-account")
        if scope["type"] != "http" or header is None:
            return await app(scope, receive, send)
        acct = ACCOUNTS[header.decode()]
        token = bind_account(acct)
        try:
            await app(scope, receive, send)
        finally:
            reset_account(token)

    return asgi


def _build_real_slot_backend(monkeypatch):
    """Real DiffusionBackend slot/cancel/unload state machine with a deterministic CPU render step."""
    backend = DiffusionBackend()
    backend._state = types.SimpleNamespace(
        repo_id = "unsloth/Z-Image-Turbo-GGUF",
        display_repo_id = "unsloth/Z-Image-Turbo-GGUF",
        base_repo = None,
        family = types.SimpleNamespace(name = "z-image", textual_inversion = None),
        pipe = object(),
        kind = "gguf",
        gguf_filename = "z-image-turbo-Q4_K_M.gguf",
    )
    slot_held = threading.Event()
    slot_release = threading.Event()
    batch_entered = threading.Event()
    batch_release = threading.Event()
    calls: list[dict] = []

    def _hold_initial_slot():
        done = threading.Event()

        def _worker():
            with backend._generation_slot(threading.Event()):
                slot_held.set()
                slot_release.wait(timeout = 10.0)
            done.set()

        t = threading.Thread(target = _worker, daemon = True)
        t.start()
        assert slot_held.wait(timeout = 5.0)
        return done

    def _status() -> dict:
        if backend._state is None:
            return {"loaded": False, "repo_id": None, "family": None, "base_repo": None}
        return {
            "loaded": True,
            "repo_id": backend._state.repo_id,
            "family": "z-image",
            "base_repo": None,
        }

    def _unload_locked() -> None:
        backend._state = None

    def _generate(
        *,
        prompt,
        seed = None,
        batch_size = 1,
        prompts = None,
        seeds = None,
        **kwargs,
    ) -> dict:
        cancel = threading.Event()
        bind_generation_cancel(cancel)
        with backend._generation_slot(cancel):
            if backend._state is None:
                raise RuntimeError(DIFFUSION_NOT_LOADED_MSG)
            calls.append(
                {
                    "account": current_account_id(),
                    "prompt": prompt,
                    "prompts": prompts,
                    "seeds": seeds,
                    "batch_size": batch_size,
                }
            )
            if prompts is not None:
                batch_entered.set()
                while not batch_release.is_set() and not cancel.wait(0.01):
                    pass
            if cancel.is_set():
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            if seeds is not None:
                base, image_seeds = seeds[0], list(seeds)
            else:
                base = 4242 if seed is None else int(seed)
                image_seeds = [base + i for i in range(batch_size)]
            labels = prompts if prompts is not None else [prompt] * len(image_seeds)
            return {
                "images": [f"{label}#{s}" for label, s in zip(labels, image_seeds)],
                "seed": base,
                "seeds": image_seeds,
                "repo_id": "unsloth/Z-Image-Turbo-GGUF",
                "negative_prompt": kwargs.get("negative_prompt"),
                "workflow": "txt2img",
            }

    monkeypatch.setattr(backend, "status", _status)
    monkeypatch.setattr(backend, "_unload_locked", _unload_locked)
    monkeypatch.setattr(backend, "generate", _generate)
    monkeypatch.setattr(
        backend,
        "request_batching",
        lambda: {"mode": "coalesce", "max_batch_size": 8},
    )
    monkeypatch.setattr(backend, "coalesce_batch_sizes", lambda *a, **k: None)
    return backend, _hold_initial_slot, slot_release, batch_entered, batch_release, calls


@pytest.fixture
def multi_account_studio(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    for name in ("_resident_accounts", "_generation_accounts", "_generation_holders"):
        monkeypatch.setattr(account_access, name, {})
    if hasattr(account_access, "_generation_riders"):
        monkeypatch.setattr(account_access, "_generation_riders", {})
    monkeypatch.setattr(account_access, "repo_is_public", lambda *a, **k: True)
    active_generations.reset_for_tests()

    backend, hold_slot, slot_release, batch_entered, batch_release, calls = (
        _build_real_slot_backend(monkeypatch)
    )
    saved: list[dict] = []

    def _save(image, meta):
        image_id = f"img{len(saved)}"
        record = {
            **meta,
            "id": image_id,
            "url": f"/api/inference/images/gallery/{image_id}/file",
            "image": image,
            "account": current_account_id(),
        }
        saved.append(record)
        return record

    monkeypatch.setattr(diffusion_module, "_diffusion_backend", backend)
    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: backend)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(engine_router, "_active_engine_name", "diffusers")
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.DIFFUSION)
    monkeypatch.setattr(gpu_arbiter, "_owner_account", OWNER_ACCT.account_id)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.CHAT, lambda: None)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.DIFFUSION, backend.unload)
    monkeypatch.setattr(gallery_module, "save", _save)
    monkeypatch.setattr(gallery_module, "image_b64", lambda image_id: "QUJD")

    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(router, prefix = "/v1")
    app.include_router(studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False

    yield (
        _accounts_middleware(app),
        backend,
        hold_slot,
        slot_release,
        batch_entered,
        batch_release,
        calls,
        saved,
    )
    slot_release.set()
    batch_release.set()
    active_generations.reset_for_tests()


async def _until(predicate, timeout = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition never held")
        await asyncio.sleep(0.01)


def _waiting() -> int:
    return sum(len(batch.members) for batch in batching._OPEN.values())


def _create(prompt: str) -> dict:
    return {"prompt": prompt, "width": 256, "height": 256, "steps": 4, "guidance": 0.0}


def test_leader_cannot_unload_or_evict_while_another_account_rides_the_running_batch(
    multi_account_studio,
):
    app, backend, hold_slot, slot_release, batch_entered, batch_release, calls, saved = (
        multi_account_studio
    )

    async def scenario():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            run_as(OWNER_ACCT, hold_slot)
            leader_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("owner fox"),
                    headers = {"x-test-account": "owner"},
                )
            )
            await _until(lambda: _waiting() >= 1)
            rider_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("bob cat"),
                    headers = {"x-test-account": "bob"},
                )
            )
            await _until(lambda: _waiting() >= 2)
            # Release the initial render so the coalesced batch enters backend._generation_slot.
            slot_release.set()
            while not batch_entered.is_set():
                await asyncio.sleep(0.01)

            # Both accounts are now actively rendering in the shared batch.
            assert account_access.foreign_media_generations(OWNER_ACCT.account_id) >= 1
            assert (
                run_as(
                    OWNER_ACCT,
                    gpu_residency.foreign_on,
                    gpu_arbiter.DIFFUSION,
                    OWNER_ACCT.account_id,
                )
                == 1
            )

            # 1) Direct engine unload as the leader refuses without cancelling the batch.
            with pytest.raises(GpuBusyForAnotherAccountError):
                backend.unload(expected_account = OWNER_ACCT.account_id)
            assert backend._state is not None

            # 2) Arbiter acquisition for CHAT as the leader refuses instead of evicting DIFFUSION.
            with pytest.raises(GpuBusyForAnotherAccountError):
                run_as(OWNER_ACCT, gpu_arbiter.acquire_for, gpu_arbiter.CHAT, lambda: None)
            assert backend._state is not None

            # 3) HTTP POST /api/inference/images/unload as the leader returns 409 gpu_busy.
            unload_resp = await client.post(
                "/api/inference/images/unload",
                headers = {"x-test-account": "owner"},
            )
            assert unload_resp.status_code == 409, unload_resp.text
            assert unload_resp.json()["error"] == "gpu_busy"
            assert backend._state is not None

            # Let the shared batch finish: both accounts receive HTTP 200 with their own image.
            batch_release.set()
            leader_resp, rider_resp = await asyncio.gather(leader_task, rider_task)
            assert leader_resp.status_code == 200, leader_resp.text
            assert rider_resp.status_code == 200, rider_resp.text
            assert [img["prompt"] for img in leader_resp.json()["images"]] == ["owner fox"]
            assert [img["prompt"] for img in rider_resp.json()["images"]] == ["bob cat"]

    asyncio.run(scenario())
    assert len(calls) == 1 and calls[0]["prompts"] == ["owner fox", "bob cat"]
    assert sorted(r["account"] for r in saved) == [BOB_ACCT.account_id, OWNER_ACCT.account_id]


def test_once_foreign_rider_stops_leader_can_unload_its_own_remaining_render(multi_account_studio):
    app, backend, hold_slot, slot_release, batch_entered, batch_release, _calls, _saved = (
        multi_account_studio
    )

    async def scenario():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            run_as(OWNER_ACCT, hold_slot)
            leader_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("owner fox"),
                    headers = {"x-test-account": "owner"},
                )
            )
            await _until(lambda: _waiting() >= 1)
            rider_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("bob cat"),
                    headers = {"x-test-account": "bob"},
                )
            )
            await _until(lambda: _waiting() >= 2)
            slot_release.set()
            while not batch_entered.is_set():
                await asyncio.sleep(0.01)

            # Bob cancels his own riding request mid-denoise.
            cancel_resp = await client.post(
                "/api/inference/images/generate/cancel",
                headers = {"x-test-account": "bob"},
            )
            assert cancel_resp.status_code == 200 and cancel_resp.json() == {"cancelled": True}
            rider_resp = await rider_task
            assert rider_resp.status_code == 409

            # With no foreign rider left in the batch, the leader can now unload its own render.
            assert run_as(OWNER_ACCT, account_access.generation_is_foreign, "diffusion") is False
            assert account_access.foreign_media_generations(OWNER_ACCT.account_id) == 0
            unload_resp = await client.post(
                "/api/inference/images/unload",
                headers = {"x-test-account": "owner"},
            )
            assert unload_resp.status_code == 200, unload_resp.text
            assert unload_resp.json()["loaded"] is False
            leader_resp = await leader_task
            assert leader_resp.status_code == 409

    asyncio.run(scenario())
    assert backend._state is None


def test_same_account_coalesced_batch_still_allows_own_unload(multi_account_studio):
    app, backend, hold_slot, slot_release, batch_entered, _batch_release, _calls, _saved = (
        multi_account_studio
    )

    async def scenario():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            run_as(OWNER_ACCT, hold_slot)
            first_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("owner fox 1"),
                    headers = {"x-test-account": "owner"},
                )
            )
            await _until(lambda: _waiting() >= 1)
            second_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("owner fox 2"),
                    headers = {"x-test-account": "owner"},
                )
            )
            await _until(lambda: _waiting() >= 2)
            slot_release.set()
            while not batch_entered.is_set():
                await asyncio.sleep(0.01)

            assert run_as(OWNER_ACCT, account_access.generation_is_foreign, "diffusion") is False
            assert account_access.foreign_media_generations(OWNER_ACCT.account_id) == 0
            unload_resp = await client.post(
                "/api/inference/images/unload",
                headers = {"x-test-account": "owner"},
            )
            assert unload_resp.status_code == 200, unload_resp.text
            assert unload_resp.json()["loaded"] is False
            r1, r2 = await asyncio.gather(first_task, second_task)
            assert r1.status_code == 409 and r2.status_code == 409

    asyncio.run(scenario())
    assert backend._state is None


def test_kill_switch_restores_leader_unload_that_cancels_the_rider(
    multi_account_studio, monkeypatch
):
    """UNSLOTH_IMAGE_BATCH_RIDER_GUARD=0: the old behaviour, where the leader's unload tears the shared batch down."""
    monkeypatch.setenv("UNSLOTH_IMAGE_BATCH_RIDER_GUARD", "0")
    app, backend, hold_slot, slot_release, batch_entered, _batch_release, _calls, _saved = (
        multi_account_studio
    )

    async def scenario():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            run_as(OWNER_ACCT, hold_slot)
            leader_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("owner fox"),
                    headers = {"x-test-account": "owner"},
                )
            )
            await _until(lambda: _waiting() >= 1)
            rider_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("bob cat"),
                    headers = {"x-test-account": "bob"},
                )
            )
            await _until(lambda: _waiting() >= 2)
            slot_release.set()
            while not batch_entered.is_set():
                await asyncio.sleep(0.01)
            assert account_access.foreign_media_generations(OWNER_ACCT.account_id) == 0
            unload_resp = await client.post(
                "/api/inference/images/unload",
                headers = {"x-test-account": "owner"},
            )
            assert unload_resp.status_code == 200, unload_resp.text
            leader_resp, rider_resp = await asyncio.gather(leader_task, rider_task)
            # Bob never asked for anything to stop, yet his render does not complete.
            assert rider_resp.status_code != 200, rider_resp.text
            return leader_resp.status_code, rider_resp.status_code, rider_resp.text[:200]

    print("kill switch:", asyncio.run(scenario()))
    assert backend._state is None


def test_managed_leader_keeps_its_progress_while_another_account_rides(multi_account_studio):
    """Riders block eviction only: the leader's own progress poll is not hidden as another account's render."""
    app, backend, hold_slot, slot_release, batch_entered, batch_release, _calls, _saved = (
        multi_account_studio
    )

    async def scenario():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            run_as(ALICE_ACCT, hold_slot)
            leader_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("alice fox"),
                    headers = {"x-test-account": "alice"},
                )
            )
            await _until(lambda: _waiting() >= 1)
            rider_task = asyncio.ensure_future(
                client.post(
                    "/api/inference/images/generate",
                    json = _create("bob cat"),
                    headers = {"x-test-account": "bob"},
                )
            )
            await _until(lambda: _waiting() >= 2)
            slot_release.set()
            while not batch_entered.is_set():
                await asyncio.sleep(0.01)

            assert account_access.foreign_media_generations(ALICE_ACCT.account_id) >= 1
            leader_progress = await client.get(
                "/api/inference/images/generate-progress", headers = {"x-test-account": "alice"}
            )
            assert "yours" not in leader_progress.json(), leader_progress.text
            rider_progress = await client.get(
                "/api/inference/images/generate-progress", headers = {"x-test-account": "bob"}
            )
            assert rider_progress.json().get("yours") is False

            batch_release.set()
            leader_resp, rider_resp = await asyncio.gather(leader_task, rider_task)
            assert leader_resp.status_code == 200 and rider_resp.status_code == 200

    asyncio.run(scenario())


@pytest.mark.parametrize("enabled", [True, False])
def test_stop_own_serial_image_waiting_for_another_account(
    multi_account_studio, monkeypatch, enabled
):
    app, backend, hold_slot, slot_release, _, _, calls, saved = multi_account_studio
    monkeypatch.setenv("UNSLOTH_IMAGE_SERIAL_STOP", "1" if enabled else "0")
    # The fixture normally forces coalescing. Use the standard resident Z-Image policy.
    monkeypatch.delattr(backend, "request_batching")
    assert backend.request_batching()["mode"] == "serial"

    def waiting():
        with backend._generation_cancel_lock:
            return set(backend._queued_cancel_owners.values())

    async def scenario():
        path = "/api/inference/images/generate"
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            done = hold_slot()
            tasks = []
            try:
                for who in ("alice", "bob"):
                    tasks.append(
                        asyncio.create_task(
                            client.post(path, json = _create(who), headers = {"x-test-account": who})
                        )
                    )
                await _until(lambda: waiting() == {ALICE_ACCT.account_id, BOB_ACCT.account_id})
                answer = await client.post(path + "/cancel", headers = {"x-test-account": "bob"})
                assert answer.json() == {"cancelled": enabled}
                if enabled:
                    await _until(tasks[1].done)
                    assert waiting() == {ALICE_ACCT.account_id}
                assert not done.is_set() and not backend.generation_holder().is_set()
                assert not tasks[0].done()
            finally:
                slot_release.set()
                alice, bob = await asyncio.gather(*tasks)
            assert alice.status_code == 200
            assert bob.status_code == (409 if enabled else 200)
            assert sorted(c["prompt"] for c in calls) == (
                ["alice"] if enabled else ["alice", "bob"]
            )
            assert len(saved) == (1 if enabled else 2)
            retry = await client.post(
                path, json = _create("retry"), headers = {"x-test-account": "bob"}
            )
            assert retry.status_code == 200
            assert calls[-1]["prompt"] == "retry"

    asyncio.run(scenario())


def test_stop_serial_image_waiting_stops_every_own_request_and_no_other_account(
    multi_account_studio, monkeypatch
):
    import routes.inference as inference

    app, backend, hold_slot, slot_release, _, _, calls, saved = multi_account_studio
    monkeypatch.delattr(backend, "request_batching")

    def waiting():
        with backend._generation_cancel_lock:
            return sorted(backend._queued_cancel_owners.values())

    async def scenario():
        path = "/api/inference/images/generate"
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            hold_slot()
            tasks = []
            try:
                # Bob has two tabs waiting, Alice one; Bob's Stop must not reach Alice.
                for who, prompt in (("bob", "bob1"), ("alice", "alice"), ("bob", "bob2")):
                    tasks.append(
                        asyncio.create_task(
                            client.post(path, json = _create(prompt), headers = {"x-test-account": who})
                        )
                    )
                    await _until(lambda n = len(tasks): len(waiting()) == n)
                answer = await client.post(path + "/cancel", headers = {"x-test-account": "bob"})
                assert answer.json() == {"cancelled": True}
                await _until(lambda: tasks[0].done() and tasks[2].done())
                assert waiting() == [ALICE_ACCT.account_id]
                assert not tasks[1].done()
                # Alice's own Stop in the same state only touches Alice.
                assert [owner for owner, _ in getattr(inference, "_serial_image_stops", [])] == [
                    ALICE_ACCT.account_id
                ]
            finally:
                slot_release.set()
                bob1, alice, bob2 = await asyncio.gather(*tasks)
            assert (bob1.status_code, alice.status_code, bob2.status_code) == (409, 200, 409)
            assert [c["prompt"] for c in calls] == ["alice"]
            assert [record["account"] for record in saved] == [ALICE_ACCT.account_id]
            assert inference._serial_image_stops == []

    asyncio.run(scenario())


def test_serial_image_ticket_deregisters_when_the_request_is_abandoned(
    multi_account_studio, monkeypatch
):
    import routes.inference as inference

    app, backend, hold_slot, slot_release, _, _, calls, saved = multi_account_studio
    monkeypatch.delattr(backend, "request_batching")

    async def scenario():
        path = "/api/inference/images/generate"
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            hold_slot()
            task = asyncio.create_task(
                client.post(path, json = _create("bob"), headers = {"x-test-account": "bob"})
            )
            try:
                await _until(lambda: len(inference._serial_image_stops) == 1)
                # A client disconnect cancels the request coroutine while its worker still waits.
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert inference._serial_image_stops == []
            finally:
                slot_release.set()

    asyncio.run(scenario())
