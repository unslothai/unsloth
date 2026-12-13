# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.training import schedule_scheduler as scheduler_module
from core.training.schedule_scheduler import TrainingScheduleScheduler
from core.training.schedules import (
    InvalidStartTime,
    request_from_payload,
    request_payload,
    resolve_start_time,
)
from models.training import TrainingStartRequest
from routes import training as training_routes
from routes.training_schedules import router
from storage import credential_secrets
from storage import training_schedules_db as db
from utils.account_context import AccountContext, OWNER

MINUTE = 60 * 1000


def ms(iso: str) -> int:
    moment = datetime.fromisoformat(iso)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo = timezone.utc)
    return int(moment.timestamp() * 1000)


def make_request(**overrides) -> TrainingStartRequest:
    values = {
        "model_name": "unsloth/Llama-3.2-1B-Instruct",
        "training_type": "LoRA/QLoRA",
        "format_type": "alpaca",
        "hf_dataset": "unsloth/alpaca",
    }
    values.update(overrides)
    return TrainingStartRequest(**values)


def make_schedule(**overrides) -> dict:
    schedule = {
        "id": "schedule-1",
        "ownerSubject": "unsloth",
        "status": db.PENDING,
        "startAt": ms("2026-10-30T09:00:00+00:00"),
        "startAtLocal": "2026-10-30T09:00",
        "timezone": "UTC",
        "modelName": "unsloth/Llama-3.2-1B-Instruct",
        "projectName": None,
        "createdAt": 1,
        "updatedAt": 1,
    }
    schedule.update(overrides)
    return schedule


def store(**overrides) -> dict:
    return db.create_schedule(make_schedule(**overrides), request_payload(make_request()))


def payload_secret_exists(schedule_id: str) -> bool:
    return credential_secrets.secret_row_exists(db.PAYLOAD_KIND, schedule_id)


@pytest.fixture
def wakes():
    return []


@pytest.fixture
def client(monkeypatch, wakes):
    async def prepare(
        request,
        via_api_key,
        *,
        stop_token_preview = True,
    ):
        prepare.calls.append((via_api_key, stop_token_preview))

    async def admit(request, current_subject, via_api_key):
        return SimpleNamespace(training_kwargs = {}, hf_token = None, resume_run = None)

    prepare.calls = []
    monkeypatch.setattr(training_routes, "_prepare_training_request", prepare)
    monkeypatch.setattr(training_routes, "_admit_training_request", admit)
    app = FastAPI()
    app.state.training_schedule_scheduler = SimpleNamespace(wake = lambda: wakes.append(True))
    app.include_router(router, prefix = "/api/train/schedules")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    with TestClient(app) as test_client:
        test_client.prepare_calls = prepare.calls
        yield test_client


@pytest.mark.parametrize(
    "start_at, zone, now, expected",
    [
        (
            "2026-10-30T09:00",
            "UTC",
            "2026-10-29T12:00",
            "2026-10-30T09:00",
        ),
        # Wall clock in the user's zone: 09:00 in Berlin is 08:00 UTC in late October.
        (
            "2026-10-30T09:00",
            "Europe/Berlin",
            "2026-10-29T12:00",
            "2026-10-30T08:00",
        ),
        # A time the clocks repeat runs at the first occurrence, as the chat schedules do.
        (
            "2026-10-25T02:30",
            "Europe/Berlin",
            "2026-10-24T12:00",
            "2026-10-25T00:30",
        ),
        # A start picked for the current minute is due now, not refused as the past.
        (
            "2026-10-29T12:00",
            "UTC",
            "2026-10-29T12:00:45",
            "2026-10-29T12:00",
        ),
    ],
)
def test_a_start_resolves_to_its_local_wall_clock(start_at, zone, now, expected):
    assert resolve_start_time(start_at, zone, ms(now)) == ms(expected)


@pytest.mark.parametrize(
    "start_at, zone",
    [
        ("2026-10-29T11:59", "UTC"),
        ("2026-13-01T09:00", "UTC"),
        ("tomorrow", "UTC"),
        ("2026-10-30T09:00", "Mars/Olympus"),
    ],
)
def test_a_start_that_cannot_happen_is_refused(start_at, zone):
    with pytest.raises(InvalidStartTime):
        resolve_start_time(start_at, zone, ms("2026-10-29T12:00"))


def test_a_saved_request_round_trips_through_its_payload():
    request = make_request(
        learning_rate = "3e-4",
        hf_token = "hf_secret",
        enable_wandb = True,
        wandb_token = "wandb_secret",
    )
    restored = request_from_payload(request_payload(request))
    assert restored == request


def test_a_schedule_stores_its_request_encrypted_and_lists_pending_first():
    schedule = store()
    assert schedule["status"] == db.PENDING
    assert payload_secret_exists(schedule["id"])
    assert request_from_payload(db.get_payload(schedule["id"])).model_name == schedule["modelName"]
    assert [row["id"] for row in db.list_schedules()] == [schedule["id"]]


def test_only_one_start_waits_per_account():
    store()
    with pytest.raises(db.TrainingScheduleExists):
        store(id = "schedule-2")


def test_cancelling_a_waiting_start_drops_its_request():
    schedule = store()
    cancelled, was_pending = db.cancel_pending(schedule["id"])
    assert was_pending
    assert cancelled["status"] == db.CANCELLED
    assert not payload_secret_exists(schedule["id"])
    again, was_pending = db.cancel_pending(schedule["id"])
    assert not was_pending and again["status"] == db.CANCELLED
    assert db.cancel_pending("missing") == (None, False)


def test_a_due_start_is_claimed_once():
    schedule = store()
    claimed, due = db.poll(schedule["startAt"])
    assert claimed["id"] == schedule["id"]
    assert claimed["status"] == db.STARTING
    assert due is None
    assert db.poll(schedule["startAt"])[0] is None


def test_a_claimed_start_that_never_began_is_given_back_at_startup():
    schedule = store()
    db.poll(schedule["startAt"])
    db.reconcile_startup(schedule["startAt"] + 1000)
    assert db.get_schedule(schedule["id"])["status"] == db.PENDING


def test_a_start_missed_while_studio_was_closed_is_not_run_late():
    schedule = store()
    late = schedule["startAt"] + db.START_GRACE_MS + MINUTE
    assert db.poll(late)[0] is None
    missed = db.get_schedule(schedule["id"])
    assert missed["status"] == db.MISSED
    assert missed["error"]
    assert not payload_secret_exists(schedule["id"])


def test_a_start_within_the_grace_still_runs():
    schedule = store()
    claimed, _ = db.poll(schedule["startAt"] + db.START_GRACE_MS - MINUTE)
    assert claimed["id"] == schedule["id"]


def test_releasing_a_claim_makes_the_start_due_again():
    schedule = store()
    db.poll(schedule["startAt"])
    assert db.release_claim(schedule["id"])
    assert not db.release_claim(schedule["id"])
    assert db.poll(schedule["startAt"])[0]["id"] == schedule["id"]


def test_settling_a_claim_records_the_outcome_and_drops_the_request():
    schedule = store()
    db.poll(schedule["startAt"])
    assert db.finish_claim(schedule["id"], db.STARTED, job_id = "job_1")
    settled = db.get_schedule(schedule["id"])
    assert settled["status"] == db.STARTED
    assert settled["jobId"] == "job_1"
    assert not payload_secret_exists(schedule["id"])
    assert not db.finish_claim(schedule["id"], db.FAILED)


def test_finished_schedules_keep_only_the_newest(monkeypatch):
    monkeypatch.setattr(db, "HISTORY_LIMIT", 2)
    for index in range(4):
        schedule = store(id = f"schedule-{index}")
        db.poll(schedule["startAt"])
        db.finish_claim(schedule["id"], db.STARTED)
    finished = [row["id"] for row in db.list_schedules() if row["status"] != db.PENDING]
    assert finished == ["schedule-3", "schedule-2"]


def test_retiring_an_account_skips_its_start_without_opening_its_db(monkeypatch):
    schedule = store()
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    # A retired account is no longer among the job accounts, so its due start is never claimed.
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [])
    monkeypatch.setattr(scheduler_module.db, "now_ms", lambda: schedule["startAt"])
    assert scheduler._claim() is None
    assert db.get_schedule(schedule["id"])["status"] == db.PENDING

    woken = []
    monkeypatch.setattr(scheduler, "wake", lambda: woken.append(True))

    def refuse():
        raise AssertionError("a retired account's studio.db must not be opened")

    monkeypatch.setattr(db, "get_connection", refuse)
    scheduler_module.retire_account_training_schedules(OWNER)
    assert woken == [True]


def test_create_list_and_cancel_over_http(client):
    response = client.post(
        "/api/train/schedules",
        json = {
            "start_at": "2099-01-01T09:00",
            "timezone": "UTC",
            "request": make_request().model_dump(mode = "json"),
        },
    )
    assert response.status_code == 201, response.text
    created = response.json()
    assert created["status"] == "pending"
    assert created["modelName"] == "unsloth/Llama-3.2-1B-Instruct"
    assert client.prepare_calls == [(False, False)]

    listed = client.get("/api/train/schedules").json()
    assert [row["id"] for row in listed["schedules"]] == [created["id"]]
    assert listed["now"] > 0

    assert client.delete(f"/api/train/schedules/{created['id']}").status_code == 204
    assert client.delete(f"/api/train/schedules/{created['id']}").status_code == 409
    assert client.delete("/api/train/schedules/missing").status_code == 404


def test_a_second_schedule_is_refused(client):
    body = {
        "start_at": "2099-01-01T09:00",
        "timezone": "UTC",
        "request": make_request().model_dump(mode = "json"),
    }
    assert client.post("/api/train/schedules", json = body).status_code == 201
    second = client.post("/api/train/schedules", json = body)
    assert second.status_code == 409
    assert "already scheduled" in second.json()["detail"]


@pytest.mark.parametrize(
    "start_at, zone",
    [("2020-01-01T09:00", "UTC"), ("nonsense", "UTC"), ("2099-01-01T09:00", "Mars/Olympus")],
)
def test_a_bad_start_is_refused_over_http(client, start_at, zone):
    response = client.post(
        "/api/train/schedules",
        json = {
            "start_at": start_at,
            "timezone": zone,
            "request": make_request().model_dump(mode = "json"),
        },
    )
    assert response.status_code == 400


def test_an_api_key_cannot_use_schedules(monkeypatch):
    app = FastAPI()
    app.include_router(router, prefix = "/api/train/schedules")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    with TestClient(app) as api_client:
        response = api_client.post(
            "/api/train/schedules",
            json = {
                "start_at": "2099-01-01T09:00",
                "timezone": "UTC",
                "request": make_request().model_dump(mode = "json"),
            },
        )
        listed = api_client.get("/api/train/schedules")
    assert response.status_code == 403
    assert listed.status_code == 403


def test_a_waiting_schedule_refuses_a_manual_start():
    store()
    with pytest.raises(HTTPException) as raised:
        asyncio.run(
            training_routes.start_training(
                make_request(), current_subject = "unsloth", via_api_key = False
            )
        )
    assert raised.value.status_code == 409
    assert "scheduled" in raised.value.detail


def _claimed_schedule() -> dict:
    schedule = store()
    db.poll(schedule["startAt"])
    return db.get_schedule(schedule["id"])


def _run_execute(
    monkeypatch,
    response = None,
    error = None,
):
    async def fake_start(request, current_subject, via_api_key):
        if error is not None:
            raise error
        return response

    monkeypatch.setattr(training_routes, "start_training", fake_start)
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    asyncio.run(scheduler._execute(OWNER, _claimed_schedule()))
    return db.list_schedules()[0]


def test_the_scheduler_starts_a_due_run(monkeypatch):
    settled = _run_execute(
        monkeypatch,
        response = SimpleNamespace(status = "queued", job_id = "job_1", message = "queued"),
    )
    assert settled["status"] == db.STARTED
    assert settled["jobId"] == "job_1"
    assert not payload_secret_exists(settled["id"])


def test_the_scheduler_records_why_a_run_could_not_start(monkeypatch):
    settled = _run_execute(
        monkeypatch,
        response = SimpleNamespace(
            status = "error",
            job_id = "someone-elses-run",
            message = "Training is already in progress.",
        ),
    )
    assert settled["status"] == db.FAILED
    assert settled["error"] == "Training is already in progress."
    assert settled["jobId"] is None


def test_the_scheduler_records_a_structured_refusal_as_its_message(monkeypatch):
    settled = _run_execute(
        monkeypatch,
        error = HTTPException(status_code = 409, detail = {"code": "job_busy", "message": "Busy"}),
    )
    assert settled["status"] == db.FAILED
    assert settled["error"] == "Busy"


def test_the_scheduler_records_a_refused_start(monkeypatch):
    settled = _run_execute(
        monkeypatch,
        error = HTTPException(status_code = 400, detail = "Model is not trainable."),
    )
    assert settled["status"] == db.FAILED
    assert settled["error"] == "Model is not trainable."


def test_the_scheduler_records_an_unexpected_start_error(monkeypatch):
    settled = _run_execute(monkeypatch, error = RuntimeError("worker exploded"))
    assert settled["status"] == db.FAILED
    assert settled["error"] == "worker exploded"


def test_deactivation_while_decoding_the_request_misses_the_schedule(monkeypatch):
    active = True
    monkeypatch.setattr(scheduler_module, "account_is_active", lambda account: active)
    decode = scheduler_module.request_from_payload
    calls = []

    def decode_then_deactivate(payload):
        nonlocal active
        active = False
        return decode(payload)

    async def fake_start(request, current_subject, via_api_key):
        calls.append(True)
        raise AssertionError("a deactivated account's schedule must not enter the training route")

    monkeypatch.setattr(scheduler_module, "request_from_payload", decode_then_deactivate)
    monkeypatch.setattr(training_routes, "start_training", fake_start)
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    asyncio.run(scheduler._execute(OWNER, _claimed_schedule()))
    settled = db.list_schedules()[0]
    assert calls == []
    assert settled["status"] == db.MISSED
    assert "no longer active" in settled["error"]
    assert not payload_secret_exists(settled["id"])


def test_deactivation_during_route_validation_misses_the_schedule(monkeypatch):
    from core.training.account_jobs import scheduled_training_fence_account

    active = True
    fenced = []
    monkeypatch.setattr(scheduler_module, "account_is_active", lambda account: active)

    async def validating_start(request, current_subject, via_api_key):
        nonlocal active
        fenced.append(scheduled_training_fence_account())
        active = False
        return SimpleNamespace(status = "error", job_id = "", message = "Failed to start training")

    monkeypatch.setattr(training_routes, "start_training", validating_start)
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    asyncio.run(scheduler._execute(OWNER, _claimed_schedule()))
    settled = db.list_schedules()[0]
    assert fenced == [OWNER]
    assert settled["status"] == db.MISSED
    assert "no longer active" in settled["error"]


def test_deactivation_during_backend_validation_blocks_the_worker_spawn(monkeypatch):
    from core.training.account_jobs import scheduled_training_fence
    from core.training.training import TrainingBackend

    account = AccountContext("scheduled-account", "alice")
    active = True
    hook_calls = []
    constructed = []

    def validate_then_deactivate(*args, **kwargs):
        nonlocal active
        active = False

    def make_process(**kwargs):
        constructed.append(kwargs)
        return SimpleNamespace(pid = 4321, start = lambda: None)

    monkeypatch.setattr("core.training.training.validate_job_paths", validate_then_deactivate)
    monkeypatch.setattr("core.training.account_jobs.account_is_active", lambda account: active)
    monkeypatch.setattr(
        "core.training.training.prepare_gpu_selection", lambda *args, **kwargs: (None, None)
    )
    monkeypatch.setattr("core.training.training._CTX.Queue", lambda: object())
    monkeypatch.setattr("core.training.training._CTX.Process", make_process)

    backend = TrainingBackend()
    with scheduled_training_fence(account):
        started = backend.start_training(
            "job-inactive-account",
            before_spawn = lambda: hook_calls.append(True),
            model_name = "unsloth/test",
            training_type = "LoRA/QLoRA",
        )
    assert started is False
    assert hook_calls == []
    assert constructed == []


def test_deactivation_before_the_final_fence_blocks_the_worker_spawn(monkeypatch):
    from core.training.account_jobs import scheduled_training_fence
    from core.training.training import TrainingBackend

    account = AccountContext("scheduled-account", "alice")
    active = True
    starts = []
    constructed = []

    def deactivate_before_spawn():
        nonlocal active
        active = False

    def make_process(**kwargs):
        constructed.append(kwargs)
        return SimpleNamespace(pid = 4321, start = lambda: starts.append(True))

    monkeypatch.setattr("core.training.training.validate_job_paths", lambda *args, **kwargs: None)
    monkeypatch.setattr("core.training.account_jobs.account_is_active", lambda account: active)
    monkeypatch.setattr(
        "core.training.training.prepare_gpu_selection", lambda *args, **kwargs: (None, None)
    )
    monkeypatch.setattr("core.training.training._CTX.Queue", lambda: object())
    monkeypatch.setattr("core.training.training._CTX.Process", make_process)
    monkeypatch.setattr(TrainingBackend, "_open_worker_stderr_capture", lambda self: None)

    backend = TrainingBackend()
    with scheduled_training_fence(account):
        started = backend.start_training(
            "job-inactive-at-spawn",
            before_spawn = deactivate_before_spawn,
            model_name = "unsloth/test",
            training_type = "LoRA/QLoRA",
        )
    assert started is False
    assert len(constructed) == 1
    assert starts == []


def test_an_unexpected_error_before_the_route_settles_the_claim_failed(monkeypatch):
    def unreadable_payload(schedule_id):
        raise RuntimeError("studio.db is locked")

    async def fake_start(request, current_subject, via_api_key):
        raise AssertionError("the route was not reached")

    monkeypatch.setattr(db, "get_payload", unreadable_payload)
    monkeypatch.setattr(training_routes, "start_training", fake_start)
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    asyncio.run(scheduler._execute(OWNER, _claimed_schedule()))
    settled = db.list_schedules()[0]
    assert settled["status"] == db.FAILED
    assert settled["error"] == "studio.db is locked"
    assert not payload_secret_exists(settled["id"])


def test_the_scheduler_loop_rewrites_a_settlement_after_a_transient_failure(monkeypatch):
    monkeypatch.setattr(scheduler_module, "_SETTLE_RETRY_SECONDS", 0.01)
    attempts = 0
    finish_claim = db.finish_claim

    def locked_then_finished(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts <= scheduler_module._SETTLE_ATTEMPTS:
            raise RuntimeError("studio.db is locked")
        return finish_claim(*args, **kwargs)

    async def fake_start(request, current_subject, via_api_key):
        return SimpleNamespace(status = "error", job_id = "", message = "Training is busy")

    schedule = store()
    monkeypatch.setattr(db, "finish_claim", locked_then_finished)
    monkeypatch.setattr(db, "now_ms", lambda: schedule["startAt"])
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    monkeypatch.setattr(training_routes, "start_training", fake_start)
    scheduler = TrainingScheduleScheduler(SimpleNamespace())

    async def run():
        scheduler.start()
        try:
            for _ in range(100):
                if db.get_schedule(schedule["id"])["status"] == db.FAILED:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("the claimed schedule was not settled")
        finally:
            await scheduler.stop()

    asyncio.run(run())
    settled = db.get_schedule(schedule["id"])
    assert attempts >= scheduler_module._SETTLE_ATTEMPTS + 1
    assert not scheduler._pending_settlements
    assert settled["status"] == db.FAILED
    assert settled["error"] == "Training is busy"
    assert not payload_secret_exists(schedule["id"])


def test_a_start_interrupted_by_shutdown_is_given_back(monkeypatch):
    monkeypatch.setattr(
        TrainingScheduleScheduler, "_training_active", staticmethod(lambda start_request_id: False)
    )
    with pytest.raises(asyncio.CancelledError):
        _run_execute(monkeypatch, error = asyncio.CancelledError())
    restored = db.list_schedules()[0]
    assert restored["status"] == db.PENDING
    assert payload_secret_exists(restored["id"])


def test_a_start_whose_request_is_gone_fails_clearly(monkeypatch):
    schedule = _claimed_schedule()
    credential_secrets.delete_secret(db.PAYLOAD_KIND, schedule["id"])
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    asyncio.run(scheduler._execute(OWNER, db.get_schedule(schedule["id"])))
    settled = db.get_schedule(schedule["id"])
    assert settled["status"] == db.FAILED
    assert "could not be read" in settled["error"]


def test_the_scheduler_claims_the_due_start_for_its_account(monkeypatch):
    schedule = store()
    monkeypatch.setattr(scheduler_module, "job_accounts", lambda: [OWNER])
    monkeypatch.setattr(scheduler_module.db, "now_ms", lambda: schedule["startAt"])
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    claimed = scheduler._claim()
    assert claimed[0].account_id == OWNER.account_id
    assert claimed[1]["id"] == schedule["id"]
    assert scheduler._due is None


def test_admission_rewrites_do_not_reach_the_saved_request(client, monkeypatch):
    async def admit(request, current_subject, via_api_key):
        request.resume_from_checkpoint = "/runs/a/checkpoint-50"
        return SimpleNamespace(training_kwargs = {}, hf_token = None, resume_run = None)

    monkeypatch.setattr(training_routes, "_admit_training_request", admit)
    response = client.post(
        "/api/train/schedules",
        json = {
            "start_at": "2099-01-01T09:00",
            "timezone": "UTC",
            "request": make_request(resume_from_checkpoint = "/runs/a").model_dump(mode = "json"),
        },
    )
    assert response.status_code == 201, response.text
    assert db.get_payload(response.json()["id"])["resume_from_checkpoint"] == "/runs/a"


def test_settlements_owed_to_a_retired_account_are_dropped(monkeypatch):
    monkeypatch.setattr(scheduler_module, "_SETTLE_RETRY_SECONDS", 0.0)
    monkeypatch.setattr(scheduler_module, "account_is_active", lambda account: False)

    def retired(*args, **kwargs):
        raise RuntimeError("account has been deleted")

    monkeypatch.setattr(db, "finish_claim", retired)
    scheduler = TrainingScheduleScheduler(SimpleNamespace())
    asyncio.run(scheduler._settle(OWNER, "gone", db.STARTED))
    assert not scheduler._pending_settlements

    scheduler._pending_settlements["queued"] = (OWNER, db.STARTED, None, None)
    asyncio.run(scheduler._retry_settlements())
    assert not scheduler._pending_settlements

    scheduler._pending_settlements["queued"] = (OWNER, db.STARTED, None, None)
    scheduler_module.retire_account_training_schedules(OWNER)
    assert not scheduler._pending_settlements


def test_shutdown_settles_only_the_run_this_schedule_spawned(monkeypatch):
    import core.training as training_pkg

    seen = []

    async def fake_start(request, current_subject, via_api_key):
        seen.append(request.start_request_id)
        raise asyncio.CancelledError()

    backend = SimpleNamespace(
        current_start_request_id = "someone-else", is_training_active = lambda: True
    )
    monkeypatch.setattr(training_pkg, "get_training_backend", lambda: backend)
    monkeypatch.setattr(training_routes, "start_training", fake_start)
    schedule = _claimed_schedule()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(TrainingScheduleScheduler(SimpleNamespace())._execute(OWNER, schedule))
    assert seen == [f"schedule-{schedule['id']}"]
    assert db.get_schedule(schedule["id"])["status"] == db.PENDING

    db.cancel_pending(schedule["id"])
    schedule_two = store(id = "second")
    db.poll(schedule_two["startAt"])
    backend.current_start_request_id = f"schedule-{schedule_two['id']}"
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(TrainingScheduleScheduler(SimpleNamespace())._execute(OWNER, schedule_two))
    assert db.get_schedule(schedule_two["id"])["status"] == db.STARTED
