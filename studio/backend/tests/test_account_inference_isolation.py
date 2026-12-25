# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import collections
import asyncio
import dataclasses
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth import policy
from auth.authentication import (
    allow_ambient_hf_token,
    authenticated_via_api_key,
    get_current_subject,
)
from core.inference import gpu_arbiter
from hub.services.models import account_access as access
from models.inference import LoadRequest, UnloadRequest
from routes import inference, models, video
from state import active_generations
from utils.account_context import (
    OWNER,
    AccountContext,
    arun_as,
    bind_account,
    reset_account,
    run_as,
)

ALICE = AccountContext("a" * 32, "alice")
BOB = AccountContext("b" * 32, "bob")


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    monkeypatch.setattr(access, "_resident_accounts", {})
    monkeypatch.setattr(inference, "_managed_catalogs", {})
    monkeypatch.setattr(inference, "_CATALOG_CACHE", {"at": 0.0, "models": []})
    monkeypatch.setattr(inference, "_ADVERTISED_CACHE", {"at": None, "paths": {}})
    monkeypatch.setattr(access, "repo_is_public", lambda *a, **k: False)
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    monkeypatch.setattr(gpu_arbiter, "_owner_account", None)
    monkeypatch.setattr(inference, "_CANCEL_REGISTRY", {})
    monkeypatch.setattr(inference, "_PENDING_CANCELS", {})
    monkeypatch.setattr(inference, "_RECENT_EXITS", collections.OrderedDict())
    active_generations.reset_for_tests()
    yield
    active_generations.reset_for_tests()


def client_for(account):
    app = FastAPI()

    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app.dependency_overrides[get_current_subject] = subject
    app.dependency_overrides[allow_ambient_hf_token] = lambda: False
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(inference.router, prefix = "/api/inference")
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.include_router(video.router, prefix = "/api/inference")
    app.include_router(models.router, prefix = "/api/models")
    return TestClient(app)


@pytest.mark.parametrize(
    "modality,paths",
    [
        ("chat", ["status", "load-progress"]),
        ("diffusion", ["images/status", "images/load-progress", "images/generate-progress"]),
        ("video", ["video/status", "video/load-progress", "video/generate-progress"]),
    ],
)
def test_resident_identity_and_progress_are_hidden_from_other_accounts(
    monkeypatch, modality, paths
):
    monkeypatch.setattr(gpu_arbiter, "_owner", modality)
    monkeypatch.setattr(gpu_arbiter, "_owner_account", ALICE.account_id)
    with client_for(BOB) as client:
        for path in paths:
            response = client.get(f"/api/inference/{path}")
            assert response.status_code == 200
            body = response.json()
            assert body.get("yours") is False, body
            assert body["loaded"] == ([] if path == "status" and modality == "chat" else True)
    assert not run_as(ALICE, access.resident_hidden, modality)
    assert not run_as(OWNER, access.resident_hidden, modality)


@pytest.mark.parametrize(
    "path,body",
    [
        ("images/load", {"model_path": "org/public"}),
        ("video/load", {"model_path": "org/public"}),
        ("unload", {"model_path": "org/public", "force_cancel_active": True}),
        ("images/unload", None),
        ("video/unload", None),
    ],
)
def test_foreign_generation_returns_retryable_409_without_cancelling_it(path, body):
    event = threading.Event()
    with run_as(BOB, active_generations.ActiveGeneration, event, model = "org/bob-private"):
        with client_for(ALICE) as client:
            response = client.post(f"/api/inference/{path}", json = body)
        assert response.status_code == 409
        body = response.json()
        assert body["error"] == "gpu_busy"
        assert body["retry_after"] == int(response.headers["retry-after"])
        assert not event.is_set()


def test_chat_load_and_raw_arbiter_error_use_the_same_retry_response(monkeypatch):
    async def fail(*args, **kwargs):
        raise gpu_arbiter.GpuBusyForAnotherAccountError("video", 1)

    monkeypatch.setattr(inference, "load_model_gated", fail)
    with client_for(ALICE) as client:
        response = client.post("/api/inference/load", json = {"model_path": "org/public"})
    assert response.status_code == 409
    body = response.json()
    assert body["error"] == "gpu_busy"
    assert body["retry_after"] == int(response.headers["retry-after"])


def test_forced_swap_cancels_only_callers_registrations():
    mine, theirs = threading.Event(), threading.Event()
    with (
        run_as(ALICE, active_generations.ActiveGeneration, mine),
        run_as(BOB, active_generations.ActiveGeneration, theirs),
    ):
        with pytest.raises(HTTPException) as exc:
            run_as(ALICE, inference._raise_or_cancel_active_generations, force = True, action = "Load")
        assert exc.value.detail["error"] == "gpu_busy"
        assert not theirs.is_set()
    with run_as(ALICE, active_generations.ActiveGeneration, mine):
        assert (
            run_as(ALICE, inference._raise_or_cancel_active_generations, force = True, action = "Load")
            == 1
        )
        assert mine.is_set()


def test_forced_swap_checks_foreign_work_before_cancelling_the_caller():
    """A force refused for another account must leave the caller's chats running."""
    mine, theirs = threading.Event(), threading.Event()
    with (
        run_as(ALICE, active_generations.ActiveGeneration, mine),
        run_as(BOB, active_generations.ActiveGeneration, theirs),
    ):
        with pytest.raises(HTTPException) as exc:
            run_as(
                ALICE,
                inference._raise_or_cancel_active_generations,
                force = True,
                action = "Installing a new transformers version",
            )
        assert exc.value.detail["error"] == "gpu_busy"
        assert not mine.is_set() and not theirs.is_set()


def test_active_generation_and_cancel_id_routes_are_scoped(monkeypatch):
    monkeypatch.setattr(inference, "_openai_llama_admission_capacity", lambda *a: 2)
    mine, theirs = threading.Event(), threading.Event()
    with (
        run_as(
            ALICE,
            inference._TrackedCancel,
            mine,
            "same-id",
            thread_id = "alice-thread",
            model = "alice/private",
        ),
        run_as(
            BOB,
            inference._TrackedCancel,
            theirs,
            "same-id",
            thread_id = "bob-thread",
            model = "bob/private",
        ),
    ):
        with client_for(ALICE) as client:
            response = client.get("/api/inference/active-generations").json()
            assert response["thread_ids"] == ["alice-thread"]
            assert response["count"] == 1
            assert "bob/private" not in str(response)
            assert client.post("/api/inference/cancel", json = {"cancel_id": "same-id"}).json() == {
                "cancelled": 1
            }
            assert client.get("/api/inference/cancel/same-id").json()["state"] == "cancelling"
        with client_for(BOB) as client:
            assert client.get("/api/inference/cancel/same-id").json()["state"] == "running"
        assert mine.is_set() and not theirs.is_set()
    with client_for(BOB) as client:
        assert client.get("/api/inference/cancel/same-id").json()["state"] == "stopped"


def test_pending_cancel_and_recreated_username_do_not_cross_accounts():
    run_as(ALICE, inference._cancel_by_cancel_id_or_stash, "pending")
    event = threading.Event()
    with run_as(BOB, inference._TrackedCancel, event, "pending"):
        assert not event.is_set()
    with run_as(AccountContext("c" * 32, "alice"), inference._TrackedCancel, event, "pending"):
        assert not event.is_set()
    with run_as(ALICE, inference._TrackedCancel, event, "pending"):
        assert event.is_set()


def test_scoped_load_request_ids_use_immutable_accounts():
    request = LoadRequest(model_path = "org/private", load_request_id = "same-request")
    alice = run_as(ALICE, inference._begin_load_attempt, request, "alice")
    replacement = AccountContext("c" * 32, "alice")
    second = run_as(replacement, inference._begin_load_attempt, request, "alice")
    try:
        cancel = UnloadRequest(model_path = "org/private", cancel_load_request_id = "same-request")
        run_as(replacement, inference._cancel_scoped_load_attempt, cancel, "alice")
        assert second.cancel_event.is_set()
        assert not alice.cancel_event.is_set()
    finally:
        inference._finish_load_attempt(alice)
        inference._finish_load_attempt(second)


@pytest.mark.parametrize("path", ["images/generate/cancel", "video/generate/cancel"])
def test_media_cancel_cannot_stop_foreign_resident(monkeypatch, path):
    monkeypatch.setattr(
        gpu_arbiter, "_owner", "diffusion" if path.startswith("images") else "video"
    )
    monkeypatch.setattr(gpu_arbiter, "_owner_account", BOB.account_id)
    with client_for(ALICE) as client:
        assert client.post(f"/api/inference/{path}").json() == {"cancelled": False}


@pytest.mark.parametrize(
    "path",
    [
        "config/org/private",
        "check-vision/org/private",
        "check-embedding/org/private",
        "loras/org/private/base-model",
        "cached-model-path?repo_id=org/private",
        "gguf-variants?repo_id=org/private",
        "download-progress?repo_id=org/private",
        "gguf-download-progress?repo_id=org/private&variant=Q4_K_M",
        "kv-cache-estimate?repo_id=org/private&quant=Q4_K_M",
    ],
)
def test_private_model_object_routes_refuse_unguarded_cache_reads(path):
    with client_for(BOB) as client:
        response = client.get(f"/api/models/{path}")
    assert response.status_code == 404, response.text


@pytest.mark.parametrize(
    "field", ["model_name", "model_local_path", "model_snapshot_path", "model_snapshot_repo_id"]
)
def test_transformers_preflight_refuses_foreign_targets(field):
    body = {"model_name": "org/public", field: "org/private"}
    with client_for(BOB) as client:
        response = client.post("/api/inference/transformers-upgrade-check", json = body)
    assert response.status_code == 404, response.text


@pytest.mark.parametrize("base,expected", [("org/private", 404), ("org/public", None)])
def test_a_resolved_adapter_base_needs_its_own_grant(monkeypatch, base, expected):
    monkeypatch.setattr(
        access, "repo_is_public", lambda repo, repo_type = "model": repo == "org/public"
    )
    config = SimpleNamespace(base_model = base, identifier = "alice/adapter")
    if expected is None:
        run_as(BOB, inference._require_resolved_base_access, config)
    else:
        with pytest.raises(HTTPException) as exc:
            run_as(BOB, inference._require_resolved_base_access, config)
        assert exc.value.status_code == expected
    inference._require_resolved_base_access(config)


def test_a_named_mlx_drafter_needs_its_own_grant(monkeypatch):
    monkeypatch.setattr(access, "repo_is_public", lambda repo, *a, **k: repo == "org/public")
    monkeypatch.setattr(inference, "_mlx_cached_drafters", lambda path: [{"repo_id": "org/d"}])
    assert run_as(BOB, inference._discoverable_drafters, "org/public") == ["org/d"]
    assert inference._discoverable_drafters("org/public") is None
    body = {"model_path": "org/public", "spec_draft_model": "org/private"}
    with client_for(BOB) as client:
        assert client.post("/api/inference/estimate-memory", json = body).status_code == 404


def test_preview_load_refuses_private_foreign_target_before_gpu_work():
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            arun_as(
                BOB,
                inference.load_model_for_preview(
                    LoadRequest(model_path = "org/private"), SimpleNamespace(scope = {}), "bob"
                ),
            )
        )
    assert exc.value.status_code == 404


def test_same_public_resident_is_available_without_loading_or_cancelling(monkeypatch):
    monkeypatch.setattr(access, "repo_is_public", lambda *a, **k: True)
    from utils import openai_auto_switch_settings

    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: False
    )
    monkeypatch.setattr(openai_auto_switch_settings, "idle_unload_is_configured", lambda: False)
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda model: True)
    monkeypatch.setattr(inference, "_claim_slot_for_non_preview", lambda request: None)
    event = threading.Event()
    with run_as(BOB, active_generations.ActiveGeneration, event):
        asyncio.run(
            arun_as(
                ALICE,
                inference._maybe_auto_switch_model(
                    "org/public", SimpleNamespace(scope = {}, state = SimpleNamespace()), "alice"
                ),
            )
        )
    assert not event.is_set()


@pytest.mark.parametrize("path", ["validate", "estimate-memory", "audio/download-plan"])
def test_model_probe_posts_cannot_read_private_cache(path):
    with client_for(BOB) as client:
        response = client.post(f"/api/inference/{path}", json = {"model_path": "org/private"})
    assert response.status_code == 404, response.text


def test_cpu_resident_provenance_does_not_depend_on_a_gpu_lease(monkeypatch):
    monkeypatch.setattr(access, "_resident_accounts", {})
    run_as(ALICE, access.note_resident_account, "chat", "org/private")
    assert run_as(BOB, access.resident_hidden, "chat", "org/private")
    assert not run_as(ALICE, access.resident_hidden, "chat", "org/private")
    assert not run_as(OWNER, access.resident_hidden, "chat", "org/private")
    assert not run_as(BOB, access.resident_hidden, "chat")


def test_stt_private_status_and_download_state_are_filtered(monkeypatch):
    monkeypatch.setattr(inference, "_stt_download_accounts", {"transformers": ALICE.account_id})
    monkeypatch.setattr(inference, "_stt_download_id_accounts", {})
    monkeypatch.setattr(access, "_resident_accounts", {})
    monkeypatch.setattr(inference, "_stt_repo_reference", lambda model, engine: model)
    run_as(ALICE, access.note_resident_account, "stt:transformers", "org/private")
    status = {"loaded_model": "org/private"}
    for engine in ["transformers", "gguf", "mtmd", "audiocpp"]:
        status[engine] = {
            "loaded_model": "org/private",
            "downloaded_models": ["org/private"],
            "download": {"model": "org/private", "error": "private error"},
        }
    result = run_as(BOB, inference._account_stt_status, status)
    assert result["loaded_model"] is None
    assert "org/private" not in str(result)
    assert "private error" not in str(result)


def test_stt_filtered_status_preserves_only_caller_relevant_attempt_identity(monkeypatch):
    monkeypatch.setattr(inference, "_stt_download_accounts", {"audiocpp": BOB.account_id})
    monkeypatch.setattr(
        inference,
        "_stt_download_id_accounts",
        {
            "audiocpp": {
                "alice-complete": ALICE.account_id,
                "bob-complete": BOB.account_id,
                "bob-active": BOB.account_id,
            }
        },
    )
    monkeypatch.setattr(inference, "_stt_repo_reference", lambda model, engine: model)
    monkeypatch.setattr(access, "model_visible", lambda model: True)
    status = {"loaded_model": None}
    for engine in ["transformers", "gguf", "mtmd", "audiocpp"]:
        status[engine] = {
            "loaded_model": None,
            "downloaded_models": [],
            "download": {"downloading": False, "completed_download_ids": []},
        }
    status["audiocpp"]["download"] = {
        "downloading": True,
        "model": "bob/private-model",
        "download_id": "bob-active",
        "completed_download_ids": ["alice-complete", "bob-complete"],
        "error": "bob private error",
    }

    result = run_as(ALICE, inference._account_stt_status, status)

    assert result["audiocpp"]["download"] == {
        "downloading": False,
        "download_id": "bob-active",
        "completed_download_ids": ["alice-complete"],
    }
    assert "private-model" not in str(result)
    assert "private error" not in str(result)


def test_stt_downloads_grant_only_the_initiator_and_cancel_is_scoped(monkeypatch):
    monkeypatch.setattr(inference, "_stt_download_accounts", {})
    monkeypatch.setattr(inference, "_stt_download_id_accounts", {})
    monkeypatch.setattr(inference, "_stt_grant_pending", {})
    monkeypatch.setattr(inference, "_stt_repo_reference", lambda model, engine: model)
    monkeypatch.setattr(access, "authorize_download", lambda *a: None)
    calls = []
    module = SimpleNamespace(
        start_model_download = lambda *a: calls.append(a) or "alice-attempt",
        download_status = lambda: {"downloading": False},
        is_model_downloaded = lambda model: True,
        cancel_model_download = lambda: calls.append("cancel") or True,
    )
    run_as(
        ALICE,
        inference._start_account_stt_download,
        module,
        "transformers",
        "org/private",
        "alice-token",
    )
    assert inference._stt_grant_pending["transformers"].wait(5)
    assert inference._stt_download_id_accounts == {
        "transformers": {"alice-attempt": ALICE.account_id}
    }
    assert run_as(ALICE, access.repo_visible, "org/private")
    assert not run_as(BOB, access.repo_visible, "org/private")
    assert run_as(BOB, inference._cancel_account_stt_download, module, "transformers") == {
        "downloading": False,
        "cancelled": False,
    }
    assert "cancel" not in calls
    assert run_as(ALICE, inference._cancel_account_stt_download, module, "transformers")[
        "cancelled"
    ]


def test_stt_download_cannot_adopt_another_accounts_job(monkeypatch):
    monkeypatch.setattr(inference, "_stt_download_accounts", {"transformers": ALICE.account_id})
    module = SimpleNamespace(download_status = lambda: {"downloading": True})
    with pytest.raises(HTTPException) as exc:
        run_as(
            BOB, inference._start_account_stt_download, module, "transformers", "org/private", False
        )
    assert exc.value.status_code == 409


def test_openai_catalog_and_advertised_paths_are_account_scoped(monkeypatch):
    from utils.account_context import current_account_id

    monkeypatch.setattr(inference, "_classified_catalog", lambda rows: rows)
    monkeypatch.setattr(
        models,
        "collect_local_models",
        lambda *_a, **_kw: [SimpleNamespace(model_id = "same/name", path = current_account_id())],
    )

    async def read(account):
        return await arun_as(account, inference._cached_local_catalog())

    for account in [ALICE, BOB, ALICE, OWNER]:
        rows = asyncio.run(read(account))
        assert rows[0].path == account.account_id
        assert run_as(account, inference._advertised_local_path, "same/name") == account.account_id


def test_the_local_id_v1_models_publishes_is_usable_by_its_own_account(monkeypatch):
    from utils.paths.storage_roots import workspace_root

    def _row(account):
        path = str(run_as(account, workspace_root) / "models" / "my-model")
        return SimpleNamespace(model_id = None, id = path, path = path)

    rows = [_row(OWNER), _row(ALICE), _row(BOB)]
    monkeypatch.setattr(inference, "_classified_catalog", lambda listed: listed)
    monkeypatch.setattr(models, "collect_local_models", lambda *_a, **_kw: rows)

    request = SimpleNamespace(
        scope = {},
        state = SimpleNamespace(),
        url = SimpleNamespace(path = "/v1/chat/completions"),
    )

    async def resolve(account):
        return await arun_as(
            account,
            inference._maybe_auto_switch_model("my-model", request, account.username),
        )

    for account in (ALICE, BOB):
        asyncio.run(resolve(account))
        assert (
            run_as(account, inference._own_local_model_for_alias, "my-model") == _row(account).path
        )
        assert run_as(account, inference._own_local_model_for_alias, "other-model") is None

    monkeypatch.setattr(inference, "_managed_catalogs", {})
    monkeypatch.setattr(models, "collect_local_models", lambda *_a, **_kw: [_row(OWNER)])
    for account in (ALICE, BOB):
        with pytest.raises(HTTPException) as refused:
            asyncio.run(resolve(account))
        assert refused.value.status_code == 404


@pytest.mark.parametrize("auto_switch", [False, True])
@pytest.mark.parametrize("public", [False, True])
def test_an_own_file_listed_under_a_foreign_residents_id_does_not_unlock_it(
    monkeypatch, auto_switch, public
):
    from utils import openai_auto_switch_settings
    from utils.paths.storage_roots import workspace_root

    own = str(run_as(ALICE, workspace_root) / "sandbox" / "org" / "private.gguf")
    row = SimpleNamespace(model_id = "org/private", id = own, path = own)
    monkeypatch.setattr(inference, "_classified_catalog", lambda listed: listed)
    monkeypatch.setattr(models, "collect_local_models", lambda *_a, **_kw: [row])
    monkeypatch.setattr(access, "repo_is_public", lambda *a, **k: public)
    monkeypatch.setattr(
        openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: auto_switch
    )
    monkeypatch.setattr(openai_auto_switch_settings, "idle_unload_is_configured", lambda: False)
    monkeypatch.setattr(inference, "_loaded_slot_ident", lambda: "org/private")
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda model: True)
    monkeypatch.setattr(inference, "_loaded_identity_satisfies", lambda model: True)
    claimed = []
    monkeypatch.setattr(inference, "_claim_slot_for_non_preview", claimed.append)
    request = SimpleNamespace(
        scope = {},
        state = SimpleNamespace(),
        url = SimpleNamespace(path = "/v1/chat/completions"),
    )
    switch = arun_as(ALICE, inference._maybe_auto_switch_model("org/private", request, "alice"))
    if public:
        asyncio.run(switch)
        assert claimed
        return
    with pytest.raises(HTTPException) as refused:
        asyncio.run(switch)
    assert refused.value.status_code == 404
    assert not claimed


def test_a_private_hub_resident_the_callers_own_token_can_fetch_is_served(monkeypatch):
    from utils import openai_auto_switch_settings
    from utils.paths.storage_roots import workspace_root

    own = str(run_as(ALICE, workspace_root) / "sandbox" / "org" / "private.gguf")
    row = SimpleNamespace(model_id = "org/private", id = own, path = own)
    monkeypatch.setattr(inference, "_classified_catalog", lambda listed: listed)
    monkeypatch.setattr(models, "collect_local_models", lambda *_a, **_kw: [row])
    monkeypatch.setattr(access, "repo_is_public", lambda *a, **k: False)
    monkeypatch.setattr(openai_auto_switch_settings, "get_openai_auto_switch_enabled", lambda: True)
    monkeypatch.setattr(openai_auto_switch_settings, "idle_unload_is_configured", lambda: False)
    monkeypatch.setattr(inference, "_loaded_slot_ident", lambda: "org/private")
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda model: True)
    monkeypatch.setattr(inference, "_loaded_identity_satisfies", lambda model: True)
    authorized = []

    async def _token_authorizes(named_model, request):
        authorized.append(named_model)
        return named_model == "org/private"

    monkeypatch.setattr(inference, "_caller_token_authorizes_download", _token_authorizes)
    claimed = []
    monkeypatch.setattr(inference, "_claim_slot_for_non_preview", claimed.append)
    request = SimpleNamespace(
        scope = {},
        state = SimpleNamespace(),
        url = SimpleNamespace(path = "/v1/chat/completions"),
    )
    asyncio.run(arun_as(ALICE, inference._maybe_auto_switch_model("org/private", request, "alice")))
    assert claimed
    assert "org/private" in authorized


def test_private_media_index_rows_cannot_bypass_filtered_openai_catalog(monkeypatch):
    picks = {
        "text-to-image": [
            ("org/private", SimpleNamespace(model_path = "org/private", gguf_filename = None), True)
        ]
    }
    monkeypatch.setattr(inference, "_validated_media_picks", lambda at: picks)
    monkeypatch.setattr(inference, "_resident_media_status", lambda task: None)
    run_as(ALICE, access.record_model_grant, "org/private")
    assert run_as(BOB, inference._media_model_objects, [], 1, 1) == []
    assert run_as(ALICE, inference._media_model_objects, [], 1, 1)[0]["id"] == "org/private"


def test_custom_stt_models_are_filtered_before_openai_listing(monkeypatch):
    from core.inference import stt_mtmd_sidecar, stt_sidecar

    monkeypatch.setattr(stt_sidecar, "is_available", lambda: True)
    monkeypatch.setattr(stt_sidecar, "is_model_downloaded", lambda model: False)
    monkeypatch.setattr(
        stt_sidecar, "get_stt_sidecar", lambda: SimpleNamespace(loaded_model = "org/private")
    )
    monkeypatch.setattr(stt_mtmd_sidecar, "is_available", lambda: False)
    monkeypatch.setattr(inference, "_downloaded_custom_stt_ids", lambda at: ("org/private",))
    run_as(ALICE, access.record_model_grant, "org/private")
    run_as(ALICE, access.note_resident_account, "stt:transformers", "org/private")
    assert run_as(BOB, inference._stt_model_objects, 1, 1) == []
    assert run_as(ALICE, inference._stt_model_objects, 1, 1)[0]["loaded"]


def test_a_whisper_cpp_copy_is_offered_only_to_the_accounts_that_may_use_it(monkeypatch):
    from core.inference import stt_ggml_sidecar, stt_mtmd_sidecar, stt_sidecar

    monkeypatch.setattr(stt_ggml_sidecar, "is_available", lambda: True)
    monkeypatch.setattr(
        stt_ggml_sidecar, "_cached_model_path", lambda size: "/x" if size == "small" else None
    )
    monkeypatch.setattr(stt_sidecar, "is_available", lambda model = None: True)
    monkeypatch.setattr(stt_sidecar, "is_model_downloaded", lambda model: False)
    monkeypatch.setattr(stt_mtmd_sidecar, "is_available", lambda: False)
    monkeypatch.setattr(inference, "_downloaded_custom_stt_ids", lambda at: ())
    run_as(ALICE, access.record_model_grant, "unslothai/whisper-small-GGUF")
    assert run_as(BOB, inference._default_stt_engine, None) == "transformers"
    assert run_as(BOB, inference._stt_model_objects, 1, 1) == []
    assert run_as(ALICE, inference._default_stt_engine, None) == "gguf"
    rows = run_as(ALICE, inference._stt_model_objects, 1, 1)
    assert [row["id"] for row in rows] == ["unsloth/whisper-small"]
    # A Transformers copy only another account may use does not take the call.
    monkeypatch.setattr(stt_sidecar, "is_model_downloaded", lambda model: True)
    assert run_as(ALICE, inference._default_stt_engine, None) == "gguf"
    assert run_as(ALICE, inference._stt_model_objects, 1, 1) == rows
    assert run_as(BOB, inference._stt_model_objects, 1, 1) == []


@pytest.mark.parametrize("kind", ["images", "video"])
def test_private_cpu_media_residents_hide_progress_and_refuse_generation_and_unload(
    monkeypatch, kind
):
    from core.inference import diffusion_engine_router, media_auto_switch
    from core.inference import video as video_engine

    _status = lambda: {"loaded": True, "repo_id": "org/private"}
    backend = SimpleNamespace(status = _status, generation_snapshot = lambda: (_status(), object()))
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(video_engine, "get_video_backend", lambda: backend)

    async def no_switch(*a, **k):
        return None

    monkeypatch.setattr(media_auto_switch, "maybe_auto_switch_media_model", no_switch)
    run_as(
        ALICE,
        access.note_resident_account,
        "diffusion" if kind == "images" else "video",
        "org/private",
    )
    with client_for(BOB) as client:
        assert client.get(f"/api/inference/{kind}/load-progress").json() == {
            "loaded": True,
            "yours": False,
        }
        hidden = client.get(f"/api/inference/{kind}/generate-progress").json()
        assert hidden["yours"] is False and hidden["active"] is False, hidden
        response = client.post(f"/api/inference/{kind}/generate", json = {"prompt": "hello"})
        assert response.status_code == 404, response.text
        assert client.post(f"/api/inference/{kind}/unload").status_code == 404


@pytest.mark.parametrize("path", ["images/generate/cancel", "video/generate/cancel"])
def test_model_loader_cannot_cancel_a_different_accounts_generation(path):
    event = threading.Event()
    with run_as(BOB, active_generations.ActiveGeneration, event):
        with client_for(OWNER) as client:
            assert client.post(f"/api/inference/{path}").json() == {"cancelled": False}
        assert not event.is_set()


def test_authorized_private_download_progress_is_visible_before_grant_completion(monkeypatch):
    from hub.services import download_lifecycle, snapshot_progress
    from hub.services.models import downloads

    registry = SimpleNamespace(active_job_refs = lambda repo: [SimpleNamespace(key = "org/private::")])
    monkeypatch.setattr(downloads, "_registry", registry)
    monkeypatch.setattr(
        download_lifecycle, "_job_accounts", {(id(registry), "org/private::"): ALICE.account_id}
    )

    async def progress(**kwargs):
        return {"downloaded_bytes": 12}

    monkeypatch.setattr(snapshot_progress, "snapshot_progress_response", progress)
    with client_for(ALICE) as client:
        assert client.get("/api/models/download-progress?repo_id=org/private").json() == {
            "downloaded_bytes": 12
        }
    with client_for(BOB) as client:
        assert client.get("/api/models/download-progress?repo_id=org/private").status_code == 404


@pytest.mark.parametrize("kind", ["loras", "controlnets"])
def test_media_adapter_catalogs_and_selection_do_not_reveal_owner_files(
    monkeypatch, tmp_path, kind
):
    from core.inference import diffusion_lora, diffusion_controlnet

    module = diffusion_lora if kind == "loras" else diffusion_controlnet
    # The real catalog entry type, so a field the route starts reading cannot make this fake raise instead.
    entry_type = (
        diffusion_lora.LoraCatalogEntry
        if kind == "loras"
        else diffusion_controlnet.ControlNetCatalogEntry
    )
    fields = {f.name for f in dataclasses.fields(entry_type)}
    values = {
        "id": "private-adapter",
        "display_name": "Private adapter",
        "source": "local",
        "fmt": "diffusers",
        "local_path": str(tmp_path / "private-weights"),
        "repo_id": None,
    }
    entry = entry_type(**{k: v for k, v in values.items() if k in fields})
    monkeypatch.setattr(module, "list_" + kind, lambda **kwargs: [entry])
    with client_for(BOB) as client:
        response = client.get("/api/models/diffusion-" + kind)
        assert response.status_code == 200, response.text
        assert response.json()[kind] == []
        assert BOB.account_id in response.json()[kind + "_dir"]
    request = SimpleNamespace(
        loras = [SimpleNamespace(id = entry.id)] if kind == "loras" else None,
        controlnet = SimpleNamespace(id = entry.id) if kind == "controlnets" else None,
    )
    with pytest.raises(HTTPException) as exc:
        run_as(BOB, access.require_media_adapters, request)
    assert exc.value.status_code == 404


def test_the_native_context_worker_runs_as_the_requesting_account(monkeypatch):
    from utils.account_context import current_account_id

    seen = []
    monkeypatch.setattr(
        models,
        "_read_native_context_length",
        lambda model, is_local: seen.append(current_account_id()) or 4096,
    )
    read = models._read_native_context_length_bounded("org/model", False)
    assert asyncio.run(arun_as(ALICE, read)) == 4096
    assert seen == [ALICE.account_id]


def test_every_model_load_worker_is_pinned_to_its_account():
    import ast
    import inspect

    from core.inference import diffusion, sd_cpp_backend, video as video_backend

    def _is_run_load(value):
        # A target may be wrapped (carry_load_budget(self._run_load)); the worker is still _run_load.
        while isinstance(value, ast.Call) and value.args:
            value = value.args[0]
        return isinstance(value, ast.Attribute) and value.attr == "_run_load"

    for module in (diffusion, sd_cpp_backend, video_backend):
        tree = ast.parse(inspect.getsource(module))
        starters = [
            node.func
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and any(
                keyword.arg == "target" and _is_run_load(keyword.value) for keyword in node.keywords
            )
        ]
        assert starters, module.__name__
        assert all(
            isinstance(func, ast.Name) and func.id == "account_thread" for func in starters
        ), module.__name__


def test_the_lora_and_controlnet_scanners_read_the_reported_directory(tmp_path, monkeypatch):
    from core.inference import diffusion_controlnet, diffusion_lora
    from utils.paths.storage_roots import workspace_root

    for account in (OWNER, ALICE):
        reported = {
            "loras": run_as(account, diffusion_lora.loras_dir),
            "controlnets": run_as(account, diffusion_controlnet.controlnets_dir),
        }
        root = run_as(account, workspace_root)
        assert reported["loras"] == root / "loras" / "diffusion"
        assert reported["controlnets"] == root / "controlnets" / "diffusion"

    owner_lora = run_as(OWNER, diffusion_lora.loras_dir) / "owner-private.safetensors"
    owner_lora.write_bytes(b"weights")
    assert [
        entry.id for entry in run_as(ALICE, diffusion_lora.list_loras) if entry.source == "local"
    ] == []
    assert any(entry.source == "local" for entry in run_as(OWNER, diffusion_lora.list_loras))


def test_stt_load_does_not_claim_a_model_another_account_switched_to(monkeypatch):
    """A load landing between the sidecar lock release and the ownership record is not adopted."""
    import json

    sidecar = SimpleNamespace(loaded_model = None, device = None)
    monkeypatch.setattr(access, "_resident_accounts", {})
    monkeypatch.setattr(access, "require_model_access", lambda *a, **k: None)
    monkeypatch.setattr(inference, "_resolve_serving_stt_engine", lambda engine: "transformers")
    monkeypatch.setattr(inference, "_stt_sidecar_for", lambda engine: sidecar)
    monkeypatch.setattr(inference, "_prepare_runtime_fallback_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(
        inference, "_stt_lifecycle", lambda: (lambda *a, **k: None, lambda *a, **k: [])
    )

    async def _watcher(request, sidecar_, cancel_event):
        return None

    async def _stop(task):
        sidecar.loaded_model = "bob/private-stt"
        run_as(BOB, access.note_resident_account, "stt:transformers", "bob/private-stt")

    monkeypatch.setattr(inference, "_await_stt_disconnect_then_cancel", _watcher)
    monkeypatch.setattr(inference, "_stop_local_disconnect_cancel_watcher", _stop)

    payload = SimpleNamespace(model = "alice/model", engine = "transformers", device = None)
    response = asyncio.run(arun_as(ALICE, inference.stt_load(payload, SimpleNamespace(), "alice")))
    assert json.loads(response.body)["loaded_model"] != "bob/private-stt"
    assert access._resident_accounts["stt:transformers"][0] == BOB.account_id


def test_implicit_transcribe_load_records_the_caller_as_resident(monkeypatch):
    sidecar = SimpleNamespace(loaded_model = None, device = None)
    monkeypatch.setattr(access, "_resident_accounts", {})
    monkeypatch.setattr(access, "require_model_access", lambda *a, **k: None)
    monkeypatch.setattr(inference, "_resolve_serving_stt_engine", lambda engine: "transformers")
    monkeypatch.setattr(inference, "_stt_sidecar_for", lambda engine: sidecar)
    monkeypatch.setattr(inference, "_stt_resolved_model_id", lambda model, engine: model)
    monkeypatch.setattr(inference, "_prepare_runtime_fallback_checkpoint", lambda *a, **k: None)

    def _load(
        model,
        engine,
        cancel_event,
        device = None,
    ):
        sidecar.loaded_model = model

    sidecar.transcribe = lambda *a, **k: {"text": "hi"}
    monkeypatch.setattr(inference, "_stt_lifecycle", lambda: (_load, lambda *a, **k: []))

    result = asyncio.run(
        arun_as(
            ALICE,
            inference._transcribe_audio_result(
                b"audio", "alice/model", None, False, "transformers"
            ),
        )
    )
    assert result == {"text": "hi"}
    assert access._resident_accounts["stt:transformers"][0] == ALICE.account_id


def test_count_tokens_refuses_another_accounts_resident_model(monkeypatch):
    monkeypatch.setattr(gpu_arbiter, "_owner", "chat")
    monkeypatch.setattr(gpu_arbiter, "_owner_account", ALICE.account_id)
    with client_for(BOB) as client:
        response = client.post(
            "/api/inference/chat/count_tokens",
            json = {"model": "org/A-GGUF", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 404, response.text


def test_legacy_generate_stream_refuses_another_accounts_resident_model(monkeypatch):
    monkeypatch.setattr(gpu_arbiter, "_owner", "chat")
    monkeypatch.setattr(gpu_arbiter, "_owner_account", ALICE.account_id)
    with client_for(BOB) as client:
        response = client.post(
            "/api/inference/generate/stream",
            json = {"messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 404, response.text
    assert "model_path" not in response.text


@pytest.mark.parametrize("override,expected", [(None, 403), ("1", None)])
def test_managed_load_cannot_enable_remote_code_unless_the_owner_opted_in(
    monkeypatch, override, expected
):
    from utils.security import consent

    monkeypatch.delenv(consent.MANAGED_REMOTE_CODE_OVERRIDE, raising = False)
    if override is not None:
        monkeypatch.setenv(consent.MANAGED_REMOTE_CODE_OVERRIDE, override)
    assert run_as(BOB, consent.managed_remote_code_refused) is (expected is not None)
    assert consent.managed_remote_code_refused() is False
    monkeypatch.setattr(access, "repo_is_public", lambda *a, **k: True)
    monkeypatch.setattr(consent, "_config_has_auto_map", lambda *a, **k: True)
    monkeypatch.setattr(
        consent, "repo_remote_code_files", lambda *a, **k: {"modeling.py": "import torch\n"}
    )
    decision = run_as(
        BOB,
        consent.evaluate_remote_code_consent_for_targets,
        ["org/public"],
        trust_remote_code = True,
    )
    assert decision.blocked is (expected is not None)
    assert decision.approvable is (expected is None)


def test_the_chat_load_refuses_managed_remote_code_before_the_worker_starts():
    """The inference worker is spawned unbound, so the route must apply the policy."""
    import inspect

    src = inspect.getsource(inference._load_model_impl)
    check = src.index("managed_remote_code_refused()")
    assert check < src.index("backend.load_model,")
    assert "MANAGED_REMOTE_CODE_REFUSAL" in src[check : check + 200]


def _fake_vad(monkeypatch, loaded = None):
    from core.inference import vad_audiocpp_sidecar

    calls: list = []
    sidecar = SimpleNamespace(
        loaded_model = loaded,
        status = lambda: {"available": True, "loaded_model": sidecar.loaded_model, "loading": None},
        load = lambda model: calls.append(("load", model)) or model,
        unload = lambda keep = None: (
            False
            if keep is not None and keep(sidecar.loaded_model)
            else calls.append(("unload",)) or True
        ),
        detect = lambda wav, model: calls.append(("detect", model))
        or {"segments": [], "speech_ms": 0},
    )
    monkeypatch.setattr(vad_audiocpp_sidecar, "get_audio_cpp_vad_sidecar", lambda: sidecar)
    return sidecar, calls


def test_vad_status_and_unload_leave_another_accounts_detector_alone(monkeypatch):
    sidecar, calls = _fake_vad(monkeypatch, loaded = "alice/private-vad-GGUF")
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    run_as(ALICE, access.note_resident_account, "vad", "alice/private-vad-GGUF")
    client = client_for(BOB)
    assert client.get("/api/inference/audio/vad/status").json()["loaded_model"] is None
    assert client.post("/api/inference/audio/vad/unload").json() == {"released": False}
    assert calls == []
    alice = client_for(ALICE)
    assert (
        alice.get("/api/inference/audio/vad/status").json()["loaded_model"] == sidecar.loaded_model
    )
    assert alice.post("/api/inference/audio/vad/unload").json() == {"released": True}
    assert calls == [("unload",)]


def test_vad_status_hides_another_accounts_in_flight_load(monkeypatch):
    sidecar, _ = _fake_vad(monkeypatch)
    sidecar.status = lambda: {
        "available": True,
        "loaded_model": None,
        "loading": "alice/private-vad-GGUF",
    }
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    assert client_for(BOB).get("/api/inference/audio/vad/status").json()["loading"] is None
    run_as(ALICE, access.note_resident_account, "vad", "alice/private-vad-GGUF")
    assert (
        client_for(ALICE).get("/api/inference/audio/vad/status").json()["loading"]
        == "alice/private-vad-GGUF"
    )


def test_a_detect_that_loads_the_detector_records_its_account(monkeypatch):
    sidecar, _ = _fake_vad(monkeypatch)
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    monkeypatch.setattr(access, "require_model_access", lambda *a, **k: None)

    def _detect(wav, model):
        sidecar.loaded_model = model
        return {"segments": [], "speech_ms": 0, "model": model}

    sidecar.detect = _detect
    bob = client_for(BOB)
    assert (
        bob.post("/api/inference/audio/vad/detect?model=bob/vad-GGUF", content = b"RIFF").status_code
        == 200
    )
    assert bob.get("/api/inference/audio/vad/status").json()["loaded_model"] == "bob/vad-GGUF"
    alice = client_for(ALICE)
    assert (
        alice.post(
            "/api/inference/audio/vad/detect?model=bob/vad-GGUF", content = b"RIFF"
        ).status_code
        == 200
    )
    assert access._resident_accounts["vad"][0] == BOB.account_id


def test_a_load_overtaken_by_another_records_no_owner(monkeypatch):
    sidecar, _ = _fake_vad(monkeypatch)
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    monkeypatch.setattr(access, "require_model_access", lambda *a, **k: None)

    def _load(model):
        # Another account's load swaps the detector before this one publishes.
        sidecar.loaded_model = "alice/vad-GGUF"
        return model

    sidecar.load = _load
    bob = client_for(BOB)
    assert bob.post("/api/inference/audio/vad/load", json = {"model": "bob/vad-GGUF"}).json() == {
        "loaded_model": "bob/vad-GGUF"
    }
    assert "vad" not in access._resident_accounts


@pytest.mark.parametrize(
    "error, status",
    [
        ("SttAudioDecodeError", 400),
        ("SttAudioTooLongError", 413),
        ("SttUnavailableError", 501),
    ],
)
def test_a_bad_clip_is_the_callers_error_not_a_500(monkeypatch, error, status):
    from core.inference import stt_sidecar

    sidecar, _ = _fake_vad(monkeypatch)
    monkeypatch.setattr(access, "require_model_access", lambda *a, **k: None)

    def _detect(wav, model):
        raise getattr(stt_sidecar, error)("bad clip")

    sidecar.detect = _detect
    res = client_for(BOB).post("/api/inference/audio/vad/detect", content = b"RIFF")
    assert res.status_code == status


def test_vad_routes_never_read_the_locked_resident_on_the_event_loop(monkeypatch):
    from core.inference import vad_audiocpp_sidecar

    def _on_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    seen: list = []

    class _Sidecar:
        @property
        def loaded_model(self):
            seen.append(("loaded_model", _on_loop()))
            return "bob/vad-GGUF"

        def status(self):
            return {"available": True, "loaded_model": None, "loading": None}

        def unload(self, keep = None):
            seen.append(("unload", _on_loop()))
            return True

        def detect(self, audio, model):
            seen.append(("detect", _on_loop()))
            return {"segments": [], "speech_ms": 0}

    monkeypatch.setattr(vad_audiocpp_sidecar, "get_audio_cpp_vad_sidecar", lambda: _Sidecar())
    monkeypatch.setattr(access, "require_model_access", lambda *a, **k: None)
    bob = client_for(BOB)
    assert bob.post("/api/inference/audio/vad/unload").json() == {"released": True}
    detect = bob.post("/api/inference/audio/vad/detect?model=bob/vad-GGUF", content = b"RIFF")
    assert detect.status_code == 200
    assert seen == [("unload", False), ("loaded_model", False), ("detect", False)]


def test_vad_unload_judges_the_resident_it_stops_under_the_sidecar_lock(monkeypatch):
    from core.inference.vad_audiocpp_sidecar import AudioCppVadSidecar

    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    run_as(ALICE, access.note_resident_account, "vad", "alice/vad-GGUF")
    sidecar = AudioCppVadSidecar.__new__(AudioCppVadSidecar)
    sidecar._lock = threading.RLock()
    stopped: list = []
    sidecar._server = SimpleNamespace(
        process = SimpleNamespace(poll = lambda: None), stop = lambda: stopped.append(1)
    )
    sidecar._model = SimpleNamespace(id = "bob/vad-GGUF")
    # Bob loaded his detector after Alice was cleared for hers: her unload must leave it running.
    run_as(BOB, access.note_resident_account, "vad", "bob/vad-GGUF")
    hidden = lambda resident: run_as(ALICE, access.resident_hidden, "vad", resident)
    assert sidecar.unload(hidden) is False and stopped == []
    assert sidecar.unload(lambda resident: False) is True and stopped == [1]


def test_an_xlora_adapter_needs_access_to_every_adapter_it_lists(tmp_path):
    # PEFT's XLoraModel opens each listed adapter by path or Hub id, past the adapter and base checks.
    import json

    adapter = tmp_path / "bob-xlora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "XLORA",
                "base_model_name_or_path": None,
                "adapters": {"0": str(tmp_path / "owner" / "outputs" / "run")},
            }
        )
    )
    config = SimpleNamespace(base_model = None, identifier = str(adapter))
    assert access.listed_adapters(str(adapter)) == [str(tmp_path / "owner" / "outputs" / "run")]
    with pytest.raises(HTTPException):
        run_as(BOB, inference._require_resolved_base_access, config)
    # The owner's loads are unchanged.
    inference._require_resolved_base_access(config)


def test_a_plain_lora_lists_no_adapters(tmp_path):
    import json

    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "org/public"})
    )
    assert access.listed_adapters(str(adapter)) == []


def test_a_base_that_is_itself_an_adapter_needs_access_to_what_it_names(tmp_path, monkeypatch):
    # transformers follows a base's own adapter_config.json to the model named there.
    import json

    public = tmp_path / "public-base"
    public.mkdir()
    (public / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": "LORA", "base_model_name_or_path": str(tmp_path / "owner" / "run")}
        )
    )
    monkeypatch.setattr(
        access,
        "require_model_access",
        lambda ref, *a, **k: None
        if ref == str(public)
        else (_ for _ in ()).throw(HTTPException(404)),
    )
    config = SimpleNamespace(base_model = str(public), identifier = "bob/adapter")
    with pytest.raises(HTTPException):
        run_as(BOB, inference._require_resolved_base_access, config)
    inference._require_resolved_base_access(config)
