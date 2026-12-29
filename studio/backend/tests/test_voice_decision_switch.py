# SPDX-License-Identifier: AGPL-3.0-only
"""Voice mode's decision checkpoint switched live: the stored pick wins over the launch env var."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference import voice_decisions as vd


@pytest.fixture
def checkpoints(monkeypatch):
    from core.systemone import catalog

    known = {"laya-ft:v3", "laya-ft:v4"}
    monkeypatch.setattr(
        catalog,
        "resolve",
        lambda name: SimpleNamespace(name = name, layout = "laya") if name in known else None,
    )
    monkeypatch.setenv(vd.ENV_CHECKPOINT, "laya-ft:v4")
    return known


def test_setting_wins_over_env_and_clearing_falls_back(checkpoints):
    assert vd.checkpoint_name() == "laya-ft:v4"
    assert vd.checkpoint_source() == "env"
    vd.set_checkpoint("laya-ft:v3")
    assert vd.checkpoint_name() == "laya-ft:v3"
    assert vd.checkpoint_source() == "setting"
    vd.set_checkpoint(None)
    assert vd.checkpoint_name() == "laya-ft:v4"
    assert vd.checkpoint_source() == "env"


def test_unknown_checkpoint_is_refused(checkpoints):
    with pytest.raises(ValueError):
        vd.set_checkpoint("laya-ft:missing")
    assert vd.checkpoint_name() == "laya-ft:v4"


def test_switch_rebuilds_on_the_new_checkpoint(checkpoints, monkeypatch, tmp_path):
    from core.inference import voice_models as vm

    asked = []

    def ask(self, state, question):
        asked.append(self.checkpoint.name)
        return {"type": "noul", "noul": 0.5, "confidence": 0.5}

    monkeypatch.setattr(vd.DecisionVoice, "ask", ask)
    models = vm.VoiceModels(root = tmp_path)
    models.judge("one")
    vd.set_checkpoint("laya-ft:v3")
    models.judge("two")  # still the resident v4 until the switch is applied
    models.switch_decision()
    models.judge("three")
    assert asked == ["laya-ft:v4", "laya-ft:v4", "laya-ft:v3"]


def test_route_sets_and_reports_the_pick(checkpoints, monkeypatch):
    from auth.authentication import get_current_subject
    from core.inference import voice_models as vm
    from core.systemone import catalog, laya_runtime
    from routes import inference

    switched, warmed = [], threading.Event()
    fake = SimpleNamespace(
        release_generation = 0,
        fenced = lambda since, fn, *args: fn(*args),
        switch_decision = lambda: switched.append(True),
        decision_state = lambda: {"state": "loading", "error": None},
        warm_decision = warmed.set,
    )
    monkeypatch.setattr(vm, "get_voice_models", lambda: fake)
    monkeypatch.setattr(catalog, "fine_tunes", lambda: [])
    monkeypatch.setattr(laya_runtime, "select", lambda *a, **k: None)
    app = FastAPI()
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    client = TestClient(app)

    got = client.get("/api/inference/voice/decision").json()
    assert (got["current"], got["source"], got["launch_default"]) == (
        "laya-ft:v4",
        "env",
        "laya-ft:v4",
    )
    assert got["models"] == []

    put = client.put("/api/inference/voice/decision", json = {"name": "laya-ft:v3"})
    assert put.status_code == 200
    assert (put.json()["current"], put.json()["source"], put.json()["state"]) == (
        "laya-ft:v3",
        "setting",
        "loading",
    )
    assert switched == [True]
    assert warmed.wait(5)

    assert client.put("/api/inference/voice/decision", json = {"name": "nope"}).status_code == 400
    cleared = client.put("/api/inference/voice/decision", json = {"name": None}).json()
    assert (cleared["current"], cleared["source"]) == ("laya-ft:v4", "env")


def test_a_stock_checkpoint_is_not_offered_and_reads_as_not_set_up(monkeypatch, tmp_path):
    from core.inference import voice_models as vm
    from core.systemone import catalog
    from routes import inference

    with pytest.raises(ValueError, match = "not trained for voice mode"):
        vd.set_checkpoint("laya-english")
    with pytest.raises(ValueError, match = "not trained for voice mode"):
        vd.set_checkpoint("default")

    from storage.studio_db import upsert_app_settings

    upsert_app_settings({vd.SETTING_KEY: "laya-english"}, read_back = False)
    monkeypatch.setenv(vd.ENV_CHECKPOINT, "laya-multilingual")
    monkeypatch.delenv(vm.ENV_DIR, raising = False)
    monkeypatch.delenv(vm.ENV_HUB, raising = False)
    assert (vd.checkpoint_name(), vd.checkpoint_source()) == (None, None)

    models = vm.VoiceModels()
    monkeypatch.setattr(vm, "get_voice_models", lambda: models)
    monkeypatch.setattr(catalog, "fine_tunes", lambda: [])
    monkeypatch.setattr(catalog, "folder_decisions", lambda: [])
    client = _voice_client([inference.router, inference.studio_router])
    # 503 makes the browser fall back to its normal pause.
    assert (
        client.post("/api/inference/voice/judge", json = {"text": "Tell me a joke."}).status_code
        == 503
    )
    assert "decision" not in models._models

    got = client.get("/api/inference/voice/decision").json()
    assert (got["current"], got["source"], got["launch_default"]) == (None, None, None)
    assert got["builtin_configured"] is False
    assert got["models"] == []
    put = client.put("/api/inference/voice/decision", json = {"name": "laya-english"})
    assert put.status_code == 400 and "not trained for voice mode" in put.json()["detail"]


def _clef_folder(folder):
    folder.mkdir(parents = True)
    for name in (
        "config.json",
        "unsloth_decision_config.json",
        "joint_head.safetensors",
        "joint_head_config.json",
    ):
        (folder / name).write_text("{}")
    return folder


def test_custom_folder_decision_models_are_found_and_kept_in_bounds(monkeypatch, tmp_path):
    from core.systemone import catalog, laya_runtime

    monkeypatch.setattr(laya_runtime, "is_cached", lambda checkpoint: True)
    root = (tmp_path / "shared").resolve()
    model = _clef_folder(root / "voice-decisions-v4-qwen")
    (root / "notes").mkdir()
    outside = _clef_folder(tmp_path / "elsewhere")
    monkeypatch.setattr(catalog, "_custom_roots", lambda: [(root, False)])

    found = catalog.folder_decisions()
    assert [(c.name, c.layout, c.label) for c in found] == [
        (catalog.FOLDER_PREFIX + str(model.resolve()), "clef", "voice-decisions-v4-qwen")
    ]
    assert catalog.resolve(found[0].name) == found[0]
    assert catalog.resolve(catalog.FOLDER_PREFIX + str(outside)) is None
    assert catalog.resolve(catalog.FOLDER_PREFIX + str(root / "notes")) is None

    vd.set_checkpoint(found[0].name)
    assert vd.checkpoint_name() == found[0].name


def test_a_refused_warm_up_reports_an_error(checkpoints, monkeypatch, tmp_path):
    from core.inference import voice_models as vm
    from core.systemone import laya_runtime

    def ask(self, state, question):
        raise RuntimeError("Decision model unavailable: Unload the resident chat model first.")

    monkeypatch.setattr(vd.DecisionVoice, "ask", ask)
    monkeypatch.setattr(
        laya_runtime,
        "status",
        lambda: {"loaded_model": None, "loading_model": None, "error_model": None, "error": None},
    )
    models = vm.VoiceModels(root = tmp_path)
    monkeypatch.setattr(vm, "get_voice_models", lambda: models)
    models.warm_decision()
    assert models.decision_state() == {
        "state": "error",
        "error": "Decision model unavailable: Unload the resident chat model first.",
    }
    models.switch_decision()
    assert models.decision_state()["state"] == "not_loaded"


def _as_account(monkeypatch, account_id, role):
    from routes import inference
    from utils import account_context

    ctx = account_context.AccountContext(account_id, account_id, role)
    monkeypatch.setattr(account_context, "current_account", lambda: ctx)
    monkeypatch.setattr(account_context, "current_account_id", lambda: account_id)
    monkeypatch.setattr(inference, "current_account_id", lambda: account_id)


def _voice_client(routers):
    from auth.authentication import get_current_subject

    app = FastAPI()
    for router in routers:
        app.include_router(router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    return TestClient(app)


def test_voice_log_routes_are_owner_only_and_outcomes_stay_with_their_account(
    monkeypatch, tmp_path
):
    from core.inference import voice_log
    from routes import inference

    monkeypatch.setenv("UNSLOTH_VOICE_LOG_DIR", str(tmp_path))
    client = _voice_client([inference.router, inference.studio_router])
    alice = voice_log.append("judge", {"text": "my pin"}, "hold", 0.2, 1.0, account = "alice")
    owners = voice_log.append("judge", {"text": "hello"}, "hold", 0.2, 1.0, account = "owner")

    _as_account(monkeypatch, "bob", "user")
    assert client.get("/api/inference/voice/laya/stats").status_code == 403
    assert client.get("/api/inference/voice/laya/export?only=all").status_code == 403
    assert client.delete("/api/inference/voice/laya/log").status_code == 403
    for row_id in (alice, owners, "missing"):
        posted = client.post(
            "/api/inference/voice/outcome", json = {"id": row_id, "outcome": "flushed"}
        )
        assert posted.status_code == 404

    _as_account(monkeypatch, "alice", "user")
    posted = client.post("/api/inference/voice/outcome", json = {"id": alice, "outcome": "flushed"})
    assert posted.status_code == 200

    _as_account(monkeypatch, "owner", "owner")
    # The owner's stats and export hold only the owner's rows, never another account's words.
    assert client.get("/api/inference/voice/laya/stats").json()["rows"] == 1
    exported = client.get("/api/inference/voice/laya/export?only=all").text
    assert "hello" in exported and "my pin" not in exported
    assert {r["id"]: r["outcome"] for r in voice_log.read_rows()} == {
        alice: "flushed",
        owners: None,
    }
    # The owner's clear leaves alice's rows and outcome alone.
    assert client.delete("/api/inference/voice/laya/log").json() == {"removed": 1}
    assert {r["id"]: r["outcome"] for r in voice_log.read_rows()} == {alice: "flushed"}


def test_a_loading_decision_checkpoint_answers_503(monkeypatch):
    from core.inference import voice_models as vm
    from routes import inference

    def loading(*args):
        raise vd.DecisionUnavailable("Decision model unavailable: laya-ft:v4 is loading", 5)

    def broken(*args):
        raise RuntimeError("something else")

    fake = SimpleNamespace(
        release_generation = 0,
        fenced = lambda since, fn, *args: fn(*args),
        note_voice_user = lambda account, session = None: None,
        session_released = lambda account, session: False,
        available = lambda name: True,
        reason = lambda name: "",
        judge = loading,
        filler = loading,
        interject = loading,
    )
    monkeypatch.setattr(vm, "get_voice_models", lambda: fake)
    client = _voice_client([inference.router])
    for path, body in (
        ("judge", {"text": "hi"}),
        ("filler", {"text": "hi"}),
        ("interject", {"prompt": "a", "utterance": "b"}),
    ):
        r = client.post(f"/api/inference/voice/{path}", json = body)
        assert (r.status_code, r.headers.get("retry-after")) == (503, "5"), path
        assert "is loading" in r.json()["detail"]

    fake.judge = broken
    r = TestClient(client.app, raise_server_exceptions = False).post(
        "/api/inference/voice/judge", json = {"text": "hi"}
    )
    assert r.status_code == 500


def test_decision_voice_raises_unavailable_while_loading(checkpoints):
    from core.systemone import laya_runtime

    def loading(checkpoint, state, question):
        raise laya_runtime.Unavailable(503, "model_loading", "laya-ft:v4 is loading", 5)

    with pytest.raises(vd.DecisionUnavailable) as err:
        vd.DecisionVoice("laya-ft:v4", decide = loading).judge("hi")
    assert err.value.retry_after == 5 and isinstance(err.value, RuntimeError)
    assert err.value.loading is True

    def busy(checkpoint, state, question):
        raise laya_runtime.Unavailable(409, "gpu_busy", "Unload the resident chat model first.", 1)

    with pytest.raises(vd.DecisionUnavailable) as err:
        vd.DecisionVoice("laya-ft:v4", decide = busy).judge("hi")
    assert err.value.loading is False


def test_a_question_for_a_model_that_did_not_load_says_why(monkeypatch, tmp_path):
    from core.inference import voice_models as vm
    from routes import inference

    monkeypatch.delenv(vd.ENV_CHECKPOINT, raising = False)
    models = vm.VoiceModels(root = tmp_path / "nope")
    with pytest.raises(vm.VoiceModelUnavailable, match = "judge model is unavailable: FileNotFound"):
        models.judge("hi")

    def gone(text):
        raise vm.VoiceModelUnavailable("Voice judge model is unavailable: switched")

    fake = SimpleNamespace(
        available = lambda name: True,
        reason = lambda name: "",
        judge = gone,
        release_generation = 0,
        fenced = lambda since, fn, *args: fn(*args),
        note_voice_user = lambda account, session = None: None,
        session_released = lambda account, session: False,
    )
    monkeypatch.setattr(vm, "get_voice_models", lambda: fake)
    r = _voice_client([inference.router]).post("/api/inference/voice/judge", json = {"text": "hi"})
    assert (r.status_code, r.json()["detail"]) == (
        503,
        "Voice judge model is unavailable: switched",
    )


def test_retiring_a_voice_skips_one_a_request_holds(monkeypatch):
    from core.inference import audio_cpp_models, model_slots
    from models.inference import LoadRequest
    from routes import inference
    from utils import multi_model_settings

    def kept_voice(refs, account = "owner"):
        return model_slots.ExtraSlot(
            SimpleNamespace(is_loaded = False, is_active = False),
            SimpleNamespace(active_model_name = None),
            account,
            request = LoadRequest(model_path = "audio-cpp/Kokoro-82M-GGUF", voice = True),
            refs = refs,
            voice = True,
        )

    held, idle, alices = kept_voice(refs = 1), kept_voice(refs = 0), kept_voice(0, "alice")
    dropped, reached = [], []

    def stop_before_the_new_slot(*args, **kwargs):
        reached.append(True)
        raise RuntimeError("stop before the new slot starts")

    monkeypatch.setattr(model_slots, "slots", [held, idle, alices])
    monkeypatch.setattr(model_slots, "drop", dropped.append)
    monkeypatch.setattr(
        audio_cpp_models,
        "resolve",
        lambda path, *a, **k: SimpleNamespace(task = "tts", unsupported = None)
        if path.startswith("audio-cpp/")
        else None,
    )
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: True)
    monkeypatch.setattr(
        inference, "get_inference_backend", lambda: SimpleNamespace(active_model_name = "org/Chat")
    )
    monkeypatch.setattr(inference, "LlamaCppBackend", stop_before_the_new_slot)

    from auth.authentication import get_current_subject
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    for router in (inference.router, inference.studio_router):
        app.include_router(router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    TestClient(app, raise_server_exceptions = False).post(
        "/api/inference/load", json = {"model_path": "audio-cpp/Other-TTS", "voice": True}
    )
    assert reached == [True]
    # Alice's kept voice is not the owner's to retire, though the owner sees every slot.
    assert dropped == [idle]
    assert model_slots.slots == [held, alices]


def test_a_symlinked_child_outside_the_folder_is_not_listed(monkeypatch, tmp_path):
    import os

    from core.systemone import catalog, laya_runtime

    monkeypatch.setattr(laya_runtime, "is_cached", lambda checkpoint: True)
    root = (tmp_path / "shared").resolve()
    root.mkdir()
    outside = _clef_folder(tmp_path / "elsewhere")
    try:
        os.symlink(outside, root / "linked")
    except OSError as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
    inside = _clef_folder(root / "real")
    os.symlink(inside, root / "alias")
    monkeypatch.setattr(catalog, "_custom_roots", lambda: [(root, False)])

    found = catalog.folder_decisions()
    assert [c.name for c in found] == [catalog.FOLDER_PREFIX + str(inside)]
    assert all(catalog.folder_decision(c.name) == c for c in found)


def test_vad_routes_check_a_managed_accounts_model_access(monkeypatch):
    """VAD load/detect gate the detector repo like STT load does, before any download or load."""
    from fastapi import HTTPException

    from core.inference import vad_audiocpp_sidecar
    from hub.dependencies import get_request_hf_token
    from hub.services.models import account_access
    from routes import inference

    checked = []

    def deny(reference, *args, **kwargs):
        checked.append(reference)
        raise HTTPException(status_code = 403, detail = "Model not allowed")

    monkeypatch.setattr(account_access, "require_model_access", deny)
    calls = []
    fake = SimpleNamespace(
        load = lambda model, *a, **k: calls.append(("load", model)) or model,
        download = lambda *a, **k: calls.append(("download", a)),
        detect = lambda *a, **k: calls.append(("detect", a)) or {},
    )
    monkeypatch.setattr(vad_audiocpp_sidecar, "get_audio_cpp_vad_sidecar", lambda: fake)
    client = _voice_client([inference.router, inference.studio_router])
    client.app.dependency_overrides[get_request_hf_token] = lambda: None
    _as_account(monkeypatch, "bob", "user")
    monkeypatch.setattr(account_access, "managed_account", lambda: True)

    load = client.post("/api/inference/audio/vad/load", json = {"model": "someorg/not-allowed-vad"})
    detect = client.post(
        "/api/inference/audio/vad/detect?model=someorg/not-allowed-vad", content = b"RIFF"
    )
    assert load.status_code == 403 and detect.status_code == 403
    assert checked == ["someorg/not-allowed-vad", "someorg/not-allowed-vad"] and calls == []


def test_a_managed_voice_load_checks_access_before_any_hub_lookup(monkeypatch):
    """voice=true runs the model-access check first; a refused repo is never resolved on the Hub."""
    from fastapi import HTTPException

    from core.inference import audio_cpp_models
    from hub.services.models import account_access
    from routes import inference

    events = []

    def deny(reference, *args, **kwargs):
        events.append(("access", reference))
        raise HTTPException(status_code = 403, detail = "Model not allowed")

    monkeypatch.setattr(account_access, "require_model_access", deny)
    monkeypatch.setattr(
        audio_cpp_models, "resolve", lambda *a, **k: events.append(("resolve", a[0])) or None
    )
    client = _voice_client([inference.router, inference.studio_router])
    _as_account(monkeypatch, "bob", "user")
    monkeypatch.setattr(account_access, "managed_account", lambda: True)

    response = client.post(
        "/api/inference/load", json = {"model_path": "secretorg/private-llm-GGUF", "voice": True}
    )
    assert response.status_code == 403
    assert events == [("access", "secretorg/private-llm-GGUF")]


def test_the_trace_probe_loads_no_decision_model(monkeypatch, tmp_path):
    from core.inference import voice_models
    from routes import inference

    def fail():
        raise AssertionError("the trace probe must not touch the voice models")

    monkeypatch.setattr(voice_models, "get_voice_models", fail)
    client = _voice_client([inference.studio_router])
    monkeypatch.delenv("UNSLOTH_VOICE_TRACE_DIR", raising = False)
    assert client.get("/api/inference/voice/trace").json() == {"trace": False}
    monkeypatch.setenv("UNSLOTH_VOICE_TRACE_DIR", str(tmp_path))
    assert client.get("/api/inference/voice/trace").json() == {"trace": True}


def test_a_clef_folder_without_the_optional_decision_config_is_still_found(monkeypatch, tmp_path):
    from core.systemone import catalog, laya_runtime
    from utils.models.model_config import CLEF_ADAPTER_MARKERS, CLEF_MARKERS

    monkeypatch.setattr(laya_runtime, "is_cached", lambda checkpoint: True)
    root = (tmp_path / "shared").resolve()
    for name, markers in (("merged-clef", CLEF_MARKERS), ("adapter-clef", CLEF_ADAPTER_MARKERS)):
        folder = root / name
        folder.mkdir(parents = True)
        for marker in markers:
            (folder / marker).write_text("{}")
        assert not (folder / "unsloth_decision_config.json").exists()
    monkeypatch.setattr(catalog, "_custom_roots", lambda: [(root, False)])
    found = sorted((c.label, c.layout) for c in catalog.folder_decisions())
    assert found == [("adapter-clef", "clef"), ("merged-clef", "clef")]


def test_a_d1_in_a_custom_folder_keeps_the_mlx_backend(monkeypatch, tmp_path):
    import json

    from core.systemone import catalog, laya_runtime

    monkeypatch.setattr(laya_runtime, "is_cached", lambda checkpoint: True)
    root = (tmp_path / "shared").resolve()
    from utils.models.model_config import CLEF_MARKERS

    (root / "my-d1").mkdir(parents = True)
    (root / "my-d1" / "config.json").write_text(json.dumps({"model_type": "d1_omni"}))
    (root / "my-clef").mkdir()
    for marker in CLEF_MARKERS:
        (root / "my-clef" / marker).write_text("{}")
    monkeypatch.setattr(catalog, "_custom_roots", lambda: [(root, False)])
    found = sorted((c.label, c.layout, c.backend) for c in catalog.folder_decisions())
    assert found == [("my-clef", "clef", "pytorch"), ("my-d1", "clef", "mlx")]


def test_the_decision_switch_takes_the_models_lock_off_the_event_loop(checkpoints, monkeypatch):
    import asyncio

    from core.inference import voice_models as vm
    from core.systemone import catalog, laya_runtime
    from routes import inference

    where = []

    def switch_decision():
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            where.append("worker thread")
        else:
            where.append("event loop")

    fake = SimpleNamespace(
        switch_decision = switch_decision,
        decision_state = lambda: {"state": "loading", "error": None},
        warm_decision = lambda: None,
    )
    monkeypatch.setattr(vm, "get_voice_models", lambda: fake)
    monkeypatch.setattr(catalog, "fine_tunes", lambda: [])
    monkeypatch.setattr(laya_runtime, "select", lambda *a, **k: None)
    put = _voice_client([inference.studio_router]).put(
        "/api/inference/voice/decision", json = {"name": "laya-ft:v3"}
    )
    assert put.status_code == 200
    assert where == ["worker thread"]


def test_a_pick_made_while_the_last_one_loads_waits_then_loads(checkpoints, monkeypatch, tmp_path):
    from core.inference import voice_models as vm
    from core.systemone import laya_runtime

    runtime = {
        "loaded_model": None,
        "loading_model": "laya-ft:v3",
        "error_model": None,
        "error": None,
    }
    asks = []

    def ask(self, state, question):
        asks.append(self.checkpoint.name)
        if runtime["loading_model"] == "laya-ft:v3":
            raise vd.DecisionUnavailable(
                "Decision model unavailable: laya-ft:v4 loads once laya-ft:v3 has finished loading",
                5,
            )
        return {"type": "noul", "noul": 0.9, "confidence": 0.9}

    def sleep(seconds):
        runtime.update(loading_model = None, loaded_model = "laya-ft:v4")

    monkeypatch.setattr(vd.DecisionVoice, "ask", ask)
    monkeypatch.setattr(laya_runtime, "status", lambda: dict(runtime))
    monkeypatch.setattr(vm.time, "sleep", sleep)
    models = vm.VoiceModels(root = tmp_path)
    monkeypatch.setattr(vm, "get_voice_models", lambda: models)
    models.warm_decision()
    assert asks == ["laya-ft:v4", "laya-ft:v4"]
    assert models.decision_state() == {"state": "loaded", "error": None}


def test_a_hub_cache_snapshot_is_labelled_by_its_repo_id(monkeypatch, tmp_path):
    from core.systemone import catalog, laya_runtime

    monkeypatch.setattr(laya_runtime, "is_cached", lambda checkpoint: True)
    root = (tmp_path / "hub" / "models--unsloth--voice-decisions-v4-qwen").resolve()
    _clef_folder(root / "snapshots" / "5c07468710a1b2c3d4e5f60718293a4b5c6d7e8f")
    monkeypatch.setattr(catalog, "_custom_roots", lambda: [(root, True)])
    assert [c.label for c in catalog.folder_decisions()] == ["unsloth/voice-decisions-v4-qwen"]
    monkeypatch.setattr(catalog, "fine_tunes", lambda: [])
    rows = [m for m in vd.picker_state()["models"] if m["kind"] == "folder"]
    assert [m["label"] for m in rows] == ["unsloth/voice-decisions-v4-qwen"]
    assert catalog.folder_label(tmp_path / "plain") == "plain"


def test_ending_voice_mode_unloads_only_the_voice_pick_and_only_when_no_one_else_uses_it(
    checkpoints, monkeypatch, tmp_path
):
    from core.inference import voice_models as vm
    from core.systemone import catalog, laya_runtime
    from routes import inference

    clock = {"now": 1000.0}
    monkeypatch.setattr(vm.time, "monotonic", lambda: clock["now"])
    pick = catalog.resolve("laya-ft:v4")
    monkeypatch.setattr(laya_runtime, "_agent", object())
    monkeypatch.setattr(laya_runtime, "_loaded", pick)
    monkeypatch.setattr(laya_runtime, "_close", lambda agent: None)
    monkeypatch.setattr(laya_runtime, "_release_memory", lambda: None)
    models = vm.VoiceModels(root = tmp_path)
    monkeypatch.setattr(vm, "get_voice_models", lambda: models)
    client = _voice_client([inference.studio_router])

    models.note_voice_user("alice")
    models.note_voice_user("bob")
    _as_account(monkeypatch, "alice", "user")
    assert client.post("/api/inference/voice/decision/release").json() == {"released": False}
    assert laya_runtime._loaded == pick
    clock["now"] += vm.VOICE_USER_WINDOW_S
    assert client.post("/api/inference/voice/decision/release").json() == {"released": True}
    assert laya_runtime._loaded is None and laya_runtime._agent is None

    # A resident that is not the voice pick is System One's: ending voice mode leaves it.
    other = catalog.resolve("laya-ft:v3")
    monkeypatch.setattr(laya_runtime, "_agent", object())
    monkeypatch.setattr(laya_runtime, "_loaded", other)
    assert client.post("/api/inference/voice/decision/release").json() == {"released": False}
    assert laya_runtime._loaded == other


def test_a_decision_request_from_a_released_voice_session_is_refused(
    checkpoints, monkeypatch, tmp_path
):
    """Sent before voice mode ended but handled after its release: refused before it marks the account active."""
    from core.inference import voice_models as vm
    from core.systemone import laya_runtime
    from routes import inference

    monkeypatch.setattr(laya_runtime, "_agent", None)
    monkeypatch.setattr(laya_runtime, "_loaded", None)
    models = vm.VoiceModels(root = tmp_path)
    monkeypatch.setattr(vm, "get_voice_models", lambda: models)
    monkeypatch.setattr(models, "available", lambda name: True)
    client = _voice_client([inference.router, inference.studio_router])
    _as_account(monkeypatch, "alice", "user")
    old = {"X-Voice-Session": "s1"}

    client.post("/api/inference/voice/decision/release", headers = old)
    stale = client.post("/api/inference/voice/judge", json = {"text": "hi"}, headers = old)
    assert stale.status_code == 503 and stale.json()["detail"] == "Voice mode ended"
    assert "alice" not in models._voice_users

    # The next voice session sends a new id and is served.
    monkeypatch.setattr(models, "judge", lambda text: 0.9)
    fresh = client.post(
        "/api/inference/voice/judge", json = {"text": "hi"}, headers = {"X-Voice-Session": "s2"}
    )
    assert fresh.status_code == 200 and fresh.json()["p_complete"] == 0.9


def test_a_late_release_from_an_older_voice_session_leaves_the_new_one_running(
    checkpoints, monkeypatch, tmp_path
):
    """Voice off and quickly on again: the old session's release lands after the new one's first request."""
    from core.inference import voice_models as vm
    from core.systemone import catalog, laya_runtime
    from routes import inference

    pick = catalog.resolve("laya-ft:v4")
    monkeypatch.setattr(laya_runtime, "_agent", object())
    monkeypatch.setattr(laya_runtime, "_loaded", pick)
    monkeypatch.setattr(laya_runtime, "_close", lambda agent: None)
    monkeypatch.setattr(laya_runtime, "_release_memory", lambda: None)
    models = vm.VoiceModels(root = tmp_path)
    monkeypatch.setattr(vm, "get_voice_models", lambda: models)
    monkeypatch.setattr(models, "available", lambda name: True)
    monkeypatch.setattr(models, "judge", lambda text: 0.9)
    client = _voice_client([inference.router, inference.studio_router])
    _as_account(monkeypatch, "alice", "user")

    new = client.post(
        "/api/inference/voice/judge", json = {"text": "hi"}, headers = {"X-Voice-Session": "s2"}
    )
    assert new.status_code == 200
    since = models.release_generation
    late = client.post("/api/inference/voice/decision/release", headers = {"X-Voice-Session": "s1"})
    assert late.json() == {"released": False}
    assert models.release_generation == since and "alice" in models._voice_users
    assert laya_runtime._loaded == pick
    # A request still in flight from the old session is refused all the same.
    stale = client.post(
        "/api/inference/voice/judge", json = {"text": "hi"}, headers = {"X-Voice-Session": "s1"}
    )
    assert stale.status_code == 503

    # The new session's own release still ends voice mode.
    done = client.post("/api/inference/voice/decision/release", headers = {"X-Voice-Session": "s2"})
    assert done.json() == {"released": True}
    assert laya_runtime._loaded is None


def test_standalone_filler_skips_a_local_tree_that_only_has_the_phrase_bank(monkeypatch, tmp_path):
    """Both env vars set, no Decision pick: a phrases-only local filler goes to the complete hub model."""
    from core.inference import voice_models as vm

    (tmp_path / "filler").mkdir()
    (tmp_path / "filler" / "phrases.json").write_text("{}")
    fetched = []

    def snapshot_download(repo, allow_patterns):
        fetched.append(repo)
        return str(tmp_path / "hub")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    assert vm.resolve_model_dir("filler", tmp_path, "Org") == tmp_path / "hub"
    assert fetched == ["Org/voice-filler"]

    # A Decision pick brings its own classifier, so the bank alone is enough there.
    assert (
        vm.resolve_model_dir("filler", tmp_path, "Org", vm.FILLER_BANK_FILES, vm.FILLER_BANK_MARKER)
        == tmp_path / "filler"
    )
    # A local tree with its classifier is still used as is.
    (tmp_path / "filler" / "models" / vm.FILLER_ONNX).mkdir(parents = True)
    assert vm.resolve_model_dir("filler", tmp_path, "Org") == tmp_path / "filler"
    assert fetched == ["Org/voice-filler"]


def test_a_decision_that_outlives_ending_voice_mode_leaves_nothing_loaded(
    checkpoints, monkeypatch, tmp_path
):
    """A request past available() when voice mode ends must not load the pick, or must unload what it loaded."""
    from core.inference import voice_models as vm
    from core.systemone import catalog, laya_runtime

    pick = catalog.resolve("laya-ft:v4")
    monkeypatch.setattr(laya_runtime, "_agent", None)
    monkeypatch.setattr(laya_runtime, "_loaded", None)
    monkeypatch.setattr(laya_runtime, "_loading", None)
    monkeypatch.setattr(laya_runtime, "_close", lambda agent: None)
    monkeypatch.setattr(laya_runtime, "_release_memory", lambda: None)
    models = vm.VoiceModels(root = tmp_path)
    loads = []

    def ask(self, state, question):
        # What laya_runtime.decide does on a cold pick: load it, then answer.
        hook = loads.pop(0) if loads else None
        if hook:
            hook()
        laya_runtime._agent, laya_runtime._loaded = object(), pick
        return {"type": "noul", "noul": 0.9, "confidence": 0.9}

    monkeypatch.setattr(vd.DecisionVoice, "ask", ask)

    # Released between available() and the decision: it stands down before loading.
    since = models.release_generation
    models.note_voice_user("alice")
    assert models.available("judge")
    assert models.release_decision("alice") is False
    with pytest.raises(vd.DecisionUnavailable, match = "Voice mode ended"):
        models.fenced(since, models.judge, "hi")
    assert laya_runtime._loaded is None and laya_runtime._agent is None

    # Released after its check but before the runtime load: what it loaded is unloaded again.
    since = models.release_generation
    models.note_voice_user("alice")
    loads.append(lambda: models.release_decision("alice"))
    assert models.fenced(since, models.judge, "hi") == 0.9
    assert laya_runtime._loaded is None and laya_runtime._agent is None

    # A new voice session since the release keeps the model it loaded.
    since = models.release_generation
    loads.append(lambda: (models.release_decision("alice"), models.note_voice_user("bob")))
    models.fenced(since, models.judge, "hi")
    assert laya_runtime._loaded == pick

    # The pick switches mid-call, then voice ends: the checkpoint that call loaded is the one dropped.
    models.release_decision("bob")
    laya_runtime._agent = laya_runtime._loaded = None
    since = models.release_generation
    models.note_voice_user("alice")
    loads.append(lambda: (vd.set_checkpoint("laya-ft:v3"), models.release_decision("alice")))
    models.fenced(since, models.judge, "hi")
    assert laya_runtime._loaded is None and laya_runtime._agent is None


def test_a_call_on_the_old_pick_mid_switch_is_the_one_a_release_unloads(
    checkpoints, monkeypatch, tmp_path
):
    """The pick is renamed before switch_decision drops the cached judge: a call in that gap runs the old checkpoint."""
    from core.inference import voice_decisions as vd
    from core.inference import voice_models as vm
    from core.systemone import laya_runtime

    for name in ("_agent", "_loaded", "_loading"):
        monkeypatch.setattr(laya_runtime, name, None)
    monkeypatch.setattr(laya_runtime, "_close", lambda agent: None)
    monkeypatch.setattr(laya_runtime, "_release_memory", lambda: None)
    vd.set_checkpoint("laya-ft:v4")
    models = vm.VoiceModels(root = tmp_path)
    release = []

    def decide(checkpoint, state, question, **_kwargs):
        laya_runtime._agent, laya_runtime._loaded = object(), checkpoint
        if release:
            release.pop()()
        return {"answers": {next(iter(question)): {"noul": 0.9}}}

    monkeypatch.setattr(laya_runtime, "decide", decide)
    models.note_voice_user("alice")
    assert models.available("judge")
    since = models.release_generation
    vd.set_checkpoint("laya-ft:v3")
    release.append(lambda: models.release_decision("alice"))
    models.fenced(since, models.judge, "hi")
    assert laya_runtime._loaded is None and laya_runtime._agent is None


def test_a_warm_up_that_outlives_ending_voice_mode_leaves_nothing_loaded(
    checkpoints, monkeypatch, tmp_path
):
    """The pick's warm-up loads on its own thread: a release during that load unloads it again, quietly."""
    from core.inference import voice_models as vm
    from core.systemone import catalog, laya_runtime

    pick = catalog.resolve("laya-ft:v4")
    monkeypatch.setattr(laya_runtime, "_agent", None)
    monkeypatch.setattr(laya_runtime, "_loaded", None)
    monkeypatch.setattr(laya_runtime, "_loading", None)
    monkeypatch.setattr(laya_runtime, "_close", lambda agent: None)
    monkeypatch.setattr(laya_runtime, "_release_memory", lambda: None)
    models = vm.VoiceModels(root = tmp_path)
    monkeypatch.setattr(vm, "get_voice_models", lambda: models)

    def ask(self, state, question):
        models.release_decision("alice")
        laya_runtime._agent, laya_runtime._loaded = object(), pick
        return {"type": "noul", "noul": 0.9, "confidence": 0.9}

    monkeypatch.setattr(vd.DecisionVoice, "ask", ask)
    models.warm_decision()
    assert laya_runtime._loaded is None and laya_runtime._agent is None
    assert models.decision_state()["error"] is None

    # Released while it waited on a previous pick's load: it stops without reporting an error.
    def busy(self, state, question):
        models.release_decision("alice")
        raise vd.DecisionUnavailable("Decision model unavailable: laya-ft:v3 is loading", 5)

    monkeypatch.setattr(vd.DecisionVoice, "ask", busy)
    monkeypatch.setattr(
        laya_runtime,
        "status",
        lambda: {
            "loaded_model": None,
            "loading_model": "laya-ft:v3",
            "error_model": None,
            "error": None,
        },
    )
    monkeypatch.setattr(vm.time, "sleep", lambda s: pytest.fail("waited after voice mode ended"))
    models.warm_decision()
    assert models._decision_error is None


def test_the_judge_logs_the_verdict_for_the_callers_threshold(monkeypatch, tmp_path):
    from core.inference import voice_log
    from core.inference import voice_models as vm
    from routes import inference

    monkeypatch.setenv("UNSLOTH_VOICE_LOG_DIR", str(tmp_path))
    fake = SimpleNamespace(
        available = lambda name: True,
        reason = lambda name: "",
        judge = lambda text: 0.6,
        release_generation = 0,
        fenced = lambda since, fn, *args: fn(*args),
        note_voice_user = lambda account, session = None: None,
        session_released = lambda account, session: False,
    )
    monkeypatch.setattr(vm, "get_voice_models", lambda: fake)
    client = _voice_client([inference.router])

    def ask(**extra):
        body = {"text": "hi", "log": True, "thread_id": "threshold-chat", **extra}
        return client.post("/api/inference/voice/judge", json = body)

    assert ask().json()["finished"] is False
    own = ask(threshold = 0.5).json()
    assert own["finished"] is True
    assert ask(threshold = 0.9).json()["finished"] is False
    assert ask(threshold = 1.5).status_code == 422

    voice_log.set_outcome(own["id"], "sent")
    rows = {r["id"]: r for r in voice_log.read_rows()}
    assert [r["verdict"] for r in rows.values()] == ["hold", "finished", "hold"]
    assert voice_log.to_training_row(rows[own["id"]])["label"] == "complete"
