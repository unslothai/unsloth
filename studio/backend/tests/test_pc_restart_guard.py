# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import os
import signal
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import pc_restart_guard as guard
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
from models.inference import LoadRequest, LoadResponse
from routes import inference as inference_routes

REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
QUANT = "UD-IQ3_XXS"
SAVED = 262144
REAL_WENT_DOWN_HARD = guard._went_down_hard


class Pc:
    def __init__(self, monkeypatch, root):
        self.monkeypatch, self.root = monkeypatch, root
        self.boot, self.hard = 1, True
        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(root))
        monkeypatch.setattr(guard, "_boot_id", lambda: f"boot-{self.boot}")
        monkeypatch.setattr(guard, "_went_down_hard", lambda since: self.hard)
        self.start_studio()

    def start_studio(self):
        self.monkeypatch.setattr(guard, "_running", {})
        self.monkeypatch.setattr(guard, "_left_over", None)
        self.monkeypatch.setattr(guard, "_set_aside", {})
        guard.start()

    def restart(self, hard = True):
        self.boot += 1
        self.hard = hard
        self.start_studio()

    @property
    def file(self):
        return self.root / "running-models.json"


@pytest.fixture
def pc(monkeypatch, tmp_path):
    return Pc(monkeypatch, tmp_path)


def load(
    context = SAVED,
    by_user = True,
    model = REPO,
    variant = QUANT,
    path = "/api/inference/load",
    **fields,
):
    request = LoadRequest(model_path = model, gguf_variant = variant, max_seq_length = context, **fields)
    caller = SimpleNamespace(url = SimpleNamespace(path = path))
    notices = []
    reach = inference_routes._load_warnings_reach_user.set(by_user)
    sink = inference_routes._restart_notices.set(notices if by_user else None)
    try:
        checked = inference_routes._careful_after_pc_restart(request, (model,), caller)
    finally:
        inference_routes._restart_notices.reset(sink)
        inference_routes._load_warnings_reach_user.reset(reach)
    return checked, notices


def run(
    owner,
    context = SAVED,
    model = REPO,
    variant = QUANT,
):
    guard.note_load(owner, model, variant, context)


def test_the_first_load_after_the_pc_went_down_uses_auto_context_once_and_says_why(pc):
    engine = object()
    run(engine)
    assert json.loads(pc.file.read_text())[0]["context"] == SAVED
    pc.restart()
    checked, notices = load()
    assert checked.max_seq_length == 0
    assert notices == [
        "The PC restarted while Muse-Glimmer-1.5-30B-GGUF was running with a 262,144 token context. "
        "It now starts with an automatic context. You can set it back in the model settings."
    ]
    run(engine, context = 0)
    guard.note_unload(engine)
    assert not pc.file.exists()
    checked, notices = load()
    assert checked.max_seq_length == SAVED and notices == []


def test_no_load_happens_by_itself_until_the_user_loads_the_model(pc):
    run(object())
    pc.restart()
    for path in ("/v1/chat/completions", "/v1/messages", "/p/demo"):
        with pytest.raises(HTTPException) as refused:
            load(by_user = False, path = path)
        assert refused.value.status_code == 409
        assert "does not load it by itself" in json.dumps(refused.value.detail)
    pc.start_studio()
    with pytest.raises(HTTPException):
        load(by_user = False)
    load()
    run(object(), context = 0)
    load(by_user = False)


def test_another_model_or_quant_is_not_touched(pc):
    run(object())
    pc.restart()
    assert load(model = "unsloth/Qwen3-1.7B-GGUF", by_user = False)[0].max_seq_length == SAVED
    assert load(variant = "Q4_K_M")[0].max_seq_length == SAVED
    assert guard.interrupted_load([f"{REPO}:{QUANT}"])
    assert not guard.interrupted_load([f"{REPO}:Q4_K_M"])


def test_a_cli_chat_beside_a_running_studio_leaves_its_note_alone(pc):
    run(object())
    noted = pc.file.read_text()
    pc.monkeypatch.setattr(guard, "_left_over", None)
    pc.monkeypatch.setattr(guard, "_running", {})
    chat = object()
    run(chat, model = "unsloth/Qwen3-1.7B-GGUF", variant = "Q4_K_M")
    guard.note_unload(chat)
    guard.note_exit()
    assert pc.file.read_text() == noted


def test_a_context_the_user_chose_since_wins(pc):
    run(object())
    pc.restart()
    checked, notices = load(context = 32768)
    assert checked.max_seq_length == 32768 and notices == []


def test_a_context_in_the_extra_arguments_gives_way_too(pc):
    run(object())
    pc.restart()
    args = ["--ctx-size", str(SAVED), "--cache-type-k", "q8_0"]
    checked, notices = load(context = 0, llama_extra_args = args)
    assert checked.llama_extra_args == ["--cache-type-k", "q8_0"]
    assert checked.max_seq_length == 0 and len(notices) == 1


def test_the_full_context_a_model_was_given_by_ctx_size_zero_is_not_auto(pc):
    backend = LlamaCppBackend(manages_processes = False)
    args = ["-c", "0", "--top-k", "20"]
    backend._restart_guard_intent = GgufLoadIntent(
        model_identifier = REPO, hf_variant = QUANT, n_ctx = 0, extra_args = args
    )
    backend._note_restart_guard()
    pc.restart()
    checked, notices = load(context = 0, llama_extra_args = args)
    assert checked.llama_extra_args == ["--top-k", "20"]
    assert "was running with its full context. It now starts" in notices[0]


def test_a_load_that_was_on_auto_loads_as_before_without_a_notice(pc):
    run(object(), context = 0)
    pc.restart()
    checked, notices = load(context = 0)
    assert checked.max_seq_length == 0 and notices == []


def test_a_second_restart_under_auto_does_not_bring_the_old_context_back(pc):
    run(object())
    pc.restart()
    load()
    run(object(), context = 0)
    pc.restart()
    checked, notices = load()
    assert checked.max_seq_length == 0
    assert notices[0].startswith("The PC restarted while Muse-Glimmer-1.5-30B-GGUF was running. ")


def test_a_crash_of_only_studio_or_the_engine_changes_nothing(pc):
    run(object())
    pc.start_studio()
    assert not pc.file.exists(), "a later ordinary restart must not find it"
    assert load()[0].max_seq_length == SAVED
    pc.restart()
    assert load(by_user = False)[0].max_seq_length == SAVED


def test_an_ordinary_windows_restart_changes_nothing(pc):
    run(object())
    pc.restart(hard = False)
    assert load(by_user = False)[0].max_seq_length == SAVED
    assert not pc.file.exists()


def test_leaving_studio_with_a_model_loaded_changes_nothing(pc):
    run(object())
    guard.note_exit()
    pc.restart()
    assert load(by_user = False)[0].max_seq_length == SAVED


def test_an_entry_of_this_boot_is_dropped_beside_an_older_one(pc):
    run(object())
    pc.restart()
    run(object(), model = "unsloth/Qwen3-1.7B-GGUF", variant = "Q4_K_M")
    pc.start_studio()
    pc.restart()
    load(by_user = False, model = "unsloth/Qwen3-1.7B-GGUF", variant = "Q4_K_M")
    with pytest.raises(HTTPException):
        load(by_user = False)


def test_models_side_by_side_are_kept_apart(pc):
    first, second = object(), object()
    run(first)
    run(second, model = "unsloth/Qwen3-1.7B-GGUF", variant = "Q4_K_M", context = 0)
    guard.note_unload(first)
    pc.restart()
    load(by_user = False)
    with pytest.raises(HTTPException):
        load(by_user = False, model = "unsloth/Qwen3-1.7B-GGUF", variant = "Q4_K_M")


@pytest.mark.parametrize(
    "name",
    [
        REPO,
        REPO.upper(),
        f"{REPO}:{QUANT}",
        f"/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/{'a' * 40}",
        rf"C:\hub\models--unsloth--Muse-Glimmer-1.5-30B-GGUF\snapshots\{'a' * 40}\m.gguf",
    ],
)
def test_one_model_is_known_under_all_its_names(pc, name):
    run(object(), model = name)
    pc.restart()
    assert guard.interrupted_load([REPO], QUANT)
    pc.start_studio()
    run(object())
    pc.restart()
    assert guard.interrupted_load([name], QUANT)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "{}",
        "[1]",
        '{"a": 1}',
        '[{"model": 1}]',
        "null",
        f'[{{"model": "{REPO}", "variant": null, "context": 1, "saved": {SAVED}, "boot": "old"}}]',
        f'[{{"model": "{REPO}", "variant": 1, "context": 1, "saved": {SAVED}, "boot": "old", "at": 1}}]',
    ],
)
def test_a_damaged_file_never_stops_a_load(pc, content):
    pc.file.write_text(content)
    pc.start_studio()
    assert load()[0].max_seq_length == SAVED
    run(object())
    pc.restart()
    assert load()[0].max_seq_length == 0


def test_a_folder_that_cannot_be_written_never_stops_a_load(pc, monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(blocker))
    run(object())
    guard.note_exit()


def test_the_file_is_on_the_disk_before_the_load_goes_on(pc, monkeypatch):
    synced = []
    fsync = os.fsync
    monkeypatch.setattr(guard.os, "fsync", lambda fd: (synced.append(pc.file.exists()), fsync(fd)))
    run(object())
    assert synced == ([False] if sys.platform == "win32" else [False, True])


def test_this_boot_and_an_earlier_one_are_told_apart(monkeypatch):
    now = {"boot": guard._boot_id(), "at": time.time()}
    assert not guard._restarted_since(now)
    assert guard._boot_time() > 0
    monkeypatch.setattr(guard, "_boot_id", lambda: "")
    assert not guard._restarted_since(now)
    assert guard._restarted_since({"boot": "", "at": guard._boot_time() - 60})


@pytest.mark.skipif(sys.platform != "win32", reason = "reads the Windows event log and registry")
def test_windows_answers_the_event_log_query(monkeypatch):
    tomorrow = time.time() + 86400
    # Nothing was logged tomorrow: a query Windows rejects would leave it to the registry, which says crash.
    assert REAL_WENT_DOWN_HARD(tomorrow) is False
    assert guard._shut_down_since(0) and not guard._shut_down_since(tomorrow)


EVENT = b"<Event><System><Provider Name='%s'/><EventID%s>%d</EventID></System></Event>"
CRASH = EVENT % (b"Microsoft-Windows-Kernel-Power", b"", 41)
SHUTDOWN = EVENT % (b"User32", b" Qualifiers='32768'", 1074)


@pytest.mark.parametrize(
    ("answer", "code", "shut_down", "hard"),
    [
        (CRASH, 0, True, True),
        (SHUTDOWN, 0, False, False),
        (b"", 0, False, False),
        (b"", 5, False, True),
        (b"", 5, True, False),
        (None, 0, False, True),
        (None, 0, True, False),
    ],
)
def test_windows_restarts_count_only_when_the_pc_crashed_first(
    monkeypatch, answer, code, shut_down, hard
):
    asked = []

    def wevtutil(command, **kwargs):
        asked.append(command)
        if answer is None:
            raise guard.subprocess.TimeoutExpired(command, 5)
        return SimpleNamespace(stdout = answer, returncode = code)

    monkeypatch.setattr(guard.sys, "platform", "win32")
    monkeypatch.setattr(guard, "_shut_down_since", lambda since: shut_down)
    monkeypatch.setattr(guard.subprocess, "run", wevtutil)
    assert REAL_WENT_DOWN_HARD.__wrapped__(1_766_620_800.0) is hard
    assert "EventID=41" in asked[0][3] and "2025-12-25T00:00:00.000Z" in asked[0][3]
    assert "/rd:false" in asked[0], "the oldest event since the load decides, not the newest"


def test_the_engine_is_noted_while_it_runs_and_not_after(pc):
    backend = LlamaCppBackend(manages_processes = False)
    backend._restart_guard_intent = GgufLoadIntent(
        model_identifier = REPO, hf_variant = QUANT, n_ctx = SAVED
    )
    try:
        backend._start_llama_process(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            dict(os.environ),
            child_gpu_physical_ids = None,
        )
        assert backend._process is not None
        (entry,) = json.loads(pc.file.read_text())
        assert (entry["model"], entry["variant"], entry["context"]) == (REPO, QUANT, SAVED)
    finally:
        backend._kill_process()
    assert not pc.file.exists()


def test_every_engine_start_is_noted_first():
    import inspect

    from core.inference import llama_cpp, orchestrator

    source = inspect.getsource(llama_cpp.LlamaCppBackend)
    assert source.count("self._note_restart_guard()\n") == source.count("_spawned = ") == 3
    worker = inspect.getsource(orchestrator.InferenceOrchestrator._spawn_subprocess)
    assert worker.index("self._note_restart_guard(config)") < worker.index("_spawned_proc.start()")


def test_the_notice_reaches_the_load_answer_and_the_status(pc, monkeypatch):
    run(object())
    pc.restart()
    backend = SimpleNamespace(last_load_warning = None, hub_access_warning = None)
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: backend)
    seen = []

    async def impl(request, fastapi_request, subject, **kwargs):
        request = inference_routes._careful_after_pc_restart(request, (REPO,), fastapi_request)
        seen.append(request.max_seq_length)
        return LoadResponse(
            status = "loaded", model = REPO, display_name = REPO, is_gguf = True, inference = {}
        )

    monkeypatch.setattr(inference_routes, "_load_model_impl", impl)
    request = LoadRequest(model_path = REPO, gguf_variant = QUANT, max_seq_length = SAVED)
    response = asyncio.run(
        inference_routes._run_tracked_load_model_impl(request, object(), "subject")
    )
    assert seen == [0]
    assert response.memory_warning.startswith("The PC restarted while ")
    assert inference_routes._status_load_warning(backend) == response.memory_warning
    with pytest.raises(HTTPException):
        asyncio.run(
            inference_routes._run_tracked_load_model_impl(
                request, object(), "subject", background = True
            )
        )


def test_the_real_load_is_refused_before_it_touches_anything(pc, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    run(object())
    pc.restart()
    monkeypatch.setattr(
        inference_routes, "get_inference_backend", lambda: pytest.fail("the load went on")
    )
    request = LoadRequest(model_path = REPO, gguf_variant = QUANT, max_seq_length = SAVED)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(inference_routes._load_model_impl(request, None, "subject"))
    assert refused.value.status_code == 409
    assert "does not load it by itself" in refused.value.detail


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason = "no SIGHUP on Windows")
def test_closing_the_terminal_leaves_no_note(pc, monkeypatch):
    import run as studio

    before = signal.getsignal(signal.SIGHUP)
    killed = []
    monkeypatch.setattr(
        studio.os, "kill", lambda pid, signum: killed.append((pid, signum, pc.file.exists()))
    )
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        studio._forget_running_models_on_hangup()
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN, "nohup keeps Studio running"
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        studio._forget_running_models_on_hangup()
        run(object())
        signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, before)
    assert killed == [(os.getpid(), signal.SIGHUP, False)]


def test_the_server_turns_the_guard_on_before_anything_loads_by_itself():
    import inspect

    import main

    startup = inspect.getsource(main.lifespan)
    assert startup.index("pc_restart_guard.start()") < startup.index("ScheduledTaskScheduler(app)")


@pytest.mark.parametrize("online", [True, False])
def test_an_audio_file_named_by_path_is_still_held_back(pc, monkeypatch, tmp_path, online):
    from core.inference import audio_cpp_models as acm

    folder = "MossFormer2-GGUF"
    model = f"{acm.AUDIO_CPP_REPO}/{folder}"
    split, enhance = (f"{folder}/mossformer2-{n}.gguf" for n in ("ss-16k-f16", "sr-48k-f16"))
    snapshot = (
        tmp_path / f"models--{acm.AUDIO_CPP_REPO.replace('/', '--')}" / "snapshots" / ("a" * 40)
    )
    (snapshot / folder).mkdir(parents = True)
    (snapshot / split).write_bytes(b"")
    monkeypatch.setattr(acm, "_hub_cache", lambda: tmp_path)
    monkeypatch.setattr(acm, "runtime_spec", lambda _family: None)
    monkeypatch.setattr(acm, "_probe_header", lambda *_a: None)
    monkeypatch.setattr(acm, "_listing_cache", {})

    def listing(*_a):
        if not online:
            raise OSError("offline")
        return [acm.RepoFile(split), acm.RepoFile(enhance)]

    monkeypatch.setattr(acm, "_hub_listing", listing)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    acm.forget()
    run(object(), context = 0, model = model, variant = "ss-16k/F16")
    pc.restart()
    with pytest.raises(HTTPException) as refused:
        load(0, by_user = False, model = model, variant = split, path = "/v1/audio/run")
    assert refused.value.status_code == 409
    if online:
        load(0, by_user = False, model = model, variant = enhance, path = "/v1/audio/run")
    load(0, model = model, variant = split)
    owner = object()
    run(owner, context = 0, model = model, variant = split)
    guard.note_unload(owner)
    load(0, by_user = False, model = model, variant = split, path = "/v1/audio/run")
    run(owner, context = 0, model = model, variant = enhance)
    pc.restart()
    load(0, by_user = False, model = model, variant = split, path = "/v1/audio/run")
    acm.forget()
