# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time

import pytest
from dataclasses import replace

from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend, _ReloadWithoutDrafter

IDLE_TAIL = ["39.33.587.864 I srv  update_slots: all slots are idle"] * 3


class _Proc:
    def __init__(
        self,
        code,
        alive_for = 0.0,
    ):
        self._code = code
        self.returncode = code
        self._dies_at = time.monotonic() + alive_for

    def poll(self):
        return None if time.monotonic() < self._dies_at else self._code

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout = None):
        return self._code


def _backend(proc, tail = IDLE_TAIL):
    b = LlamaCppBackend()
    b._speculative_type = "draft-mtp"
    b._mtp_runtime_fallback_active = True
    b._process = proc
    b._stdout_lines = list(tail)
    # Auto asked native context and 4 slots; with the drafter it served 1 x 104,192.
    b._last_load_intent = GgufLoadIntent(
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        n_ctx = 1048576,
        max_seq_length_auto_derived = True,
        n_parallel = 4,
        n_parallel_from_default = True,
        speculative_type = "auto",
    )
    b._kv_cache_context_total = 104192
    b._requested_n_ctx = 1048576
    b._requested_n_parallel = 4
    b._commit_effective_parallel_slots(1)
    b._slots_cut_for_drafter = True
    return b


def _record_loads(monkeypatch, b):
    loads, done = [], threading.Event()

    def load_model(intent):
        loads.append(intent)
        b._last_load_intent = intent
        b._crash_pinned_ask_n_ctx = None
        b._slots_cut_for_drafter = b._slots_cut_for_host_ram = False
        done.set()
        return True

    monkeypatch.setattr(b, "load_model", load_model)
    return loads, done


def _settle(b):
    deadline = time.monotonic() + 5
    while b._mtp_runtime_fallback_in_progress and time.monotonic() < deadline:
        time.sleep(0.02)


@pytest.mark.parametrize(
    "code",
    [
        0xFFFFFFFF,  # Stop-Process on Windows: the 09:09 kill on GR33N
        1,  # Popen.terminate / taskkill /F
        -15,  # SIGTERM
        0,  # llama-server's own graceful SIGTERM / SIGINT exit
    ],
)
def test_a_stop_from_outside_is_not_an_mtp_crash(code):
    assert _backend(_Proc(code))._exit_shows_a_crash(_Proc(code)) is False


@pytest.mark.parametrize(
    "code, tail",
    [
        (-6, IDLE_TAIL),  # SIGABRT
        (3, IDLE_TAIL),  # MSVC abort()
        (0xC0000005, IDLE_TAIL),  # access violation
        (-9, IDLE_TAIL),  # SIGKILL: may be an OOM kill
        (1, IDLE_TAIL + ["12.03.340.052 E llama_decode: failed to decode, ret = -3"]),
        (
            1,
            IDLE_TAIL + ["\x1b[31m12.03.340.052 \x1b[0mE llama_decode: failed, ret = -3"],
        ),  # coloured
        (0xFFFFFFFF, IDLE_TAIL + ["GGML_ASSERT(n_tokens <= n_batch) failed"]),
    ],
)
def test_a_crash_exit_or_an_error_in_the_log_still_counts(code, tail):
    proc = _Proc(code)
    assert _backend(proc, tail)._exit_shows_a_crash(proc) is True


def test_a_stopped_server_is_left_to_the_respawn_with_mtp(monkeypatch):
    b = _backend(_Proc(0xFFFFFFFF))
    loads, _ = _record_loads(monkeypatch, b)
    assert b._maybe_recover_from_mtp_crash() is False
    assert loads == []
    assert b._mtp_runtime_fallback_in_progress is False


def test_a_server_stopped_while_the_request_was_failing_respawns_as_planned(monkeypatch):
    # Alive at the gate even on a loaded host, dead well inside _recover's 5 s wait.
    b = _backend(_Proc(0xFFFFFFFF, alive_for = 2.0))
    monkeypatch.setattr(b, "_server_socket_is_open", lambda: False)
    loads, _ = _record_loads(monkeypatch, b)
    respawned = threading.Event()
    monkeypatch.setattr(b, "_respawn_if_dead", lambda: respawned.set() or True)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert respawned.wait(timeout = 10)
    _settle(b)
    assert loads == []


@pytest.mark.parametrize("alive_for", [0.0, 2.0])
def test_a_memory_crash_is_left_to_the_respawn_that_keeps_more_free(monkeypatch, alive_for):
    proc = _Proc(-6, alive_for = alive_for)
    b = _backend(proc, IDLE_TAIL + ["0.10.543.233 E CUDA error: out of memory"])
    b._gpu_oom_process = proc
    monkeypatch.setattr(b, "_server_socket_is_open", lambda: False)
    loads, _ = _record_loads(monkeypatch, b)
    respawned = threading.Event()
    monkeypatch.setattr(b, "_respawn_if_dead", lambda: respawned.set() or True)
    recovers = b._maybe_recover_from_mtp_crash(RuntimeError("peer closed"))
    assert recovers is bool(alive_for)
    assert not recovers or respawned.wait(timeout = 10)
    _settle(b)
    assert loads == []


@pytest.mark.parametrize("respawns, extras_kept", [(2, True), (3, False)])
def test_memory_crashes_end_up_dropping_a_drafter_from_the_extra_args(
    monkeypatch, respawns, extras_kept
):
    monkeypatch.delenv("UNSLOTH_GPU_OOM_MAX_RESPAWNS", raising = False)
    extras = ("--spec-type", "draft-mtp", "--top-k", "5")
    proc = _Proc(-6)
    b = _backend(proc)
    b._speculative_type = None
    b._last_load_intent = replace(b._last_load_intent, extra_args = extras)
    b._gpu_oom_process = proc
    b._gpu_oom_respawns = respawns
    b._gpu_oom_device = (proc, 0)
    loads, done = _record_loads(monkeypatch, b)
    records, kept_free = b.load_model, []

    def load_model(intent):
        kept_free.append(b._gpu_oom_recovery)
        return records(intent)

    monkeypatch.setattr(b, "load_model", load_model)
    assert (b._maybe_recover_from_mtp_crash() or b._respawn_if_dead()) is True
    assert done.wait(timeout = 5)
    _settle(b)
    (restart,) = loads
    assert tuple(restart.extra_args) == (extras if extras_kept else ("--top-k", "5"))
    # Either way the restart is planned against this crash, with more kept free on its card.
    assert b._gpu_oom_strikes == (b._metal_oom_key(restart), 1)
    ((key, margins, headroom),) = kept_free
    assert key == b._metal_oom_key(restart) and min(*margins.values(), headroom) >= 1024
    assert b._gpu_oom_recovery is None


@pytest.mark.parametrize("mode", ["auto", "mtp"])
def test_the_last_memory_crash_drops_the_drafter_but_remembers_it_was_asked_for(monkeypatch, mode):
    for name in ("UNSLOTH_GPU_OOM_FALLBACK", "UNSLOTH_GPU_OOM_MAX_RESPAWNS"):
        monkeypatch.delenv(name, raising = False)
    proc = _Proc(-6)
    b = _backend(proc)
    b._gpu_oom_process = proc
    b._gpu_oom_respawns = 3
    b._last_load_intent = replace(b._last_load_intent, speculative_type = mode)
    b._mtp_draft_path = "sidecar.gguf"

    def load(intent):
        b._last_load_intent = intent
        b._requested_spec_mode = intent.speculative_type
        b._mtp_draft_path = None
        return True

    monkeypatch.setattr(b, "load_model", load)
    assert not b._maybe_recover_from_mtp_crash()
    assert b._respawn_if_dead()
    assert b._last_load_intent.speculative_type == "off"
    assert b._requested_spec_mode == mode
    assert b._mtp_draft_suppressed_path == "sidecar.gguf"
    assert b._spec_fallback_reason == "runtime_error"


@pytest.mark.parametrize("starts", [True, False])
def test_a_memory_crash_gives_up_the_drafter_or_context_not_both(monkeypatch, starts):
    proc = _Proc(-6)
    b = _backend(proc)
    b._gpu_oom_process = proc
    crashed = b._last_load_intent
    loads, _ = _record_loads(monkeypatch, b)
    records, headroom = b.load_model, []

    def load_model(intent):
        headroom.append(b._gpu_oom_headroom_mib(intent))
        if b._gpu_oom_can_drop_drafter:
            raise _ReloadWithoutDrafter(["llama-server", "-c", "41472"], {}, 0)
        return starts and records(intent)

    monkeypatch.setattr(b, "load_model", load_model)
    assert b._maybe_recover_from_mtp_crash() is False
    assert b._respawn_if_dead() is starts
    assert headroom[0] > 0 and headroom[1] == headroom[0]
    assert b._gpu_oom_can_drop_drafter is False
    if not starts:
        assert b._gpu_oom_strikes == (b._metal_oom_key(crashed), 1)
        return
    (restart,) = loads
    assert (restart.speculative_type, restart.n_ctx, restart.n_parallel) == ("off", 104192, 1)
    assert restart.max_seq_length_auto_derived is True
    assert b.asked_n_ctx == 1048576 and b._slots_cut_for_drafter is True
    assert b._spec_fallback_reason == "runtime_error"


def test_an_unload_during_the_planning_stops_the_reload_without_the_drafter(monkeypatch):
    proc = _Proc(-6)
    b = _backend(proc)
    b._gpu_oom_process = proc
    loads = []

    def load_model(intent):
        loads.append(intent)
        b._cancel_event.set()
        raise _ReloadWithoutDrafter([], {}, 0)

    monkeypatch.setattr(b, "load_model", load_model)
    assert b._respawn_if_dead() is False
    assert len(loads) == 1


@pytest.mark.parametrize(
    "restart, costs",
    [
        # Gemma 4 26B UD-Q2_K_XL, RTX 4090, 15,400 MiB free: the plan without this rule.
        (["-c", "41472", "--parallel", "4", "--kv-unified"], True),
        (["-c", "150000", "--parallel", "1"], True),
        (["-c", "187392", "--parallel", "4", "--kv-unified"], False),
        (["-c", "50688", "--spec-type", "draft-mtp"], False),
        (["-c", "200000", "--parallel", "4"], True),
    ],
)
def test_a_restart_that_costs_the_drafter_and_context(restart, costs):
    b = LlamaCppBackend()
    b._gpu_oom_crashed_launch = (
        ["llama-server", "-c", "187392", "--parallel", "1", "--spec-type", "draft-mtp"],
        {},
    )
    assert b._gpu_oom_costs_drafter_and_context(["llama-server", *restart], {}) is costs


@pytest.mark.parametrize("cut_by", ["drafter", "host_ram"])
def test_the_crash_reload_keeps_the_served_context_and_slots(monkeypatch, cut_by):
    b = _backend(_Proc(-6))
    b._slots_cut_for_drafter = cut_by == "drafter"
    b._slots_cut_for_host_ram = cut_by == "host_ram"
    loads, done = _record_loads(monkeypatch, b)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert done.wait(timeout = 5)
    _settle(b)
    (fallback,) = loads
    assert fallback.speculative_type == "off"
    assert (fallback.n_ctx, fallback.max_seq_length_auto_derived) == (104192, True)
    assert (fallback.n_parallel, fallback.n_parallel_from_default) == (1, False)
    assert b._requested_n_ctx == 1048576
    assert b._requested_n_parallel == 4
    assert (b._slots_cut_for_drafter, b._slots_cut_for_host_ram) == (
        cut_by == "drafter",
        cut_by == "host_ram",
    )
    assert b._spec_fallback_reason == "runtime_error"


def test_a_quiet_crash_loop_falls_back_after_two_respawns(monkeypatch):
    b = _backend(_Proc(1))
    loads, done = _record_loads(monkeypatch, b)
    for _ in range(2):
        b._process = _Proc(1)
        assert b._maybe_recover_from_mtp_crash() is False
    b._process = _Proc(1)
    assert b._maybe_recover_from_mtp_crash() is True
    assert done.wait(timeout = 5)
    _settle(b)
    (fallback,) = loads
    assert fallback.speculative_type == "off"


def test_the_same_dead_child_counts_once(monkeypatch):
    b = _backend(_Proc(1))
    _record_loads(monkeypatch, b)
    for _ in range(5):
        assert b._maybe_recover_from_mtp_crash() is False


def test_the_crash_reload_restores_the_requested_ctx_as_it_was(monkeypatch):
    b = _backend(_Proc(-6))
    b._requested_n_ctx = 104192
    loads, done = _record_loads(monkeypatch, b)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert done.wait(timeout = 5)
    _settle(b)
    assert b._requested_n_ctx == 104192


def test_oom_strikes_and_the_asked_context_follow_the_pinned_reload(monkeypatch):
    b = _backend(_Proc(-6))
    snapshot = b._last_load_intent
    b._metal_oom_strikes = (b._metal_oom_key(snapshot), 1)
    b._gpu_oom_strikes = (b._metal_oom_key(snapshot), 1)
    loads, done = _record_loads(monkeypatch, b)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert done.wait(timeout = 5)
    _settle(b)
    pinned = b._metal_oom_key(b._last_load_intent)
    assert b._metal_oom_strikes == (pinned, 1)
    assert b._gpu_oom_strikes == (pinned, 1)
    assert b._last_load_intent.n_ctx == 104192
    assert b.asked_n_ctx == 1048576


def test_the_pinned_reload_fits_with_the_earned_gpu_oom_headroom(monkeypatch):
    b = _backend(_Proc(-6))
    b._gpu_oom_strikes = (b._metal_oom_key(b._last_load_intent), 2)
    seen, done = [], threading.Event()

    def load_model(intent):
        seen.append(b._gpu_oom_headroom_mib(intent))
        done.set()
        return False

    monkeypatch.setattr(b, "load_model", load_model)
    snapshot_key = b._metal_oom_key(b._last_load_intent)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert done.wait(timeout = 5)
    _settle(b)
    assert seen and seen[0] > 0
    assert b._gpu_oom_strikes == (snapshot_key, 2)


def test_a_later_respawn_of_the_pinned_server_keeps_the_original_ask(monkeypatch):
    b = _backend(_Proc(-6))
    b._requested_n_ctx = 0
    loads, done = _record_loads(monkeypatch, b)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert done.wait(timeout = 5)
    _settle(b)
    pinned = b._last_load_intent

    def commit(intent):
        b._last_load_intent = intent
        b._requested_n_ctx = int(intent.n_ctx)
        b._requested_n_parallel = int(intent.n_parallel)
        b._slots_cut_for_drafter = b._slots_cut_for_host_ram = False
        b._crash_pinned_ask_n_ctx = None
        b._process = _Proc(None, alive_for = 60)
        return True

    monkeypatch.setattr(b, "load_model", commit)
    # A compatible GPU request rewrites the intent's pin; the ask must still come back.
    b._last_load_intent = pinned = replace(pinned, gpu_ids = (0,))
    b._process = _Proc(-9)
    b._mtp_runtime_fallback_active = False
    assert b._respawn_if_dead() is True
    assert b._last_load_intent is pinned
    assert (b._requested_n_ctx, b._requested_n_parallel) == (0, 4)
    assert b._slots_cut_for_drafter is True
    assert b.asked_n_ctx == 1048576
    assert b._spec_fallback_reason == "runtime_error"


def test_the_restored_ask_keeps_slot_saves_working(monkeypatch):
    b = _backend(_Proc(-6))
    loads, done = [], threading.Event()

    def load_model(intent):
        loads.append(intent)
        b._last_load_intent = intent
        b._requested_n_ctx = int(intent.n_ctx)
        b._slot_loaded_identity = ("gguf", b._slot_launch_fingerprint())
        done.set()
        return True

    monkeypatch.setattr(b, "load_model", load_model)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert done.wait(timeout = 5)
    _settle(b)
    assert b._requested_n_ctx == 1048576
    assert b._slot_loaded_identity == ("gguf", b._slot_launch_fingerprint())


def test_a_typed_context_stays_typed_on_the_crash_reload(monkeypatch):
    b = _backend(_Proc(-6))
    b._last_load_intent = replace(
        b._last_load_intent, n_ctx = 131072, max_seq_length_auto_derived = False
    )
    loads, done = _record_loads(monkeypatch, b)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    assert done.wait(timeout = 5)
    _settle(b)
    assert (loads[0].n_ctx, loads[0].max_seq_length_auto_derived) == (104192, False)
