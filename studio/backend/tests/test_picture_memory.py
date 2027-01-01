# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import gpu_memory_squeeze as gms
from core.inference import picture_memory as pm
from core.inference.llama_cpp import LlamaCppBackend
from models.inference import InferenceStatusResponse

MIB = 1024 * 1024
# RTX 5080, Muse Glimmer, 12-31: the encoder missed the card by 13 MiB and each picture took 68 s.
NO_ROOM = (
    "0.26.389.474 W mtmd_visit_encode: encoding on the CPU, no room: needs 258.89 + 112.01 MiB of CUDA0, "
    "255.00 MiB of the text model, 742.19 MiB free (said once, each picture tries the device again)"
)
ENCODED = "0.32.265.409 I mtmd_visit_encode: encoded on CUDA0 in 937.4 ms with the weights in host memory: 258.89 MiB"


def _use(
    others,
    own = 0,
    server = 14_000,
):
    return gms.CardUse(0, others * MIB, server * MIB, own * MIB)


def _watch(*uses):
    readings = iter(uses)
    watch = pm.PictureMemoryWatch(SimpleNamespace(pid = 7), {}, lambda: next(readings))
    watch._in_background = lambda work: work()
    return watch.start()


def test_the_missing_memory_is_what_the_server_lacked():
    assert pm.missing_mib(NO_ROOM, {}) == 13
    assert pm.missing_mib(NO_ROOM, {pm.FREE_ENV: "400"}) == 29
    lent = NO_ROOM.replace("255.00 MiB of the text", "258.89 MiB of the text").replace(
        "742.19", "450.00"
    )
    assert pm.missing_mib(lent, {}) == 47
    assert pm.missing_mib(NO_ROOM.replace("no room", "the device failed"), {}) is None
    assert pm.missing_mib(ENCODED, {}) is None


@pytest.mark.parametrize(
    "then, now, cause",
    [
        (_use(700), _use(1200), "other"),
        (_use(700, own = 100), _use(700, own = 900), "own"),
        # The same programs as at the start, or the server itself grew: nobody else is to blame.
        (_use(700), _use(700), "no_room"),
        (_use(700), _use(705, server = 14_400), "no_room"),
        (_use(1200), _use(700), "no_room"),
        # Neither alone took the missing 13 MiB.
        (_use(700), _use(710, own = 10), "no_room"),
        (None, _use(1200), "no_room"),
        (_use(700), None, "no_room"),
    ],
)
def test_another_program_is_named_only_if_it_took_the_memory_after_the_start(then, now, cause):
    watch = _watch(then, now)
    watch.on_line(NO_ROOM)
    assert watch.note == {"missing_mib": 13, "cause": cause, "server": 7}


def test_a_picture_read_on_the_card_again_ends_the_note():
    watch = _watch(_use(700), _use(1200))
    watch.on_line(NO_ROOM)
    watch.on_line(ENCODED)
    assert watch.note is None


def test_a_slow_reading_does_not_bring_back_a_note_that_ended():
    watch = _watch(_use(700), _use(1200))
    waiting = []
    watch._in_background = waiting.append
    watch.on_line(NO_ROOM)
    watch.on_line(ENCODED)
    waiting.pop()()
    assert watch.note is None


def test_a_failed_reading_never_blames_a_program():
    def broken():
        raise OSError("no nvidia-smi")

    watch = pm.PictureMemoryWatch(SimpleNamespace(pid = 7), {}, broken)
    watch._in_background = lambda work: work()
    watch.start().on_line(NO_ROOM)
    assert watch.note["cause"] == "no_room"


def test_linux_reading_splits_the_card_by_process(monkeypatch):
    rows = {
        "--query-gpu=memory.used": [[15_000]],
        "--query-compute-apps=pid,used_memory": [[7, 13_000], [8, 300], [9, 1_000]],
    }
    monkeypatch.setattr(pm.sys, "platform", "linux")
    monkeypatch.setattr(pm, "_nvidia_smi_rows", lambda query, gpu_ids: rows[query])
    monkeypatch.setattr(gms, "_own_pids", lambda: {7, 8})
    use = pm.read_card_use(7, [0])
    # The browser draws and is in no list of compute programs: the rest of the card is its share.
    assert (use.others_dedicated, use.own_dedicated) == (1_700 * MIB, 300 * MIB)
    assert pm.read_card_use(99, [0]) is None
    assert pm.read_card_use(7, [0, 1]) is None


def _backend(lines):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._process = SimpleNamespace(stdout = iter(lines), pid = 7, args = [])
    backend._stdout_lines = []
    backend._healthy = True
    return backend


def test_the_server_log_reaches_the_status():
    backend = _backend([NO_ROOM])
    assert backend.picture_memory is None
    backend._picture_memory_watch = _watch(_use(700), _use(1200))
    backend._picture_memory_watch.proc = backend._process
    assert backend.picture_memory == {}
    assert InferenceStatusResponse(picture_memory = {}).picture_memory.missing_mib == 0
    backend._drain_stdout()
    status = InferenceStatusResponse(picture_memory = backend.picture_memory)
    assert status.picture_memory.model_dump() == {"missing_mib": 13, "cause": "other", "server": 7}
    backend._process = None
    assert backend.picture_memory is None


@pytest.mark.parametrize("visits", [True, False])
def test_only_a_server_whose_projector_visits_the_card_is_watched(monkeypatch, visits):
    backend = _backend([])
    backend._gpu_ids = [0]
    backend._mmproj_visit_process = backend._process if visits else None
    backend._process_env = (backend._process, {pm.FREE_ENV: "320"})
    monkeypatch.setattr(pm.PictureMemoryWatch, "start", lambda self: self)
    backend._start_picture_memory_watch([(0, 15_000)], {})
    watch = backend._picture_memory_watch
    assert (watch is not None) is visits
    if visits:
        assert watch._env[pm.FREE_ENV] == "320"
