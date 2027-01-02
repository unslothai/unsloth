# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import sys
from types import SimpleNamespace

import pytest

from utils import idle_memory

MB = 1 << 20


def _run(
    monkeypatch,
    sizes,
    busy = (),
    after = 60 * MB,
    model = False,
):
    check = -1
    cpu = 0.0
    resident = 0
    given = []

    class Over(BaseException):
        pass

    async def sleep(seconds):
        nonlocal check, cpu, resident
        check += 1
        if check == len(sizes):
            raise Over
        if sizes[check] is not None:
            resident = sizes[check] * MB
        cpu += seconds * (0.5 if check in busy else 0.015)

    def give_back():
        nonlocal resident
        given.append(check)
        resident = after

    monkeypatch.setattr(idle_memory, "_give_back", lambda: give_back)
    monkeypatch.setattr(idle_memory, "_a_model_waits", lambda: model)
    monkeypatch.setattr(idle_memory, "_resident_bytes", lambda: resident)
    monkeypatch.setattr(idle_memory.time, "process_time", lambda: cpu)
    monkeypatch.setattr(idle_memory.asyncio, "sleep", sleep)
    with pytest.raises(Over):
        asyncio.run(idle_memory.return_idle_memory())
    return given


def test_an_idle_server_gives_its_memory_back_once(monkeypatch):
    assert _run(monkeypatch, [740] + [None] * 9) == [1]


def test_a_busy_server_keeps_its_memory_until_it_rests(monkeypatch):
    assert _run(monkeypatch, [740] + [None] * 9, busy = range(4)) == [5]


def test_it_gives_back_again_only_after_a_page_took_much_more(monkeypatch):
    assert _run(monkeypatch, [740, None, 150, None, None, 700, None, None]) == [1, 5]


def test_it_lowers_the_baseline_after_memory_drops_on_its_own(monkeypatch):
    assert _run(monkeypatch, [740, None, 100, 400, None], after = 600 * MB) == [1, 3]


def test_memory_in_use_stays(monkeypatch):
    assert _run(monkeypatch, [6000] * 6) == []
    assert _run(monkeypatch, [740] * 6, model = True) == []


@pytest.mark.parametrize(
    "status, loading, waits",
    [({"loaded": True}, (), True), ({"loaded": False}, ("org/a",), True), ({}, (), False)],
)
def test_a_loaded_image_model_counts_as_in_use(monkeypatch, status, loading, waits):
    from core.inference import media_keepwarm

    engine = SimpleNamespace(status = lambda: status, loading_repo_ids = lambda: loading)
    monkeypatch.setattr(
        media_keepwarm, "_ENGINES", {"diffusion": lambda: engine, "video": lambda: None}
    )
    monkeypatch.delitem(sys.modules, "core.inference.stt_sidecar", raising = False)
    assert idle_memory._a_model_waits() is waits


@pytest.mark.parametrize(
    "module, content",
    [
        (
            "core.inference.stt_sidecar",
            {
                "get_stt_sidecar": lambda: SimpleNamespace(
                    loaded_model = None, is_loading = lambda: True
                )
            },
        ),
        ("core.rag.embeddings", {"_model": object()}),
        (
            "core.inference.diffusion_segment",
            {"_segmenter": SimpleNamespace(loaded = False, parked = True)},
        ),
        ("core.systemone.laya_runtime", {"_agent": object(), "_loading": None}),
        ("core.systemone.laya_runtime", {"_agent": None, "_loading": object()}),
    ],
)
def test_speech_search_and_mask_models_count_as_in_use(monkeypatch, module, content):
    for name in (
        "core.inference.stt_sidecar",
        "core.rag.embeddings",
        "core.inference.diffusion_segment",
        "core.systemone.laya_runtime",
        "core.inference.media_keepwarm",
    ):
        monkeypatch.delitem(sys.modules, name, raising = False)
    assert not idle_memory._a_model_waits()
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(**content))
    assert idle_memory._a_model_waits()


def test_the_names_it_reads_exist():
    from core.inference import diffusion_segment, stt_sidecar
    from core.rag import embeddings
    from core.systemone import laya_runtime

    assert hasattr(embeddings, "_model") and hasattr(diffusion_segment, "_segmenter")
    assert hasattr(laya_runtime, "_agent") and hasattr(laya_runtime, "_loading")
    masks = diffusion_segment.MaskSegmenter()
    assert not masks.loaded and not masks.parked
    assert not stt_sidecar.WhisperSttSidecar().is_loading()


def test_a_failure_does_not_end_the_watch(monkeypatch):
    tried = []

    def fail():
        tried.append(1)
        raise OSError("refused")

    sleeps = iter(range(5))

    async def sleep(_):
        if next(sleeps, None) is None:
            raise KeyboardInterrupt

    monkeypatch.setattr(idle_memory, "_give_back", lambda: fail)
    monkeypatch.setattr(idle_memory, "_a_model_waits", lambda: False)
    monkeypatch.setattr(idle_memory, "_resident_bytes", lambda: 740 * MB)
    monkeypatch.setattr(idle_memory.time, "process_time", lambda: 0.0)
    monkeypatch.setattr(idle_memory.asyncio, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(idle_memory.return_idle_memory())
    assert len(tried) > 1


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_the_switch_turns_it_off(monkeypatch, value):
    monkeypatch.setenv(idle_memory.ENV_VAR, value)
    asyncio.run(asyncio.wait_for(idle_memory.return_idle_memory(), 5))


@pytest.mark.skipif(sys.platform != "win32", reason = "working sets are a Windows matter")
def test_windows_takes_unused_pages_out_of_the_process():
    give_back = idle_memory._give_back()
    block = bytearray(200 * MB)
    block[::4096] = b"x" * len(block[::4096])
    before = idle_memory._resident_bytes()
    give_back()
    assert idle_memory._resident_bytes() < before - 150 * MB
    assert block[4096 * 1000] == ord("x")
