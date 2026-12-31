# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The same Manual load twice starts llama-server once: with every GPU count, from `unsloth start` and the API."""

import asyncio
import subprocess
import types

import pytest

import unsloth_cli.commands.start as start_cli
from core.inference.llama_cpp import LlamaCppBackend
from models.inference import LoadRequest
from routes import inference as route

from .test_llama_cpp_placement import _REAL_POPEN, _backend

ROW = (11000, 12288)
CARDS = {"0": [], "1": [(0, *ROW)], "2": [(0, *ROW), (1, *ROW)], "unknown": None}


class _Studio:
    """The routes `unsloth start` calls, on a real backend whose llama-server is a stand-in."""

    def __init__(self, tmp_path, monkeypatch, rows):
        self.backend, self.model = _backend(tmp_path, vulkan = False, memory = rows or [])
        self.starts = []

        def cards(binary = None, **_kw):
            if rows is None:
                raise OSError("no driver")
            return list(rows)

        def popen(cmd, **kwargs):
            if not cmd or str(cmd[0]) != "/fake/llama-server":
                return _REAL_POPEN(cmd, **kwargs)
            self.starts.append([str(part) for part in cmd])
            return types.SimpleNamespace(
                pid = 2**31 - 1,
                stdout = (),
                returncode = None,
                poll = lambda: None,
                terminate = lambda: None,
                wait = lambda timeout = None: 0,
                kill = lambda: None,
            )

        monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(cards))
        monkeypatch.setitem(
            route.sys.modules, "main", types.SimpleNamespace(_system_gpu_cache = None)
        )
        monkeypatch.setattr(route, "_probed_gpu_card_count", None)
        monkeypatch.setattr(route, "get_llama_cpp_backend", lambda: self.backend)
        monkeypatch.setattr(subprocess, "Popen", popen)

    def load(self, **payload):
        scope = types.SimpleNamespace(
            app = types.SimpleNamespace(state = types.SimpleNamespace(llama_parallel_slots = 1)),
            headers = {},
            state = types.SimpleNamespace(),
        )
        request = LoadRequest(**payload)
        return asyncio.run(route._load_model_impl(request, scope, current_subject = "t"))

    def http(
        self,
        method,
        url,
        _key,
        payload = None,
        **_kw,
    ):
        path = url.partition("?")[0].partition("/api/inference/")[2]
        if path == "status":
            return asyncio.run(route._slot_status("t")).model_dump(mode = "json")
        assert path == "loaded-models", f"unexpected request: {method} {url}"
        return {"data": [{"id": self.model.stem, "loaded": True}]}


@pytest.fixture(params = CARDS)
def studio(request, tmp_path, monkeypatch):
    studio = _Studio(tmp_path, monkeypatch, CARDS[request.param])
    monkeypatch.setattr(start_cli, "_http_json", studio.http)
    monkeypatch.setattr(
        start_cli,
        "_load_model_with_progress",
        lambda _base, _key, _model, _load, payload: studio.load(**payload).model_dump(),
    )
    return studio


def _command(studio, model):
    """`unsloth start --gpu-memory-mode manual`, with and without --model."""
    options = start_cli.LoadOptions(
        gpu_memory_mode = "manual", supplied = frozenset({"gpu_memory_mode"})
    )
    start_cli._resolve_model("http://127.0.0.1:8888", "k", model, options)


ASKS = {
    "api": lambda studio: studio.load(model_path = str(studio.model), gpu_memory_mode = "manual"),
    "start": lambda studio: _command(studio, None),
    "start --model": lambda studio: _command(studio, str(studio.model)),
}


@pytest.mark.parametrize("ask", ASKS)
@pytest.mark.parametrize("flags", [None, ["--threads", "3"], ["-ngl", "0", "--threads", "3"]])
def test_the_same_manual_load_twice_starts_the_model_once(studio, ask, flags):
    studio.load(model_path = str(studio.model), llama_extra_args = flags)
    assert len(studio.starts) == 1
    counts = []
    for _ in range(3):
        ASKS[ask](studio)
        counts.append(len(studio.starts))
    # At most one new start, and none when the same command is repeated.
    assert counts[0] <= 2 and counts == [counts[0]] * 3
    if flags and "-ngl" in flags:
        assert counts[0] == 2
