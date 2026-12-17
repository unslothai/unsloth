# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A KV-write step-down that halves Studio-chosen slots (4 -> 2, no host room for the cache) kept
the request recorded at 4 and never recorded the cut, so a later explicit 4-slot request matched
the 2-slot process and was served silently. The cut is now recorded like the host-RAM slot cut: an
Auto request still reuses the process, an explicit request for more slots reloads."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _sidecar_fit_helpers as h  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

SET_ROWS = (
    "pre-allocated tensor (cache_k_l20 (reshaped) (view)) in a buffer "
    "(Vulkan0) that cannot run the operation (SET_ROWS)"
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_KV_WRITE_STEPDOWN", raising = False)
    for key in [k for k in __import__("os").environ if k.startswith("LLAMA_ARG_")]:
        monkeypatch.delenv(key, raising = False)


def _recovered(tmp_path, monkeypatch, *, room):
    monkeypatch.setattr(lc, "_kv_host_room", lambda *a, **k: room)
    backend, gguf = h.cuda_backend(tmp_path, vulkan = True)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: i > 0,
        crash = lambda i, cmd: -6 if i == 0 else None,
        stdout = lambda i, cmd: (SET_ROWS,) if i == 0 else ("model loaded",),
        n_ctx = 1040768,
        n_parallel = 4,
        n_parallel_from_default = True,
    )
    assert cmds.loaded and len(cmds) == 2, [c[-4:] for c in cmds]
    return backend, cmds


def test_a_slot_cut_makes_an_explicit_request_reload(tmp_path, monkeypatch):
    backend, cmds = _recovered(tmp_path, monkeypatch, room = False)
    assert h.last(cmds[1], "--parallel") == "2"
    assert backend.effective_parallel_slots == 2
    intent = backend._last_load_intent
    # Another Auto request may reuse the 2-slot process.
    assert backend._runtime_matches_intent(intent, None)
    # An explicit 4 must not be served by 2 slots.
    assert not backend._runtime_matches_intent(replace(intent, n_parallel_from_default = False), None)


def test_no_cut_keeps_matching_explicit_requests(tmp_path, monkeypatch):
    backend, cmds = _recovered(tmp_path, monkeypatch, room = True)
    assert "--no-kv-offload" in cmds[1] and h.last(cmds[1], "--parallel") == "4"
    assert backend.effective_parallel_slots == 4
    intent = backend._last_load_intent
    assert backend._runtime_matches_intent(replace(intent, n_parallel_from_default = False), None)
