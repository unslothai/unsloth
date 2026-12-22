# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Muse Glimmer 1.5 resident on CUDA or ROCm drafts DFlash2 at depth 7; UNSLOTH_MUSE_DFLASH_DEEP=0 keeps 3."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from core.inference import llama_cpp as lc  # noqa: E402


def _n(
    monkeypatch,
    env = None,
    **kw,
):
    monkeypatch.setattr(lc, "_dflash_block_size", lambda path: 8)
    if env is None:
        monkeypatch.delenv(lc._DFLASH_MUSE_DEEP_ENV, raising = False)
    else:
        monkeypatch.setenv(lc._DFLASH_MUSE_DEEP_ENV, env)
    return lc._dflash_default_draft_n_max("x.gguf", **kw)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_muse_resident_drafts_seven(monkeypatch, backend):
    assert _n(monkeypatch, backend = backend, spilled = False, muse = True) == 7


def test_kill_switch_keeps_three(monkeypatch):
    for backend in ("cuda", "rocm"):
        assert _n(monkeypatch, env = "0", backend = backend, spilled = False, muse = True) == 3


def test_other_targets_and_placements_unchanged(monkeypatch):
    assert _n(monkeypatch, backend = "cuda", spilled = False) == 3
    assert _n(monkeypatch, backend = "cuda", spilled = True, muse = True) == 3
    assert _n(monkeypatch, backend = "cuda", spilled = False, split = True, muse = True) == 3
    assert _n(monkeypatch, backend = "apu", spilled = False, muse = True) == 3
    assert _n(monkeypatch, backend = "unified", spilled = False, muse = True) == 5
