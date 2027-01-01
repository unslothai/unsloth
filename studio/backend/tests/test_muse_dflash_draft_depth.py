# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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


@pytest.mark.parametrize("backend", ["cuda", "rocm", "apu"])
def test_muse_resident_drafts_seven(monkeypatch, backend):
    assert _n(monkeypatch, backend = backend, spilled = False, muse = True) == 7


def test_kill_switch_keeps_three(monkeypatch):
    for backend in ("cuda", "rocm"):
        assert _n(monkeypatch, env = "0", backend = backend, spilled = False, muse = True) == 3


def test_other_targets_and_placements_unchanged(monkeypatch):
    assert _n(monkeypatch, backend = "cuda", spilled = False) == 3
    assert _n(monkeypatch, backend = "cuda", spilled = True, muse = True) == 3
    assert _n(monkeypatch, backend = "cuda", spilled = False, split = True, muse = True) == 3
    assert _n(monkeypatch, backend = "amd-vulkan", spilled = False, muse = True) == 3
    assert _n(monkeypatch, backend = "unified", spilled = False, muse = True) == 5


def test_a_spark_drafts_seven_with_the_timed_files_only(monkeypatch):
    monkeypatch.setattr(lc, "_model_file_name", lambda path: path.lower())
    backend = lc.LlamaCppBackend()
    model, draft = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"

    def n(
        model = model,
        draft = draft,
        arch = "muse-glimmer",
        host = ("win32", "ARM64"),
        caps = {0: 121},
        **kw,
    ):
        backend._architecture = arch
        monkeypatch.setattr(lc.sys, "platform", host[0])
        monkeypatch.setattr(lc.platform, "machine", lambda: host[1])
        monkeypatch.setattr(backend, "_cuda_compute_caps", lambda: caps)
        spark = backend._muse_on_spark(model, draft)
        kw = {"backend": "unified", "spilled": False, "muse": True, **kw}
        return _n(monkeypatch, muse_spark = spark, **kw)

    assert n() == n(host = ("linux", "aarch64")) == 7
    assert n(model = "Muse-Glimmer-1.5-30B-Q8_0.gguf") == 5
    assert n(draft = "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf") == 5
    assert n(arch = "qwen3") == 5
    assert n(host = ("linux", "x86_64")) == n(host = ("darwin", "arm64")) == 5
    assert n(caps = {}) == n(caps = {0: 101}) == n(caps = {0: 121, 1: 89}) == 5
    assert n(spilled = True) == 3
    assert n(env = "0") == 5


def test_a_spark_drafts_seven_only_where_the_context_was_not_cut():
    room = lc._ctx_leaves_room_for_drafts
    assert (
        room(0, 1048576, 1048576) and room(32768, 32768, 1048576) and room(262144, 262144, 1048576)
    )
    assert not room(0, 1048320, 1048576) and not room(0, None, 1048576) and not room(0, 4096, None)
    assert not room(262145, 262400, 1048576) and not room(1048576, 1048576, 1048576)
