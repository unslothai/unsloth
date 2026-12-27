# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_SHARED_RAM_KV_GROWS: chat memory that starts small where the GPU shares the RAM (off by default)."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as L  # noqa: E402

pytestmark = pytest.mark.xdist_group("shared_ram_growing_chat")

SWITCH = L._SHARED_RAM_KV_GROWS_ENV
NAMES = ("LLAMA_KV_LEND", "LLAMA_KV_LEND_STEP", "LLAMA_KV_LEND_ANY_DEVICE")
GROWS = dict(zip(NAMES, ("8192", "8192", "1")))
CMD = ["llama-server", "-c", "162560", "--parallel", "4", "--kv-unified"]


def _lib(tmp_path, names = NAMES):
    (tmp_path / "libllama.so").write_bytes(b"\0".join(n.encode() for n in names) + b"\0")
    return tmp_path


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in (*NAMES, SWITCH, *L._KV_RESIDENT_USER_ENVS):
        monkeypatch.delenv(name, raising = False)


def test_off_unless_asked_for(tmp_path, monkeypatch):
    lib = _lib(tmp_path)
    assert L._shared_ram_kv_grows_env(CMD, {}, lib) == {}
    monkeypatch.setenv(SWITCH, "0")
    assert L._shared_ram_kv_grows_env(CMD, {}, lib) == {}
    monkeypatch.setenv(SWITCH, "1")
    assert L._shared_ram_kv_grows_env(CMD, {}, lib) == GROWS


@pytest.mark.parametrize(
    "cmd, env",
    [
        (["llama-server", "-c", "8192", "--parallel", "1"], {}),
        (["llama-server", "-c", "162560", "--parallel", "4"], {}),
        ([*CMD, "--swa-full"], {}),
        (CMD, {"LLAMA_SHARE_COMPUTE_BUFFERS": "1"}),
        (CMD, {"LLAMA_KV_LEND": "4096"}),
        (CMD, {"LLAMA_KV_RESIDENT": "1"}),
    ],
    ids = ["short", "separate-chats", "swa-full", "shared-buffers", "own-start", "own-window"],
)
def test_left_alone_where_llama_cpp_would_refuse_or_the_user_chose(tmp_path, monkeypatch, cmd, env):
    monkeypatch.setenv(SWITCH, "1")
    assert L._shared_ram_kv_grows_env(cmd, env, _lib(tmp_path)) == {}


def test_a_build_that_cannot_grow_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    assert L._shared_ram_kv_grows_env(CMD, {}, _lib(tmp_path, NAMES[:2])) == {}
    assert L._shared_ram_kv_grows_env(CMD, {}, None) == {}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    base = {
        k: v
        for k, v in H.PROFILES["gb10_linux"].items()
        if k not in ("hide", "prebuilt", "release_tag") and not k.endswith("_lib")
    }
    profiles = {
        f"spark_{ram}": {**base, "free_mib": ram // 2, "avail_mib": ram} for ram in (20000, 40000)
    }
    cells = [f"cuda-linux|gemma4_26b_a4b_q4kxl|v110|g4|r128|{p}" for p in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    rows = H.plan_variants(
        tmp_path_factory.mktemp("growing_chat"),
        [(cells, {}, release), (cells, {SWITCH: "1"}, release)],
        profiles,
    )
    return cells, rows


def test_context_chats_and_drafter_stay_and_only_a_short_pc_grows(plans):
    (short, roomy), (off, on) = plans
    for cell in (short, roomy):
        assert on[cell][2] == off[cell][2]
        assert not set(NAMES) & set(off[cell][0]["env_added"])
    assert H.flag(on[short][2], "--load-mode") == "mmap"
    assert H.flag(on[short][2], "--parallel") == "4"
    added = on[short][0]["env_added"]
    assert {k: added.get(k) for k in NAMES} == GROWS
    assert not set(NAMES) & set(on[roomy][0]["env_added"])
