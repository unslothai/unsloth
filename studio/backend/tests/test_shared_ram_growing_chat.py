# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat memory that starts small where the GPU shares the RAM: by itself on a DGX Spark short of RAM, else by switch."""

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


@pytest.mark.parametrize(
    "switch, short_dgx_spark, grows",
    [(None, False, False), (None, True, True), ("0", True, False), ("1", False, True)],
)
def test_who_gets_it(tmp_path, monkeypatch, switch, short_dgx_spark, grows):
    if switch is not None:
        monkeypatch.setenv(SWITCH, switch)
    got = L._shared_ram_kv_grows_env(CMD, {}, _lib(tmp_path), short_dgx_spark = short_dgx_spark)
    assert got == (GROWS if grows else {})


def test_what_the_plan_leaves(tmp_path):
    projector = tmp_path / "mmproj.gguf"
    with open(projector, "wb") as f:
        f.truncate(1200 << 20)
    pictures = ["--mmproj", str(projector)]
    # The launch that left 0.95 to 1.47 GiB on a DGX Spark.
    assert L._planned_ram_left_mib([*CMD, "--fit-target", "2563", *pictures]) == 1539
    in_ram = [*CMD, "--fit-target", "5381", *pictures, "--no-mmproj-offload"]
    assert L._planned_ram_left_mib(in_ram) == 3157
    assert L._planned_ram_left_mib(CMD) == 0
    assert L._planned_ram_left_mib([*CMD, "--fit-target", "8192"]) == 7168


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

    def now(name, **extra):
        kept = {
            k: v
            for k, v in H.PROFILES[name].items()
            if k not in ("hide", "prebuilt", "release_tag") and not k.endswith("_lib")
        }
        return {**kept, "wddm": None, **extra}

    profiles = {
        f"spark_{ram}": now("gb10_linux", free_mib = ram // 2, avail_mib = ram)
        for ram in (20000, 40000)
    }
    # Same free RAM, but the plan leaves over 4 GiB of it.
    profiles["spark_roomy"] = now("gb10_linux", free_mib = 20000, avail_mib = 20000)
    profiles["own_memory"] = {"avail_mib": 12000}
    profiles["strix_20000"] = now("gfx1151_torch", avail_mib = 20000, apu_pool_mib = (18976, 100575))
    cells = {p: f"cuda-linux|gemma4_26b_a4b_q4kxl|v110|g4|r128|{p}" for p in profiles}
    cells["strix_20000"] = "rocm-linux|gemma4_26b_a4b_q4kxl|v100|g4|r128|strix_20000"
    cells["untested family"] = "cuda-linux|qwen36_35b_a3b_q4kxl|v110|g4|r128|spark_20000"
    cells["own_memory"] = "cuda-linux|gemma4_26b_a4b_q4kxl|v8|g4|r128|own_memory"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    rows = H.plan_variants(
        tmp_path_factory.mktemp("growing_chat"),
        [(list(cells.values()), env, release) for env in ({}, {SWITCH: "0"}, {SWITCH: "1"})],
        profiles,
    )
    return {p: [r[c] for r in rows] for p, c in cells.items()}


@pytest.mark.parametrize(
    "pc, by_itself, on",
    [
        ("spark_20000", True, True),
        ("spark_40000", False, False),
        ("spark_roomy", False, True),
        ("own_memory", False, False),
        ("strix_20000", False, True),
        ("untested family", False, True),
    ],
)
def test_context_chats_and_drafter_stay_and_only_a_short_dgx_spark_grows_by_itself(
    plans, pc, by_itself, on
):
    default, never, always = plans[pc]
    assert default[2] == never[2] == always[2]
    got = [{k: v for k, v in row[0]["env_added"].items() if k in NAMES} for row in plans[pc]]
    assert got == [GROWS if by_itself else {}, {}, GROWS if on else {}]
    if on:
        assert H.flag(default[2], "--load-mode") == "mmap"
        assert H.flag(default[2], "--parallel") == "4"
