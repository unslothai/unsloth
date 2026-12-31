# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from utils import binary_scan  # noqa: E402

HOST = "HSA_USERPTR_FOR_PAGED_MEM"
ALL = {
    HOST: "0",
    "GPU_PINNED_MIN_XFER_SIZE": "4096",
    "HSA_SVM_FOR_PAGED_MEM": "0",
}
SWITCH = "UNSLOTH_HIP_FIXED_HOST_MEMORY"
ROWS = tuple(r for r in lc._PIN_OPT_INS if r.env == HOST)
RESIDENT = ("-ngl", "-1", "--fit", "off")
SPILL = ("--fit", "on", "--moe-cache-mib", "auto")


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in (*ALL, SWITCH, "LLAMA_ARG_LOAD_MODE", "GGML_CUDA_ENABLE_UNIFIED_MEMORY"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    real = lc.os.path.exists
    monkeypatch.setattr(lc.os.path, "exists", lambda p: p == "/dev/kfd" or real(p))
    binary_scan.clear()
    yield
    binary_scan.clear()


def _plan(
    path,
    env = (),
    *,
    runtime = (HOST,),
    arch = "qwen4exp",
    backend = "rocm",
    gfx = "gfx1201",
    n_gpus = 1,
    args = RESIDENT,
):
    path.mkdir(exist_ok = True)
    (path / "llama-server").write_bytes(b"\x7fELF" + b"\0" * 64)
    if runtime is not None:
        (path / "libhsa-runtime64.so.1").write_bytes(
            b"x\0" + b"".join(name.encode() + b"\0" for name in runtime)
        )
    env = dict(env)
    lc._pin_opt_in_env(
        [str(path / "llama-server"), "-m", "m.gguf", *args],
        env,
        architecture = arch,
        backend = backend,
        n_gpus = n_gpus,
        hip_arch = gfx,
        rows = ROWS,
    )
    return env


@pytest.mark.parametrize("gfx", ["gfx1201", "gfx1201:xnack-"])
def test_qwen4_on_an_r9700_registers_no_ordinary_memory(tmp_path, gfx):
    assert _plan(tmp_path, gfx = gfx) == ALL


def test_other_models_are_unchanged(tmp_path):
    for arch in ("gemma4", "qwen35", "llama"):
        assert _plan(tmp_path, arch = arch) == {}


def test_an_expert_cache_is_unchanged(tmp_path, monkeypatch):
    for switch in ("auto", "on"):
        monkeypatch.setenv(SWITCH, switch)
        assert _plan(tmp_path, args = SPILL) == {}
        assert _plan(tmp_path, args = (*SPILL, "--load-mode", "none")) == {}


@pytest.mark.parametrize("name", [n for n in ALL if n != HOST])
def test_a_value_of_the_user_stays(tmp_path, name):
    assert _plan(tmp_path, {name: "1"}) == {**ALL, name: "1"}


def test_a_user_value_of_the_first_switch_keeps_the_row_off(tmp_path):
    assert _plan(tmp_path, {HOST: "1"}) == {HOST: "1"}


def test_one_switch_turns_all_of_it_off(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "off")
    assert _plan(tmp_path) == {}


def test_managed_memory_is_unchanged(tmp_path):
    env = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}
    assert _plan(tmp_path, env) == env


def test_other_cards_only_on_request(tmp_path, monkeypatch):
    assert _plan(tmp_path, gfx = "gfx1030") == {}
    assert _plan(tmp_path, gfx = "gfx1200") == {}
    assert _plan(tmp_path, gfx = "gfx1151") == {}
    assert _plan(tmp_path, n_gpus = 2) == {}
    monkeypatch.setenv(SWITCH, "on")
    assert _plan(tmp_path, gfx = "gfx1030") == ALL


def test_other_backends_and_builds_without_the_runtime_are_unchanged(tmp_path):
    assert _plan(tmp_path / "a", backend = "vulkan") == {}
    assert _plan(tmp_path / "b", backend = "cuda") == {}
    assert _plan(tmp_path / "c", runtime = None) == {}
    assert _plan(tmp_path / "d", runtime = ()) == {}


def test_windows_and_wsl_are_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "on")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _plan(tmp_path) == {}
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.os.path, "exists", lambda p: False)
    assert _plan(tmp_path) == {}
