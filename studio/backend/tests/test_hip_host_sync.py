# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from utils import cpu_threads  # noqa: E402

HS = "GGML_CUDA_HOST_SYNC"
LIMIT = lc._HIP_HOST_SYNC_MAX_CPUS
CUDA_LIMIT = lc._CUDA_HOST_SYNC_MAX_CPUS
CUDA_LIB = "libggml-cuda.so"


@pytest.fixture(autouse = True)
def _not_wsl(monkeypatch):
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)


def _sync(
    tmp_path,
    quota,
    *,
    key = HS,
    env = None,
    lib_name = "libggml-hip.so",
):
    (tmp_path / lib_name).write_bytes(b"x\0" + key.encode() + b"\0")
    return lc._host_sync_env(env or {}, lib_dir = tmp_path, cpu_quota = quota)


@pytest.mark.parametrize("quota", [0.1, 0.5, 0.7, LIMIT])
def test_small_quota_blocks(tmp_path, quota):
    assert _sync(tmp_path, quota) == {HS: "block"}
    assert _sync(tmp_path, lambda: quota, env = {"A": "1"}) == {"A": "1", HS: "block"}


@pytest.mark.parametrize("quota", [None, 0.0, LIMIT + 0.01, 1.15, 2.0, 4.0, 30.6])
def test_uncapped_or_large_quota_unchanged(tmp_path, quota):
    assert _sync(tmp_path, quota) is None


@pytest.mark.parametrize("value", ["", "default", "block", "poll"])
def test_user_value_kept(tmp_path, value):
    assert _sync(tmp_path, 0.5, env = {HS: value}) is None


def test_library_must_read_the_variable(tmp_path):
    def quota():
        raise AssertionError("the quota is only read for a library that knows the variable")

    assert _sync(tmp_path, quota, key = "GGML_CUDA_HOST_SYNCED") is None
    assert lc._host_sync_env({}, lib_dir = None, cpu_quota = quota) is None


@pytest.mark.parametrize(
    "quota, want", [(0.1, "block"), (CUDA_LIMIT, "block"), (0.7, None), (1.0, None)]
)
def test_cuda_blocks_only_under_a_smaller_quota(tmp_path, quota, want):
    assert (_sync(tmp_path, quota, lib_name = CUDA_LIB) or {}).get(HS) == want


def test_wsl_keeps_cuda_polling(monkeypatch, tmp_path):
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _sync(tmp_path, 0.3, lib_name = CUDA_LIB) is None
    (tmp_path / CUDA_LIB).unlink()
    assert _sync(tmp_path, 0.3) == {HS: "block"}


def test_cuda_keeps_the_user_value_and_needs_a_new_library(tmp_path):
    assert _sync(tmp_path, 0.3, lib_name = CUDA_LIB, env = {HS: "default"}) is None
    assert _sync(tmp_path, 0.3, lib_name = CUDA_LIB, key = "GGML_CUDA_HOST_SYNCED") is None


@pytest.mark.parametrize(
    "platform, v2, v1, want",
    [
        ("linux", 0.7, None, 0.7),
        ("linux", None, 1.25, 1.25),
        ("linux", 6.0, 2.0, 6.0),
        ("linux", None, None, None),
        ("win32", 0.7, 0.7, None),
    ],
)
def test_quota_is_fractional(monkeypatch, platform, v2, v1, want):
    monkeypatch.setattr(cpu_threads.sys, "platform", platform)
    monkeypatch.setattr(cpu_threads, "_cgroup_v2_cpu_quota", lambda: v2)
    monkeypatch.setattr(cpu_threads, "_cgroup_v1_cpu_quota", lambda: v1)
    assert cpu_threads._cpu_quota() == want


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize(
    "backend, small, large", [("hip", "q07", "q4"), ("cuda", "q05", "q07")], ids = ["hip", "cuda"]
)
def test_launch_sets_it_only_under_a_small_quota(tmp_path, backend, small, large):
    group = {"hip": "rocm-linux", "cuda": "cuda-linux"}[backend]
    small, *others = (
        f"{group}|gemma4_26b_a4b_q4kxl|v32|g4|r64|{backend}_sync_{p}"
        for p in (small, large, "uncapped", "oldlib")
    )
    plans, user = H.plan_variants(tmp_path, [([small, *others], {}), ([small], {HS: "default"})])
    assert plans[small][0]["env_added"].get(HS) == "block", plans[small][1]
    for cid in others:
        assert HS not in plans[cid][0]["env_added"], (cid, plans[cid][1])
    assert plans[small][2] == plans[others[1]][2]
    assert user[small][0]["env_added"].get(HS, "default") == "default"
