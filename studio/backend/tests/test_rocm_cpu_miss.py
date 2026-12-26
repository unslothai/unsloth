# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

MISS = "LLAMA_MOE_CPU_MISS"
HIPX = "GGML_HIP_CPU_EXPERTS"
SHARE = "LLAMA_MOE_CPU_MISS_DEV_SHARE"
IB = "GGML_CUDA_INPUT_BATCH"
CMD = ["llama-server", "-m", "q.gguf", "--moe-cache-mib", "auto"]
ON = {"UNSLOTH_MOE_CPU_MISS": "1"}
BOTH = {MISS: "1", HIPX: "1"}

LLAMA_STRINGS = lc._ROCM_CPU_MISS_LLAMA_STRINGS
HIP_STRINGS = lc._ROCM_CPU_MISS_HIP_STRINGS
FULL = (*LLAMA_STRINGS, *HIP_STRINGS)


def _lib(path, keys):
    path.mkdir(parents = True, exist_ok = True)
    (path / "libggml-hip.so").write_bytes(
        b"x\0" + b"".join(k.encode() + b"\0" for k in keys if k in HIP_STRINGS or k == IB)
    )
    (path / "libllama.so").write_bytes(
        b"x\0" + b"".join(k.encode() + b"\0" for k in keys if k in LLAMA_STRINGS)
    )
    return path


def _pin(
    tmp_path,
    *,
    keys = FULL,
    env = None,
    switch_env = ON,
    **kw,
):
    args = dict(gpu_backend = "rocm", single_gpu = True, arch = "gfx1200", gemma4 = False, cmd = CMD)
    args.update(kw)
    lib = _lib(tmp_path / ("lib_%d" % abs(hash(tuple(keys)))), keys)
    return lc._hip_pin_env(dict(env or {}), lib_dir = lib, switch_env = switch_env, **args)


def test_off_by_default(tmp_path):
    assert _pin(tmp_path, switch_env = {}) is None
    for value in ("", "auto", "0"):
        assert _pin(tmp_path, switch_env = {"UNSLOTH_MOE_CPU_MISS": value}) is None


def test_switch_turns_it_on(tmp_path):
    assert _pin(tmp_path) == BOTH
    assert _pin(tmp_path, arch = "gfx1100") == BOTH


def test_needs_every_library_string(tmp_path):
    assert {
        MISS,
        SHARE,
        HIPX,
        "LLAMA_MOE_CPU_POOL_PROMOTE",
        "ggml_backend_host_alloc_coherent",
    } <= set(FULL)
    for drop in sorted(set(FULL)):
        keys = tuple(k for k in FULL if k != drop)
        assert _pin(tmp_path, keys = keys) is None, drop
    # a string only counts in its own library: the HIP switch in libggml-hip, the share in libllama
    lib = tmp_path / "swapped"
    lib.mkdir()
    (lib / "libllama.so").write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in HIP_STRINGS))
    (lib / "libggml-hip.so").write_bytes(
        b"x\0" + b"".join(k.encode() + b"\0" for k in LLAMA_STRINGS)
    )
    args = dict(gpu_backend = "rocm", single_gpu = True, arch = "gfx1200", gemma4 = False, cmd = CMD)
    assert lc._hip_pin_env({}, lib_dir = lib, switch_env = ON, **args) is None


def test_coexists_with_kv_lend(tmp_path):
    env = {"LLAMA_KV_LEND": "20480"}
    assert _pin(tmp_path, env = env) == {"LLAMA_KV_LEND": "20480", **BOTH}
    assert env == {"LLAMA_KV_LEND": "20480"}


def test_scope(tmp_path):
    assert _pin(tmp_path, cmd = ["llama-server", "-m", "q.gguf"]) is None
    assert _pin(tmp_path, cmd = None) is None
    assert _pin(tmp_path, gpu_backend = "cuda") is None
    assert _pin(tmp_path, gpu_backend = "vulkan") is None
    assert _pin(tmp_path, single_gpu = False) is None


def test_user_values_win(tmp_path):
    assert _pin(tmp_path, env = {MISS: "0"}) is None
    assert _pin(tmp_path, env = {HIPX: "0"}) is None


def test_other_rocm_pins_unchanged(tmp_path):
    assert _pin(tmp_path, keys = (IB,)) == {IB: "1"}
    assert _pin(tmp_path, keys = (IB, *FULL)) == {IB: "1", **BOTH}
    assert _pin(tmp_path, keys = (IB, *FULL), switch_env = {}) == {IB: "1"}


def test_launch_path_passes_the_argv():
    import inspect

    src = inspect.getsource(lc)
    i = src.index("else _hip_pin_env(")
    assert "cmd = run_cmd" in src[i : src.index("if _hip_env is not None", i)]
