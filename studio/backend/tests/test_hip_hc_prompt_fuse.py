# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGML_HIP_HC_PROMPT_FUSE=1 for Qwen4 launches on one measured HIP RDNA GPU (gfx1201, gfx1151), gated on the HIP library."""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

HC = "GGML_HIP_HC_PROMPT_FUSE"
SW = "UNSLOTH_HIP_HC_PROMPT_FUSE"


def _lib(
    path,
    keys,
    name = "libggml-hip.so",
):
    path.mkdir(parents = True, exist_ok = True)
    (path / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    return path


def _fuse(
    tmp_path,
    *,
    keys = (HC,),
    env = None,
    switch_env = None,
    lib_name = "libggml-hip.so",
    **kw,
):
    args = dict(gpu_backend = "rocm", single_gpu = True, arch = "gfx1201", qwen4 = True)
    args.update(kw)
    lib = _lib(tmp_path / ("lib_" + lib_name + "_".join(keys)), keys, name = lib_name)
    return lc._hip_hc_prompt_fuse_env(
        dict(env or {}), lib_dir = lib, switch_env = switch_env or {}, **args
    )


def test_names():
    assert lc._HIP_HC_PROMPT_FUSE_ENV == HC
    assert lc._HIP_HC_PROMPT_FUSE_SWITCH == SW


def test_qwen4_on_rdna4_r9700(tmp_path):
    assert _fuse(tmp_path) == {HC: "1"}
    assert _fuse(tmp_path, arch = "gfx1201:sramecc-:xnack-") == {HC: "1"}
    assert _fuse(tmp_path, arch = "GFX1201") == {HC: "1"}
    assert _fuse(tmp_path, arch = lambda: "gfx1201") == {HC: "1"}


@pytest.mark.parametrize(
    "arch",
    [
        "gfx1200",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1030",
        "gfx942",
        "gfx12010",
        "",
        None,
    ],
)
def test_unmeasured_archs_stay_off(tmp_path, arch):
    assert _fuse(tmp_path, arch = arch) is None
    assert _fuse(tmp_path, arch = lambda: arch) is None


def test_other_models_stay_off(tmp_path):
    asked = []
    assert _fuse(tmp_path, qwen4 = False, arch = lambda: asked.append(1) or "gfx1201") is None
    assert not asked  # the arch probe (torch) is never touched for other models


@pytest.mark.parametrize("backend", ["cuda", "vulkan", "metal", "sycl"])
def test_only_hip(tmp_path, backend):
    asked = []
    assert _fuse(tmp_path, gpu_backend = backend, arch = lambda: asked.append(1) or "gfx1201") is None
    assert not asked


def test_strix_halo_apu(tmp_path):
    # gfx1151 (Radeon 8060S) plans as "unified"; a "rocm" plan of the same arch qualifies too
    assert _fuse(tmp_path, gpu_backend = "unified", arch = "gfx1151") == {HC: "1"}
    assert _fuse(tmp_path, gpu_backend = "rocm", arch = lambda: "gfx1151") == {HC: "1"}
    assert _fuse(tmp_path, gpu_backend = "unified", arch = "gfx1150") is None
    assert _fuse(tmp_path, gpu_backend = "unified", arch = None) is None
    assert _fuse(tmp_path, gpu_backend = "unified", arch = "gfx1151", keys = ()) is None


def test_multi_gpu(tmp_path):
    asked = []
    assert _fuse(tmp_path, single_gpu = False, arch = lambda: asked.append(1) or "gfx1201") is None
    assert not asked


def test_library_must_read_the_variable(tmp_path):
    asked = []
    assert _fuse(tmp_path, keys = (), arch = lambda: asked.append(1) or "gfx1201") is None
    assert _fuse(tmp_path, keys = ("GGML_CUDA_HC_PROMPT_FUSE",)) is None
    assert not asked  # a library without the marker never triggers the torch arch probe
    assert _fuse(tmp_path, lib_name = "libggml-cuda.so") is None
    assert (
        lc._hip_hc_prompt_fuse_env(
            {}, gpu_backend = "rocm", single_gpu = True, arch = "gfx1201", qwen4 = True, lib_dir = None
        )
        is None
    )


@pytest.mark.parametrize("value", ["0", "1", "", "off"])
def test_user_value_kept(tmp_path, value):
    assert _fuse(tmp_path, env = {HC: value}) is None


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_kill_switch(tmp_path, value):
    assert _fuse(tmp_path, switch_env = {SW: value}) is None


@pytest.mark.parametrize("value", ["1", "on", ""])
def test_switch_on_or_unset(tmp_path, value):
    assert _fuse(tmp_path, switch_env = {SW: value}) == {HC: "1"}


def test_kill_switch_reads_the_process_env(tmp_path, monkeypatch):
    monkeypatch.setenv(SW, "0")
    lib = _lib(tmp_path / "lib", (HC,))
    out = lc._hip_hc_prompt_fuse_env(
        {}, gpu_backend = "rocm", single_gpu = True, arch = "gfx1201", qwen4 = True, lib_dir = lib
    )
    assert out is None


def test_env_passthrough(tmp_path):
    out = _fuse(tmp_path, env = {"HIP_VISIBLE_DEVICES": "0", "GGML_CUDA_INPUT_BATCH": "1"})
    assert out == {"HIP_VISIBLE_DEVICES": "0", "GGML_CUDA_INPUT_BATCH": "1", HC: "1"}


def test_launch_path_calls_it():
    # whitespace-free: the formatter splits the lambda over several lines
    src = re.sub(r"\s+", "", inspect.getsource(lc))
    assert src.count("else_hip_hc_prompt_fuse_env(") == 1
    i = src.index("else_hip_hc_prompt_fuse_env(")
    call = src[i : i + 600]
    assert "qwen4=self._is_qwen4_model(model_path)" in call
    assert "arch=lambda_i=_pin_gpu_ids[0]:self._rocm_arch_by_physical_id().get(_i)" in call
    assert "single_gpu=_fit_devices==1" in call
    # same single-GPU guard as the default-on ROCm pins, and it runs after them
    assert (
        "if_spawn_cpu_onlyornot_detected_gpusorlen(_pin_gpu_ids)!=1else_hip_hc_prompt_fuse_env("
        in src
    )
    assert src.index("else_hip_pin_env(") < i
