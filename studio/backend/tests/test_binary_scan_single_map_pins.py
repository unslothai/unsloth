# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every native library marker queried across CUDA, HIP, Vulkan, and static-server paths shares one mmap per file."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from utils import binary_scan as bs  # noqa: E402


def test_hip_library_mapped_once_across_inkling_and_qwen4_hc_fuse_probes(tmp_path):
    (tmp_path / "libggml-hip.so").write_bytes(
        b"x\0GGML_CUDA_INPUT_BATCH\0GGML_CUDA_MOE_SCALE_REDUCE\0GGML_HIP_HC_PROMPT_FUSE\0"
        b"flash_attn_ext_banded_q8_ggml_type8E\0"
    )
    bs.clear()
    bs.map_counts.clear()
    assert lc._gpu_lib_has_banded_quant_kv(tmp_path, "hip") is True
    assert (
        lc._lib_reads_env(tmp_path, lc._GGML_GPU_LIB_GLOBS["hip"], lc._CUDA_INPUT_BATCH_ENV) is True
    )
    assert lc._hip_hc_prompt_fuse_env(
        {},
        lib_dir = tmp_path,
        gpu_backend = "rocm",
        single_gpu = True,
        arch = "gfx1201",
        qwen4 = True,
    ) == {lc._HIP_HC_PROMPT_FUSE_ENV: "1"}
    assert list(bs.map_counts.values()) == [1], bs.map_counts


def test_cuda_library_mapped_once_across_inkling_toolkit_and_win_keepalive_pause(tmp_path):
    (tmp_path / "ggml-cuda.dll").write_bytes(
        b"x\0Cuda compilation tools, release 13.0, V13.0.88\0"
        b"flash_attn_ext_banded_q8_ggml_type8E\0"
        b"GGML_CUDA_HC_PROMPT_FUSE\0GGML_CUDA_KEEPALIVE_PROMPT_PAUSE\0"
    )
    bs.clear()
    bs.map_counts.clear()
    assert lc._gpu_lib_has_banded_quant_kv(tmp_path, "cuda") is True
    assert lc._ggml_cuda_toolkit(tmp_path) == (13, 0)
    assert (
        lc._lib_reads_env(tmp_path, lc._GGML_GPU_LIB_GLOBS["cuda"], lc._CUDA_HC_PROMPT_FUSE_ENV)
        is True
    )
    assert lc._win_cuda_keepalive_prompt_pause_value({}, lib_dir = tmp_path) == "1"
    assert list(bs.map_counts.values()) == [1], bs.map_counts


def test_libllama_mapped_once_across_kv_fallback_and_vk_gdn_pending(tmp_path):
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF\0")
    (tmp_path / "libllama.so.1").write_bytes(
        b"x\0LLAMA_KV_HOST_FALLBACK\0GGML_VK_GDN_PENDING\0indexer_sel_rows\0"
    )
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"x\0GGML_VK_HC_DOWN_SILU\0GGML_VK_QK_RMS_PAIR\0"
        b"GGML_VK_GDN_BETA_GATE\0GGML_VK_HC_POST_NORM\0GGML_VK_GDN_PENDING\0"
        b"GGML_VK_KERNEL_CACHE_DIR\0"
    )
    card = dict(
        index = 0,
        name = "AMD Radeon AI PRO R9700 (RADV GFX1201)",
        type_known = True,
        is_igpu = False,
    )
    cmd = [
        str(server),
        "--device",
        "Vulkan0",
        "--parallel",
        "1",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
    ]
    bs.clear()
    bs.map_counts.clear()
    assert lc._kv_host_fallback_available(str(server), {}) is True
    assert lc._llama_lib_has_qsa_kv_rows(tmp_path, {}) is True
    folder = lc._vulkan_kernel_cache_dir({}, str(server))
    assert folder is not None
    env = {lc._VULKAN_KERNEL_CACHE_DIR_ENV: folder}
    out = lc._vk_pin_env(cmd, env, lib_dir = tmp_path, devices = (card,))
    assert out is not None and out.get("GGML_VK_GDN_PENDING") == "1"
    assert all(count == 1 for count in bs.map_counts.values()), bs.map_counts


def test_static_llama_server_mapped_once_across_fitter_fallback_and_dsv41_guard(tmp_path):
    server = tmp_path / "llama-server"
    server.write_bytes(
        b"\x7fELF\0common_fit_draft_target\0LLAMA_KV_HOST_FALLBACK\0"
        b"LLAMA_DSV41_BOS_SINK_GUARD\0"
    )
    bs.clear()
    bs.map_counts.clear()
    assert lc._fitter_has_marker(str(server), lc._FIT_MEASURES_BORROWED_DRAFT_MARKERS) is True
    assert lc._kv_host_fallback_available(str(server), {}) is True
    assert lc._dsv41_bos_sink_guard_env(
        {},
        str(server),
        "deepseek41",
        ("DeepSeek-V4.1-Flash-1214",),
    ) == {lc._DSV41_BOS_SINK_GUARD_ENV: "1"}
    assert list(bs.map_counts.values()) == [1], bs.map_counts
