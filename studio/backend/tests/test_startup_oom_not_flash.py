# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A startup abort after a GPU allocation failure is out of memory, not a flash-attention crash:
the ladder must not turn flash attention off for it (that only grows the compute buffer), a
projector that ran out of memory goes straight to the projector on CPU, and a flash-attention-off
retry that itself runs out of compute-buffer memory hands flash attention back to later rungs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402

from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend  # noqa: E402

# The projector's weights fail to allocate after the text model is up, then ggml aborts (exit -6).
PROJECTOR_OOM_ABORT = """\
load_hparams: Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 857.61 MiB on device 0: cudaMalloc failed: out of memory
ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA0 buffer of size 899265152
#4  0x00007fddd9f33a2b in ggml_print_backtrace () from libggml-base.so.1
#5  0x00007fddd9f33bc2 in ggml_abort () from libggml-base.so.1
#6  0x00007fddd9f5077b in ggml_backend_buffer_set_usage () from libggml-base.so.1
#7  0x00007fddd91f5777 in mtmd_model_loader::load_tensors(mtmd_model&, ggml_backend_buffer_type*, bool) () from libmtmd.so.1
#11 0x00007fddd90e3852 in mtmd_init_from_file () from libmtmd.so.1"""
# The flash-attention-off launch's compute buffer then does not fit either (exit 1).
COMPUTE_OOM = """\
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9301.77 MiB on device 0: cudaMalloc failed: out of memory
graph_reserve: failed to allocate compute buffers
llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers
srv  server_run_i: exiting due to model loading error"""
# A genuine flash-attention kernel fault: no allocation failure anywhere.
FLASH_KERNEL_ABORT = """\
CUDA error: an illegal memory access was encountered
  current device: 0, in function ggml_cuda_flash_attn_ext at fattn.cu:312
#5  0x00007f in ggml_abort () from libggml-base.so.1"""


def _replay(
    tmp_path,
    outcomes,
    envs = None,
    extra_args = ("--flash-attn", "on"),
):
    """Each spawn takes the next (exit code, output) from ``outcomes``; past the end, healthy."""
    backend, gguf = placement._backend_non_vulkan(tmp_path, memory = [(0, 24_000, 24_576)])
    mmproj = placement._write_gguf(tmp_path / "mmproj.gguf", architecture = "clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    spawned = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return placement._REAL_POPEN(cmd, **kwargs)
        spawned.append(list(cmd))
        if envs is not None:
            envs.append(dict(kwargs.get("env") or {}))
        rc, out = outcomes[len(spawned) - 1] if len(spawned) <= len(outcomes) else (None, "")
        return type(
            "Process",
            (),
            {
                "pid": 100 + len(spawned),
                "stdout": iter([line + "\n" for line in out.splitlines()]),
                "returncode": rc,
                "poll": lambda self: rc,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: rc or 0,
                "kill": lambda self: None,
            },
        )()

    def health(timeout, **_kw):
        i = len(spawned)
        if i <= len(outcomes) and outcomes[i - 1][0] is not None:
            backend._stdout_lines = outcomes[i - 1][1].splitlines()
            return False
        return True

    backend._wait_for_health = health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        try:
            backend.load_model(
                GgufLoadIntent(
                    gguf_path = str(gguf),
                    model_identifier = "test",
                    is_vision = True,
                    # Manual layers with the fitter off, as in the report: no fit-on recovery.
                    gpu_memory_mode = "manual",
                    gpu_layers = 14,
                    extra_args = list(extra_args),
                )
            )
        except Exception:
            pass
    return spawned


def _flash(cmd):
    values = [cmd[i + 1] for i, tok in enumerate(cmd) if tok in ("--flash-attn", "-fa")]
    return values[-1] if values else None


def test_a_projector_oom_abort_goes_to_the_cpu_projector_with_flash_attention_on(tmp_path):
    spawned = _replay(tmp_path, [(-6, PROJECTOR_OOM_ABORT)])
    assert len(spawned) == 2, spawned
    assert "--mmproj" in spawned[1] and "--no-mmproj-offload" in spawned[1], spawned[1]
    assert _flash(spawned[1]) == "on", spawned[1]


def test_a_genuine_flash_attention_crash_still_turns_it_off(tmp_path):
    spawned = _replay(tmp_path, [(-6, FLASH_KERNEL_ABORT)])
    assert len(spawned) >= 2, spawned
    assert _flash(spawned[1]) == "off", spawned[1]


def test_a_failed_flash_attention_off_retry_hands_it_back(tmp_path):
    spawned = _replay(tmp_path, [(-6, FLASH_KERNEL_ABORT), (1, COMPUTE_OOM), (1, COMPUTE_OOM)])
    assert _flash(spawned[1]) == "off", spawned
    assert len(spawned) >= 3, spawned
    assert all(_flash(cmd) == "on" for cmd in spawned[2:]), spawned


def test_the_projector_oom_reads_as_out_of_memory():
    assert LlamaCppBackend._is_gpu_memory_start_failure(PROJECTOR_OOM_ABORT)
    assert not LlamaCppBackend._is_gpu_memory_start_failure(FLASH_KERNEL_ABORT)


def test_the_hand_back_restores_the_env_the_flash_attention_off_rung_dropped(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_CACHE_TYPE_V", "q8_0")
    envs = []
    spawned = _replay(
        tmp_path, [(-6, FLASH_KERNEL_ABORT), (1, COMPUTE_OOM), (1, COMPUTE_OOM)], envs = envs
    )
    assert len(spawned) >= 3, spawned
    assert envs[0].get("LLAMA_ARG_CACHE_TYPE_V") == "q8_0", envs[0]
    assert "LLAMA_ARG_CACHE_TYPE_V" not in envs[1], envs[1]
    assert all(e.get("LLAMA_ARG_CACHE_TYPE_V") == "q8_0" for e in envs[2:]), envs[2:]


def test_a_projector_oom_with_mtp_skips_the_drafter_retry(tmp_path):
    spawned = _replay(
        tmp_path,
        [(-6, PROJECTOR_OOM_ABORT)],
        extra_args = ("--flash-attn", "on", "--spec-type", "mtp"),
    )
    assert "mtp" in " ".join(spawned[0]), spawned[0]
    assert len(spawned) == 2, spawned
    # Straight to the CPU projector: the drafter was not the cause, so MTP stays.
    assert "--no-mmproj-offload" in spawned[1], spawned[1]
    assert "mtp" in " ".join(spawned[1]), spawned[1]
    assert _flash(spawned[1]) == "on", spawned[1]
