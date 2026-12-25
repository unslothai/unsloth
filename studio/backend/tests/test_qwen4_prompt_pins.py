# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 prompt pins with unchanged numerics: unslothai/llama.cpp#675 (GGML_CUDA_HC_PROMPT_FUSE, fused
hyper-connection post + RMS norm + q8_1 quantize) and #688 (GGML_CUDA_MMQ_FIXUP_FAST). Each is set only for
a single-GPU CUDA Qwen4 launch whose ggml CUDA library reads the switch, and each has its own kill switch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

HC = {"GGML_CUDA_HC_PROMPT_FUSE": "1"}
FIX = {"GGML_CUDA_MMQ_FIXUP_FAST": "1"}
BOTH = {**HC, **FIX}
KEYS = (*HC, *FIX)
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "launch_plan" / "golden.txt"


def _build(lib_dir, libs):
    lib_dir.mkdir(parents = True, exist_ok = True)
    for name, keys in libs.items():
        (lib_dir / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    return lib_dir


def _cmd(model, *extra):
    return ["llama-server", "-m", model, "--parallel", "2", "--fit", "on", *extra]


# Studio's 16 GB spilled argv shape and a resident 32 GB one
QWEN4_SPILLED = _cmd(
    "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "-c", "65536", "-ub", "1024", "--moe-cache-mib", "auto"
)
QWEN4_RESIDENT = _cmd("Qwen4-35B-A3B-UD-IQ3_XXS.gguf", "-c", "131072")
GEMMA_CMD = _cmd("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "--moe-cache-mib", "auto")


def _ours(out, env):
    if out is None:
        return None
    added = {k: v for k, v in out.items() if k in KEYS and k not in env}
    return {**env, **added} if added else None


def _pin(
    cmd,
    env = None,
    *,
    lib_dir,
    backend = "cuda",
    single = True,
    qwen4 = True,
    gemma4 = False,
    switch = None,
):
    env = {} if env is None else env
    return _ours(
        lc._cuda_pin_env(
            cmd,
            env,
            gpu_backend = backend,
            single_gpu = single,
            gemma4 = gemma4,
            qwen4 = qwen4,
            switch_env = {} if switch is None else switch,
            lib_dir = lib_dir,
        ),
        env,
    )


@pytest.fixture
def pinned(tmp_path):
    return _build(tmp_path, {"libllama.so": (), "libggml-cuda.so": tuple(KEYS)})


@pytest.mark.parametrize("cmd", [QWEN4_SPILLED, QWEN4_RESIDENT])
def test_qwen4_cuda_gets_both(pinned, cmd):
    env = {"A": "1"}
    assert _pin(cmd, env, lib_dir = pinned) == {"A": "1", **BOTH}
    assert env == {"A": "1"}


def test_windows_library_name(tmp_path):
    lib = _build(tmp_path, {"llama.dll": (), "ggml-cuda.dll": tuple(KEYS)})
    assert _pin(QWEN4_SPILLED, lib_dir = lib) == BOTH


def test_each_waits_for_its_own_marker(tmp_path):
    hc_only = _build(tmp_path / "a", {"libggml-cuda.so": tuple(HC)})
    assert _pin(QWEN4_SPILLED, lib_dir = hc_only) == HC
    fix_only = _build(tmp_path / "b", {"libggml-cuda.so": tuple(FIX)})
    assert _pin(QWEN4_SPILLED, lib_dir = fix_only) == FIX
    # the marker must sit in the CUDA library, not in libllama
    wrong = _build(tmp_path / "c", {"libllama.so": tuple(KEYS)})
    assert _pin(QWEN4_SPILLED, lib_dir = wrong) is None
    assert _pin(QWEN4_SPILLED, lib_dir = None) is None


@pytest.mark.parametrize(
    "switch, expected",
    [
        ({"UNSLOTH_QWEN4_HC_PROMPT_FUSE": "0"}, FIX),
        ({"UNSLOTH_QWEN4_MMQ_FIXUP_FAST": "off"}, HC),
        ({"UNSLOTH_QWEN4_HC_PROMPT_FUSE": "0", "UNSLOTH_QWEN4_MMQ_FIXUP_FAST": "0"}, None),
        ({"UNSLOTH_QWEN4_HC_PROMPT_FUSE": "1"}, BOTH),
        ({"UNSLOTH_QWEN4_PROMPT_PINS": "0"}, None),
        ({"UNSLOTH_QWEN4_PROMPT_PINS": "off", "UNSLOTH_QWEN4_HC_PROMPT_FUSE": "1"}, None),
        ({"UNSLOTH_QWEN4_PROMPT_PINS": "1"}, BOTH),
    ],
)
def test_kill_switches(pinned, switch, expected):
    assert _pin(QWEN4_SPILLED, lib_dir = pinned, switch = switch) == expected


@pytest.mark.parametrize("user", ["0", "1", "", "yes"])
def test_a_user_value_is_left_alone(pinned, user):
    env = {"GGML_CUDA_HC_PROMPT_FUSE": user}
    assert _pin(QWEN4_SPILLED, dict(env), lib_dir = pinned) == {**env, **FIX}
    env = {"GGML_CUDA_MMQ_FIXUP_FAST": user}
    assert _pin(QWEN4_SPILLED, dict(env), lib_dir = pinned) == {**env, **HC}


def test_other_models_backends_and_multi_gpu_get_nothing(pinned):
    assert _pin(GEMMA_CMD, lib_dir = pinned, qwen4 = False, gemma4 = True) is None
    assert _pin(QWEN4_SPILLED, lib_dir = pinned, qwen4 = False) is None
    assert _pin(QWEN4_SPILLED, lib_dir = pinned, backend = "hip") is None
    assert _pin(QWEN4_SPILLED, lib_dir = pinned, backend = "vulkan") is None
    assert _pin(QWEN4_SPILLED, lib_dir = pinned, single = False) is None


def test_golden_cells_carry_the_pins():
    """The published release has both pins; only Qwen4 launches on NVIDIA carry them."""
    rows = GOLDEN.read_text(encoding = "utf-8").splitlines()
    for key in KEYS:
        got = [r for r in rows if f"{key}=1" in r]
        assert got, key
        assert all(r.startswith("cuda-") and "|qwen4_" in r for r in got), key
