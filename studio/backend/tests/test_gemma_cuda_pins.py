# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default-on CUDA pins for Gemma-4-26B-A4B launches: #678 compact 1D FA position mask
(``LLAMA_FA_POS_MASK=1``, single-slot non-unified ``--fit on``) and #680 fused per-expert
down-scale reduction (``GGML_CUDA_MOE_SCALE_REDUCE=1``, all single-GPU CUDA Gemma-4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

POS_MASK = {"LLAMA_FA_POS_MASK": "1"}
SCALE_REDUCE = {"GGML_CUDA_MOE_SCALE_REDUCE": "1"}
BOTH = {**POS_MASK, **SCALE_REDUCE}
KEYS = (*POS_MASK, *SCALE_REDUCE)
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "launch_plan" / "golden.txt"
PINNED = None  # a lib dir whose libraries carry both pins (set per module below)


def _build(lib_dir, libs):
    """Write fake libraries into lib_dir; each carries the env names listed for it."""
    for name, keys in libs.items():
        (lib_dir / name).write_bytes(b"x\0" + b"".join(k.encode() + b"\0" for k in keys))
    return lib_dir


@pytest.fixture(scope = "module", autouse = True)
def _pinned_build(tmp_path_factory):
    global PINNED
    PINNED = _build(
        tmp_path_factory.mktemp("pinned"),
        {"libllama.so": tuple(POS_MASK), "libggml-cuda.so": tuple(SCALE_REDUCE)},
    )


GEMMA_FIT_1SLOT_CMD = [
    "llama-server",
    "-m",
    "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
    "-md",
    "mtp.gguf",
    "--spec-type",
    "mtp",
    "--spec-draft-n-max",
    "2",
    "--parallel",
    "1",
    "-c",
    "142080",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "--fit",
    "on",
    "--moe-cache-mib",
    "auto",
]

GEMMA_RESIDENT_CMD = [
    "llama-server",
    "-m",
    "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
    "--parallel",
    "1",
    "-c",
    "151296",
    "--fit",
    "off",
    "-ngl",
    "-1",
]


def _ours(out, env):
    """Launch env restricted to the two Gemma-4 pins, or None when neither was added."""
    if out is None:
        return None
    added = {k: v for k, v in out.items() if k in KEYS and k not in env}
    return {**env, **added} if added else None


def _pin(
    cmd,
    env = None,
    *,
    backend = "cuda",
    single = True,
    gemma4 = True,
    qwen4 = False,
    inkling2 = False,
    qwen38_gqa6 = False,
    qwen35moe = False,
    switch = None,
    lib_dir = "pinned",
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
            inkling2 = inkling2,
            qwen38_gqa6 = qwen38_gqa6,
            qwen35moe = qwen35moe,
            switch_env = {} if switch is None else switch,
            lib_dir = PINNED if lib_dir == "pinned" else lib_dir,
        ),
        env,
    )


def test_gemma_spilled_one_slot_non_unified_gets_both():
    env = {"A": "1"}
    assert _pin(GEMMA_FIT_1SLOT_CMD, env) == {"A": "1", **BOTH}
    assert env == {"A": "1"}
    # Also fires for v10-style spec=none (no drafter) and -fit=on without --moe-cache-mib auto.
    no_mtp = [
        "llama-server",
        "-m",
        "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "--parallel",
        "1",
        "-fit=on",
    ]
    assert _pin(no_mtp) == BOTH
    # Explicit --no-kv-unified overrides LLAMA_ARG_KV_UNIFIED=1.
    assert _pin([*no_mtp, "--no-kv-unified"], {"LLAMA_ARG_KV_UNIFIED": "1"}) == {
        "LLAMA_ARG_KV_UNIFIED": "1",
        **BOTH,
    }


@pytest.mark.parametrize(
    "cmd, env",
    [
        (GEMMA_RESIDENT_CMD, {}),
        ([*GEMMA_FIT_1SLOT_CMD, "--parallel", "2"], {}),
        (
            [
                a
                for i, a in enumerate(GEMMA_FIT_1SLOT_CMD)
                if a != "--parallel" and GEMMA_FIT_1SLOT_CMD[i - 1] != "--parallel"
            ],
            {},
        ),
        ([*GEMMA_FIT_1SLOT_CMD, "--kv-unified"], {}),
        ([*GEMMA_FIT_1SLOT_CMD, "-kvu"], {}),
        (GEMMA_FIT_1SLOT_CMD, {"LLAMA_ARG_KV_UNIFIED": "1"}),
        ([*GEMMA_FIT_1SLOT_CMD, "--fit", "off"], {}),
    ],
)
def test_pos_mask_respects_single_slot_non_unified_fit_on_while_scale_reduce_stays_on(cmd, env):
    assert _pin(cmd, dict(env)) == {**env, **SCALE_REDUCE}


def test_only_gemma4_gets_pins():
    assert _pin(GEMMA_FIT_1SLOT_CMD, gemma4 = False) is None
    assert _pin(GEMMA_FIT_1SLOT_CMD, gemma4 = False, qwen4 = True) is None
    assert _pin(GEMMA_FIT_1SLOT_CMD, gemma4 = False, inkling2 = True) is None
    assert _pin(GEMMA_FIT_1SLOT_CMD, gemma4 = False, qwen38_gqa6 = True) is None
    assert _pin(GEMMA_FIT_1SLOT_CMD, gemma4 = False, qwen35moe = True) is None


def test_multi_gpu_not_engaged():
    assert _pin(GEMMA_FIT_1SLOT_CMD, single = False) is None
    assert _pin(GEMMA_RESIDENT_CMD, single = False) is None


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_non_cuda_not_engaged(backend):
    assert _pin(GEMMA_FIT_1SLOT_CMD, backend = backend) is None
    assert _pin(GEMMA_RESIDENT_CMD, backend = backend) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switches_are_independent(value):
    assert _pin(GEMMA_FIT_1SLOT_CMD, switch = {"UNSLOTH_GEMMA_FA_POS_MASK": value}) == SCALE_REDUCE
    assert _pin(GEMMA_FIT_1SLOT_CMD, switch = {"UNSLOTH_GEMMA_MOE_SCALE_REDUCE": value}) == POS_MASK
    assert (
        _pin(
            GEMMA_FIT_1SLOT_CMD,
            switch = {"UNSLOTH_GEMMA_FA_POS_MASK": value, "UNSLOTH_GEMMA_MOE_SCALE_REDUCE": value},
        )
        is None
    )


def test_kill_switches_read_from_process_env(monkeypatch):
    def run():
        out = lc._cuda_pin_env(
            GEMMA_FIT_1SLOT_CMD,
            {},
            gpu_backend = "cuda",
            single_gpu = True,
            gemma4 = True,
            qwen4 = False,
            lib_dir = PINNED,
        )
        return _ours(out, {})

    monkeypatch.delenv("UNSLOTH_GEMMA_FA_POS_MASK", raising = False)
    monkeypatch.delenv("UNSLOTH_GEMMA_MOE_SCALE_REDUCE", raising = False)
    assert run() == BOTH
    monkeypatch.setenv("UNSLOTH_GEMMA_FA_POS_MASK", "0")
    assert run() == SCALE_REDUCE
    monkeypatch.setenv("UNSLOTH_GEMMA_MOE_SCALE_REDUCE", "0")
    assert run() is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_values_win_independently(value):
    assert _pin(GEMMA_FIT_1SLOT_CMD, {"LLAMA_FA_POS_MASK": value}) == {
        "LLAMA_FA_POS_MASK": value,
        **SCALE_REDUCE,
    }
    assert _pin(GEMMA_FIT_1SLOT_CMD, {"GGML_CUDA_MOE_SCALE_REDUCE": value}) == {
        "GGML_CUDA_MOE_SCALE_REDUCE": value,
        **POS_MASK,
    }
    assert (
        _pin(
            GEMMA_FIT_1SLOT_CMD,
            {"LLAMA_FA_POS_MASK": value, "GGML_CUDA_MOE_SCALE_REDUCE": value},
        )
        is None
    )


def test_spawn_site_logs_gemma_pins():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    j = src.index('"CUDA pins: %s."')
    block = src[j : j + 1500]
    assert '"GGML_CUDA_"' in block
    assert "_LLAMA_FA_POS_MASK_ENV" in block


def test_spawn_site_passes_the_lib_dir():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    j = src.index("else _cuda_pin_env(")
    assert "lib_dir = _llama_lib_dir(binary) if binary else None," in src[j : j + 2000]


def test_build_without_the_pins_gets_none(tmp_path):
    assert _pin(GEMMA_FIT_1SLOT_CMD, lib_dir = None) is None
    assert _pin(GEMMA_RESIDENT_CMD, lib_dir = None) is None
    assert (
        _pin(
            GEMMA_FIT_1SLOT_CMD,
            lib_dir = _build(tmp_path, {"libllama.so": (), "libggml-cuda.so": ()}),
        )
        is None
    )


def test_each_pin_reads_its_own_library(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    assert (
        _pin(GEMMA_FIT_1SLOT_CMD, lib_dir = _build(tmp_path / "a", {"libllama.so": tuple(POS_MASK)}))
        == POS_MASK
    )
    assert (
        _pin(
            GEMMA_FIT_1SLOT_CMD,
            lib_dir = _build(tmp_path / "b", {"libggml-cuda.so": tuple(SCALE_REDUCE)}),
        )
        == SCALE_REDUCE
    )
    # Each name only counts in its own library.
    swapped = {"libllama.so": tuple(SCALE_REDUCE), "libggml-cuda.so": tuple(POS_MASK)}
    assert _pin(GEMMA_FIT_1SLOT_CMD, lib_dir = _build(tmp_path / "c", swapped)) is None


def test_windows_build_markers(tmp_path):
    libs = {"llama.dll": tuple(POS_MASK), "ggml-cuda.dll": tuple(SCALE_REDUCE)}
    assert _pin(GEMMA_FIT_1SLOT_CMD, lib_dir = _build(tmp_path, libs)) == BOTH


def test_golden_cells_wait_for_the_prebuilt():
    """The golden harness models today's prebuilt, which lacks both pins, so no cell carries them yet."""
    text = GOLDEN.read_text(encoding = "utf-8")
    assert "|gemma4_" in text
    for key in KEYS:
        assert key not in text
