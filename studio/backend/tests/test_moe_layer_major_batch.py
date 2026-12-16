# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_MOE_LAYER_MAJOR_BATCH for spilled Gemma-4 launches with an expert cache on 12-16 GB CUDA cards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

# Studio's Gemma-4 26B UD-Q4_K_XL 12 GB Auto launch (RTX 4070): the shared-KV MTP pair.
_GEMMA_12 = (
    "--parallel 1 --flash-attn on --no-context-shift -c 177152 --batch-size 1792 --ubatch-size 896 "
    "--fit on --fit-target 512 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp "
    "--spec-draft-n-max 2 --spec-draft-n-ubatch 1 --load-mode none --moe-cache-mib auto"
).split()
# The 16 GB plan (RTX 5060 Ti): two slots, -ub 2048 and the default -b.
_GEMMA_16 = (
    "--parallel 2 --flash-attn on -c 163072 --ubatch-size 2048 --fit on --fit-target 512 "
    "--kv-unified --spec-type draft-mtp --spec-draft-n-max 2 --load-mode none --moe-cache-mib auto"
).split()
# A -b 2048 -ub 1024 plan (the rule itself; Studio only passes family = True for Gemma-4).
_B2048_U1024 = "--parallel 1 -c 32768 --ubatch-size 1024 --fit on --fit-target 512 --moe-cache-mib auto".split()


@pytest.fixture
def lib(tmp_path):
    (tmp_path / "libllama.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_UNION\0")
    (tmp_path / "libllama-common.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_BATCH\0")
    return tmp_path


def _env(
    lib,
    cmd = _GEMMA_12,
    env = None,
    **kw,
):
    args = dict(
        family = True,
        gpu_backend = "cuda",
        single_gpu = True,
        total_mib = 12282,
        available_mib = 60000,
        model_mib = 16223,
        lib_dir = lib,
        switch_env = {},
    )
    args.update(kw)
    return lc._moe_layer_major_batch_env({"A": "1"} if env is None else env, cmd, **args)


def test_batch_covers_8k_tokens_within_ten_ubatches():
    assert (
        lc._lm_group_batch(1792, 896, 177152) == 8960
    )  # library default 3584: 4 + 4 + 2 -> one group
    assert lc._lm_group_batch(2048, 2048, 163072) == 8192  # 4096 -> 8192
    assert lc._lm_group_batch(2048, 1024, 32768) == 8192
    assert lc._lm_group_batch(3072, 1536, 32768) == 9216
    # Ten ubatches at most: -ub 512 stays at the library default.
    assert lc._lm_group_batch(2048, 512, 32768) is None
    assert lc._lm_group_batch(1024, 512, 32768) == 5120
    assert lc._lm_group_batch(1024, 256, 32768) is None
    # -ub must divide -b (the library keeps n_batch otherwise), and the group cannot pass the context.
    assert lc._lm_group_batch(2048, 1536, 32768) is None
    assert lc._lm_group_batch(1792, 896, 5000) is None
    assert lc._lm_group_batch(1792, 896, 7168) == 7168
    assert lc._lm_group_batch(1792, 896, 8000) == 7168
    assert lc._lm_group_batch(0, 896, 32768) is None


def test_studio_plans_get_one_group_per_8k(lib):
    env = {"A": "1"}
    assert _env(lib, env = env) == {"A": "1", "LLAMA_MOE_LAYER_MAJOR_BATCH": "8960"}
    assert env == {"A": "1"}
    assert _env(lib, _GEMMA_16, total_mib = 16311)["LLAMA_MOE_LAYER_MAJOR_BATCH"] == "8192"
    assert _env(lib, _B2048_U1024, total_mib = 12288)["LLAMA_MOE_LAYER_MAJOR_BATCH"] == "8192"
    for on in ("1", "on", "auto", ""):
        assert _env(lib, switch_env = {"UNSLOTH_MOE_GROUPS": on}) is not None
    assert _env(lib, env = {"LLAMA_MOE_LAYER_MAJOR_LOG": "1"}) is not None


@pytest.mark.parametrize("off", ["0", "off", "false", "no"])
def test_kill_switch(lib, off):
    assert _env(lib, switch_env = {"UNSLOTH_MOE_GROUPS": off}) is None


@pytest.mark.parametrize(
    "env",
    [
        {"LLAMA_MOE_LAYER_MAJOR_BATCH": "4096"},
        {"LLAMA_MOE_LAYER_MAJOR_BATCH": "0"},
        {"LLAMA_MOE_LAYER_MAJOR": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_SERVER": "0"},
        {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "600"},
        {"LLAMA_ARG_BATCH": "4096"},
        {"LLAMA_ARG_UBATCH": "512"},
        {"LLAMA_ARG_CTX_SIZE": "8192"},
    ],
)
def test_inherited_settings_win(lib, env):
    assert _env(lib, env = env) is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(family = False),
        dict(gpu_backend = "rocm"),
        dict(gpu_backend = "vulkan"),
        dict(single_gpu = False),
        dict(total_mib = None),
        dict(total_mib = 10240),
        dict(total_mib = 24564),
        dict(available_mib = None),
        dict(model_mib = None),
        # weights + the larger group's masks (6 x 177152 x 896 x 2 bytes = 1816 MiB) + 4 GiB spare
        dict(available_mib = 16223 + 1816 + 4096 - 1),
        dict(lib_dir = None),
    ],
)
def test_stands_down(lib, kw):
    assert _env(lib, **kw) is None


def test_host_room_bound(lib):
    assert _env(lib, available_mib = 16223 + 1817 + 4096) is not None


def test_library_must_advertise_the_controls(lib):
    (lib / "libllama.so.1").write_bytes(b"x\0")
    assert _env(lib) is None
    (lib / "libllama.so.1").write_bytes(b"x\0LLAMA_MOE_LAYER_MAJOR_UNION\0")
    (lib / "libllama-common.so.1").write_bytes(b"x\0")
    assert _env(lib) is None


@pytest.mark.parametrize(
    "cmd",
    [
        [a for a in _GEMMA_12 if a not in ("--moe-cache-mib", "auto")],
        _GEMMA_12 + ["--moe-cache-mib", "0"],
        _GEMMA_12 + ["--ubatch-size", "512"],  # 1792 % 512 != 0
        _B2048_U1024 + ["--ubatch-size", "1536"],  # 2048 % 1536 != 0
        _GEMMA_12 + ["-c", "4096"],
        [a for a in _GEMMA_12 if a not in ("-c", "177152")],
        _GEMMA_12 + ["--batch-size"],
    ],
)
def test_plans_the_rule_does_not_cover(lib, cmd):
    assert _env(lib, cmd) is None


def test_moe_cache_mib_number_counts(lib):
    assert _env(lib, _GEMMA_12 + ["--moe-cache-mib", "5000"]) is not None
