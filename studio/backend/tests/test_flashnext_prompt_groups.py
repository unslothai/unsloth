# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Prompt groups of a spilled Qwen3.8-Flash-Next on one 32 GB CUDA card."""

import pytest
from core.inference import llama_cpp as lc

CMD = ["llama-server", "-c", "231936", "--ubatch-size", "2048", "--moe-cache-mib", "auto"]


@pytest.fixture
def lib(tmp_path):
    (tmp_path / "libllama-common.so.1").write_bytes(b"\0LLAMA_MOE_LAYER_MAJOR_BATCH\0")
    (tmp_path / "libllama.so.1").write_bytes(
        b"\0LLAMA_MOE_LAYER_MAJOR_UNION\0LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB\0"
    )
    return tmp_path


def _env(
    lib,
    env = None,
    cmd = CMD,
    extra_args = None,
    switch_env = None,
    **kw,
):
    args = dict(
        flashnext = True,
        studio_moe_cache = True,
        gpu_backend = "cuda",
        single_gpu = True,
        total_mib = 32607,
        available_mib = 250000,
        model_mib = 116000,
        lib_dir = lib,
        platform = "linux",
    )
    args.update(kw)
    return lc._flashnext_prompt_groups_env(
        env or {"A": "1"}, cmd, extra_args, switch_env = switch_env or {}, **args
    )


def test_groups_and_their_room(lib):
    assert _env(lib) == {
        "A": "1",
        "LLAMA_MOE_LAYER_MAJOR_BATCH": "8192",
        "LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "192",
    }


@pytest.mark.parametrize(
    "kw",
    [
        {"flashnext": False},
        {"studio_moe_cache": False},
        {"gpu_backend": "rocm"},
        {"single_gpu": False},
        {"total_mib": 24576},
        {"total_mib": 49152},
        {"total_mib": None},
        {"platform": "win32"},
        {"env": {"LLAMA_MOE_LAYER_MAJOR_BATCH": "4096"}},
        {"env": {"LLAMA_ARG_UBATCH": "1024"}},
        {"extra_args": ["-b", "2048"]},
        {"switch_env": {"UNSLOTH_FLASHNEXT_PROMPT_GROUPS": "0"}},
        {"switch_env": {"UNSLOTH_MOE_GROUPS": "0"}},
        {"cmd": [*CMD[:-1], "0"]},
        {"cmd": [*CMD, "--model-draft", "d.gguf"]},
        {"cmd": [*CMD, "--spec-draft-model=d.gguf"]},
        {"cmd": [*CMD, "--spec-draft-hf", "a/b"]},
        # 116000 + 1812 (mask) + 4096 MiB
        {"available_mib": 121907},
        {"available_mib": None},
        {"model_mib": None},
        {"cmd": [*CMD[:3], "--ubatch-size", "1024", *CMD[5:]]},
        {"cmd": ["llama-server", "-c", "8192", *CMD[3:]]},
    ],
)
def test_other_plans_keep_the_library_default(lib, kw):
    assert _env(lib, **kw) is None


def test_enough_system_ram_for_the_wider_mask(lib):
    assert _env(lib, available_mib = 121908) is not None


@pytest.mark.parametrize("missing", ["BATCH", "UNION", "RESERVE_MIB"])
def test_build_without_one_of_the_switches(lib, missing):
    for f in lib.iterdir():
        f.write_bytes(f.read_bytes().replace(f"LAYER_MAJOR_{missing}".encode(), b"x"))
    assert _env(lib) is None
