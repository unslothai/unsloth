# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama.cpp repacks CPU weights of some types into private buffers (CPU_REPACK) even when the file is
memory-mapped: 275,400 MiB of them for DeepSeek-V4.1-Flash UD-Q8_K_XL on a CPU-only build. A computer
without a graphics card, or with an integrated Vulkan one, then runs out of memory on a model larger than
its RAM instead of reading it from the file. The launch plan table covers the whole launch per computer."""

from __future__ import annotations

import struct

import pytest

import core.inference.llama_cpp as L
from core.inference.llama_cpp import LlamaCppBackend

MIB = 1024**2
Q4_K, Q8_0, IQ2_XXS, BF16, MXFP4, MXFP8 = 12, 8, 16, 30, 39, 63


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in ("UNSLOTH_REPACK_RAM_GUARD", "LLAMA_ARG_REPACK", "GGML_CPU_REPACK_Q51"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(L, "_HOST_RAM_HEADROOM_MIB", 0)
    _machine(monkeypatch, "x86_64")


def _machine(
    monkeypatch,
    name,
    amx = False,
):
    monkeypatch.setattr(L.platform, "machine", lambda: name)
    monkeypatch.setattr(L, "_cpu_has_amx", lambda: amx)


def _gguf(path, tensors):
    """A header with ``(name, ggml type, MiB)`` tensors over a sparse body."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    key = b"general.architecture"
    head += struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, 5) + b"llama"
    offset = 0
    for name, ggml_type, mib in tensors:
        raw = name.encode()
        head += struct.pack("<Q", len(raw)) + raw + struct.pack("<IQIQ", 1, 32, ggml_type, offset)
        offset += mib * MIB
    data = -(-len(head) // 32) * 32
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(data + offset)
    return str(path)


@pytest.fixture
def moe(tmp_path):
    # 100 MiB in all, 60 of them experts that are repacked everywhere.
    return _gguf(
        tmp_path / "moe.gguf",
        [
            ("token_embd.weight", Q4_K, 10),
            ("blk.0.ffn_gate_exps.weight", MXFP4, 60),
            ("blk.0.attn_q.weight", BF16, 30),
        ],
    )


def _exceeds(
    model,
    avail_mib,
    *flags,
    env = None,
    **kw,
):
    return L._repack_copies_exceed_ram(
        ["llama-server", "-m", model, *flags], env or {}, avail_mib = avail_mib, **kw
    )


def test_only_a_model_that_does_not_fit_keeps_its_file_mapping(moe):
    assert L._repacked_weight_bytes(moe) == (60 * MIB, 100 * MIB)
    assert _exceeds(moe, 99)
    assert not _exceeds(moe, 100)
    assert not _exceeds(moe, None)


def test_context_and_buffers_count(moe):
    assert not _exceeds(moe, 120, other_bytes = 20 * MIB)
    assert _exceeds(moe, 120, other_bytes = 21 * MIB)


@pytest.mark.parametrize(
    "flags, env",
    [
        (("--load-mode", "none"), {}),
        (("--mlock",), {}),
        (("--repack",), {}),
        (("--no-repack",), {}),
        ((), {"LLAMA_ARG_REPACK": "1"}),
    ],
)
def test_private_loads_and_a_named_repack_setting_are_left_alone(moe, flags, env):
    assert not _exceeds(moe, 50, *flags, env = env)


def test_kill_switch(moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_REPACK_RAM_GUARD", "0")
    assert not _exceeds(moe, 50)


def test_a_quant_without_repacked_types_is_left_alone(tmp_path):
    model = _gguf(
        tmp_path / "iq2.gguf",
        [("token_embd.weight", Q4_K, 10), ("blk.0.ffn_gate_exps.weight", IQ2_XXS, 90)],
    )
    assert L._repacked_weight_bytes(model) == (0, 100 * MIB)
    assert not _exceeds(model, 50)


def test_a_lookup_table_read_from_the_file_does_not_count(tmp_path):
    model = _gguf(
        tmp_path / "table.gguf",
        [("per_layer_token_embd.weight", Q4_K, 500), ("blk.0.ffn_gate_exps.weight", MXFP4, 60)],
    )
    assert L._repacked_weight_bytes(model) == (60 * MIB, 60 * MIB)
    assert not _exceeds(model, 100)


def test_every_shard_of_a_split_counts(tmp_path):
    for i in (1, 2):
        _gguf(tmp_path / f"m-0000{i}-of-00002.gguf", [(f"blk.{i}.ffn_up_exps.weight", MXFP4, 40)])
    first = str(tmp_path / "m-00001-of-00002.gguf")
    assert L._repacked_weight_bytes(first) == (80 * MIB, 80 * MIB)


@pytest.mark.parametrize(
    "machine, amx, ggml_type, repacked",
    [
        ("x86_64", False, MXFP4, True),
        ("x86_64", False, Q4_K, True),
        ("x86_64", False, Q8_0, False),
        ("AMD64", True, Q8_0, True),
        ("arm64", False, Q8_0, True),
        ("aarch64", False, MXFP4, True),
        ("arm64", False, BF16, False),
        ("x86_64", True, IQ2_XXS, False),
        ("x86_64", True, MXFP8, False),
    ],
)
def test_the_repacked_types_per_cpu(tmp_path, monkeypatch, machine, amx, ggml_type, repacked):
    _machine(monkeypatch, machine, amx)
    model = _gguf(tmp_path / "t.gguf", [("blk.0.ffn_up.weight", ggml_type, 8)])
    assert (L._repacked_weight_bytes(model)[0] > 0) is repacked


def test_an_integrated_gpu_with_its_own_memory():
    # Ryzen AI MAX+ 395 with 96 of 128 GB set aside in the BIOS, then the same chip sharing all of it.
    assert L._igpu_own_memory_mib(108777, 32406) == 108777 - 32406
    assert L._igpu_own_memory_mib(120000, 128000) == 0
    assert L._igpu_own_memory_mib(33000, 32406) == 0
    assert L._igpu_own_memory_mib(33000, None) == 0


def test_an_unreadable_file_changes_nothing(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"GGUF\x03\x00\x00\x00")
    assert not _exceeds(str(bad), 1)
    assert not _exceeds(str(tmp_path / "missing.gguf"), 1)


@pytest.mark.parametrize(
    "avail_mib, can, want", [(50, True, True), (200, True, False), (50, False, False)]
)
def test_the_cpu_retry_after_a_failed_gpu_start(moe, monkeypatch, avail_mib, can, want):
    """The retry has no device, so the card's host buffer that kept the file mapped is gone."""
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda *a, **k: avail_mib)
    )
    cmd = LlamaCppBackend._cpu_isolated_replay(
        ["llama-server", "-m", moe, "--n-gpu-layers", "99"], {}, {"supports_no_repack": can}
    )
    assert cmd[-2:] == ["--device", "none"] or cmd[-1] == "--no-repack"
    assert ("--no-repack" in cmd) is want
