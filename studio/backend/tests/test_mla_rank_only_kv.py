# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama.cpp runs a model as MLA only when its GGUF carries BOTH MLA head lengths
(llama-hparams.cpp:llama_hparams::is_mla; deepseek2 reads them as optional). Older
DeepSeek-R1 / V3 / V3-0324 conversions carry kv_lora_rank alone and get the full
per-head K and V cache, so pricing them as MLA under-reserved the KV by 40%."""

import struct

import pytest

from core.inference.llama_cpp import LlamaCppBackend

MIB = 1 << 20
GIB = 1 << 30


def _kv(key: str, value) -> bytes:
    k = key.encode()
    head = struct.pack("<Q", len(k)) + k
    if isinstance(value, str):
        v = value.encode()
        return head + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v
    return head + struct.pack("<I", 4) + struct.pack("<I", int(value))


def _write_gguf(path, arch: str, fields: dict) -> str:
    kvs = [_kv("general.architecture", arch)]
    kvs += [_kv(f"{arch}.{key}", value) for key, value in fields.items()]
    with open(path, "wb") as handle:
        handle.write(struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs)))
        for kv in kvs:
            handle.write(kv)
    return str(path)


def _read(path) -> LlamaCppBackend:
    probe = object.__new__(LlamaCppBackend)
    probe._model_identifier = "publisher/model"
    probe._read_gguf_metadata(str(path))
    return probe


# Header fields as published (unsloth/DeepSeek-R1-GGUF vs unsloth/DeepSeek-R1-GGUF-UD, V3.1).
_DS_COMMON = {
    "block_count": 61,
    "context_length": 163840,
    "embedding_length": 7168,
    "attention.head_count": 128,
    "attention.q_lora_rank": 1536,
    "attention.kv_lora_rank": 512,
    "rope.dimension_count": 64,
}
DS_RANK_ONLY = {
    **_DS_COMMON,
    "attention.head_count_kv": 128,
    "attention.key_length": 192,
    "attention.value_length": 128,
}
DS_BOTH = {
    **_DS_COMMON,
    "attention.head_count_kv": 1,
    "attention.key_length": 576,
    "attention.value_length": 512,
    "attention.key_length_mla": 192,
    "attention.value_length_mla": 128,
}
# Two layers, four heads: the tiny GGUFs a CPU llama.cpp (b13146) loaded at -c 32768 logged
# "K (f16): 96.00 MiB, V (f16): 64.00 MiB" rank-only and "K (f16): 72.00 MiB, V (f16): 0.00 MiB" with both.
_TINY = {
    "block_count": 2,
    "context_length": 4096,
    "embedding_length": 256,
    "attention.head_count": 4,
    "attention.q_lora_rank": 64,
    "attention.kv_lora_rank": 512,
    "rope.dimension_count": 64,
}
TINY_RANK_ONLY = {
    **_TINY,
    "attention.head_count_kv": 4,
    "attention.key_length": 192,
    "attention.value_length": 128,
}
TINY_BOTH = {
    **_TINY,
    "attention.head_count_kv": 1,
    "attention.key_length": 576,
    "attention.value_length": 512,
    "attention.key_length_mla": 192,
    "attention.value_length_mla": 128,
}


def _full_kv(
    layers,
    cells,
    heads,
    k,
    v,
    bpe = 2,
):
    return layers * cells * heads * (k + v) * bpe


def _mla_kv(
    layers,
    cells,
    k,
    bpe = 2,
):
    return layers * cells * k * bpe


# (row id, arch, header, f16 KV bytes at 32768 cells as llama.cpp allocates them, llama.cpp MLA?)
ROWS = [
    ("deepseek_r1_rank_only", "deepseek2", DS_RANK_ONLY, _full_kv(61, 32768, 128, 192, 128), False),
    ("deepseek_r1_ud_both", "deepseek2", DS_BOTH, _mla_kv(61, 32768, 576), True),
    ("tiny_rank_only_llamacpp_160mib", "deepseek2", TINY_RANK_ONLY, 160 * MIB, False),
    ("tiny_both_llamacpp_72mib", "deepseek2", TINY_BOTH, 72 * MIB, True),
    (
        # One MLA length is not MLA either (is_mla needs both).
        "deepseek_key_length_mla_only",
        "deepseek2",
        {**DS_RANK_ONLY, "attention.key_length_mla": 192},
        _full_kv(61, 32768, 128, 192, 128),
        False,
    ),
    (
        # minicpm3 reads kv_lora_rank but never the MLA lengths: always the full cache.
        "minicpm3_rank_only",
        "minicpm3",
        {
            "block_count": 62,
            "context_length": 32768,
            "embedding_length": 2560,
            "attention.head_count": 40,
            "attention.head_count_kv": 40,
            "attention.key_length": 96,
            "attention.value_length": 64,
            "attention.kv_lora_rank": 256,
            "attention.q_lora_rank": 768,
        },
        _full_kv(62, 32768, 40, 96, 64),
        False,
    ),
    (
        "llama_control",
        "llama",
        {
            "block_count": 32,
            "context_length": 131072,
            "embedding_length": 4096,
            "attention.head_count": 32,
            "attention.head_count_kv": 8,
            "attention.key_length": 128,
            "attention.value_length": 128,
        },
        _full_kv(32, 32768, 8, 128, 128),
        False,
    ),
]


@pytest.fixture(autouse = True)
def _offline(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_OFFLINE", "1")


@pytest.mark.parametrize("row,arch,fields,expected,is_mla", ROWS, ids = [r[0] for r in ROWS])
def test_kv_estimate_matches_llama_cpp_allocation(tmp_path, row, arch, fields, expected, is_mla):
    probe = _read(_write_gguf(tmp_path / f"{row}.gguf", arch, fields))
    assert probe._can_estimate_kv()
    assert probe._estimate_kv_cache_bytes(32768, "f16") == expected
    assert (probe._kv_lora_rank is not None) is is_mla


@pytest.mark.parametrize("row,arch,fields,expected,is_mla", ROWS, ids = [r[0] for r in ROWS])
def test_symmetric_kv_follows_is_mla(tmp_path, row, arch, fields, expected, is_mla):
    # llama-context.cpp: is_mla() || deepseek4 || deepseek41 rejects K != V; plain K/V accepts it.
    probe = _read(_write_gguf(tmp_path / f"{row}.gguf", arch, fields))
    assert probe._target_kv_symmetry() is is_mla


@pytest.mark.parametrize("arch", ["deepseek4", "deepseek41"])
def test_deepseek4_family_stays_symmetric_without_mla_keys(tmp_path, arch):
    fields = {
        "block_count": 43,
        "context_length": 1048576,
        "embedding_length": 4096,
        "attention.head_count": 64,
        "attention.head_count_kv": 1,
        "attention.key_length": 512,
        "attention.value_length": 512,
    }
    probe = _read(_write_gguf(tmp_path / "v4.gguf", arch, fields))
    assert probe._kv_lora_rank is None
    assert probe._target_kv_symmetry() is True


def test_rank_only_header_keeps_both_lengths_none(tmp_path):
    probe = _read(_write_gguf(tmp_path / "r1.gguf", "deepseek2", DS_RANK_ONLY))
    assert probe._key_length_mla is None and probe._value_length_mla is None
    both = _read(_write_gguf(tmp_path / "ud.gguf", "deepseek2", DS_BOTH))
    assert (both._key_length_mla, both._value_length_mla, both._kv_lora_rank) == (192, 128, 512)


def test_rereading_a_both_lengths_header_after_rank_only_is_mla_again(tmp_path):
    probe = _read(_write_gguf(tmp_path / "r1.gguf", "deepseek2", DS_RANK_ONLY))
    probe._read_gguf_metadata(_write_gguf(tmp_path / "ud.gguf", "deepseek2", DS_BOTH))
    assert probe._kv_lora_rank == 512
    assert probe._estimate_kv_cache_bytes(32768, "f16") == _mla_kv(61, 32768, 576)


@pytest.mark.parametrize(
    "k,v,expected",
    [
        (192, 128, True),
        (192, None, False),
        (None, 128, False),
        (0, 128, False),
        (None, None, False),
    ],
)
def test_gguf_is_mla_needs_both_lengths(k, v, expected):
    from core.inference.llama_cpp import _gguf_is_mla
    assert _gguf_is_mla(k, v) is expected


def test_auto_ctx_for_rank_only_r1_fits_the_real_cache(tmp_path):
    # DeepSeek-R1 UD-IQ1_S (130.6 GiB, rank-only header) on 4 x 80 GB pooled.
    probe = _read(_write_gguf(tmp_path / "r1.gguf", "deepseek2", DS_RANK_ONLY))
    weights = int(130.6 * GIB)
    mib = 4 * 80 * 1024
    ctx = probe._fit_context_to_vram(163840, mib, weights, "f16", pooled = True, total_mib = mib)
    real_kv = _full_kv(61, ctx, 128, 192, 128)
    assert weights + real_kv <= mib * MIB
    # Priced as MLA K-only (the old reading) the same budget picked about 64K, which needs ~299 GiB of KV.
    assert ctx < 48 * 1024
