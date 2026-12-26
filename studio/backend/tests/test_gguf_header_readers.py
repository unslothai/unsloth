# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every Studio reader of a GGUF header goes through one walk: what each one answers for a cut-off
or damaged file, and that none of them reads a tokenizer entry by entry."""

from __future__ import annotations

import io
import struct

import pytest

from core.inference import audio_cpp_models, diffusion_content, engram_tables
from core.rag import embed_llama_server
from utils.models import gguf_lora
from utils.models import gguf_metadata as gm

STRING, ARRAY, U32, BOOL = 8, 9, 4, 7
TENSOR = b"model.diffusion_model.img_in.weight"


def _s(raw: bytes) -> bytes:
    return struct.pack("<Q", len(raw)) + raw


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _u32_array(*values: int) -> bytes:
    return struct.pack(f"<IQ{len(values)}I", U32, len(values), *values)


def _tokens(count: int) -> bytes:
    return struct.pack("<IQ", STRING, count) + b"".join(_s(b"t%d" % i) for i in range(count))


def _gguf(*kvs, tensors = ()) -> bytes:
    out = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    out += b"".join(_s(key) + _u32(vtype) + value for key, vtype, value in kvs)
    return out + b"".join(_s(name) + struct.pack("<I2QIQ", 2, 64, 32, 1, 0) for name in tensors)


def _file(
    tmp_path,
    data: bytes,
    name = "m.gguf",
) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


ARCH = (b"general.architecture", STRING, _s(b"nomic-bert"))


@pytest.fixture
def walked(monkeypatch):
    """The sizes of the string arrays skipped in one buffered walk."""
    sizes: list[int] = []
    real = gm.skip_gguf_strings
    monkeypatch.setattr(gm, "skip_gguf_strings", lambda f, n: sizes.append(n) or real(f, n))
    return sizes


def test_audio_cpp_and_embedder_headers_skip_a_tokenizer_in_one_walk(tmp_path, walked):
    data = _gguf(ARCH, (b"tokenizer.ggml.tokens", ARRAY, _tokens(5000)))
    header = audio_cpp_models.parse_header(io.BytesIO(data))
    assert (header.architecture, header.complete) == ("nomic-bert", True)
    assert walked == [5000]
    walked.clear()
    assert embed_llama_server._gguf_pooling(_file(tmp_path, data)) == "mean"
    assert walked == [5000]


def test_an_arch_uint_before_the_tokenizer_is_read_without_crossing_it(tmp_path, walked):
    path = _file(
        tmp_path,
        _gguf(
            ARCH,
            (b"nomic-bert.context_length", U32, _u32(2048)),
            (b"nomic-bert.pooling_type", U32, _u32(2)),
            (b"tokenizer.ggml.tokens", ARRAY, _tokens(50)),
        ),
    )
    assert gm.read_gguf_arch_uint(path, "context_length") == 2048
    assert embed_llama_server._gguf_pooling(path) == "cls"
    assert walked == []


def test_a_cut_off_header_keeps_what_each_reader_kept(tmp_path):
    path = _file(
        tmp_path,
        _gguf(
            ARCH,
            (b"nomic-bert.context_length", U32, _u32(2048)),
            (b"general.type", STRING, _s(b"adapter")),
            (b"split.no", U32, _u32(1)),
        )[:-6],
    )
    assert gm.read_gguf_general_metadata(path) == {
        "general.architecture": "nomic-bert",
        "general.type": "adapter",
    }
    assert gm.read_gguf_context_length(path) == 2048
    assert gguf_lora.is_adapter_gguf(path)
    header = audio_cpp_models.read_local_header(path)
    assert (header.architecture, header.complete) == ("nomic-bert", False)
    # These cannot tell a missing answer from one past the cut.
    assert gm.read_gguf_ints(path, {"split.no", "split.count"}) == {}
    assert gm.read_gguf_split_count(path) is None
    assert gm.gguf_has_mrope_sections(path) is None
    assert gm._gguf_shard_has_named_tensor(path, "token_embd.weight") is None
    assert diffusion_content._read_gguf_header(path) is None


def test_a_cut_off_tensor_table_still_classifies_a_diffusion_file(tmp_path):
    data = _gguf(ARCH, tensors = (TENSOR, b"second.weight"))
    shapes, meta = diffusion_content._read_gguf_header(_file(tmp_path, data[:-5]))
    assert shapes == {TENSOR.decode(): [32, 64]}
    assert meta == {"general.architecture": "nomic-bert"}


def test_an_array_under_the_split_count_key_is_not_a_count(tmp_path):
    path = _file(tmp_path, _gguf(ARCH, (b"split.count", ARRAY, _u32_array(2, 3))))
    assert gm.read_gguf_split_count(path) == 0


def test_a_damaged_length_reads_as_unreadable(tmp_path):
    """The length must not size a read: Python raises MemoryError for this one."""
    huge = struct.pack("<Q", 1 << 60)
    kv = _file(tmp_path, _gguf(ARCH, ARCH)[: -len(_s(ARCH[0]) + _u32(8) + ARCH[2])] + huge)
    assert embed_llama_server._gguf_pooling(kv) == "mean"
    table = _file(tmp_path, _gguf(ARCH, tensors = (TENSOR,)), "table.gguf")
    with open(table, "r+b") as f:
        f.seek(len(_gguf(ARCH)))
        f.write(huge)
    assert engram_tables._ple_table_type(table) is None


@pytest.mark.parametrize("at", [8, 16])
def test_an_impossible_count_reads_as_unreadable(tmp_path, at):
    """The rest of the file is zeros, which parse as entries, so a walk without a bound runs on and on."""
    data = bytearray(_gguf(tensors = (TENSOR,)) + bytes(1 << 16))
    data[at : at + 8] = struct.pack("<Q", (1 << 20) + 1)
    path = _file(tmp_path, bytes(data))
    with open(path, "rb") as f:
        tensors, kvs = gm.read_gguf_counts(f)
        with pytest.raises(ValueError, match = "GGUF with 1048577"):
            next(gm.iter_gguf_kv(f, kvs) if at == 16 else gm.iter_gguf_tensors(f, tensors))
    assert gm._gguf_shard_has_named_tensor(path, "token_embd.weight") is None


def test_the_shared_memo_keeps_readers_and_keys_apart_until_the_file_changes(tmp_path):
    def data(size: int) -> bytes:
        return _gguf(
            ARCH,
            (b"nomic-bert.embedding_length", U32, _u32(size)),
            (b"nomic-bert.nextn_predict_layers", U32, _u32(1)),
            (b"clip.has_audio_encoder", BOOL, b"\1"),
        )

    path = _file(tmp_path, data(768))
    for _ in range(2):
        assert gm.read_gguf_embedding_length(path) == 768
        assert gm.read_gguf_nextn_predict_layers(path) == 1
        assert gm.read_mmproj_audio_capability(path) is True
        assert gm.read_mmproj_vision_capability(path) is None
        assert gm.read_gguf_architecture(path) == "nomic-bert"
    _file(tmp_path, data(1024) + b"\0")
    assert gm.read_gguf_embedding_length(path) == 1024
