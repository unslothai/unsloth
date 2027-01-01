# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
gp = pytest.importorskip("unsloth.models.gguf_packed")

VOCAB = 5000


def _write_gguf(path: Path):
    writer = gguf.GGUFWriter(str(path), arch = "llama")
    writer.add_string("general.name", "tiny é中")
    writer.add_uint32("llama.block_count", 1)
    writer.add_uint32("llama.context_length", 128)
    writer.add_uint32("llama.embedding_length", 64)
    writer.add_uint32("llama.feed_forward_length", 128)
    writer.add_uint32("llama.attention.head_count", 4)
    writer.add_uint32("llama.attention.head_count_kv", 4)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_bool("llama.flag", True)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    tokens = [f"t{i}" for i in range(VOCAB - 4)] + ["", "Ġé", "中文", "<|x|>"]
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("tokenizer.ggml.token_type", [1] * (VOCAB - 1) + [3])
    writer.add_array("tokenizer.ggml.scores", [-(i / 7.0) for i in range(VOCAB)])
    writer.add_array("tokenizer.ggml.merges", [f"t t{i}" for i in range(VOCAB // 2)])
    writer.add_uint32("tokenizer.ggml.eos_token_id", VOCAB - 1)
    writer.add_array("llama.small_ints", [3, 1, 2])
    writer.add_array("llama.one", ["only"])
    writer.add_array("llama.empty", [])
    writer.add_array("llama.bools", [bool(i % 3) for i in range(100)])
    writer.add_array("llama.floats64", [float(i) / 3 for i in range(100)])
    writer.add_array("llama.short_strings", ["a", "bé"])
    writer.add_tensor("token_embd.weight", np.zeros((VOCAB, 64), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _same(
    a,
    b,
    where = "$",
):
    assert type(a) is type(b), (where, type(a), type(b))
    if isinstance(a, dict):
        assert list(a) == list(b), where
        for key in a:
            _same(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for index, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{index}]")
    else:
        assert a == b, (where, a, b)


@pytest.fixture
def tiny(tmp_path):
    import transformers.modeling_gguf_pytorch_utils as module

    path = tmp_path / "tiny.gguf"
    _write_gguf(path)
    gp._install_gguf_metadata_memo()
    return module, str(path)


def test_load_gguf_checkpoint_reads_the_vocabulary_in_bulk(tiny, monkeypatch):
    module, path = tiny
    stock = module.load_gguf_checkpoint(
        path, return_tensors = False
    )  # no load open: the stock reader
    parts = []
    get_field_parts = gguf.GGUFReader._get_field_parts

    def counting(self, *args, **kwargs):
        parts.append(1)
        return get_field_parts(self, *args, **kwargs)

    monkeypatch.setattr(gguf.GGUFReader, "_get_field_parts", counting)
    with gp._gguf_metadata_memo():
        fast = module.load_gguf_checkpoint(path, return_tensors = False)
    _same(stock, fast)
    assert len(fast["tokenizer"]["tokens"]) == VOCAB
    # Element by element the vocabulary alone is over 10k calls; in bulk it is one per short field.
    assert len(parts) < 100


def test_legacy_reader_sees_output_on_a_later_shard(tiny, tmp_path):
    module, path = tiny
    first = tmp_path / "tiny-00001-of-00002.gguf"
    Path(path).rename(first)
    # Reading just the tokenizer must not need the other shard.
    with gp._gguf_metadata_memo():
        assert len(module.load_gguf_checkpoint(str(first))["tokenizer"]["tokens"]) == VOCAB

    second = tmp_path / "tiny-00002-of-00002.gguf"
    writer = gguf.GGUFWriter(str(second), arch = "llama")
    writer.add_tensor("output.weight", np.ones((VOCAB, 64), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with gp._scanning_gguf_splits(), gp._gguf_metadata_memo():
        config = module.load_gguf_checkpoint(str(first))["config"]
    assert config["tie_word_embeddings"] is False


def test_fast_reader_fields_match_the_stock_reader(tiny):
    from unsloth.models.gguf_fast_metadata import _BULK, _fast_reader_class

    _, path = tiny
    stock, fast = gguf.GGUFReader(path), _fast_reader_class()(path)
    assert list(stock.fields) == list(fast.fields)
    assert [t.name for t in stock.tensors] == [t.name for t in fast.tensors]
    assert stock.data_offset == fast.data_offset
    for name, field in stock.fields.items():
        other = fast.fields[name]
        if hasattr(
            field, "contents"
        ):  # gguf >= 0.16; older readers are covered through load_gguf_checkpoint
            assert other.contents() == field.contents(), name
        assert other.offset == field.offset
        bulk = other.types[-1] is _BULK
        assert bulk == (field.types[0] == gguf.GGUFValueType.ARRAY and len(field.data) >= 64), name


def test_read_metadata_matches_the_stock_reader(tiny):
    reader = pytest.importorskip("transformers.integrations.gguf.reader")
    if not hasattr(reader, "_read_metadata"):
        pytest.skip(
            reason = "transformers < 5.18 has no reader._read_metadata; nothing is patched there"
        )
    _, path = tiny
    asked = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")
    stock = [reader._read_metadata(reader._mapped(path), path, arrays) for arrays in ((), asked)]
    stock_names = reader.read_gguf_metadata(path)
    assert getattr(reader._read_metadata, "_unsloth_fast_gguf", False)
    with gp._gguf_metadata_memo():
        fast = [reader._read_metadata(reader._mapped(path), path, arrays) for arrays in ((), asked)]
        _same(stock_names, reader.read_gguf_metadata(path))
    _same(stock, fast)
    assert stock[0][0]["tokenizer.ggml.tokens"] == VOCAB
    assert len(stock[1][0]["tokenizer.ggml.tokens"]) == VOCAB


def test_a_broken_file_raises_the_stock_error(tmp_path):
    from unsloth.models.gguf_fast_metadata import _open_reader

    path = tmp_path / "bad.gguf"
    path.write_bytes(b"NOPE" + b"\0" * 64)
    with pytest.raises(ValueError, match = "GGUF magic invalid"):
        _open_reader(str(path))


def test_copy_parsed_is_a_deepcopy():
    from unsloth.models.gguf_fast_metadata import copy_parsed

    shared = [1, 2]
    parsed = {
        "config": {"a": 1, "rope": {"x": [1.5, None]}, "s": shared, "t": shared, "tup": (1, "a")},
        "tokenizer": {"tokens": [f"t{i}" for i in range(1000)], "nested": [[1], {"k": "v"}]},
        "odd": np.arange(3),
    }
    got, want = copy_parsed(parsed), copy.deepcopy(parsed)
    assert got["odd"].tolist() == want["odd"].tolist() and got["odd"] is not parsed["odd"]
    got.pop("odd"), want.pop("odd")
    _same(got, want)
    assert got["config"]["s"] is got["config"]["t"] and got["config"]["s"] is not shared
    assert got["tokenizer"]["tokens"] is not parsed["tokenizer"]["tokens"]
    assert got["tokenizer"]["nested"][0] is not parsed["tokenizer"]["nested"][0]
