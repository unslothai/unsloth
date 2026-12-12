# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A GGUF load reads the file's metadata (AutoConfig probes, the config, the tokenizer) with one gguf.GGUFReader
parse, not one per read; each caller still gets its own copy, and tensor reads are never served from it."""

from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
gp = pytest.importorskip("unsloth.models.gguf_packed")


def _write_gguf(path: Path):
    writer = gguf.GGUFWriter(str(path), arch = "llama")
    writer.add_string("general.name", "tiny")
    writer.add_uint32("llama.block_count", 1)
    writer.add_uint32("llama.context_length", 128)
    writer.add_uint32("llama.embedding_length", 64)
    writer.add_uint32("llama.feed_forward_length", 128)
    writer.add_uint32("llama.attention.head_count", 4)
    writer.add_uint32("llama.attention.head_count_kv", 4)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(300)])
    writer.add_array("tokenizer.ggml.token_type", [1] * 300)
    writer.add_array("tokenizer.ggml.merges", [f"t t{i}" for i in range(100)])
    writer.add_tensor("token_embd.weight", np.zeros((300, 64), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def counted(monkeypatch, tmp_path):
    import transformers.modeling_gguf_pytorch_utils as module

    path = tmp_path / "tiny.gguf"
    _write_gguf(path)
    if hasattr(
        gp, "_install_gguf_metadata_memo"
    ):  # absent before the memo: the load test counts every parse
        gp._install_gguf_metadata_memo()
        assert module.load_gguf_checkpoint.__wrapped__ is gp._GGUF_METADATA_HOOKED[0]
    parses = []
    reader = gguf.GGUFReader

    def counting(*args, **kwargs):
        parses.append(1)
        return reader(*args, **kwargs)

    monkeypatch.setattr(gguf, "GGUFReader", counting)
    return module, str(path), parses


def test_metadata_is_parsed_once_inside_a_load(counted):
    module, path, parses = counted
    with gp._gguf_metadata_memo():
        first = module.load_gguf_checkpoint(path, return_tensors = False)
        first["config"]["edited_by_caller"] = True
        first["tokenizer"]["tokens"].append("extra")
        again = [module.load_gguf_checkpoint(path, return_tensors = False) for _ in range(3)]
    assert len(parses) == 1
    for other in again:
        assert "edited_by_caller" not in other["config"]
        assert other["tokenizer"]["tokens"][-1] == "t299"
    plain = module.load_gguf_checkpoint(path, return_tensors = False)
    assert len(parses) == 2
    assert plain == again[0]


def test_no_memo_outside_a_load(counted):
    module, path, parses = counted
    for _ in range(3):
        module.load_gguf_checkpoint(path, return_tensors = False)
    assert len(parses) == 3


def test_a_new_load_or_a_changed_file_parses_again(counted, tmp_path):
    module, path, parses = counted
    with gp._gguf_metadata_memo():
        module.load_gguf_checkpoint(path, return_tensors = False)
    with gp._gguf_metadata_memo():
        module.load_gguf_checkpoint(path, return_tensors = False)
        other = tmp_path / "other.gguf"
        _write_gguf(other)
        module.load_gguf_checkpoint(str(other), return_tensors = False)
    assert len(parses) == 3


def test_tensor_reads_are_never_memoized(counted):
    module, path, parses = counted
    with gp._gguf_metadata_memo():
        module.load_gguf_checkpoint(path, return_tensors = False)
        try:  # transformers wants the model for a tensor read; only the parse count matters here
            module.load_gguf_checkpoint(path, return_tensors = True)
        except Exception:
            pass
    assert len(parses) == 2


def test_a_gguf_load_call_parses_the_metadata_once(counted, tmp_path):
    # The loader entry point (FastLanguageModel / FastModel.from_pretrained) opens the scope around the whole load.
    module, path, parses = counted
    reads = []

    @gp.gguf_packed_config_scope
    def from_pretrained(model_name, **kwargs):
        for _ in range(4):  # AutoConfig probes, the config, the tokenizer
            reads.append(module.load_gguf_checkpoint(path, return_tensors = False)["config"])
        return None, None

    from_pretrained(str(tmp_path), gguf_file = "tiny.gguf", local_files_only = True)
    assert len(reads) == 4 and all(r == reads[0] for r in reads)
    assert len(parses) == 1


def test_names_transformers_bound_at_import_are_wrapped(monkeypatch):
    # transformers 5.5 to 5.18: configuration_utils / tokenization_auto import load_gguf_checkpoint at module import.
    import sys
    import types

    import transformers.modeling_gguf_pytorch_utils as module

    original = getattr(module.load_gguf_checkpoint, "__wrapped__", module.load_gguf_checkpoint)
    monkeypatch.setattr(module, "load_gguf_checkpoint", original)
    monkeypatch.setattr(gp, "_GGUF_METADATA_HOOKED", [])
    bound = types.ModuleType("transformers._unsloth_test_bound")
    bound.load_gguf_checkpoint = original
    monkeypatch.setitem(sys.modules, bound.__name__, bound)
    gp._install_gguf_metadata_memo()
    assert module.load_gguf_checkpoint is not original
    assert bound.load_gguf_checkpoint is module.load_gguf_checkpoint
