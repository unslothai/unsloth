# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    if hasattr(gp, "_install_gguf_metadata_memo"):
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
        try:
            module.load_gguf_checkpoint(path, return_tensors = True)
        except Exception:
            pass
    assert len(parses) == 2


def test_a_gguf_load_call_parses_the_metadata_once(counted, tmp_path):
    module, path, parses = counted
    reads = []

    @gp.gguf_packed_config_scope
    def from_pretrained(model_name, **kwargs):
        for _ in range(4):
            reads.append(module.load_gguf_checkpoint(path, return_tensors = False)["config"])
        return None, None

    from_pretrained(str(tmp_path), gguf_file = "tiny.gguf", local_files_only = True)
    assert len(reads) == 4 and all(r == reads[0] for r in reads)
    assert len(parses) == 1


def test_names_transformers_bound_at_import_are_wrapped(monkeypatch):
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


@pytest.fixture
def no_stock_vocabulary(monkeypatch):
    """The stock reader's parse of an array field fails on a vocabulary, so a load that uses it is found out."""
    from gguf.gguf_reader import GGUFReader

    stock = GGUFReader._get_field_parts

    def guarded(self, offs, raw_type):
        if raw_type == gguf.GGUFValueType.ARRAY:
            count = int(self._get(offs + 4, np.uint64)[0])
            assert count < 64, f"the stock reader parses an array of {count} entries"
        return stock(self, offs, raw_type)

    monkeypatch.setattr(GGUFReader, "_get_field_parts", guarded)


def _write_rope_gguf(path, factors):
    writer = gguf.GGUFWriter(str(path), arch = "llama")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(300)])
    writer.add_array("tokenizer.ggml.token_type", [1] * 300)
    if factors is not None:
        writer.add_tensor("rope_freqs.weight", np.array(factors, dtype = np.float32))
    writer.add_tensor("token_embd.weight", np.zeros((300, 64), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("factors", [None, [1.0, 2.5, 8.0]])
def test_rope_factors_are_read_without_the_vocabulary(no_stock_vocabulary, tmp_path, factors):
    path = tmp_path / "rope.gguf"
    _write_rope_gguf(path, factors)
    found = gp._read_gguf_rope_freqs(str(path))
    assert (None if found is None else found.tolist()) == factors


def test_the_tokenizer_scope_shares_one_parse(counted, no_stock_vocabulary, monkeypatch, tmp_path):
    from unsloth import _gguf_load

    module, path, parses = counted
    monkeypatch.setattr(gguf, "GGUFReader", gguf.gguf_reader.GGUFReader)
    with _gguf_load._gguf_tokenizer_scope(str(tmp_path), None, True):
        first = module.load_gguf_checkpoint(path, return_tensors = False)
        memo = gp._GGUF_METADATA_MEMO.get()
        assert len(memo) == 1
        # The model load around a tokenizer load, or a load handed on to another class, keeps what was parsed.
        with gp._gguf_metadata_memo():
            assert gp._GGUF_METADATA_MEMO.get() is memo
            assert module.load_gguf_checkpoint(path, return_tensors = False) == first
        assert gp._GGUF_METADATA_MEMO.get() is memo
    assert gp._GGUF_METADATA_MEMO.get() is None


def test_the_cpu_loader_parses_the_metadata_once(tmp_path):
    import os
    import subprocess
    import sys

    path = tmp_path / "tiny.gguf"
    _write_gguf(path)
    script = """
import sys
import gguf.gguf_reader as reader
import unsloth
from unsloth import _cpu_init
import transformers.modeling_gguf_pytorch_utils as module

opened, init = [], reader.GGUFReader.__init__
def counting(self, *args, **kwargs):
    opened.append(type(self).__name__)
    init(self, *args, **kwargs)
reader.GGUFReader.__init__ = counting

def load(*args, **kwargs):
    for _ in range(3):
        module.load_gguf_checkpoint(sys.argv[1], return_tensors = False)
    return "model", "tokenizer"
_cpu_init._cpu_from_pretrained = load
for packed in (False, True):
    assert _cpu_init._cpu_load("folder", gguf_file = "tiny.gguf", gguf_packed = packed) == ("model", "tokenizer")
print("OPENED", opened)
"""
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_ALLOW_CPU"}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_GPU_PATH = "1",
        UNSLOTH_FORCE_CPU = "1",
        HF_HUB_OFFLINE = "1",
    )
    root = str(Path(gp.__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert "OPENED ['FastGGUFReader', 'FastGGUFReader']" in out.stdout, out.stdout[-2000:]


def test_a_reader_we_do_not_know_gets_every_part(monkeypatch):
    """transformers >= 5.28 names every part of a split GGUF. Only our reader opens the others by itself."""
    import transformers.modeling_gguf_pytorch_utils as module

    asked = []

    def load_gguf_checkpoint(gguf_checkpoint_path, return_tensors = False):
        asked.append(gguf_checkpoint_path)
        return {"config": {}, "tokenizer": {}, "tensors": {}}

    monkeypatch.setattr(module, "load_gguf_checkpoint", load_gguf_checkpoint)
    monkeypatch.setattr(gp, "_GGUF_METADATA_HOOKED", [])
    gp._install_gguf_metadata_memo()
    parts = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    with gp._gguf_metadata_memo(), gp._scanning_gguf_splits():
        module.load_gguf_checkpoint(parts, True)
    assert asked == [parts]
