# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GGUF tensors are read by several threads: same bytes, dtypes and shapes as transformers' own copy."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch

_FILE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "gguf_fast_read.py"
_spec = importlib.util.spec_from_file_location("_unsloth_gguf_fast_read_under_test", _FILE)
fast = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fast)

try:
    import transformers.integrations.gguf.reader as reader
except ImportError:  # transformers < 5.18
    reader = None


def _map(path, mode = "r"):
    return fast._remember_file(lambda name: np.memmap(name, mode = mode, dtype = np.uint8))(path)


@pytest.fixture
def blob(tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "_BLOCK", 1 << 12)
    monkeypatch.setattr(fast, "_MIN_BYTES", 1 << 13)
    monkeypatch.setattr(fast, "_PIECE", 3 << 12)
    monkeypatch.setattr(fast, "_TRIAL_BYTES", 5 << 12)
    monkeypatch.setattr(fast, "_CHOICES", {})
    data = np.random.default_rng(0).integers(0, 256, 200_003, dtype = np.uint8)
    path = tmp_path / "model.gguf"
    path.write_bytes(data.tobytes())
    return data, _map(path)


@pytest.fixture
def patched(monkeypatch):
    if reader is None:
        pytest.skip("transformers has no GGUF reader of its own")
    calls = []
    original = reader.LazyGgufTensor.__getitem__

    def stock(self, index):
        calls.append(self)
        return original(self, index)

    monkeypatch.setattr(reader.LazyGgufTensor, "__getitem__", stock)
    monkeypatch.setattr(reader, "_mapped", reader._mapped)
    assert fast.install_parallel_gguf_reads(reader) and fast.install_parallel_gguf_reads(reader)
    return calls


@pytest.mark.parametrize(
    "start, size", [(0, 200_003), (1, 150_001), (4096, 8192), (77_777, 99_999)]
)
def test_same_bytes(blob, start, size):
    data, mapped = blob
    # A slice of a slice, as expert parallel loading cuts a stack.
    got = fast.read_mapped_bytes(mapped[start:][:size])
    assert got.dtype == torch.uint8 and np.array_equal(got.numpy(), data[start : start + size])


def test_unusual_views_take_the_stock_copy(blob):
    data, mapped = blob
    assert fast.read_mapped_bytes(mapped[:100]) is None  # small
    assert fast.read_mapped_bytes(mapped[::2]) is None
    assert fast.read_mapped_bytes(data) is None  # not a file
    assert fast.read_mapped_bytes(torch.from_numpy(data)) is None
    assert fast.read_mapped_bytes(np.memmap(mapped.filename, mode = "r", dtype = np.uint8)) is None
    private = _map(mapped.filename, "c")
    private[:] = 0
    assert fast.read_mapped_bytes(private) is None


@pytest.mark.skipif(os.name == "nt", reason = "Windows keeps a mapped file in place")
def test_a_replaced_file_takes_the_stock_copy(blob):
    data, mapped = blob
    other = Path(mapped.filename).with_suffix(".new")
    changed = data.copy()
    changed[100] ^= 255
    other.write_bytes(changed.tobytes())
    stat = os.stat(mapped.filename)
    os.utime(other, ns = (stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(other, mapped.filename)
    assert fast.read_mapped_bytes(mapped[:]) is None


@pytest.mark.parametrize("error", [OSError, EOFError, ValueError, MemoryError, None])
@pytest.mark.parametrize("threads", [1, 8])
def test_any_failed_block_takes_the_stock_copy(blob, monkeypatch, error, threads):
    data, mapped = blob
    monkeypatch.setattr(fast._ThreadChoice, "next", lambda self: threads)
    if error is None:  # a file cut short
        monkeypatch.setattr(fast, "_identity", lambda file: mapped._unsloth_identity)
        real = open

        def cut(path, *args, **kwargs):
            Path(short).write_bytes(data[:100_000].tobytes())
            return real(short, *args, **kwargs)

        short = str(mapped.filename) + ".short"
        monkeypatch.setattr(fast, "open", cut, raising = False)
    else:
        read = fast._read_block

        def fail_late(path, offset, target, identity):
            if offset + len(target) == len(data):
                raise error("late")
            read(path, offset, target, identity)

        monkeypatch.setattr(fast, "_read_block", fail_late)
    assert fast.read_mapped_bytes(mapped[:]) is None


@pytest.mark.parametrize("ggml_type", [0, 1, 30, 2])
def test_tensors_equal_transformers_own(blob, patched, ggml_type):
    data, mapped = blob
    view = mapped[32 : 32 + 64_000]
    dtype = reader._TORCH_DTYPE.get(ggml_type)
    shape = (10, 6_400 // (dtype.itemsize if dtype else 1))
    lazy = reader.LazyGgufTensor(view, ggml_type, shape)
    got = lazy[...]
    assert not patched
    lazy[0]  # an index other than [...] is left to transformers
    assert len(patched) == 1
    patched.clear()
    want = torch.from_numpy(data[32 : 32 + 64_000].copy())
    want = want.view(dtype) if dtype else want
    assert got.dtype == want.dtype and got.shape == shape
    assert torch.equal(got.reshape(-1).view(torch.uint8), want.view(torch.uint8))
    got.zero_()  # a private copy: the file and later reads keep their values
    assert torch.equal(lazy[...].reshape(-1).view(torch.uint8), want.view(torch.uint8))


def test_a_whole_file_loads_through_the_patched_reader(blob, patched):
    data, mapped = blob
    info = reader.TensorInfo("t", (40, 400), 0, 64, 64_000)
    header = reader.GgufHeader(str(mapped.filename), "llama", (info,), 32)
    got = reader.load_gguf_state_dict(header)["t"][...]
    assert not patched
    assert np.array_equal(got.reshape(-1).view(torch.uint8).numpy(), data[96 : 96 + 64_000])


def test_off_switch_and_failed_reads_use_the_stock_copy(blob, patched, monkeypatch):
    data, mapped = blob
    lazy = reader.LazyGgufTensor(mapped[:64_000], 2, (64_000,))
    monkeypatch.setenv("UNSLOTH_GGUF_PARALLEL_READ", "0")
    assert np.array_equal(lazy[...].numpy(), data[:64_000]) and len(patched) == 1
    monkeypatch.delenv("UNSLOTH_GGUF_PARALLEL_READ")

    def refuse(*args, **kwargs):
        raise OSError("gone")

    monkeypatch.setattr(fast, "open", refuse, raising = False)
    assert np.array_equal(lazy[...].numpy(), data[:64_000]) and len(patched) == 2


@pytest.mark.parametrize("speed", [{1: 100, 8: 60}, {1: 100, 8: 900}])
def test_a_drive_keeps_the_faster_way(speed):
    """A hard disk where eight readers seek against each other stays with one; a fast drive uses all."""
    choice = fast._ThreadChoice(8)
    faster = max(speed, key = speed.get)

    def read(nbytes):
        threads = choice.next()
        choice.record(threads, nbytes, nbytes / speed[threads])
        return threads

    tried = [read(fast._PIECE) for _ in range(4)]
    assert sorted(tried) == [1, 1, 8, 8]
    assert {read(fast._PIECE) for _ in range(20)} == {faster}
    read(fast._TRIAL_EVERY)
    assert {read(fast._PIECE) for _ in range(4)} == {
        1,
        8,
    }  # checked again: the page cache may have run out
    assert read(fast._PIECE) == faster


def test_the_choice_is_per_file_system_and_used(blob):
    data, mapped = blob
    for _ in range(3):
        assert np.array_equal(fast.read_mapped_bytes(mapped[:]).numpy(), data)
    (choice,) = fast._CHOICES.values()
    assert choice.best in (1, choice.threads)
