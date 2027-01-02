# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
pytest.importorskip("diffusers.quantizers.gguf.utils")
mlu = pytest.importorskip("diffusers.models.model_loading_utils")
sfu = pytest.importorskip("diffusers.loaders.single_file_utils")

from core.inference import diffusion_fast_load as fl  # noqa: E402
from core.inference import diffusion_gguf_mmap as gm  # noqa: E402
from core.inference import diffusion_load_stop as ls  # noqa: E402
from core.inference import gguf_threaded_read as tr  # noqa: E402
from core.inference import page_read_ahead  # noqa: E402

T = gguf.GGMLQuantizationType
WINDOWS = sys.platform == "win32"


class Stopped(RuntimeError):
    pass


@pytest.fixture(autouse = True)
def windows(monkeypatch):
    monkeypatch.delenv(tr.GGUF_READ_THREADS_ENV, raising = False)
    monkeypatch.setattr(tr, "_CHUNK_BYTES", 64 << 10)
    monkeypatch.setattr(gm, "gguf_mmap_enabled", lambda: False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda path: True)
    monkeypatch.setattr(tr.os, "cpu_count", lambda: 6)
    gm.uninstall_gguf_mmap()
    yield
    gm.uninstall_gguf_mmap()


@pytest.fixture
def path(tmp_path):
    rng = np.random.default_rng(0)
    writer = gguf.GGUFWriter(str(tmp_path / "m.gguf"), "flux")
    for i, kind in enumerate((T.Q8_0, T.Q4_0, T.BF16)):
        raw = gguf.quants.quantize(rng.standard_normal((300, 1024)).astype(np.float32), kind)
        writer.add_tensor(f"blocks.{i}.weight", raw, raw_shape = raw.shape, raw_dtype = kind)
    writer.add_tensor("norm.weight", rng.standard_normal(77).astype(np.float32))
    writer.add_tensor("proj.bias", rng.standard_normal((3, 5)).astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(tmp_path / "m.gguf")


@pytest.fixture
def reads(monkeypatch):
    seen = []
    real = fl.read_exactly

    def read_exactly(handle, offset, view):
        seen.append((threading.current_thread(), offset, len(view)))
        time.sleep(0.002)
        real(handle, offset, view)

    monkeypatch.setattr(fl, "read_exactly", read_exactly)
    return seen


def _reader_threads():
    return [t for t in threading.enumerate() if t.name.startswith("unsloth-gguf-read")]


def test_same_weights_as_the_stock_reader_on_several_threads(path, reads):
    stock = mlu.load_gguf_checkpoint(path)
    assert gm.install_gguf_mmap() is True
    if hasattr(stock, "metadata"):
        header = mlu.load_gguf_checkpoint(path, return_tensors = False)
        assert not header and header.metadata == stock.metadata and not reads
    got = sfu.load_single_file_checkpoint(path)
    if hasattr(stock, "metadata"):
        assert got.metadata == stock.metadata
    assert list(got) == list(stock)
    for name, want in stock.items():
        have = got[name]
        assert type(have) is type(want) and have.dtype == want.dtype, name
        assert have.shape == want.shape, name
        assert getattr(have, "quant_type", None) == getattr(want, "quant_type", None), name
        plain = have.as_subclass(torch.Tensor)
        assert torch.equal(plain, want.as_subclass(torch.Tensor)), name
        plain.zero_()
    assert len({thread for thread, _at, _size in reads}) > 1
    assert sum(size for *_rest, size in reads) == sum(
        t.as_subclass(torch.Tensor).numel() * t.element_size() for t in stock.values()
    )
    assert all(
        at // tr._CHUNK_BYTES == (at + size - 1) // tr._CHUNK_BYTES for _t, at, size in reads
    )
    assert not _reader_threads()


def test_a_slow_drive_is_read_in_file_order_by_the_load_itself(path, reads, monkeypatch):
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda path: False)
    gm.install_gguf_mmap()
    mlu.load_gguf_checkpoint(path)
    assert {thread for thread, _at, _size in reads} == {threading.current_thread()}
    assert [at for _t, at, _size in reads] == sorted(at for _t, at, _size in reads)


@pytest.mark.parametrize("fast", [True, False])
def test_stop_ends_the_read_at_once(path, reads, monkeypatch, fast):
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda path: fast)
    monkeypatch.setattr(tr, "_STOP_POLL_S", 0.001)
    monkeypatch.setattr(tr, "_CHUNK_BYTES", 4096)
    gm.install_gguf_mmap()

    def check():
        if len(reads) > 8:
            raise Stopped("stopped")

    opened = []
    monkeypatch.setattr(mlu, "open", lambda *a, **k: opened.append(a), raising = False)
    with ls.load_stop_scope(check), pytest.raises(Stopped):
        sfu.load_state_dict(path)
    assert not opened, "diffusers read the whole file as text"
    assert len(reads) < os.path.getsize(path) // 4096 // 2
    assert not _reader_threads()


@pytest.mark.parametrize("fast", [True, False])
def test_a_failing_read_ends_the_load(path, monkeypatch, fast):
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda path: fast)
    real = fl.read_exactly

    def read_exactly(handle, offset, view):
        if offset > 200_000:
            raise OSError("the device is not ready")
        real(handle, offset, view)

    monkeypatch.setattr(fl, "read_exactly", read_exactly)
    gm.install_gguf_mmap()
    with pytest.raises(OSError, match = "not ready"):
        mlu.load_gguf_checkpoint(path)
    with pytest.raises(OSError, match = "Unable to load weights"):
        sfu.load_state_dict(path)
    assert not _reader_threads()


def test_missing_and_short_files_fail_as_before(path):
    stock = mlu.load_gguf_checkpoint
    gm.install_gguf_mmap()
    with open(path, "r+b") as handle:
        handle.truncate(os.path.getsize(path) // 2)
    for bad in (path, path + ".gone.gguf"):
        with pytest.raises(Exception) as before:
            stock(bad)
        with pytest.raises(type(before.value)):
            mlu.load_gguf_checkpoint(bad)


@pytest.mark.skipif(not WINDOWS, reason = "only Windows refuses it")
def test_the_file_can_be_replaced_while_the_weights_are_in_use(path):
    gm.install_gguf_mmap()
    weights = mlu.load_gguf_checkpoint(path)
    os.replace(path, path + ".old")
    os.remove(path + ".old")
    assert weights


def test_threads_by_drive_cores_and_switch(monkeypatch):
    assert tr.read_threads("m.gguf") == 6
    monkeypatch.setattr(tr.os, "cpu_count", lambda: 64)
    assert tr.read_threads("m.gguf") == tr._MAX_THREADS
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda path: False)
    assert tr.read_threads("m.gguf") == 1
    for value, threads in (("3", 3), ("0", 0), ("100000", 64), ("\u00b2", 1), ("-1", 1), ("x", 1)):
        monkeypatch.setenv(tr.GGUF_READ_THREADS_ENV, value)
        assert tr.read_threads("m.gguf") == threads, value


def test_the_switch_gives_the_stock_reader_back(path, reads, monkeypatch):
    gm.install_gguf_mmap()
    monkeypatch.setenv(tr.GGUF_READ_THREADS_ENV, "0")
    assert mlu.load_gguf_checkpoint(path) and not reads
    gm.uninstall_gguf_mmap()
    assert not getattr(sfu.load_state_dict, "_unsloth_stoppable", False)


def test_uninstall_keeps_a_later_patch(monkeypatch):
    before = sfu.load_state_dict
    gm.install_gguf_mmap()
    ours = sfu.load_state_dict

    def later(*args, **kwargs):
        return ours(*args, **kwargs)

    monkeypatch.setattr(sfu, "load_state_dict", later)
    gm.uninstall_gguf_mmap()
    assert sfu.load_state_dict is later
    sfu.load_state_dict = ours
    gm.uninstall_gguf_mmap()
    assert sfu.load_state_dict is before


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_systems_keep_their_reader(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    stock = mlu.load_gguf_checkpoint
    assert gm.install_gguf_mmap() is False
    assert mlu.load_gguf_checkpoint is stock and tr.read_threads("m.gguf") == 0


def test_the_minimax_h3_text_encoder_is_read_the_same_way(tmp_path, reads, monkeypatch):
    from core.inference import video_minimax_h3_te as te

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1024, 300, bias = False)
            self.norm = torch.nn.Parameter(torch.zeros(64))
            self.skip = torch.nn.Parameter(torch.zeros(4, 32))

    rng = np.random.default_rng(1)
    file = str(tmp_path / "te.gguf")
    writer = gguf.GGUFWriter(file, "qwen3vl")
    raw = gguf.quants.quantize(rng.standard_normal((300, 1024)).astype(np.float32), T.Q4_0)
    writer.add_tensor("proj.weight", raw, raw_shape = raw.shape, raw_dtype = T.Q4_0)
    writer.add_tensor("norm", rng.standard_normal(64).astype(np.float32))
    raw = gguf.quants.quantize(rng.standard_normal((4, 32)).astype(np.float32), T.BF16)
    writer.add_tensor("skip", raw, raw_shape = raw.shape, raw_dtype = T.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    states = []
    for switch in ("0", "4"):
        monkeypatch.setenv(tr.GGUF_READ_THREADS_ENV, switch)
        encoder = Encoder()
        state, quantized, _swapped = te._h3_gguf_state(encoder, file, torch.bfloat16)
        assert quantized == {"proj"} and bool(reads) == (switch == "4")
        states.append({**state, "proj": encoder.proj.weight.as_subclass(torch.Tensor)})
    assert states[0].keys() == states[1].keys()
    for name, want in states[0].items():
        assert states[1][name].dtype == want.dtype and torch.equal(states[1][name], want), name
