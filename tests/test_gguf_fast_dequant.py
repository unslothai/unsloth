# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A dense GGUF load decodes large tensors in pieces (card or CPU threads) with the gguf package's values, bit for bit."""

import mmap

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")
fd = pytest.importorskip("unsloth.models.gguf_fast_dequant")
fm = pytest.importorskip("unsloth.models.gguf_fast_metadata")
gp = pytest.importorskip("unsloth.models.gguf_packed")

from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as T  # noqa: E402

TYPES = (
    "Q4_K Q5_K Q6_K Q8_0 Q3_K Q2_K IQ4_XS IQ4_NL IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M "
    "Q4_0 Q4_1 Q5_0 Q5_1 TQ1_0 TQ2_0 BF16 F16"
).split()


def _blocks(name, shape):
    block, size = GGML_QUANT_SIZES[T[name]]
    data = np.random.default_rng(3).integers(
        0, 256, (*shape[:-1], shape[-1] // block * size), dtype = np.uint8
    )
    return data.view(np.float16) if name == "F16" else data


def _same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32
    nan = np.isnan(a)
    assert (np.isnan(b) == nan).all()
    assert (a[~nan].view(np.int32) == b[~nan].view(np.int32)).all()


@pytest.fixture
def small_pieces(monkeypatch):
    monkeypatch.setattr(fd, "_MIN_VALUES", 1)
    monkeypatch.setattr(fd, "_CPU_PIECE", 3 * 256)
    monkeypatch.setattr(fd, "_CARD_PIECE", 5 * 256)
    monkeypatch.setattr(fd, "_card", lambda: None)
    monkeypatch.delenv("UNSLOTH_GGUF_FAST_DEQUANT", raising = False)
    used, decode = [], fd._decode
    monkeypatch.setattr(fd, "_decode", lambda *a: (used.append(a[3]), decode(*a))[1])
    return used


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", TYPES)
def test_every_type_keeps_its_bits(small_pieces, name):
    for shape in ((23, 512), (3, 7, 256), (1, 256)):
        data = _blocks(name, shape)
        _same_bits(gguf.dequantize(data, T[name]), fd.dequantize_fast(data, T[name]))
    assert small_pieces == [1, 3, 3]


@pytest.mark.filterwarnings("ignore")
def test_a_card_that_is_full_leaves_it_to_the_cpu(small_pieces, monkeypatch):
    decode, tried = fd._decode, []

    def full_card(rows, out, ggml_type, rows_per_piece, device):
        tried.append(device.type)
        if device.type == "meta":
            raise RuntimeError("CUDA out of memory")
        return decode(rows, out, ggml_type, rows_per_piece, device)

    monkeypatch.setattr(fd, "_card", lambda: torch.device("meta"))
    monkeypatch.setattr(fd, "_decode", full_card)
    data = _blocks("Q4_K", (23, 512))
    _same_bits(gguf.dequantize(data, T.Q4_K), fd.dequantize_fast(data, T.Q4_K))
    assert tried == ["meta", "cpu"]
    monkeypatch.setenv("UNSLOTH_GGUF_FAST_DEQUANT", "cpu")
    fd.dequantize_fast(data, T.Q4_K)
    assert tried == ["meta", "cpu", "cpu"]


@pytest.mark.filterwarnings("ignore")
def test_a_default_device_around_the_load_does_not_matter(small_pieces):
    data = _blocks("IQ3_XXS", (8, 256))
    data.setflags(write = False)
    with torch.device("meta"), torch.inference_mode():
        fast = fd.dequantize_fast(data, T.IQ3_XXS)
    assert small_pieces
    _same_bits(gguf.dequantize(data, T.IQ3_XXS), fast)


def test_off_small_and_float32_take_the_stock_call(small_pieces, monkeypatch):
    values = np.arange(1024, dtype = np.float32).reshape(2, 512)
    assert fd.dequantize_fast(values, T.F32).base is not None
    monkeypatch.setenv("UNSLOTH_GGUF_FAST_DEQUANT", "0")
    fd.dequantize_fast(_blocks("Q8_0", (4, 256)), T.Q8_0)
    monkeypatch.delenv("UNSLOTH_GGUF_FAST_DEQUANT")
    monkeypatch.setattr(fd, "_MIN_VALUES", 1 << 20)
    fd.dequantize_fast(_blocks("Q8_0", (4, 256)), T.Q8_0)
    with pytest.raises(Exception):
        fd.dequantize_fast(np.zeros((4, 33), dtype = np.uint8), T.Q8_0)
    assert small_pieces == []


def test_only_a_fresh_array_is_taken_without_a_copy(tmp_path):
    view = fm._NUMPY_VIEW
    assert view.float32 is np.float32
    fresh = np.ones((4, 6), dtype = np.float32)
    assert view.copy(fresh) is fresh
    reshaped = fresh.reshape(6, 4)
    assert view.copy(reshaped) is reshaped
    assert view.copy(fresh.T).flags.owndata and view.copy(fresh[:, ::2]).flags.owndata
    path = tmp_path / "weights"
    path.write_bytes(bytes(96))
    mapped = np.memmap(path, mode = "r")[:96].view(np.float32)
    with open(path, "rb") as file:
        raw = np.frombuffer(mmap.mmap(file.fileno(), 0, access = mmap.ACCESS_READ), dtype = np.float32)
    for stored in (mapped, np.asarray(mapped), raw):
        copied = view.copy(stored)
        assert copied.flags.owndata and copied.flags.writeable


def test_a_dense_load_gives_the_stock_tensors(small_pieces, monkeypatch, tmp_path):
    from transformers import AutoModelForCausalLM
    from tests.test_gguf_packed_lora import _new_gguf_path, _write_llama_gguf

    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    built = []
    stock_map = gguf.get_tensor_name_map
    monkeypatch.setattr(
        gguf, "get_tensor_name_map", lambda *a, **k: (built.append(a), stock_map(*a, **k))[1]
    )

    def load():
        return AutoModelForCausalLM.from_pretrained(
            tmp_path, gguf_file = "tiny.gguf", dtype = torch.float32
        ).state_dict()

    stock = load()
    maps = len(built)
    assert small_pieces == []
    with gp._gguf_metadata_memo():
        fast = load()
    assert small_pieces and maps > len(built) - maps > 0
    assert list(stock) == list(fast)
    assert all(torch.equal(stock[name], fast[name]) for name in stock)
    assert fm._NAME_MAP == []
