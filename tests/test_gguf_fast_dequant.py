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
    from tests.test_gguf_packed_lora import _write_llama_gguf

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


HALF = [torch.bfloat16, torch.float16]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize("name", TYPES)
def test_16_bit_is_what_the_float32_values_become(small_pieces, name, dtype):
    data = _blocks(name, (3, 7, 256))
    want = torch.from_numpy(gguf.dequantize(data, T[name]).copy()).to(dtype)
    with fd.decode_to(dtype):
        half = fd.dequantize_fast(data, T[name])
    assert type(half) is fd.HalfArray and small_pieces
    got = half.to_torch()
    assert got.dtype == dtype and got.shape == want.shape
    nan = want.isnan()
    assert torch.equal(got.isnan(), nan)
    assert torch.equal(got[~nan].view(torch.int16), want[~nan].view(torch.int16))
    assert type(fd.dequantize_fast(data, T[name])) is np.ndarray


def _half(shape = (4, 6), dtype = torch.bfloat16):
    values = torch.arange(24, dtype = dtype).reshape(shape)
    half = values.view(torch.uint16).numpy().copy().view(fd.HalfArray)
    half.dtype_of_values = dtype
    return half, values


def test_16_bit_values_can_be_reshaped_but_not_read_as_numbers():
    half, values = _half()
    moved = half.reshape(2, 2, 6).swapaxes(1, 0).reshape(4, 6)
    assert torch.equal(moved.to_torch(), values.reshape(2, 2, 6).transpose(1, 0).reshape(4, 6))
    assert torch.equal(np.expand_dims(half, 1).to_torch(), values[:, None])
    assert torch.equal(half.T.to_torch(), values.T) and torch.equal(
        half[1:3].to_torch(), values[1:3]
    )
    assert torch.equal(fm._TorchTakesHalfArrays().from_numpy(fm._NUMPY_VIEW.copy(half)), values)
    for read in (
        lambda: half - 1,
        lambda: np.log(half),
        lambda: half.sum(),
        lambda: half.astype(np.float32),
        lambda: np.copy(half),
        lambda: np.stack([half, half]),
        lambda: np.array_split(half, 2),
    ):
        with pytest.raises(fd.NeedsFloat32):
            read()


def test_only_plain_processors_get_16_bit():
    import transformers.modeling_gguf_pytorch_utils as module

    table = fm._Processors(module.TENSOR_PROCESSORS, torch.bfloat16)
    given = {}
    with fd.decode_to(None):
        for name in [*module.TENSOR_PROCESSORS, "qwen3"]:
            assert table.get(name, module.TensorProcessor) is module.TENSOR_PROCESSORS.get(
                name, module.TensorProcessor
            )
            given[name] = fd._WANTED.get() is torch.bfloat16
    assert given["llama"] and given["qwen3"] and given["gemma2"]
    assert not any(
        given.get(name) for name in ("qwen2moe", "qwen3moe", "gpt_oss", "bloom", "gpt2", "mamba")
    )
    assert fd._WANTED.get() is None


@pytest.mark.parametrize("why", ["16 bit", "arithmetic", "handed over"])
@pytest.mark.parametrize("dtype", HALF)
def test_a_16_bit_load_gives_the_stock_tensors(small_pieces, monkeypatch, tmp_path, dtype, why):
    import inspect
    import transformers.modeling_gguf_pytorch_utils as module
    from transformers import AutoModelForCausalLM
    from tests.test_gguf_packed_lora import _write_llama_gguf

    if (
        "torch_dtype"
        not in inspect.signature(inspect.unwrap(module.load_gguf_checkpoint)).parameters
    ):
        pytest.skip("this Transformers converts the tensors later")
    _write_llama_gguf(tmp_path / "tiny.gguf")

    def load():
        return AutoModelForCausalLM.from_pretrained(
            tmp_path, gguf_file = "tiny.gguf", dtype = dtype
        ).state_dict()

    stock = load()
    halves, to_torch = [], fd.HalfArray.to_torch
    monkeypatch.setattr(
        fd.HalfArray, "to_torch", lambda self: (halves.append(1), to_torch(self))[1]
    )
    process = module.LlamaTensorProcessor.process

    def processed(self, weights, name, **kwargs):
        if why == "arithmetic" and name == "token_embd.weight":
            weights = weights * 1
        if why == "handed over" and name == "token_embd.weight":
            kwargs["parsed_parameters"]["tensors"]["extra"] = torch.tensor(
                weights.view(np.ndarray).copy()
            )
        return process(self, weights, name, **kwargs)

    monkeypatch.setattr(module.LlamaTensorProcessor, "process", processed)
    with gp._gguf_metadata_memo():
        fast = load()
    assert small_pieces and (halves or why == "arithmetic")
    assert list(stock) == list(fast)
    assert all(stock[n].dtype == fast[n].dtype and torch.equal(stock[n], fast[n]) for n in stock)
