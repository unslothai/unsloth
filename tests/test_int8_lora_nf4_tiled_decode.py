# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth.kernels import int8_lora
from unsloth.models import float8_training as f8t

bnb_functional = pytest.importorskip("bitsandbytes.functional")
QuantState = bnb_functional.QuantState

NF4 = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524981498718,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ]
)


def _absmax(quant_state):
    if not quant_state.nested:
        return quant_state.absmax.float()
    s2 = quant_state.state2
    idx = torch.arange(quant_state.absmax.numel()) // s2.blocksize
    return s2.code[quant_state.absmax.long()] * s2.absmax[idx] + quant_state.offset


def _decode(packed, quant_state, device):
    raw = packed.contiguous().view(-1).view(torch.uint8)
    codes = torch.stack(((raw >> 4) & 15, raw & 15), 1).view(-1).long()
    n = quant_state.shape[0] * quant_state.shape[1]
    codes = codes[:n]
    scale = _absmax(quant_state)[torch.arange(n) // quant_state.blocksize]
    return (NF4[codes] * scale).to(quant_state.dtype).view(quant_state.shape)


def _nf4(
    N,
    K,
    dtype,
    storage,
    nested,
    blocksize,
    blocksize2 = 256,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    n = N * K
    raw = torch.randint(0, 256, (n // 2,), generator = g, dtype = torch.uint8)
    blocks = -(-n // blocksize)
    if nested:
        state2 = QuantState(
            absmax = torch.rand(-(-blocks // blocksize2), generator = g) + 0.5,
            code = torch.randn(256, generator = g) * 0.01,
            blocksize = blocksize2,
            dtype = torch.float32,
        )
        absmax = torch.randint(0, 256, (blocks,), generator = g, dtype = torch.uint8)
        offset = torch.tensor(0.0371)
    else:
        state2 = offset = None
        absmax = torch.rand(blocks, generator = g) * 0.05 + 1e-3
    qs = QuantState(
        absmax = absmax,
        shape = torch.Size([N, K]),
        code = NF4.clone(),
        blocksize = blocksize,
        quant_type = "nf4",
        dtype = dtype,
        offset = offset,
        state2 = state2,
    )
    packed = raw.view(storage).view(-1, 1)
    return packed, qs


@pytest.fixture
def ref_decode(monkeypatch):
    seen = []

    def decode(packed, quant_state, device):
        seen.append(int(quant_state.shape[0]))
        return _decode(packed, quant_state, device)

    monkeypatch.setattr(int8_lora, "_nf4_dense", decode)
    int8_lora.reset_int8_lora_stats()
    return seen


def _same(a, b):
    assert a[0].dtype == b[0].dtype == torch.int8 and a[1].dtype == b[1].dtype == torch.float32
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1].view(torch.int32), b[1].view(torch.int32))


ROWS = int8_lora.QUANTIZE_ROWS


@pytest.mark.parametrize("blocksize", [64, 128, 256])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("storage", [torch.uint8, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tiled_codes_match_the_whole_decode(ref_decode, dtype, storage, nested, blocksize):
    N, K = 2 * ROWS + 136, 128
    packed, qs = _nf4(N, K, dtype, storage, nested, blocksize)
    assert int8_lora.nf4_row_tiles(packed, qs)
    whole = int8_lora.quantize_weight(_decode(packed, qs, None))
    tiled = int8_lora.quantize_nf4_weight(packed, qs, torch.device("cpu"))
    _same(tiled, whole)
    assert ref_decode == [ROWS, ROWS, 136]
    assert int8_lora.INT8_LORA_STATS["nf4_tile_decode"] == 3


@pytest.mark.parametrize("nested", [False, True])
def test_small_chunks_and_wide_rows(ref_decode, nested):
    N, K = 24 * 5 + 7, 384
    packed, qs = _nf4(N, K, torch.bfloat16, torch.float16, nested, 256, blocksize2 = 4)
    assert int8_lora.nf4_row_tiles(packed, qs, 24)
    whole = int8_lora.quantize_weight(_decode(packed, qs, None), 24)
    _same(int8_lora.quantize_nf4_weight(packed, qs, torch.device("cpu"), 24), whole)
    assert ref_decode == [24] * 5 + [7]


@pytest.mark.parametrize(
    "case",
    [
        "block_straddles_chunk",
        "nested_block_straddles_chunk",
        "storage_word_straddles_chunk",
        "one_chunk",
        "fp4",
        "list_state",
    ],
)
def test_unaligned_layouts_decode_the_whole_weight(ref_decode, case):
    rows, N, K, blocksize, storage, nested, blocksize2 = 24, 100, 128, 64, torch.uint8, False, 256
    if case == "block_straddles_chunk":
        rows, blocksize = 3, 256
    elif case == "nested_block_straddles_chunk":
        nested, blocksize2 = True, 64
    elif case == "storage_word_straddles_chunk":
        # K=8 is too narrow to quantize, so only the nf4_row_tiles layout check runs.
        rows, N, K, blocksize, storage = 1, 6, 8, 8, torch.float64
    elif case == "one_chunk":
        rows = N
    packed, qs = _nf4(N, K, torch.bfloat16, storage, nested, blocksize, blocksize2)
    if case == "storage_word_straddles_chunk":
        assert int8_lora.nf4_row_tiles(packed, qs, 2)
        assert not int8_lora.nf4_row_tiles(packed, qs, rows)
        return
    if case == "fp4":
        qs.quant_type = "fp4"
    if case == "list_state":
        qs = [qs.absmax, qs.shape, qs.dtype, qs.blocksize, None, "nf4", qs.code]
        assert not int8_lora.nf4_row_tiles(packed, qs, rows)
        return
    assert not int8_lora.nf4_row_tiles(packed, qs, rows)
    whole = int8_lora.quantize_weight(_decode(packed, qs, None), rows)
    _same(int8_lora.quantize_nf4_weight(packed, qs, torch.device("cpu"), rows), whole)
    assert ref_decode == [N]
    assert int8_lora.INT8_LORA_STATS["nf4_tile_decode"] == 0


def test_tiles_are_views_and_leave_the_quant_state_alone():
    N, K = 2 * ROWS + 8, 128
    packed, qs = _nf4(N, K, torch.bfloat16, torch.uint8, True, 64)
    absmax, absmax2, shape = qs.absmax, qs.state2.absmax, qs.shape
    tile_packed, tile = int8_lora._nf4_row_tile(packed, qs, ROWS, 2 * ROWS)
    assert tile_packed.data_ptr() == packed.data_ptr() + ROWS * K // 2
    assert tile.absmax.data_ptr() == absmax.data_ptr() + ROWS * K // 64
    assert tile.state2.absmax.data_ptr() == absmax2.data_ptr() + 4 * (ROWS * K // 64 // 256)
    assert tile.shape == (ROWS, K) and tile.nested and tile.offset is qs.offset
    assert qs.absmax is absmax and qs.state2.absmax is absmax2 and qs.shape == shape


def test_bitsandbytes_quantized_weight_tiles_bitwise(monkeypatch):
    w = torch.randn(2 * ROWS + 40, 128, dtype = torch.bfloat16)
    try:
        packed, qs = bnb_functional.quantize_4bit(
            w, blocksize = 64, compress_statistics = True, quant_type = "nf4"
        )
    except Exception as error:  # pragma: no cover - backend specific
        pytest.skip(f"bitsandbytes CPU NF4 unavailable: {error}")
    # Outside the skip: a failing decode is a regression, not a missing backend.
    full = bnb_functional.dequantize_4bit(packed, qs)
    monkeypatch.setattr(
        int8_lora, "_nf4_dense", lambda p, q, d: bnb_functional.dequantize_4bit(p, q)
    )
    assert int8_lora.nf4_row_tiles(packed, qs)
    _same(
        int8_lora.quantize_nf4_weight(packed, qs, torch.device("cpu")),
        int8_lora.quantize_weight(full),
    )


def test_attach_estimate_prices_one_decoded_chunk():
    N, K = 3 * ROWS, 256
    packed, qs = _nf4(N, K, torch.bfloat16, torch.uint8, True, 64)
    base = types.SimpleNamespace(weight = packed)
    packed.quant_state = qs
    codes = 2 if int8_lora._CACHE_T else 1
    _, peak = f8t._nf4_int8_growth([base])
    assert peak == codes * N * K + 18 * ROWS * K
    packed, qs = _nf4(
        N, K, torch.bfloat16, torch.uint8, False, 4096 * 3
    )  # chunk ends inside a block
    base = types.SimpleNamespace(weight = packed)
    packed.quant_state = qs
    _, peak = f8t._nf4_int8_growth([base])
    assert peak == codes * N * K + 2 * N * K + 16 * ROWS * K


def test_offloaded_weight_moves_once_not_per_tile(monkeypatch):
    # A host-offloaded base refreshed on its compute device: the packed weight is copied
    # once, and every tile decodes from a view of that copy.
    from unsloth.kernels import utils as kernel_utils

    N, K = 2 * ROWS + 8, 128
    packed, qs = _nf4(N, K, torch.bfloat16, torch.uint8, True, 64)
    device = torch.device("meta")
    seen = []
    monkeypatch.setattr(
        kernel_utils,
        "fast_dequantize",
        lambda p, q: seen.append(p.device)
        or torch.empty(tuple(q.shape), dtype = q.dtype, device = p.device),
    )
    moves = []
    to = torch.Tensor.to

    def counting_to(self, *args, **kwargs):
        out = to(self, *args, **kwargs)
        if (
            self.device.type == "cpu"
            and out.device == device
            and self.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
        ):
            moves.append(self.numel())
        return out

    monkeypatch.setattr(torch.Tensor, "to", counting_to)
    wq, ws = int8_lora.quantize_nf4_weight(packed, qs, device)
    assert int8_lora.nf4_row_tiles(packed, qs)
    assert seen == [device] * 3
    assert moves == [packed.numel()]
    assert wq.device == ws.device == device
