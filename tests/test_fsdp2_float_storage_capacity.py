# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bitsandbytes <= 0.50 under-allocates float packed storage; 0.51 sizes it right, so no guard is installed there and
the same checks run on its own quantize_4bit. Loaded from its file: importing unsloth needs a GPU."""

import importlib
import importlib.util
from pathlib import Path

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")
import bitsandbytes.functional as F  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
# (rows, cols): ceil(n / 2) bytes not a multiple of 2 (and 4), then aligned controls.
_SHORT = ((2, 3), (3, 6), (5, 10), (7, 7), (1, 1), (129, 130), (130, 129))
# Odd widths only: even widths hit the native CPU dequant, which views exactly ceil(n / 2) bytes.
_ODD_WIDTH = tuple(shape for shape in _SHORT if shape[-1] % 2)
_ALIGNED = ((64, 64), (4, 8), (130, 256))
_STORAGE = (torch.bfloat16, torch.float16, torch.float32)


def _load():
    path = _ROOT / "unsloth" / "models" / "fsdp2_qlora.py"
    spec = importlib.util.spec_from_file_location("_unsloth_fsdp2_qlora_capacity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def q(monkeypatch):
    global bnb, F
    # Whatever bitsandbytes is live now (an earlier test may have swapped in Unsloth's stand-in).
    bnb = importlib.import_module("bitsandbytes")
    F = importlib.import_module("bitsandbytes.functional")
    if getattr(bnb, "__unsloth_shim__", False):
        pytest.skip("Unsloth's stand-in sizes its own storage")
    original = F.quantize_4bit
    while getattr(original, "_unsloth_packed_capacity", False):
        original = original.__wrapped__
    monkeypatch.setattr(F, "quantize_4bit", original)
    return _load()


def _need(n, storage):
    item = storage.itemsize
    return -(-(-(-n // 2)) // item) * item


# 0.50+ CPU dequantize reads only the payload of a padded buffer; older CPU backends size output from it.
_PADDED_CPU_DEQUANT = tuple(int(x) for x in bnb.__version__.split(".")[:2]) >= (0, 50)


def _byte_reference(A, nested):
    try:
        return F.quantize_4bit(
            A, blocksize = 64, compress_statistics = nested, quant_type = "nf4", quant_storage = torch.uint8
        )
    except (NotImplementedError, RuntimeError) as error:
        pytest.skip(
            f"bitsandbytes {bnb.__version__} cannot quantize {tuple(A.shape)} on CPU: {error}"
        )


def _guard(q):
    """Install the guard where this bitsandbytes needs it: True on builds that allocate short, else False with
    bitsandbytes' own quantize_4bit left in place (0.51+)."""
    short = q._quantize_4bit_underallocates()
    original = F.quantize_4bit
    assert q._guard_float_storage_quantize() == short
    if not short:
        assert F.quantize_4bit is original
    return short


def test_supported_releases_under_allocate(q):
    version = tuple(int(x) for x in bnb.__version__.split(".")[:2])
    if version <= (0, 50):
        assert q._quantize_4bit_underallocates()
    else:
        # 0.51 sizes float packed storage as ceil(ceil(n / 2) / itemsize) elements
        assert not q._quantize_4bit_underallocates()


@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize("storage", _STORAGE)
@pytest.mark.parametrize("shape", _SHORT + _ALIGNED)
def test_guarded_storage_holds_every_packed_byte(q, shape, storage, nested):
    torch.manual_seed(0)
    A = torch.randn(shape, dtype = torch.bfloat16)
    ref_packed, ref_state = _byte_reference(A, nested)
    _guard(q)
    packed, state = F.quantize_4bit(
        A, blocksize = 64, compress_statistics = nested, quant_type = "nf4", quant_storage = storage
    )
    n = A.numel()
    raw = packed.reshape(-1).view(torch.uint8)
    need = -(-ref_packed.numel() // storage.itemsize)
    assert packed.dtype == storage and packed.shape == (need, 1)
    if ref_packed.numel() == -(-n // 2):
        assert need * storage.itemsize == _need(n, storage)
    assert torch.equal(raw[: ref_packed.numel()], ref_packed.reshape(-1))
    assert not raw[ref_packed.numel() :].any()
    assert state.shape == ref_state.shape and torch.equal(state.absmax, ref_state.absmax)
    if not _PADDED_CPU_DEQUANT:
        return
    reference = F.dequantize_4bit(ref_packed, ref_state)
    payload = raw[: ref_packed.numel()].reshape(-1, 1)
    assert torch.equal(F.dequantize_4bit(payload, state), reference)
    if shape[-1] % 2 and packed.shape[0] > 1:
        assert torch.equal(F.dequantize_4bit(packed, state), reference)


@pytest.mark.parametrize("shape", _ODD_WIDTH)
def test_params4bit_quantizes_short_weights(q, shape):
    torch.manual_seed(1)
    w = torch.randn(shape, dtype = torch.bfloat16)

    def params(storage):
        return bnb.nn.Params4bit(
            w.clone(), requires_grad = False, quant_type = "nf4", quant_storage = storage, blocksize = 64
        ).to("cpu")

    _byte_reference(w, False)
    reference = params(torch.uint8)
    if reference.quant_state is None:
        pytest.skip(f"bitsandbytes {bnb.__version__} does not quantize on CPU")
    _guard(q)
    packed = params(torch.bfloat16)
    assert packed.dtype == torch.bfloat16 and packed.quant_state.shape == w.shape
    raw = packed.data.reshape(-1).view(torch.uint8)
    assert torch.equal(raw[: reference.numel()], reference.data.reshape(-1))
    assert torch.equal(packed.quant_state.absmax, reference.quant_state.absmax)
    if _PADDED_CPU_DEQUANT:
        assert torch.equal(
            F.dequantize_4bit(packed.data, packed.quant_state),
            F.dequantize_4bit(reference.data, reference.quant_state),
        )


def test_aligned_and_byte_storage_pass_straight_through(q):
    calls = []
    original = F.quantize_4bit

    def spy(A, *args, **kwargs):
        calls.append(kwargs.get("quant_storage"))
        return original(A, *args, **kwargs)

    _byte_reference(torch.randn(3, 6, dtype = torch.bfloat16), False)
    F.quantize_4bit = spy
    if not _guard(q):
        return  # nothing wraps bitsandbytes' own quantize_4bit
    A = torch.randn(64, 64, dtype = torch.bfloat16)
    F.quantize_4bit(A, quant_type = "nf4", quant_storage = torch.bfloat16)
    F.quantize_4bit(torch.randn(3, 6, dtype = torch.bfloat16), quant_type = "nf4")
    assert calls == [torch.bfloat16, None]
    guarded = F.quantize_4bit
    assert q._guard_float_storage_quantize() and F.quantize_4bit is guarded


def test_fixed_builds_get_no_guard(q, monkeypatch):
    monkeypatch.setattr(q, "_quantize_4bit_underallocates", lambda: False)
    original = F.quantize_4bit
    assert not q._guard_float_storage_quantize()
    assert F.quantize_4bit is original


def _config(**kwargs):
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", **kwargs)


@pytest.mark.parametrize(
    "survives, explicit, guarded",
    (
        (True, None, True),
        (False, None, False),
        (False, torch.float16, True),
        (True, torch.uint8, True),  # explicit uint8 is the default: replaced
    ),
)
def test_set_fsdp2_quant_storage_guards_float_storage(q, monkeypatch, survives, explicit, guarded):
    monkeypatch.setattr(q, "float_storage_survives_wrap", lambda *a, **k: survives)
    kwargs = {} if explicit is None else {"bnb_4bit_quant_storage": explicit}
    config = _config(**kwargs)
    original = F.quantize_4bit
    q.set_fsdp2_quant_storage(config, torch.bfloat16)
    guarded = guarded and q._quantize_4bit_underallocates()  # 0.51+: never wrapped
    assert (F.quantize_4bit is not original) == guarded
    assert getattr(F.quantize_4bit, "_unsloth_packed_capacity", False) == guarded
