# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Device moves must keep Int4PackedLinear's compute dtype; only float casts may change it (CPU, no forward)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

FLOATS = [torch.float16, torch.bfloat16, torch.float32]


def _int4_linear(dtype):
    from unsloth.models.compressed_tensors_int4 import make_int4_packed_linear
    return make_int4_packed_linear(
        nn.Linear(32, 16, bias = False),
        SimpleNamespace(weights = SimpleNamespace(num_bits = 4, group_size = 32)),
        {"weight_packed": ((16, 4), torch.int32), "weight_scale": ((16, 1), dtype)},
        dtype = dtype,
        device = "cpu",
    )


@pytest.mark.parametrize("nested", [False, True], ids = ["layer", "nested"])
@pytest.mark.parametrize("dtype", FLOATS, ids = str)
def test_device_moves_keep_the_compute_dtype(dtype, nested):
    layer = _int4_linear(dtype)
    model = nn.Sequential(nn.ModuleDict({"proj": layer})) if nested else layer
    for move in (lambda m: m.to("cpu"), lambda m: m.to(torch.device("cpu")), lambda m: m.cpu()):
        move(model)
        assert layer._int4_dtype == dtype
        assert layer.quant_state.dtype == dtype


@pytest.mark.parametrize("start", FLOATS, ids = str)
def test_float_casts_change_the_compute_dtype_but_not_the_packed_tensors(start):
    layer = _int4_linear(start)
    for target in (*FLOATS, *reversed(FLOATS)):
        nn.Sequential(layer).to("cpu", target)
        assert layer.quant_state.dtype == target
        assert layer.weight_packed.dtype == torch.int32 and layer.weight_scale.dtype == start


@pytest.mark.filterwarnings("ignore:Complex modules")
@pytest.mark.parametrize("dtype", FLOATS, ids = str)
def test_dtypes_the_kernels_cannot_compute_in_are_ignored(dtype):
    layer = _int4_linear(dtype)
    with pytest.raises(TypeError):
        layer.to(torch.int32)
    for target in (torch.int32, torch.complex64, torch.float64):
        layer.type(target)
        assert layer.quant_state.dtype == dtype
    layer.to(torch.complex64)
    assert layer.quant_state.dtype == dtype
