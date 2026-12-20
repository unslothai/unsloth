# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"), reason = "needs torch float8 dtypes"
)


def _nvfp4_linear(global_scale_shape):
    from unsloth.models.loader_utils import _UnslothNVFP4Linear

    lin = torch.nn.Linear(32, 8, bias = False)
    del lin.weight
    lin.__class__ = _UnslothNVFP4Linear
    lin.weight_packed = torch.nn.Parameter(
        torch.randint(0, 256, (8, 16), dtype = torch.uint8), requires_grad = False
    )
    lin.weight_scale = torch.nn.Parameter(
        (torch.rand(8, 2) + 0.5).to(torch.float8_e4m3fn), requires_grad = False
    )
    lin.weight_global_scale = torch.nn.Parameter(
        torch.full(global_scale_shape, 1e5), requires_grad = False
    )
    return lin


@pytest.mark.parametrize("global_scale_shape", [(), (1,)])
def test_nvfp4_scalar_global_scale_survives_a_dtype_cast(global_scale_shape):
    lin = _nvfp4_linear(global_scale_shape)
    before = {k: v.clone() for k, v in lin.state_dict().items()}
    lin.half()
    after = lin.state_dict()
    assert set(after) == set(before) == {"weight_packed", "weight_scale", "weight_global_scale"}
    for k, v in before.items():
        assert after[k].dtype == v.dtype and torch.equal(after[k].float(), v.float())
    assert lin._unsloth_nvfp4_dtype == torch.float16


def _routed_ct_fp8(monkeypatch):
    ct_quant = pytest.importorskip("compressed_tensors.quantization")
    from torch._subclasses.fake_tensor import FakeTensorMode

    from unsloth.models import loader_utils

    monkeypatch.setenv("UNSLOTH_COMPRESSED_TENSORS_FP8_KERNELS", "1")
    monkeypatch.setattr(loader_utils, "_zoo_peft_forward_keeps_fp8_inputs", lambda: True)
    # Built on meta, routed on fake CUDA tensors: no CUDA-linked torch needed.
    lin = torch.nn.Linear(32, 16, bias = True, device = "meta", dtype = torch.bfloat16)
    mode = FakeTensorMode(allow_non_fake_inputs = True)
    with mode:
        lin.weight = torch.nn.Parameter(
            torch.empty(16, 32, device = "cuda", dtype = torch.float8_e4m3fn), requires_grad = False
        )
        lin.weight_scale = torch.nn.Parameter(
            torch.empty(16, 1, device = "cuda", dtype = torch.float32), requires_grad = False
        )
        lin.bias = torch.nn.Parameter(
            torch.empty(16, device = "cuda", dtype = torch.bfloat16), requires_grad = False
        )
    lin.quantization_scheme = ct_quant.QuantizationScheme(
        targets = ["Linear"],
        weights = ct_quant.QuantizationArgs(
            num_bits = 8, type = "float", strategy = "channel", symmetric = True, dynamic = False
        ),
    )
    model = torch.nn.Module()
    model.lin = lin
    model.config = types.SimpleNamespace(quantization_config = {"quant_method": "compressed-tensors"})
    with mode:
        assert loader_utils._route_compressed_tensors_fp8_to_unsloth(model) == 1
    # Routed while CUDA-resident (fake); now give it real CPU storage to cast.
    lin.weight = torch.nn.Parameter(
        torch.full((16, 32), 0.015625).to(torch.float8_e4m3fn), requires_grad = False
    )
    lin.weight_scale = torch.nn.Parameter(torch.full((16, 1), 1e5), requires_grad = False)
    lin.bias = torch.nn.Parameter(torch.zeros(16, dtype = torch.bfloat16), requires_grad = False)
    return model


@pytest.mark.parametrize("cast", ["half", "bfloat16", "float"])
def test_routed_compressed_tensors_fp8_keeps_codes_and_scale_through_a_dtype_cast(
    monkeypatch, cast
):
    model = _routed_ct_fp8(monkeypatch)
    getattr(model, cast)()
    lin = model.lin
    want = getattr(torch, {"half": "float16", "bfloat16": "bfloat16", "float": "float32"}[cast])
    assert lin.weight.dtype == torch.float8_e4m3fn and lin.weight_scale.dtype == torch.float32
    assert lin.bias.dtype == want and lin._unsloth_ct_compute_dtype == want
    assert bool((lin.weight.float() == 0.015625).all()) and bool((lin.weight_scale == 1e5).all())
    assert set(dict(model.named_parameters())) == {"lin.weight", "lin.bias", "lin.weight_scale"}


def test_routed_compressed_tensors_fp8_still_moves_device(monkeypatch):
    model = _routed_ct_fp8(monkeypatch)
    model.to("meta")
    assert model.lin.weight.device.type == "meta" and model.lin.weight_scale.device.type == "meta"
    assert model.lin.weight.dtype == torch.float8_e4m3fn


def test_fp8_lora_base_output_dtype_follows_autocast_at_every_row_count(monkeypatch):
    from unsloth.kernels import fp8_lora as FL

    base = torch.nn.Linear(64, 48, bias = False, dtype = torch.bfloat16)
    base.requires_grad_(False)
    FL.attach_fp8_lora_base(base)
    seen = []
    monkeypatch.setattr(
        FL._Fp8FrozenLinear,
        "apply",
        lambda x, weight, *a: seen.append(x.dtype)
        or torch.nn.functional.linear(x, weight.to(x.dtype)),
    )
    dtypes = {}
    with torch.autocast("cpu", dtype = torch.bfloat16):
        for rows in (8, 32):
            dtypes[rows] = base(torch.randn(rows, 64)).dtype
    assert dtypes == {8: torch.bfloat16, 32: torch.bfloat16}
    assert seen == [torch.bfloat16]  # the FP8 route ran for 32 rows, on the autocast dtype


def test_routed_compressed_tensors_fp8_materializes_from_meta_and_shares_memory(monkeypatch):
    model = _routed_ct_fp8(monkeypatch)
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    model.to("meta").to_empty(device = "cpu")
    assert model.lin.weight.dtype == torch.float8_e4m3fn and model.lin.weight.device.type == "cpu"
    model.load_state_dict(saved)
    assert torch.equal(model.lin.weight_scale, saved["lin.weight_scale"])
    model.share_memory()
    assert all(p.is_shared() for p in model.parameters())


def test_routed_compressed_tensors_fp8_merge_after_half_is_one_dtype(monkeypatch):
    from unsloth.models import loader_utils

    model = _routed_ct_fp8(monkeypatch)
    model.half()
    lin = model.lin

    def decompress(module):  # compressed-tensors decodes in the scale's dtype (fp32 here)
        w = module.weight.float() * module.weight_scale
        del module.weight_scale
        module.weight = torch.nn.Parameter(w, requires_grad = False)

    monkeypatch.setattr(loader_utils, "_decompress_like_a_full_load", decompress)
    loader_utils._dequantize_routed_linear_(lin)
    assert lin.weight.dtype == lin.bias.dtype == torch.float16
    assert "_apply" not in lin.__dict__
    lin(torch.randn(2, 32, dtype = torch.float16))


def test_fp8_lora_base_leaves_fp64_alone_and_runs_on_torch_without_device_autocast_args(
    monkeypatch,
):
    from unsloth.kernels import fp8_lora as FL
    with torch.autocast("cpu", dtype = torch.bfloat16):
        assert FL._autocast_dtype_for(torch.zeros(2, dtype = torch.float64)) is None
        assert FL._autocast_dtype_for(torch.zeros(2)) == torch.bfloat16
        real = torch.is_autocast_enabled

        def old_api(*args):
            if args:
                raise TypeError("is_autocast_enabled() takes no arguments (1 given)")
            return real("cuda")

        monkeypatch.setattr(torch, "is_autocast_enabled", old_api)
        assert FL._autocast_dtype_for(torch.zeros(2)) == torch.bfloat16


def _ct_fp8_with_bf16_scale(monkeypatch, code, scale):
    pytest.importorskip("compressed_tensors.compressors")
    model = _routed_ct_fp8(monkeypatch)
    lin = model.lin
    lin.weight = torch.nn.Parameter(
        torch.full((16, 32), code).to(torch.float8_e4m3fn), requires_grad = False
    )
    lin.weight_scale = torch.nn.Parameter(
        torch.full((16, 1), scale, dtype = torch.bfloat16), requires_grad = False
    )
    return model


@pytest.mark.parametrize(
    "code, scale, cast",
    [(1.125, 0.1, "half"), (1.125, 0.1, "float"), (448.0, 146.0, "half"), (1.125, 0.1, "bfloat16")],
)
def test_routed_fp8_merge_rounds_once_to_the_compute_dtype(monkeypatch, code, scale, cast):
    # The real compressed-tensors decompressor decodes in the scale's dtype: a bf16 scale must not round the merged
    # weight to bf16 first (1.125 * 0.1 moved 3 fp16 ulps; 448 * 146 = 65408 became inf in fp16).
    from unsloth.models import loader_utils

    model = _ct_fp8_with_bf16_scale(monkeypatch, code, scale)
    getattr(model, cast)()
    lin = model.lin
    want = (lin.weight.double() * lin.weight_scale.double()).to(lin.bias.dtype)
    loader_utils._dequantize_routed_linear_(lin)
    assert lin.weight.dtype == lin.bias.dtype
    assert torch.equal(lin.weight, want), (lin.weight[0, 0].item(), want[0, 0].item())
    assert bool(torch.isfinite(lin.weight).all())
    lin(torch.randn(2, 32, dtype = lin.bias.dtype))


def _ct_nvfp4(global_scale):
    ct_quant = pytest.importorskip("compressed_tensors.quantization")
    pytest.importorskip("compressed_tensors.compressors")
    torch.manual_seed(0)
    lin = _nvfp4_linear(())
    lin.weight_global_scale.data.fill_(global_scale)
    lin.bias = torch.nn.Parameter(torch.zeros(8, dtype = torch.bfloat16), requires_grad = False)
    lin._unsloth_nvfp4_dtype = torch.bfloat16
    lin.quantization_scheme = ct_quant.QuantizationScheme(
        targets = ["Linear"],
        format = "nvfp4-pack-quantized",
        weights = ct_quant.QuantizationArgs(
            num_bits = 4,
            type = "float",
            strategy = "tensor_group",
            group_size = 16,
            symmetric = True,
            dynamic = False,
        ),
    )
    return lin


@pytest.mark.parametrize("cast", ["half", "float", "bfloat16"])
@pytest.mark.parametrize("global_scale", [1.0, 3.7])
def test_nvfp4_merge_after_a_cast_is_one_dtype_and_rounds_once(cast, global_scale):
    from unsloth.kernels.nvfp4 import nvfp4_dequantize
    from unsloth.models import loader_utils

    lin = _ct_nvfp4(global_scale)
    getattr(lin, cast)()
    fp32 = nvfp4_dequantize(
        lin.weight_packed, lin.weight_scale, lin.weight_global_scale, torch.float32
    )
    loader_utils._dequantize_routed_linear_(lin)
    assert lin.weight.dtype == lin.bias.dtype
    if cast != "bfloat16":  # bf16 keeps compressed-tensors' own decode, as a full load gives
        assert torch.equal(lin.weight, fp32.to(lin.bias.dtype))
    lin(torch.randn(2, 32, dtype = lin.bias.dtype))


def test_routed_layers_move_and_cast_under_a_meta_default_device(monkeypatch):
    lin = _nvfp4_linear(())
    model = _routed_ct_fp8(monkeypatch)
    with torch.device("meta"):
        lin.cpu()
        model.to("cpu")
        model.half()
    assert (
        lin.weight_packed.device.type == "cpu"
        and model.lin._unsloth_ct_compute_dtype == torch.float16
    )


def test_routed_fp8_layers_sharing_a_weight_still_share_it_after_a_move(monkeypatch):
    model = _routed_ct_fp8(monkeypatch)
    other = _routed_ct_fp8(monkeypatch).lin
    other.weight = model.lin.weight
    other.weight_scale = model.lin.weight_scale
    model.other = other
    tag = model.lin.weight
    model._apply(
        lambda t: t.clone()
    )  # a move to another device of the same kind (cuda:0 -> cuda:1)
    assert (
        model.lin.weight is model.other.weight
        and model.lin.weight_scale is model.other.weight_scale
    )
    assert model.lin.weight is tag and model.lin.weight.dtype == torch.float8_e4m3fn


def test_failed_move_leaves_every_quantization_tensor_untouched(monkeypatch):
    from unsloth.models import loader_utils

    model = _routed_ct_fp8(monkeypatch)
    lin = model.lin
    weight, scale = lin.weight.data, lin.weight_scale.data
    calls = []

    def fn(t):
        calls.append(t.dtype)
        if (
            t.dtype == torch.float32 and t.numel()
        ):  # the scale's real move fails after the weight's succeeded
            raise RuntimeError("injected allocation failure")
        return t.clone()

    with pytest.raises(RuntimeError, match = "injected"):
        loader_utils._apply_quant_keeping_storage_dtype(
            {"weight": lin.weight, "weight_scale": lin.weight_scale}, fn
        )
    assert lin.weight.data.data_ptr() == weight.data_ptr()
    assert lin.weight_scale.data.data_ptr() == scale.data_ptr()


def test_nvfp4_merge_decodes_once(monkeypatch):
    from unsloth.models import loader_utils

    lin = _ct_nvfp4(1.0)
    lin.half()
    monkeypatch.setattr(
        "compressed_tensors.compressors.decompress_module",
        lambda module: pytest.fail("decoded a second time"),
    )
    loader_utils._dequantize_routed_linear_(lin)
    assert lin.weight.dtype == torch.float16 and "weight_packed" not in lin._parameters
