# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import torch


def test_onthefly_merge_dequantize_detaches_and_restores_the_int8_base(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    from unsloth.kernels import int8_lora
    from unsloth.kernels.fp4_quantize import fp4_quantize_weight
    from unsloth.kernels.nvfp4 import nvfp4_dequantize
    from unsloth.models.loader_utils import _UnslothNVFP4Linear
    from unsloth.models.onthefly_quant import _dequantize_onthefly_

    base = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)
    g = torch.Generator().manual_seed(0)
    w = (torch.randn((256, 256), generator = g) * 0.02).to(torch.bfloat16)
    packed, scale, global_scale = fp4_quantize_weight(w, "nvfp4")
    del base._parameters["weight"]
    base._parameters["weight_packed"] = torch.nn.Parameter(packed, requires_grad = False)
    base._parameters["weight_scale"] = torch.nn.Parameter(scale, requires_grad = False)
    base._parameters["weight_global_scale"] = torch.nn.Parameter(global_scale, requires_grad = False)
    base.__class__ = _UnslothNVFP4Linear
    base._unsloth_nvfp4_dtype = torch.bfloat16
    base._unsloth_onthefly_fp4 = True
    base.dequantize_ = _dequantize_onthefly_.__get__(base)

    dense = nvfp4_dequantize(packed, scale, global_scale, torch.bfloat16)
    state = int8_lora.Int8NVFP4BaseState(base.weight)
    restored = []
    orig_restore = state.restore

    def tracking_restore(module):
        restored.append(module)
        return orig_restore(module)

    state.offloaded = True
    state.restore = tracking_restore
    base.__dict__["_unsloth_fp8_lora"] = state
    base.forward = types.MethodType(int8_lora._int8_nf4_base_forward, base)
    base._apply = types.MethodType(int8_lora._nvfp4_base_apply, base)
    base.__dict__["_unsloth_fp8_lora_load_hook"] = base.register_load_state_dict_post_hook(
        int8_lora._nf4_requantize_after_load
    )

    base.dequantize_()
    assert restored == [base]
    for key in (
        "_unsloth_fp8_lora",
        "_unsloth_fp8_lora_load_hook",
        "forward",
        "_apply",
        "dequantize_",
    ):
        assert key not in base.__dict__
    assert type(base) is torch.nn.Linear and not base._unsloth_onthefly_fp4
    assert torch.equal(base.weight.data, dense)
    base.to(dtype = torch.float32)
    assert base.weight.dtype == torch.float32
    base.to(dtype = torch.bfloat16)
    base.load_state_dict({"weight": dense})
    x = torch.randn(3, 256, dtype = torch.bfloat16)
    torch.testing.assert_close(base(x), x @ dense.t())
