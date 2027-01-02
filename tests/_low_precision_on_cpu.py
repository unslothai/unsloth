# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import torch

CALLS = {"fp8": 0, "int8": 0, "fp8_lora": 0}


def _to_float8_tensors(model):
    import torchao.quantization.quant_api as quant_api

    from unsloth.models import loader_utils

    def product(
        a,
        scale_a,
        b,
        scale_b,
        output_dtype,
        bias = None,
        use_fast_accum = True,
    ):
        CALLS["fp8"] += 1
        out = ((a.float() * scale_a) @ (b.float() * scale_b)).to(output_dtype)
        return out if bias is None else out + bias

    # `quantize_` the function shadows that package.
    name = "torchao.quantization.quantize_.workflows.float8.float8_tensor"
    sys.modules[name].addmm_float8_unwrapped_inference = product
    quant_api._check_hardware_support = lambda *args, **kwargs: None
    quant_api.quantize_(
        model,
        loader_utils._get_torchao_fp8_config("row"),
        filter_fn = lambda m, name: type(m) is torch.nn.Linear and "lm_head" not in name,
    )
    loader_utils._enable_float8_tensor_backward(model)


def loader(load, kind):
    from unsloth.models import float8_training as float8
    from unsloth.models import onthefly_quant, tp_env

    os.environ["UNSLOTH_INT8_LORA_MIN_HIDDEN"] = "0"

    def from_pretrained(
        model_name,
        load_in_4bit = True,
        load_in_8bit = False,
        load_in_16bit = False,
        full_finetuning = False,
        fast_inference = False,
        load_in_fp8 = False,
        float8_training = None,
        **kwargs,
    ):
        model, tokenizer = load(
            model_name, load_in_4bit = False, **dict(kwargs, dtype = torch.bfloat16)
        )
        if load_in_fp8:
            _to_float8_tensors(model)
        if float8_training:
            recipes = {"int8_lora": float8.INT8_LORA_RECIPE, "fp8_lora": float8.FP8_LORA_RECIPE}
            float8.mark_fp8_lora(model, recipes[float8_training])
        return model, tokenizer

    wrapped = onthefly_quant.onthefly_lowbit_load(tp_env.tensor_parallel_env_load(from_pretrained))
    asked = {
        "fp8": dict(load_in_fp8 = True),
        "int8": dict(load_in_8bit = "int8"),
        "fp8_lora": dict(float8_training = "fp8_lora"),
    }
    return wrapped, asked[kind]


def before_training(model, kind):
    if kind == "int8":
        from _int8_lora_ddp_worker import _cpu_kernels

        from unsloth.kernels import fp8_lora, int8_lora
        from unsloth.models import float8_training

        int8_lora.MIN_HIDDEN, fp8_lora._OFFLOAD_CPU_WEIGHTS = 0, True
        int8_lora._MIN_ROWS = 1  # multi-process: 16 bit below 2048 rows
        _cpu_kernels(torch, int8_lora)
        product = int8_lora.int8_lora_fwd

        def counted(*args, **kwargs):
            CALLS["int8"] += 1
            return product(*args, **kwargs)

        int8_lora.int8_lora_fwd = counted
        return len(float8_training.enable_fp8_lora(model, allow_cpu = True))
    if kind == "fp8_lora":
        from unsloth.kernels import fp8_lora
        from unsloth.models import float8_training

        def rows(a, b, scale_a, scale_b, dtype, fast_accum):
            CALLS["fp8_lora"] += 1
            return ((a.float() * scale_a) @ (b.float() * scale_b)).to(dtype)

        fp8_lora._MIN_ROWS = 0
        fp8_lora._scaling_for = lambda device: "row"
        fp8_lora._rowwise_ok = lambda dtype, device: True
        fp8_lora._rowwise_scaled_mm = rows
        return len(float8_training.enable_fp8_lora(model, allow_cpu = True))
    return sum(type(p).__name__ == "Float8Tensor" for p in model.parameters())
