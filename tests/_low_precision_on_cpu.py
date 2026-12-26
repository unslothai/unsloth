# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import torch

CALLS = {"fp8": 0, "int8": 0}


def _to_float8_tensors(model):
    """torchao's Float8Tensor layers. A CPU has no FP8 matmul: the product comes from the unpacked codes."""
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

    # `quantize_` the function hides the package of that name from a dotted import.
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

    os.environ.update(UNSLOTH_CPU_BF16 = "1", UNSLOTH_INT8_LORA_MIN_HIDDEN = "0")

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
            assert float8_training == "int8_lora", float8_training
            float8.mark_fp8_lora(model, float8.INT8_LORA_RECIPE)
        return model, tokenizer

    wrapped = onthefly_quant.onthefly_lowbit_load(tp_env.tensor_parallel_env_load(from_pretrained))
    return wrapped, dict(load_in_fp8 = True) if kind == "fp8" else dict(load_in_8bit = "int8")


def before_training(model, kind):
    """The int8 base goes on with the adapter, which only a GPU's get_peft_model does.
    Returns how many layers hold the format."""
    if kind == "int8":
        from _int8_lora_ddp_worker import _cpu_kernels

        from unsloth.kernels import fp8_lora, int8_lora
        from unsloth.models import float8_training

        int8_lora.MIN_HIDDEN, fp8_lora._OFFLOAD_CPU_WEIGHTS = 0, True
        int8_lora._MIN_ROWS = 1  # below 2048 rows a multi-process run multiplies in 16 bit
        _cpu_kernels(torch, int8_lora)
        product = int8_lora.int8_lora_fwd

        def counted(*args, **kwargs):
            CALLS["int8"] += 1
            return product(*args, **kwargs)

        int8_lora.int8_lora_fwd = counted
        return len(float8_training.enable_fp8_lora(model, allow_cpu = True))
    return sum(type(p).__name__ == "Float8Tensor" for p in model.parameters())
