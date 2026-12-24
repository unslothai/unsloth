# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Per-architecture modules kept out of bitsandbytes 4-bit / 8-bit, on top of unsloth_zoo's
SKIP_QUANTIZATION_MODULES. Standalone (stdlib only) so the CPU backend, which never imports the GPU
model stack, loads this file and applies the same list as the GPU loaders."""


def _mamba_ssm_importable():
    import importlib.util
    try:
        return importlib.util.find_spec("mamba_ssm") is not None
    except (ImportError, ValueError):
        return True  # unknown: keep the dense weights the fused kernel needs


def _architecture_skip_modules(model_types):
    """Extra modules kept out of bitsandbytes; shared by the device-map planner and the load."""
    model_types = model_types or []
    skip = []
    # Nemotron-H uses 'mixer' (not 'mamba') for Mamba layers, whose fused kernels pass out_proj.weight straight to F.linear and fail with quantized Params4bit, so skip out_proj.
    if any(mt == "nemotron_h" for mt in model_types):
        skip.append("out_proj")
    # Mamba's transformers 5 slow path does dt_proj.weight @ time_step, which fails on Params4bit; dt_proj is tiny.
    if any(mt == "mamba" for mt in model_types):
        skip.append("dt_proj")
    # mamba_ssm's fused mamba_inner_fn reads these .weight as dense matrices; the slow path is fine with 4-bit.
    if any(mt in ("mamba", "falcon_mamba") for mt in model_types) and _mamba_ssm_importable():
        skip.extend(m for m in ("dt_proj", "x_proj", "out_proj") if m not in skip)
    # LongCat-Flash MLA: NF4 on q_b_proj / kv_b_proj badly hurts loss; both are small.
    if any(mt in ("longcat_flash", "longcat_flash_lsa") for mt in model_types):
        skip.extend(("q_b_proj", "kv_b_proj"))
    # Kimi-K3's attention residuals read the Linear(hidden, 1) projections' .weight as a score vector, which a packed Params4bit cannot be.
    if any(mt in ("kimi_k3", "kimi_linear") for mt in model_types):
        skip.extend(("self_attention_res_proj", "mlp_res_proj", "output_attn_res_proj"))
    # Moonshine's LM head is proj_out (untied on moonshine-streaming): kept 16-bit like lm_head, which the fused CE loss reads as a plain weight.
    if any(mt in ("moonshine", "moonshine_streaming") for mt in model_types):
        skip.append("proj_out")
    # WavLM's attention hands q/k/v/out_proj.weight to F.multi_head_attention_forward, which a packed Params4bit cannot be.
    if any(mt == "wavlm" for mt in model_types):
        # Qualified so a composite's decoder stays quantized: 5.x matches "attention.q_proj" as a suffix; a bare
        # "attention" on 4.x also caught a BERT decoder's (cross)attention, so name WavLM's own layers instead.
        skip.extend(
            (
                "attention.q_proj",
                "attention.k_proj",
                "attention.v_proj",
                "attention.out_proj",
            )
        )
        skip.extend(f"encoder.layers.{i}.attention" for i in range(48))
    # DeepSeek-V4.1's o_a_proj is a grouped nn.Linear (G weight blocks applied per head group); bitsandbytes swaps it
    # for a plain Linear4bit whose forward multiplies every group by the whole weight.
    if any(mt.startswith("deepseek_v41") for mt in model_types):
        skip.append("o_a_proj")
    # Inkling 2 Mini's loop message gates cast their input to `down_proj.weight.dtype` (uint8 once packed, which
    # truncates the activations to integers) and declare both gate projections fp32-strict; all three are rank 64.
    if any(mt.startswith("inkling2_loop") for mt in model_types):
        skip.extend(
            f"{gate}_message_gate.{proj}"
            for gate in ("q", "k", "v", "mlp")
            for proj in ("down_proj", "forget_gate_proj", "message_gate_proj")
        )
    # Gemma 3n AltUp clamps prediction_coefs.weight.data in place every training step, which fails on packed
    # uint8 weights; the same four modules unsloth/gemma-3n-*-unsloth-bnb-4bit keeps in 16-bit.
    # transformers 5 matches a skip key as a suffix of each Linear's name, so the ModuleList children are listed too.
    if any(mt.startswith("gemma3n") for mt in model_types):
        skip.extend(("correction_coefs", "prediction_coefs"))
        for name in ("altup_projections", "altup_unembed_projections"):
            skip.append(name)
            skip.extend(f"{name}.{i}" for i in range(8))
    # Qwen4 hyper-connections mix every layer's residual streams, so NF4 rounding on them compounds (PR #21399).
    if any(mt.startswith("qwen4") for mt in model_types):
        skip.extend(("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"))
    return skip
