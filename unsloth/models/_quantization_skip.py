# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Per-architecture modules kept out of bitsandbytes 4/8-bit. Stdlib only: the CPU backend loads this file too."""


def _mamba_ssm_importable():
    import importlib.util
    try:
        return importlib.util.find_spec("mamba_ssm") is not None
    except (ImportError, ValueError):
        return True


def _architecture_skip_modules(model_types):
    model_types = model_types or []
    skip = []
    # Nemotron-H's fused Mamba kernels pass out_proj.weight straight to F.linear, which fails on Params4bit.
    if any(mt == "nemotron_h" for mt in model_types):
        skip.append("out_proj")
    if any(mt == "mamba" for mt in model_types):
        skip.append("dt_proj")
    if any(mt in ("mamba", "falcon_mamba") for mt in model_types) and _mamba_ssm_importable():
        skip.extend(m for m in ("dt_proj", "x_proj", "out_proj") if m not in skip)
    if any(mt in ("longcat_flash", "longcat_flash_lsa") for mt in model_types):
        skip.extend(("q_b_proj", "kv_b_proj"))
    if any(mt in ("kimi_k3", "kimi_linear") for mt in model_types):
        skip.extend(("self_attention_res_proj", "mlp_res_proj", "output_attn_res_proj"))
    if any(mt in ("moonshine", "moonshine_streaming") for mt in model_types):
        skip.append("proj_out")
    if any(mt == "wavlm" for mt in model_types):
        # On transformers 4.x a bare "attention" also matches a BERT decoder's attention.
        skip.extend(
            (
                "attention.q_proj",
                "attention.k_proj",
                "attention.v_proj",
                "attention.out_proj",
            )
        )
        skip.extend(f"encoder.layers.{i}.attention" for i in range(48))
    if any(mt.startswith("deepseek_v41") for mt in model_types):
        skip.append("o_a_proj")
    # Inkling 2's loop message gates cast inputs to down_proj.weight.dtype; packed uint8 would truncate them.
    if any(mt.startswith("inkling2_loop") for mt in model_types):
        skip.extend(
            f"{gate}_message_gate.{proj}"
            for gate in ("q", "k", "v", "mlp")
            for proj in ("down_proj", "forget_gate_proj", "message_gate_proj")
        )
    # Gemma 3n AltUp clamps prediction_coefs.weight in place when training, which fails on packed uint8.
    if any(mt.startswith("gemma3n") for mt in model_types):
        skip.extend(("correction_coefs", "prediction_coefs"))
        for name in ("altup_projections", "altup_unembed_projections"):
            skip.append(name)
            skip.extend(f"{name}.{i}" for i in range(8))
    if any(mt.startswith("qwen4") for mt in model_types):
        skip.extend(("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"))
    return skip
