# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The estimate must count Whisper's decoder and its own layer names, not one decoder-only stack."""

import json

import pytest

from utils.hardware import hardware
from utils.hardware.vram_estimation import (
    compute_activation_bytes,
    compute_lora_params,
    compute_total_params,
    extract_arch_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

# d_model, encoder layers, decoder layers
SIZES = {
    "tiny": (384, 4, 4),
    "base": (512, 6, 6),
    "small": (768, 12, 12),
    "medium": (1024, 24, 24),
    "large-v3": (1280, 32, 32),
    "large-v3-turbo": (1280, 32, 4),
    "distil-large-v3": (1280, 32, 2),
    "distil-small.en": (768, 12, 4),
}


@pytest.fixture(scope = "module", params = SIZES.values(), ids = SIZES.keys())
def whisper(request, tmp_path_factory):
    d_model, encoder_layers, decoder_layers = request.param
    raw = dict(
        model_type = "whisper",
        d_model = d_model,
        encoder_layers = encoder_layers,
        decoder_layers = decoder_layers,
        num_hidden_layers = encoder_layers,
        encoder_attention_heads = d_model // 64,
        decoder_attention_heads = d_model // 64,
        encoder_ffn_dim = 4 * d_model,
        decoder_ffn_dim = 4 * d_model,
        num_mel_bins = 128 if d_model == 1280 else 80,
        vocab_size = 51866,
    )
    config = transformers.WhisperConfig(**{k: v for k, v in raw.items() if k != "model_type"})
    with torch.device("meta"):
        model = transformers.WhisperForConditionalGeneration(config)
    folder = tmp_path_factory.mktemp("whisper")
    (folder / "config.json").write_text(json.dumps(raw), encoding = "utf-8")
    arch = extract_arch_config(hardware._load_config_for_gpu_estimate(str(folder)))
    assert arch == extract_arch_config(config)
    return arch, model, str(folder)


@pytest.mark.parametrize("targets", ["all-linear", ["q_proj", "v_proj"], ["fc1", "out_proj"]])
def test_lora_weights_match_the_model(whisper, targets):
    arch, model, _ = whisper
    real = sum(
        (module.in_features + module.out_features) * 64
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name != "proj_out"
        and (targets == "all-linear" or name.rsplit(".", 1)[-1] in targets)
    )
    assert compute_lora_params(arch, 64, targets) == real


def test_total_weights_match_the_model(whisper):
    arch, model, _ = whisper
    real = sum(p.numel() for p in model.parameters())
    # The two convolutions and the position tables are not counted.
    assert compute_total_params(arch) == pytest.approx(real, rel = 0.05)


@pytest.mark.parametrize("training_type", ["LoRA/QLoRA", "Full Finetuning"])
def test_the_app_estimate_prices_whisper_in_16bit(whisper, training_type):
    _, model, folder = whisper

    def estimate(**kwargs):
        return hardware.estimate_required_model_memory_gb(
            folder, training_type = training_type, target_modules = ["q_proj", "v_proj"], **kwargs
        )

    gb, metadata = estimate(load_in_4bit = False)
    assert metadata["estimation_mode"] == "detailed"
    real = sum(p.numel() for p in model.parameters()) * 2 / 1024**3
    assert metadata["vram_breakdown"]["model_weights_gb"] == pytest.approx(real, rel = 0.05)
    if training_type == "LoRA/QLoRA":
        assert estimate(load_in_4bit = True)[0] == gb
    assert estimate(load_in_4bit = False, max_seq_length = 131072)[0] == gb


# Peak of one step in GB, minus weights and gradients: bf16, SDPA, batch 2, 60 label tokens.
@pytest.mark.parametrize(
    "d_model, layers, checkpointing, measured",
    [
        (1280, (6, 2), "true", 0.238),
        (1280, (6, 2), "none", 0.823),
        (384, (6, 2), "true", 0.080),
        (384, (6, 2), "none", 0.282),
    ],
)
def test_activations_are_near_a_measured_step(d_model, layers, checkpointing, measured):
    arch = extract_arch_config(
        transformers.WhisperConfig(
            d_model = d_model,
            encoder_layers = layers[0],
            decoder_layers = layers[1],
            encoder_attention_heads = d_model // 64,
            encoder_ffn_dim = 4 * d_model,
        )
    )
    for attention in ("sdpa", "eager"):
        estimate = compute_activation_bytes(arch, 2, 448, checkpointing, True, attention)
        assert estimate / 1024**3 == pytest.approx(measured, rel = 0.35)
