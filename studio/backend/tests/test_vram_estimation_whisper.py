# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The estimate must count Whisper's decoder and its own layer names, not one decoder-only stack."""

import pytest

from utils.hardware.vram_estimation import (
    compute_lora_params,
    compute_total_params,
    extract_arch_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope = "module", params = [32, 2], ids = ["large-v3", "distil"])
def whisper(request):
    config = transformers.WhisperConfig(
        d_model = 1280,
        encoder_layers = 32,
        decoder_layers = request.param,
        encoder_attention_heads = 20,
        decoder_attention_heads = 20,
        encoder_ffn_dim = 5120,
        decoder_ffn_dim = 5120,
        num_mel_bins = 128,
        vocab_size = 51866,
    )
    with torch.device("meta"):
        model = transformers.WhisperForConditionalGeneration(config)
    return extract_arch_config(config), model


@pytest.mark.parametrize("targets", ["all-linear", ["q_proj", "v_proj"], ["fc1", "out_proj"]])
def test_lora_weights_match_the_model(whisper, targets):
    arch, model = whisper
    real = sum(
        (module.in_features + module.out_features) * 64
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name != "proj_out"
        and (targets == "all-linear" or name.rsplit(".", 1)[-1] in targets)
    )
    assert compute_lora_params(arch, 64, targets) == real


def test_total_weights_match_the_model(whisper):
    arch, model = whisper
    real = sum(p.numel() for p in model.parameters())
    # The two convolutions and the position tables are not counted.
    assert compute_total_params(arch) == pytest.approx(real, rel = 0.02)
