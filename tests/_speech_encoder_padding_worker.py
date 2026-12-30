# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loads tiny speech and text models with the real loaders and compares them with plain Transformers."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

_SIZES = dict(
    vocab_size = 16,
    hidden_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 2,
    intermediate_size = 64,
)
_CONVOLUTIONS = dict(
    conv_dim = (16, 16),
    conv_stride = (5, 2),
    conv_kernel = (10, 3),
    num_feat_extract_layers = 2,
    num_conv_pos_embeddings = 16,
    num_conv_pos_embedding_groups = 2,
    feat_extract_norm = "layer",
)
_CLIPS = [
    np.random.default_rng(i).normal(size = n).astype("float32") for i, n in ((0, 4000), (1, 1500))
]


def _saved(kind, folder):
    torch.manual_seed(0)
    if kind == "Wav2Vec2Bert":
        config = transformers.Wav2Vec2BertConfig(
            feature_projection_input_dim = 160, output_hidden_size = 32, **_SIZES
        )
        extractor = transformers.SeamlessM4TFeatureExtractor()
    else:
        config = getattr(transformers, f"{kind}Config")(**_SIZES, **_CONVOLUTIONS)
        extractor = transformers.Wav2Vec2FeatureExtractor(return_attention_mask = True)
    getattr(transformers, f"{kind}ForCTC")(config).save_pretrained(folder)
    extractor.save_pretrained(folder)


def _short_clip(model, extractor):
    batch = extractor(_CLIPS, sampling_rate = 16000, padding = True, return_tensors = "pt")
    with torch.no_grad():
        return model.eval()(**batch).logits[1].float()


@pytest.mark.parametrize("kind", ["Wav2Vec2", "Hubert", "WavLM", "Wav2Vec2Bert"])
def test_a_speech_encoder_reads_a_batch_as_plain_transformers_does(kind, tmp_path):
    from unsloth import FastLanguageModel, FastModel

    _saved(kind, tmp_path / "model")
    plain = transformers.AutoModelForCTC.from_pretrained(
        tmp_path / "model", torch_dtype = torch.float32
    )
    expected = _short_clip(
        plain, transformers.AutoFeatureExtractor.from_pretrained(tmp_path / "model")
    )
    model, extractor = FastModel.from_pretrained(
        str(tmp_path / "model"),
        auto_model = transformers.AutoModelForCTC,
        max_seq_length = 64,
        dtype = torch.float32,
        load_in_4bit = False,
        device_map = {"": "cpu"},
    )
    model.enable_input_require_grads()
    model.disable_input_require_grads()
    for loader in (FastModel, FastLanguageModel):
        for switch in (loader.for_inference, loader.for_training):
            switch(model)
            assert extractor.padding_side == "right"
            torch.testing.assert_close(
                _short_clip(model, extractor), expected, atol = 1e-4, rtol = 1e-4
            )

    FastModel.for_inference(model)
    extractor.save_pretrained(tmp_path / "saved")
    saved = json.loads(
        (tmp_path / "saved" / "preprocessor_config.json").read_text(encoding = "utf-8")
    )
    assert saved["padding_side"] == "right"


@pytest.mark.parametrize(
    "name, auto_class",
    [
        ("tiny-random-T5ForConditionalGeneration", None),
        ("tiny-random-BertForSequenceClassification", "AutoModelForSequenceClassification"),
    ],
)
def test_text_encoders_keep_their_side_in_fast_language_model(name, auto_class):
    from unsloth import FastLanguageModel

    options = {} if auto_class is None else {"auto_model": getattr(transformers, auto_class)}
    model, tokenizer = FastLanguageModel.from_pretrained(
        f"hf-internal-testing/{name}",
        max_seq_length = 64,
        dtype = torch.float32,
        load_in_4bit = False,
        device_map = {"": "cpu"},
        **options,
    )
    assert tokenizer.padding_side == "right"
    FastLanguageModel.for_inference(model)
    assert tokenizer.padding_side == "right"
