# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fp8_full_finetune_dequant import _write_tiny_tokenizer  # noqa: E402

CHECKPOINT_WINDOW = 2048
EXTENDED_LENGTH = 4 * CHECKPOINT_WINDOW
SHORT_LENGTH = CHECKPOINT_WINDOW // 2

# Records the config each load hands to transformers, then stops before any weight is read.
_CAPTURE = r"""
import json, sys, torch
tests_dir, folder, route, max_seq_length, out_path = sys.argv[1:6]
sys.path.insert(0, tests_dir)
if not torch.cuda.is_available():
    # No weight is read, so a GPU-less box runs this too, under the CI spoof.
    import _zoo_aggressive_cuda_spoof
    _zoo_aggressive_cuda_spoof.apply()
import unsloth, transformers
from unsloth import FastLanguageModel, FastModel

class StopBeforeWeights(Exception):
    pass

def capture(cls, *args, config = None, **kwargs):
    rope = dict(getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {})
    rope_type = rope.get("rope_type") or rope.get("type")
    with open(out_path, "w", encoding = "utf-8") as file:
        json.dump([None if rope_type == "default" else rope_type, rope.get("factor"),
                   config.max_position_embeddings], file)
    raise StopBeforeWeights

transformers.AutoModelForCausalLM.from_pretrained = classmethod(capture)
routes = {
    "full_finetuning": (FastLanguageModel, dict(full_finetuning = True)),
    "load_in_8bit": (FastLanguageModel, dict(load_in_8bit = True, load_in_4bit = False)),
    "fastmodel": (FastModel, dict(load_in_4bit = False)),
}
entry, kwargs = routes[route]
try:
    entry.from_pretrained(folder, max_seq_length = int(max_seq_length), dtype = torch.bfloat16,
                          device_map = "cpu", **kwargs)
except StopBeforeWeights:
    pass
"""


def _write_checkpoint(folder, kind):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Phi3Config, Phi3ForCausalLM

    shape = dict(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = CHECKPOINT_WINDOW,
        tie_word_embeddings = False,
    )
    rotary_pairs = shape["hidden_size"] // shape["num_attention_heads"] // 2
    if kind == "plain":
        config = LlamaConfig(**shape)
    elif kind == "llama3":
        config = LlamaConfig(
            **shape,
            rope_scaling = {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": CHECKPOINT_WINDOW // 8,
            },
        )
    elif kind == "yarn":
        # Qwen's long-context recipe: YaRN added to the config, max_position_embeddings left as is.
        config = LlamaConfig(
            **shape,
            rope_scaling = {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": CHECKPOINT_WINDOW,
            },
        )
    else:
        config = Phi3Config(
            **shape,
            pad_token_id = 0,
            original_max_position_embeddings = CHECKPOINT_WINDOW // 4,
            rope_scaling = {
                "type": "longrope",
                "short_factor": [1.0] * rotary_pairs,
                "long_factor": [4.0] * rotary_pairs,
            },
        )
    model_class = LlamaForCausalLM if config.model_type == "llama" else Phi3ForCausalLM
    torch.manual_seed(0)
    model_class(config).save_pretrained(folder)
    _write_tiny_tokenizer(str(folder))


def _captured(tmp_path, kind, route, max_seq_length):
    folder = tmp_path / kind
    _write_checkpoint(folder, kind)
    out_path = tmp_path / "captured.json"
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            _CAPTURE,
            tests_dir,
            str(folder),
            route,
            str(max_seq_length),
            str(out_path),
        ],
        capture_output = True,
        text = True,
        env = {**os.environ, "HF_HUB_OFFLINE": "1"},
        timeout = 600,
    )
    if not out_path.is_file():
        raise AssertionError((run.stdout[-3000:], run.stderr[-3000:]))
    return json.loads(out_path.read_text(encoding = "utf-8"))


ROUTES = ("full_finetuning", "load_in_8bit", "fastmodel")


@pytest.mark.parametrize("route", ROUTES)
def test_plain_rope_past_the_window_gets_the_lora_route_linear_scaling(tmp_path, route):
    # FastLlamaModel (the 4-bit / 16-bit LoRA route) sets linear x4 and widens the window to 8192.
    assert _captured(tmp_path, "plain", route, EXTENDED_LENGTH) == [
        "linear",
        EXTENDED_LENGTH / CHECKPOINT_WINDOW,
        EXTENDED_LENGTH,
    ]


@pytest.mark.parametrize("route", ROUTES)
def test_within_the_window_nothing_changes(tmp_path, route):
    assert _captured(tmp_path, "plain", route, SHORT_LENGTH) == [None, None, CHECKPOINT_WINDOW]


@pytest.mark.parametrize("route", ROUTES)
def test_native_llama3_scaling_is_kept_past_the_window(tmp_path, route):
    assert _captured(tmp_path, "llama3", route, EXTENDED_LENGTH) == [
        "llama3",
        8.0,
        EXTENDED_LENGTH,
    ]


@pytest.mark.parametrize("route", ROUTES)
def test_native_yarn_is_left_alone_past_the_window(tmp_path, route):
    assert _captured(tmp_path, "yarn", route, EXTENDED_LENGTH) == [
        "yarn",
        4.0,
        CHECKPOINT_WINDOW,
    ]


@pytest.mark.parametrize("route", ROUTES)
def test_longrope_is_left_alone(tmp_path, route):
    assert _captured(tmp_path, "longrope", route, EXTENDED_LENGTH) == [
        "longrope",
        None,
        CHECKPOINT_WINDOW,
    ]
