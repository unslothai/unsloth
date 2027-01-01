# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses context parallelism accepts Gemma 3 as Unsloth's own loader gives it: compiled and patched."""

import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("transformers.models.gemma3")
pytest.importorskip("bitsandbytes")

TESTS = pathlib.Path(__file__).resolve().parent

SCRIPT = r"""
import sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/.."]
import _zoo_aggressive_cuda_spoof as spoof
spoof.apply()
import torch
import unsloth
from unsloth import FastModel, context_parallel as cp
from unsloth.models import llama, vision
for module in (llama, vision):
    module.get_device_stats = lambda *args: ("GPU", "GPU", 24.0)
from tokenizers import Tokenizer, models
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, PreTrainedTokenizerFast

words = {"<pad>": 0, "</s>": 1, "<s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 96)}}
PreTrainedTokenizerFast(
    tokenizer_object = Tokenizer(models.WordLevel(words, unk_token = "<unk>")),
    pad_token = "<pad>", eos_token = "</s>", bos_token = "<s>", unk_token = "<unk>",
).save_pretrained(sys.argv[2])
Gemma3ForCausalLM(Gemma3TextConfig(
    vocab_size = 96, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 8, sliding_window = 8, query_pre_attn_scalar = 8,
    layer_types = ["sliding_attention", "full_attention"], max_position_embeddings = 256,
)).save_pretrained(sys.argv[2])
for load in range(2):
    model, _ = FastModel.from_pretrained(
        sys.argv[2], load_in_4bit = False, max_seq_length = 64, dtype = torch.float32)
    attention = type(cp._attention_modules(model)[0])
    assert attention.__module__.startswith("unsloth_compiled_module_"), attention
    cp._check_cp_model(model, 2, "ulysses")
    print("ACCEPTED", load)
"""


@pytest.mark.parametrize("float32", ["0", "1"])
def test_the_loaded_gemma3_is_accepted(tmp_path, float32):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_ALLOW_CPU = "1",
        UNSLOTH_FORCE_FLOAT32 = float32,
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
    )
    for name in ("UNSLOTH_FORCE_CPU", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_DISABLE_CPU_FALLBACK"):
        env.pop(name, None)
    script = tmp_path / "run.py"
    script.write_text(SCRIPT, encoding = "utf-8")
    done = subprocess.run(
        [sys.executable, str(script), str(TESTS), str(tmp_path / "model")],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert done.stdout.count("ACCEPTED") == 2, done.stdout[-2000:] + done.stderr[-5000:]
