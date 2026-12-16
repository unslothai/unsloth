# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trainer.train() aligns config.eos_token_id with the tokenizer (transformers >= 5). A model whose submodules baked
the pretrained EOS in at construction (Qwen4's n-gram PLE embedding) must keep that config EOS, else the saved
config reloads into a model that segments n-grams differently from the one that trained. Models without such a
module keep the stock alignment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[1])), unsloth.__file__
import torch, transformers as t, tokenizers
import transformers.trainer as trainer_module

out = {"has_align": hasattr(trainer_module, "align_special_tokens")}
if out["has_align"]:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "<eot>": 4, **{f"w{i}": i for i in range(5, 64)}}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    tok = t.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>",
                                    eos_token = "<eot>", unk_token = "<unk>")

    class NGram(torch.nn.Module):
        def __init__(self, eos):
            super().__init__()
            self.eos_token_id = eos
            self.ngram_embedding = torch.nn.Embedding(8, 4)

    class LongcatNgramEmbedding(torch.nn.Module):
        def __init__(self, eos):
            super().__init__()
            self.eos_token_id = eos
            self.embedders = torch.nn.ModuleList([torch.nn.Embedding(8, 4)])

    def build(baked):
        model = t.LlamaForCausalLM(t.LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64,
                                                 num_hidden_layers = 1, num_attention_heads = 2,
                                                 num_key_value_heads = 1, bos_token_id = 1, eos_token_id = 2,
                                                 pad_token_id = 0))
        if baked:
            model.model.ple = baked(model.config.eos_token_id)
        return model

    for name, baked in (("baked", NGram), ("named", LongcatNgramEmbedding), ("plain", None)):
        model = build(baked)
        trainer_module.align_special_tokens(model, tok)
        gen = model.generation_config.eos_token_id
        out[name] = {
            "config_eos": model.config.eos_token_id,
            "generation_eos": gen if isinstance(gen, list) else [gen],
        }
json.dump(out, open(sys.argv[2], "w"))
print("PROBE_DONE")
"""


def test_baked_eos_survives_trainer_alignment(tmp_path):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    result = tmp_path / "result.json"
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(_ROOT), str(result)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0 and "PROBE_DONE" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    out = json.loads(result.read_text())
    if not out["has_align"]:
        pytest.skip(
            "transformers < 5 has no module-level align_special_tokens (Qwen4 needs >= 5.26)"
        )
    # A model with a module that baked EOS 2 keeps config EOS 2; generation still stops on the tokenizer's 4.
    assert out["baked"]["config_eos"] == 2, out
    assert 4 in out["baked"]["generation_eos"], out
    assert out["named"]["config_eos"] == 2, out
    # Stock alignment untouched elsewhere.
    assert out["plain"]["config_eos"] == 4, out
