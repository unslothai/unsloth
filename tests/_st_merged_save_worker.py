# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Runs in its own process, as _st_decoder_adapter_worker, whose helpers it uses."""

import os
import shutil
import sys
import tempfile

from _st_decoder_adapter_worker import LORA, close, encode, load, make_base, train

import torch
import transformers.modeling_utils as modeling_utils
from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, Qwen3ForCausalLM

from unsloth import FastSentenceTransformer

SHARDS = {"max_shard_size": "40KB"}


def make_plain_decoder(folder):
    make_base(folder)
    inner, plain = os.path.join(folder, "inner"), os.path.join(folder, "plain")
    Qwen3ForCausalLM(AutoConfig.from_pretrained(inner)).save_pretrained(plain)
    for name in os.listdir(inner):
        if name.startswith("token"):
            shutil.copy(os.path.join(inner, name), plain)
    return plain


def weight_files(folder):
    return sorted(name for name in os.listdir(folder) if name.startswith("model"))


def main(make, full):
    work = tempfile.mkdtemp()
    model = load(make(work), full_finetuning = full)
    if not full:
        model = FastSentenceTransformer.get_peft_model(model, **LORA)
    writes, write = [], modeling_utils.safe_save_file
    modeling_utils.safe_save_file = lambda tensors, name, *args, **kwargs: (
        writes.append(os.path.basename(str(name))),
        write(tensors, name, *args, **kwargs),
    )
    out = os.path.join(work, "out")
    for options in ({}, SHARDS, {}):
        train(model)
        want, trained = encode(model), [(n, p.requires_grad) for n, p in model.named_parameters()]
        writes.clear()
        model.save_pretrained_merged(out, **options)
        assert [(n, p.requires_grad) for n, p in model.named_parameters()] == trained
        close(encode(model), want, 0)
        assert not [name for name in os.listdir(out) if name.startswith("adapter")]
        written = weight_files(out)
        if full:
            assert sorted(writes) == [name for name in written if not name.endswith(".json")]
            assert ("model.safetensors" in written) != bool(options), written
            assert ("model.safetensors.index.json" in written) == bool(options), written
        stock = SentenceTransformer(out, device = "cpu", model_kwargs = {"dtype": torch.float32})
        close(
            stock.encode(["a red square", "square a a red", "red"], convert_to_tensor = True),
            want,
            5e-3,
        )
        close(encode(load(out, for_inference = True)), want, 5e-3)
    shutil.rmtree(work)
    print("WORKER OK")


if __name__ == "__main__":
    main(make_base if sys.argv[1] == "modules" else make_plain_decoder, sys.argv[2] == "full")
