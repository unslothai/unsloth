# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Loads tiny models the way a new Colab or Kaggle machine does; the caller sets the environment and the folder."""

import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _model_hub_requests_worker import HOME, HUB, CudaIsHostMemory, load, model_files  # noqa: E402

import sentencepiece  # noqa: E402
import torch  # noqa: E402
from tokenizers import Tokenizer, decoders, models, normalizers  # noqa: E402
from unsloth import FastLanguageModel, save, tokenizer_utils  # noqa: E402

save.KAGGLE_TMP = tokenizer_utils.KAGGLE_TMP = os.path.abspath("kaggle_tmp")


def spm_files():
    model = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator = iter([f"hello world w{i} abc" for i in range(500)]),
        model_writer = model,
        vocab_size = 60,
        model_type = "bpe",
        minloglevel = 2,
    )
    pieces = sentencepiece.SentencePieceProcessor(model_proto = model.getvalue())
    vocab = {pieces.id_to_piece(i): i for i in range(len(pieces))}
    merges = [
        next((p[:i], p[i:]) for i in range(len(p) - 1, 0, -1) if p[:i] in vocab and p[i:] in vocab)
        for p in vocab
        if len(p) > 1 and not p.startswith("<")
    ]
    fast = Tokenizer(models.BPE(vocab, merges, unk_token = "<unk>", fuse_unk = True))
    fast.normalizer = normalizers.Replace(" ", "\u2581")
    fast.decoder = decoders.Replace("\u2581", " ")
    fast.add_special_tokens(["<unk>", "<s>", "</s>", "<pad>"])
    config = {
        "tokenizer_class": "GemmaTokenizer",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
    }
    config["pad_token"] = "<pad>"
    config["added_tokens_decoder"] = {"60": {"content": "<pad>", "special": True}}
    return {
        **model_files(3.0),
        "tokenizer.json": fast.to_str().encode(),
        "tokenizer.model": model.getvalue(),
        "tokenizer_config.json": json.dumps(config).encode(),
    }


def contents(folder):
    names = ("tokenizer", "added_tokens", "special_tokens", "chat_template")
    return {
        p.name: p.read_bytes().hex() for p in Path(folder).iterdir() if p.name.startswith(names)
    }


def own_folders():
    found = Path.cwd().rglob("huggingface_tokenizers_cache/models--*")
    return sorted(path.name for path in found)


def main():
    out = {"hosted": [tokenizer_utils.IS_COLAB_ENVIRONMENT, tokenizer_utils.IS_KAGGLE_ENVIRONMENT]}
    HUB.commit("org/model", model_files(1.0))
    out["first"] = load()
    out["first folders"] = own_folders()
    out["again"] = load()
    HUB.commit("org/tokenizer", model_files(2.0))
    out["other repo"] = load(tokenizer_name = "org/tokenizer")
    out["other repo folders"] = own_folders()

    HUB.commit("org/spm", spm_files())
    with CudaIsHostMemory():
        model, tokenizer = FastLanguageModel.from_pretrained(
            "org/spm",
            max_seq_length = 32,
            dtype = torch.float32,
            load_in_4bit = False,
            device_map = {"": "cpu"},
        )
        tokenizer.save_pretrained("before")
        os.environ["HF_HUB_OFFLINE"] = "1"
        save.IS_COLAB_ENVIRONMENT = not save.IS_KAGGLE_ENVIRONMENT
        save._merge_needs_cache_purge = lambda *args: True
        save.unsloth_save_model(model, tokenizer, "first", save_method = "merged_16bit")
        out["purged"] = not Path(HOME, "hub", "models--org--spm", "snapshots").exists()
        save.unsloth_save_model(model, tokenizer, "second", save_method = "merged_16bit")
        tokenizer.save_pretrained("after")
    out["saved"] = {name: contents(name) for name in ("before", "first", "second", "after")}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
