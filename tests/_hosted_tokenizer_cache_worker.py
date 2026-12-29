# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Loads tiny models the way a new Colab or Kaggle machine does; the caller sets the environment and the folder."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _model_hub_requests_worker import CONFIG, HOME, HUB, CudaIsHostMemory, load, model_files  # noqa: E402

from tokenizers import Tokenizer, models  # noqa: E402
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402
from unsloth import save, tokenizer_utils  # noqa: E402

tokenizer_utils.KAGGLE_TMP = os.path.abspath("kaggle_tmp")


class Purged(Exception):
    pass


def own_folders():
    found = Path.cwd().rglob("huggingface_tokenizers_cache/models--*")
    return sorted(path.name for path in found)


def main():
    out = {"hosted": [tokenizer_utils.IS_COLAB_ENVIRONMENT, tokenizer_utils.IS_KAGGLE_ENVIRONMENT]}
    HUB.commit("org/model", {**model_files(1.0), "tokenizer.model": b"sentencepiece"})
    out["first"] = load()
    out["first folders"] = own_folders()
    out["again"] = load()
    HUB.commit("org/tokenizer", model_files(2.0))
    out["other repo"] = load(tokenizer_name = "org/tokenizer")
    out["other repo folders"] = own_folders()

    # A merge on a short disk deletes the model from the cache before the tokenizer is saved.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>")),
        unk_token = "<unk>",
    )
    tokenizer.name_or_path = "org/model"
    with CudaIsHostMemory():
        model = LlamaForCausalLM(CONFIG)
    model.config._name_or_path = "org/model"
    save.IS_COLAB_ENVIRONMENT = True
    save._merge_needs_cache_purge = lambda *args: True
    free = save._free_cached_model

    def free_and_stop(model):
        free(model)
        raise Purged

    save._free_cached_model = free_and_stop
    try:
        save.unsloth_save_model(model, tokenizer, "merged", save_method = "merged_16bit")
    except Purged:
        out["purged"] = not Path(HOME, "hub", "models--org--model").exists()
    out["merged"] = os.listdir("merged") if os.path.isdir("merged") else []
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
