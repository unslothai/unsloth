# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which weight files of a checkpoint folder a model was loaded from. A folder can hold more than one save."""

import json
import os
import re
import shutil

__all__ = ["link_or_copy", "loaded_weights", "names_other_weights", "write_plain_index"]

_A_SAVE = re.compile(r"(model|pytorch_model)(\.[^.]+)?(-\d{5}-of-\d{5})?\.(safetensors|bin)")
_AN_INDEX = re.compile(r"(model\.safetensors|pytorch_model\.bin)\.index(\.[^.]+)?\.json")


def names_other_weights(model):
    """The variant or file name a load asked for instead of model.safetensors, else None."""
    named = getattr(getattr(model, "config", None), "transformers_weights", None)
    return getattr(model, "_unsloth_hub_variant", None) or named


def _shards(folder, index):
    try:
        with open(os.path.join(folder, index), "r", encoding = "utf-8") as file:
            return set(json.load(file).get("weight_map", {}).values())
    except (OSError, ValueError):
        return set()


def loaded_weights(model, folder):
    """({file: name without a variant}, index, other files) in the order transformers looks for them.

    None if there is nothing to pick, or for vLLM, which follows the index on its own."""
    if getattr(model, "vllm_engine", None) is not None:
        return None
    names = set(os.listdir(folder))
    variant = getattr(model, "_unsloth_hub_variant", None)
    named = getattr(getattr(model, "config", None), "transformers_weights", None)
    tag = f".{variant}" if variant else ""
    choices = [
        (f"model{tag}.safetensors", "model.safetensors"),
        (f"model.safetensors.index{tag}.json", None),
        (f"pytorch_model{tag}.bin", "pytorch_model.bin"),
        (f"pytorch_model.bin.index{tag}.json", None),
    ]
    if isinstance(named, str):
        choices = [(named, None if named.endswith(".json") else "model.safetensors")]
    for source, plain in choices:
        if source not in names:
            continue
        index = None if plain else source
        files = (
            {source: plain}
            if plain
            else {n: n.replace(tag, "", 1) for n in _shards(folder, source)}
        )
        if not files or not files.keys() <= names:
            return None  # shards in subfolders or missing: not a choice between two saves
        indexes = {n for n in names if _AN_INDEX.fullmatch(n)}
        others = {n for n in names if _A_SAVE.fullmatch(n)}.union(
            *(_shards(folder, n) for n in indexes)
        )
        others = ((others & names) - files.keys()) | (indexes - {index})
        if not others and all(k == v for k, v in files.items()):
            return None
        return files, index, others
    return None


def write_plain_index(folder, index, files, target):
    with open(os.path.join(folder, index), "r", encoding = "utf-8") as file:
        content = json.load(file)
    content["weight_map"] = {k: files[v] for k, v in content["weight_map"].items()}
    kind = "model.safetensors" if ".safetensors" in index else "pytorch_model.bin"
    with open(os.path.join(target, f"{kind}.index.json"), "w", encoding = "utf-8") as file:
        json.dump(content, file, indent = 2)


def link_or_copy(source, target):
    # Linux os.link hard-links a symlink itself, and a Hub snapshot's relative one breaks once moved.
    source = os.path.realpath(source)
    for link in (os.link, os.symlink):
        try:
            return link(source, target)
        except OSError:
            continue
    shutil.copy2(source, target)
