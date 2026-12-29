# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which weight files of a checkpoint folder a model was loaded from. A folder can hold more than one save."""

import json
import os
import re
import shutil

__all__ = [
    "link_or_copy",
    "loaded_weights",
    "names_other_weights",
    "older_zoo_mixes_saves",
    "write_plain_index",
]

_A_SAVE = re.compile(r"(model|pytorch_model)(\.[^.]+)?(-\d{5}-of-\d{5})?\.(safetensors|bin)")
_AN_INDEX = re.compile(r"(model\.safetensors|pytorch_model\.bin)\.index(\.[^.]+)?\.json")


def names_other_weights(model):
    """The file name (it wins, as in transformers) or variant a load asked for, else None."""
    named = getattr(getattr(model, "config", None), "transformers_weights", None)
    return named or getattr(model, "_unsloth_hub_variant", None)


def _shards(folder, index):
    try:
        with open(os.path.join(folder, index), "r", encoding = "utf-8") as file:
            return set(json.load(file).get("weight_map", {}).values())
    except (OSError, ValueError):
        return set()


def _is_one_save(saves, indexes):
    """By the names alone, so the usual checkpoint costs no read."""
    if not indexes:
        return len(saves) < 2
    shards = [_A_SAVE.fullmatch(n) for n in saves]
    return len(indexes) == 1 and (
        not shards
        or (
            all(m[3] for m in shards)
            and len({(m[1], m[2], m[3][-5:], m[4]) for m in shards}) == 1
            and len(shards) == int(shards[0][3][-5:])
        )
    )


def loaded_weights(model, folder):
    """({file: name without a variant}, index, other files) in the order transformers looks for them.

    None if there is nothing to pick, or for vLLM, which follows the index on its own."""
    if getattr(model, "vllm_engine", None) is not None:
        return None
    names = set(os.listdir(folder))
    saves = {n for n in names if _A_SAVE.fullmatch(n)}
    indexes = {n for n in names if _AN_INDEX.fullmatch(n)}
    asked = names_other_weights(model)
    if not asked and _is_one_save(saves, indexes):
        return None
    variant = getattr(model, "_unsloth_hub_variant", None)
    named = getattr(getattr(model, "config", None), "transformers_weights", None)
    tag = f".{variant}" if variant and not named else ""
    choices = [
        (f"model{tag}.safetensors", "model.safetensors"),
        (f"model.safetensors.index{tag}.json", None),
        (f"pytorch_model{tag}.bin", "pytorch_model.bin"),
        (f"pytorch_model.bin.index{tag}.json", None),
    ]
    if isinstance(named, str):
        choices = [(named, None if named.endswith(".json") else "model.safetensors")]
    listed = {n: _shards(folder, n) for n in indexes}
    for source, plain in choices:
        if source not in names:
            continue
        index = None if plain else source
        if plain and not asked:
            # An index that names the loaded file is of the same save: its other files (an MTP head) stay.
            index = next((n for n in sorted(indexes) if source in listed[n]), None)
        files = (
            {n: n.replace(tag, "", 1) for n in _shards(folder, index)} if index else {source: plain}
        )
        if not files or not files.keys() <= names:
            return None  # shards in subfolders or missing: not a choice between two saves
        others = ((saves.union(*listed.values()) & names) - files.keys()) | (indexes - {index})
        if not others and all(k == v for k, v in files.items()):
            return None
        return files, index, others
    return None


def older_zoo_mixes_saves(model):
    """An older unsloth_zoo merges the shards an index names, also when model.safetensors beside it was loaded."""
    from unsloth_zoo import saving_utils

    if hasattr(saving_utils, "_files_of_one_save"):
        return False
    try:
        folder = getattr(model, "_unsloth_modelscope_snapshot", None) or model.config._name_or_path
        if not os.path.isdir(folder):
            from huggingface_hub import try_to_load_from_cache
            folder = os.path.dirname(
                try_to_load_from_cache(
                    folder,
                    "config.json",
                    cache_dir = getattr(model, "_unsloth_hub_cache_dir", None),
                    revision = getattr(model.config, "_commit_hash", None),
                )
            )
        folder = os.path.join(folder, getattr(model, "_unsloth_hub_subfolder", None) or "")
        files, _, others = loaded_weights(model, folder) or ((), None, ())
    except Exception:
        return False
    return "model.safetensors" in files and any("safetensors" in n for n in others)


def write_plain_index(folder, index, files, target):
    with open(os.path.join(folder, index), "r", encoding = "utf-8") as file:
        content = json.load(file)
    content["weight_map"] = {k: files[v] for k, v in content["weight_map"].items()}
    kind = "model.safetensors" if ".safetensors" in index else "pytorch_model.bin"
    with open(os.path.join(target, f"{kind}.index.json"), "w", encoding = "utf-8") as file:
        json.dump(content, file, indent = 2)


def link_or_copy(
    source,
    target,
    copy = True,
):
    # Linux os.link hard-links a symlink itself, and a Hub snapshot's relative one breaks once moved.
    source = os.path.realpath(source)
    for link in (os.link, os.symlink):
        try:
            return link(source, target)
        except OSError:
            continue
    if not copy:
        raise OSError(f"no link to {source} can be made at {target}")
    shutil.copy2(source, target)
