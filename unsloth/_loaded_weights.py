# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which weight files of a folder that holds several saves a model was loaded from."""

import json
import math
import os
import re
import shutil

__all__ = [
    "is_torchao_weight",
    "link_or_copy",
    "loaded_weights",
    "names_other_weights",
    "older_zoo_mixes_saves",
    "trained_since_load",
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
    """({file: plain name}, index, other files) as transformers picks them, None for one save or vLLM (follows the index)."""
    if getattr(model, "vllm_engine", None) is not None:
        return None
    names = set(os.listdir(folder))
    saves = {n for n in names if _A_SAVE.fullmatch(n)}
    indexes = {n for n in names if _AN_INDEX.fullmatch(n)}
    asked = names_other_weights(model)
    if not asked and _is_one_save(saves, indexes):
        return None
    from unsloth.models._weight_file import checkpoint_file_taken

    variant = getattr(model, "_unsloth_hub_variant", None)
    tag = f".{variant}" if variant and asked == variant else ""
    source = checkpoint_file_taken(folder, model.config, variant)
    if source is None:
        bins = (f"pytorch_model{tag}.bin", f"pytorch_model.bin.index{tag}.json")
        source = next((n for n in bins if n in names), None)
    if source not in names:
        return None
    listed = {n: _shards(folder, n) for n in indexes}
    index = source if source.endswith(".json") else None
    if index is None and not asked:
        # An index that names the loaded file is of the same save: its other files (an MTP head) stay.
        index = next((n for n in sorted(indexes) if source in listed[n]), None)
    if index:
        files = {n: n.replace(tag, "", 1) for n in _shards(folder, index)}
    else:
        files = {source: "pytorch_model.bin" if source.endswith(".bin") else "model.safetensors"}
    if not files or not files.keys() <= names:
        return None  # shards in subfolders or missing: not a choice between two saves
    others = ((saves.union(*listed.values()) & names) - files.keys()) | (indexes - {index})
    if not others and all(k == v for k, v in files.items()):
        return None
    return files, index, others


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


def _reverses(conversion):
    """False for the reading of quantized weights (torchao), which has no way back and renames nothing."""
    try:
        conversion.reverse_transform()
    except NotImplementedError:
        return False
    return True


def _saved_names(model, params):
    """{name in the checkpoint: live tensor}, as save_pretrained names them."""
    from unsloth.import_fixes import _revert_weight_conversion_fn

    revert = _revert_weight_conversion_fn()
    if revert is not None:
        conversions = model.__dict__.get("_weight_conversions", None)
        try:
            if isinstance(conversions, (list, tuple)):
                model._weight_conversions = [c for c in conversions if _reverses(c)]
            return revert(model, dict(params))
        finally:
            if isinstance(conversions, (list, tuple)):
                model._weight_conversions = conversions
    named = {}
    renames = getattr(model, "_checkpoint_conversion_mapping", None) or {}
    for name, param in params.items():
        for new, old in ((v, k) for k, v in renames.items()):
            name, found = re.subn(new, re.sub(r"\(.*\)", "", old.lstrip("^")), name)
            if found:
                break
        named[name] = param
    return named


class _SavedWeights:
    def __init__(self, folder, files):
        self.folder, self.of, self.open = folder, {}, {}
        for file in files:
            path = os.path.join(folder, file)
            if file.endswith(".safetensors"):
                from safetensors import safe_open
                self.open[file] = safe_open(path, framework = "pt")
                names = self.open[file].keys()
            else:
                import torch
                self.open[file] = names = torch.load(
                    path, map_location = "cpu", weights_only = True, mmap = True
                )
            self.of.update(dict.fromkeys(names, file))

    def get(self, name):
        source = self.open[self.of[name]]
        return source[name] if isinstance(source, dict) else source.get_slice(name)


def _rows_to_compare(shape, whole):
    """(start, stop) of rows. A large weight is sampled: an optimizer step changes all of a matrix."""
    rows, width = shape[0], math.prod(shape[1:])
    if whole or rows * width <= 1 << 21:
        step = max(1, (1 << 24) // width)
        return [(at, min(at + step, rows)) for at in range(0, rows, step)]
    take, parts = max(1, (1 << 15) // width), min(rows, 16)
    return [(at, min(at + take, rows)) for at in (i * (rows - 1) // parts for i in range(parts))]


def _differs(live, name, saved, table):
    import torch

    if name not in saved.of:
        return True
    stored = saved.get(name)
    shape = tuple(stored.shape if isinstance(stored, torch.Tensor) else stored.get_shape())
    if shape != tuple(live.shape):
        return True
    if not shape:
        shape, live, stored = (
            (1,),
            live[None],
            [stored[...]] if not isinstance(stored, torch.Tensor) else stored[None],
        )
    scale = saved.get(f"{name}_scale")[:] if f"{name}_scale" in saved.of else None
    for start, stop in _rows_to_compare(shape, table):
        now, then = live[start:stop], stored[start:stop].to(live.device)
        if not then.is_floating_point():
            return True
        if then.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and then.dtype != now.dtype:
            if scale is None or scale.numel() not in (1, shape[0]):
                return True
            rows = scale.reshape(-1, 1).to(live.device)
            then = then.to(now.dtype) * (rows if len(rows) == 1 else rows[start:stop]).to(now.dtype)
        then = then.to(now.dtype)
        if torch.equal(now, then):
            continue
        # Loading a table clears the row of the padding token.
        if not table or not ((now == then).all(-1) | (now == 0).all(-1)).all():
            return True
    return False


def is_torchao_weight(param):
    """A quantized weight of torchao: it does not train, although a load leaves `requires_grad` set."""
    return type(param).__module__.startswith("torchao.")


def trained_since_load(
    model,
    folder,
    only = None,
):
    """True when a trainable weight (of the names `only`) is not the one `folder` holds, or cannot be found there."""
    import torch

    if not isinstance(model, torch.nn.Module) or not os.path.isdir(folder):
        return False
    params = {
        name: param.detach()
        for name, param in model.named_parameters()
        if param.requires_grad
        and param.is_floating_point()
        and param.device.type != "meta"
        and not is_torchao_weight(param)
        and (only is None or name in only)
    }
    if not params:
        return False
    picked = loaded_weights(model, folder)
    files = [n for n in (picked[0] if picked else os.listdir(folder)) if _A_SAVE.fullmatch(n)]
    if not picked and any(n.endswith(".safetensors") for n in files):
        files = [n for n in files if n.endswith(".safetensors")]
    if not files:
        return False
    try:
        table = model.get_input_embeddings().weight
    except Exception:
        table = None
    try:
        saved = _SavedWeights(folder, files)
    except Exception:
        return False  # not readable, which the converter reports
    try:
        with torch.no_grad():
            named = _saved_names(model, params)
            tables = {k for k, v in named.items() if table is not None and v.shape == table.shape}
            # The small ones first: they are read whole, and training changes them too.
            order = sorted(named, key = lambda name: named[name].numel())
            return any(_differs(named[name], name, saved, name in tables) for name in order)
    except Exception:
        return True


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
