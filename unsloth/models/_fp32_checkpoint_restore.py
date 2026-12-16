# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Full finetuning keeps some weights in float32 (norms under bfloat16 mixed precision, every weight under
float16 / float32 mixed precision), and save_pretrained writes them as float32. A 16-bit load rounds those
tensors first and the training preparation only upcasts the rounded value, so a reloaded full finetune lost
every norm update smaller than half a bfloat16 step. This re-reads such tensors from the checkpoint."""

import json
import os
import re

import torch

__all__ = ["restore_float32_checkpoint_weights"]

_NORM_CLASS = re.compile(r"(?i)(rms_?norm|layer_?norm)")
# Same name tokens as unsloth_zoo.training_utils.prepare_model_for_training's norm test.
_NORM_NAME_TOKENS = ("norm.", "_layernorm", "layer_norm", "norm1.", "norm2.")


def _norm_parameter_ids(model):
    ids = set()
    for _, module in model.named_modules():
        if _NORM_CLASS.search(type(module).__name__):
            for _, p in module.named_parameters(recurse = False):
                ids.add(id(p))
    for name, p in model.named_parameters(remove_duplicate = False):
        if any(t in name for t in _NORM_NAME_TOKENS):
            ids.add(id(p))
    return ids


def _checkpoint_files(
    model_name,
    revision = None,
    subfolder = None,
    cache_dir = None,
    token = None,
):
    """Local safetensors files of a checkpoint that is already on disk; never downloads."""
    if not isinstance(model_name, str):
        return []
    sub = subfolder or ""

    def find(filename):
        if os.path.isdir(model_name):
            path = os.path.join(model_name, sub, filename)
            return path if os.path.isfile(path) else None
        try:
            from transformers.utils import cached_file
            return cached_file(
                model_name,
                filename,
                subfolder = sub,
                revision = revision,
                cache_dir = cache_dir,
                token = token,
                local_files_only = True,
                _raise_exceptions_for_missing_entries = False,
                _raise_exceptions_for_connection_errors = False,
            )
        except Exception:
            return None

    index = find("model.safetensors.index.json")
    if index is not None:
        try:
            with open(index, "r", encoding = "utf-8") as f:
                shards = sorted(set(json.load(f).get("weight_map", {}).values()))
        except Exception:
            return []
        files = [find(s) for s in shards]
        return [f for f in files if f is not None]
    single = find("model.safetensors")
    return [single] if single is not None else []


# Wrapper names a composite model adds or drops between its saved keys and its parameter names
# (legacy "language_model.model.*" vs "model.language_model.*", "vision_tower.vision_model.*" vs "model.vision_tower.*").
_WRAPPER_TOKENS = frozenset(("model", "language_model", "vision_model"))


def _canonical(name):
    return ".".join(t for t in name.split(".") if t not in _WRAPPER_TOKENS)


def _match_keys(names, keys):
    """Parameter name -> checkpoint key: exact, else one key sharing the trailing components, else one key with the
    same name once wrapper prefixes are dropped (only if no other parameter or key has that name)."""
    keys = set(keys)
    by_tail = {}
    for k in keys:
        by_tail.setdefault(".".join(k.split(".")[-4:]), []).append(k)
    keys_by_canon, names_by_canon = {}, {}
    for k in keys:
        keys_by_canon.setdefault(_canonical(k), []).append(k)
    for n in names:
        names_by_canon.setdefault(_canonical(n), []).append(n)
    out = {}
    for n in names:
        if n in keys:
            out[n] = n
            continue
        cands = [
            k
            for k in by_tail.get(".".join(n.split(".")[-4:]), ())
            if k.endswith("." + n) or n.endswith("." + k)
        ]
        if len(cands) == 1:
            out[n] = cands[0]
            continue
        c = _canonical(n)
        if len(keys_by_canon.get(c, ())) == 1 and len(names_by_canon[c]) == 1:
            out[n] = keys_by_canon[c][0]
    return out


@torch.no_grad()
def restore_float32_checkpoint_weights(
    model,
    model_name,
    full_finetuning,
    float32_mixed_precision = None,
    revision = None,
    subfolder = None,
    cache_dir = None,
    token = None,
):
    """Copy float32 checkpoint tensors over 16-bit loaded parameters that full finetuning holds in float32.
    Returns how many parameters were restored."""
    if (
        not full_finetuning
        or os.environ.get("UNSLOTH_DISABLE_FLOAT32_CHECKPOINT_RESTORE", "0") == "1"
    ):
        return 0
    params = [
        (n, p)
        for n, p in model.named_parameters()
        if p.dtype in (torch.bfloat16, torch.float16) and p.device.type != "meta"
    ]
    if not params:
        return 0
    loaded_dtype = params[0][1].dtype
    if float32_mixed_precision is None:
        float32_mixed_precision = loaded_dtype != torch.bfloat16
    # bfloat16 mixed precision upcasts only the norms; float16 and float32 mixed precision upcast everything.
    if loaded_dtype == torch.bfloat16 and not float32_mixed_precision:
        norm_ids = _norm_parameter_ids(model)
        params = [(n, p) for n, p in params if id(p) in norm_ids]
    if not params:
        return 0
    files = _checkpoint_files(model_name, revision, subfolder, cache_dir, token)
    if not files:
        return 0
    try:
        from safetensors import safe_open
    except ImportError:
        return 0
    fp32_keys = {}
    for path in files:
        try:
            with safe_open(path, framework = "pt") as f:
                for k in f.keys():
                    if f.get_slice(k).get_dtype() == "F32":
                        fp32_keys[k] = path
        except Exception:
            continue
    if not fp32_keys:
        return 0
    matched = _match_keys([n for n, _ in params], fp32_keys)
    wanted = {}
    for n, p in params:
        k = matched.get(n)
        if k is not None:
            wanted.setdefault(fp32_keys[k], []).append((k, p))
    restored = 0
    for path, items in wanted.items():
        with safe_open(path, framework = "pt") as f:
            for k, p in items:
                t = f.get_tensor(k)
                if tuple(t.shape) != tuple(p.shape):
                    continue
                # In place on .data keeps the Parameter object, so tied references stay tied.
                p.data = t.to(device = p.device, dtype = torch.float32)
                restored += 1
    if restored:
        print(
            f"Unsloth: Kept {restored} float32 weights of the checkpoint in float32 for full finetuning "
            "(a 16-bit load would round them)."
        )
    return restored
