# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""ModelOpt NVFP4 loads as compressed-tensors NVFP4A16, with global_scale = 1 / weight_scale_2."""

import fnmatch
import functools
import glob
import json
import os
import re
from typing import Optional

import torch

__all__ = [
    "modelopt_nvfp4_plan",
    "arm_modelopt_nvfp4_loading",
    "install_modelopt_nvfp4_loading",
    "is_modelopt_nvfp4_config",
    "modelopt_fp8_embedding_names",
    "arm_saved_fp8_tables",
    "refuse_modelopt_nvfp4_merged_save",
    "MODELOPT_NVFP4_ATTR",
]

MODELOPT_NVFP4_ATTR = "_unsloth_modelopt_nvfp4"
_PLAN_ATTR = "_unsloth_modelopt_nvfp4_plan"
_FP8_TABLES_ATTR = "_unsloth_modelopt_fp8_tables"
_NVFP4_NAMES_ATTR = "_unsloth_modelopt_nvfp4_names"
_FP8_LINEARS_ATTR = "_unsloth_modelopt_fp8_linears"
_MXFP8_NAMES_ATTR = "_unsloth_modelopt_mxfp8_names"
_BLOCKS_ATTR = "_unsloth_modelopt_blocks"
_INDEX_ATTR = "_unsloth_modelopt_scale_index"
_DECODED_ATTR = "_unsloth_modelopt_decoded"
_NOT_READ_ATTR = "_unsloth_modelopt_not_read"
# The extra prediction layers, which transformers does not build, may be stored in any format.
_NOT_READ = "not read"
_MXFP8_BLOCK = 32
# Serialized with the config: a saved base checkpoint (compressed-tensors) has no other record of its FP8 tables.
FP8_TABLES_SAVED_ATTR = "unsloth_fp8_embedding_tables"
# text_only loads drop the VLM wrapper prefix from module names.
_TEXT_ONLY_PREFIXES = (("model.language_model.", "model."), ("language_model.model.", "model."))
_DROPPED = (r"\.input_scale$", r"\.k_scale$", r"\.v_scale$")


def _as_dict(quant):
    from .modelopt_fp8 import _as_dict as as_dict
    return as_dict(quant)


def _quant_block(quant):
    inner = quant.get("quantization")
    return inner if isinstance(inner, dict) else {}


def _mixed_layers(quant) -> Optional[dict]:
    """{module: "NVFP4" | "FP8" | "MXFP8"} of a MIXED_PRECISION export, else None."""
    layers = quant.get("quantized_layers")
    if layers is None:
        layers = _quant_block(quant).get("quantized_layers")
    if not isinstance(layers, dict) or not layers:
        return None
    out = {}
    for name, spec in layers.items():
        if not isinstance(spec, dict):
            return None
        algo = str(spec.get("quant_algo", "")).upper()
        try:
            group = int(spec.get("group_size", 16) or 0)
        except (TypeError, ValueError):
            return None
        # W4A16_NVFP4 is the same weight format without activation scales, which are not used here.
        if algo in ("NVFP4", "W4A16_NVFP4") and group == 16:
            out[str(name)] = "NVFP4"
        elif algo == "MXFP8" and int(spec.get("group_size") or _MXFP8_BLOCK) == _MXFP8_BLOCK:
            out[str(name)] = "MXFP8"
        elif algo == "FP8" and not spec.get("group_size") and not spec.get("block_size"):
            # Per-tensor only: FP8Embedding applies one scalar weight_scale.
            out[str(name)] = "FP8"
        elif "mtp" in str(name).split("."):
            out[str(name)] = _NOT_READ
        else:
            return None
    return out if "NVFP4" in out.values() else None


def is_modelopt_nvfp4_config(quant) -> bool:
    quant = _as_dict(quant)
    # "modelopt_mixed" is how some MIXED_PRECISION exports spell it (Nemotron-3.5-Super-VL).
    if quant is None or str(quant.get("quant_method", "")).lower() not in (
        "modelopt",
        "modelopt_mixed",
    ):
        return False
    algo = str(quant.get("quant_algo") or _quant_block(quant).get("quant_algo")).upper()
    if algo == "MIXED_PRECISION":
        # Experts-only NVFP4 recipes (Qwen4-35B-A3B-NVFP4): NVFP4 Linears / expert stacks plus FP8 embedding tables.
        return _mixed_layers(quant) is not None
    return algo == "NVFP4"


def use_one_modelopt_name(config) -> str:
    """Write "modelopt_mixed" as "modelopt", the name every check for these checkpoints looks for."""
    quant = dict(_as_dict(config.quantization_config))
    quant["quant_method"] = "modelopt"
    config.quantization_config = quant
    return "modelopt"


def name_modelopt_config(config) -> bool:
    """Writes the "quant_method" that a ModelOpt checkpoint up to 0.33 leaves out, for all later readers."""
    quant = getattr(config, "quantization_config", None)
    named = _as_dict(quant)
    if named is quant or named is None or named.get("quant_method") != "modelopt":
        return False
    config.quantization_config = named
    return True


def _group_ok(group, mixed: bool = False) -> bool:
    if not isinstance(group, dict):
        return False
    w = group.get("weights")
    if not isinstance(w, dict):
        return False
    if str(w.get("type", "float")).lower() != "float" or w.get("dynamic", False):
        return False
    if mixed:
        # MIXED_PRECISION groups target module names; quantized_layers says which algorithm each one uses.
        bits = int(w.get("num_bits", 0) or 0)
        if bits == 8:
            return (
                w.get("strategy", "tensor") in (None, "tensor")
                and not w.get("group_size")
                and not w.get("block_structure")
            )
        return bits == 4 and int(w.get("group_size", 16) or 0) == 16
    return (
        int(w.get("num_bits", 4) or 0) == 4
        and int(w.get("group_size", 16) or 0) == 16
        and list(group.get("targets") or ["Linear"]) == ["Linear"]
    )


def _glob_regex(pattern) -> str:
    # Python 3.14 ends fnmatch.translate with \z, which older `re` rejects when a saved config is reloaded.
    return re.sub(r"\\z$", r"\\Z", fnmatch.translate(pattern))


def _name_hit(mod_name, wanted):
    """Original quantized_layers entry naming module ``mod_name`` (exact, dotted suffix or glob), else None."""
    hit = wanted.get(mod_name)
    if hit is not None:
        return hit
    for v, name in wanted.items():
        if mod_name.endswith("." + v):
            return name
        if any(c in v for c in "*?[") and (
            fnmatch.fnmatchcase(mod_name, v) or fnmatch.fnmatchcase(mod_name, "*." + v)
        ):
            return name
    return None


def _ct_ignore(names, config) -> list:
    renames = _rename_sets(config)
    out = []
    for name in names:
        for v in _variants(name, renames):
            # compressed-tensors matches exact names, or `re:` patterns with re.match.
            entry = "re:" + _glob_regex(v) if any(c in v for c in "*?[") else v
            out.append(entry)
    return list(dict.fromkeys(out))


def _rename_sets(config) -> list:
    """The model's own renames, and those with the renames of the models inside it."""
    from .modelopt_fp8 import _checkpoint_renames
    return [_checkpoint_renames(config), _checkpoint_renames(config, parts = True)]


def _variants(name, rename_sets) -> list:
    from .modelopt_fp8 import _renamed

    out = [str(name)] + [_renamed(str(name), renames) for renames in rename_sets]
    out += ["model." + v for v in out if not v.startswith(("*", "model."))]
    out += [
        tgt + v[len(src) :] for v in out for src, tgt in _TEXT_ONLY_PREFIXES if v.startswith(src)
    ]
    return list(dict.fromkeys(out))


def _globs_below(n) -> list:
    """Globs that together match exactly the numbers 0 to n - 1, as `12` -> `[0-9]`, `1[0-1]`."""
    last = str(n - 1)
    out = ["[0-9]" if k == 1 else "[1-9]" + "[0-9]" * (k - 1) for k in range(1, len(last))]
    for i, digit in enumerate(last):
        low = 1 if i == 0 and len(last) > 1 else 0
        high = int(digit) - (i < len(last) - 1)
        if low <= high:
            out.append(f"{last[:i]}[{low}-{high}]" + "[0-9]" * (len(last) - i - 1))
    return out


def _few_names_for_all_experts(names) -> list:
    """Globs replace complete expert ranges: listing every name would make a pattern of megabytes."""
    groups, out = {}, []
    for name in names:
        m = re.fullmatch(r"(.*\.experts\.)(\d+)(\..*)", str(name))
        if m:
            groups.setdefault((m[1], m[3]), {})[int(m[2])] = name
        else:
            out.append(name)
    for (head, tail), found in groups.items():
        whole = len(found) == max(found) + 1
        out += [head + i + tail for i in _globs_below(len(found))] if whole else found.values()
    return out


def _only_these_linears(names, config) -> str:
    """compressed-tensors `re:` ignore entry matching every module outside ``names`` (and their children)."""
    renames = _rename_sets(config)
    keep = []
    for name in _few_names_for_all_experts(names):
        for v in _variants(name, renames):
            if any(c in v for c in "*?["):
                # fnmatch.translate gives "(?s:...)\\Z" (Python 3.14: "\\z"); keep the body so the alternation can be prefixed.
                pattern = re.sub(r"^\(\?s:(.*)\)\\[Zz]$", r"\1", fnmatch.translate(v), flags = re.S)
            else:
                pattern = re.escape(v)
            keep.append(pattern)
    return "re:^(?!(?:" + "|".join(dict.fromkeys(keep)) + r")(?:\.|$))"


def modelopt_fp8_embedding_names(config) -> list:
    """FP8 entries of a MIXED_PRECISION ModelOpt config (per-tensor FP8 embedding tables)."""
    quant = _as_dict(getattr(config, "quantization_config", None))
    layers = _mixed_layers(quant) if quant is not None else None
    return sorted(n for n, a in (layers or {}).items() if a == "FP8")


def modelopt_nvfp4_plan(config) -> Optional[dict]:
    """compressed-tensors NVFP4A16 quantization_config for a ModelOpt NVFP4 config, else None."""
    quant = _as_dict(getattr(config, "quantization_config", None))
    if quant is None or not is_modelopt_nvfp4_config(quant):
        return None
    block = _quant_block(quant)
    mixed = _mixed_layers(quant)
    # MIXED_PRECISION sets group sizes per entry (checked by _mixed_layers); the block may hold null.
    if mixed is None and int(block.get("group_size", 16) or 0) != 16:
        return None
    groups = quant.get("config_groups")
    if isinstance(groups, dict) and mixed is not None:
        unread = {name for name, algo in mixed.items() if algo == _NOT_READ}
        groups = {
            key: group
            for key, group in groups.items()
            if not (
                isinstance(group, dict)
                and group.get("targets")
                and unread.issuperset(map(str, group["targets"]))
            )
        }
    if groups is not None:
        if (
            not isinstance(groups, dict)
            or not groups
            or not all(_group_ok(g, mixed = mixed is not None) for g in groups.values())
        ):
            return None
    ignore = quant.get("ignore")
    if ignore is None:
        ignore = quant.get("exclude_modules")
    if ignore is None:
        ignore = block.get("exclude_modules")
    # Muse-Spark: `exclude_modules` holds parts of names, `modules_to_not_convert` the modules they stand for.
    ignore = _ct_ignore(
        list(ignore or []) + list(quant.get("modules_to_not_convert") or []), config
    )
    if mixed is not None:
        # Only the listed NVFP4 modules are packed: every other Linear keeps its 16-bit checkpoint weight.
        ignore.append(_only_these_linears([n for n, a in mixed.items() if a == "NVFP4"], config))
    weights = {
        "num_bits": 4,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor_group",
        "group_size": 16,
        "dynamic": False,
    }
    return {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": weights,
                "input_activations": None,
                "output_activations": None,
                "format": "nvfp4-pack-quantized",
            }
        },
        "ignore": ignore,
        "kv_cache_scheme": None,
    }


def arm_modelopt_nvfp4_loading(config, verbose: bool = True) -> Optional[dict]:
    plan = modelopt_nvfp4_plan(config)
    if plan is None or not install_modelopt_nvfp4_loading():
        return None
    fp8_tables = modelopt_fp8_embedding_names(config)
    plan_source = getattr(config, "quantization_config", None)
    try:
        config.quantization_config = plan
        setattr(config, MODELOPT_NVFP4_ATTR, True)
        if fp8_tables:
            setattr(config, _FP8_TABLES_ATTR, fp8_tables)
        nvfp4 = _mixed_layers(_as_dict(plan_source) or {})
        for attr, algo in (
            (_NVFP4_NAMES_ATTR, "NVFP4"),
            (_MXFP8_NAMES_ATTR, "MXFP8"),
            (_NOT_READ_ATTR, _NOT_READ),
        ):
            names = sorted(n for n, a in (nvfp4 or {}).items() if a == algo)
            if names:
                setattr(config, attr, names)
    except Exception:
        return None
    from .packed_expert_loader import install_packed_expert_loading

    install_packed_expert_loading()
    refuse_modelopt_nvfp4_merged_save()
    if verbose:
        print(
            "Unsloth: NVIDIA ModelOpt NVFP4 checkpoint detected; loading its weights as compressed-tensors "
            "NVFP4 (W4A16: the activation and kv-cache scales are not used)."
        )
    return plan


def _header_shapes(path, dtype = None):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return {k: tuple(v["shape"]) for k, v in header.items() if dtype in (None, v["dtype"])}


def _files_from_name(config):
    """Safetensors shards of an already resolved local dir or hub snapshot (transformers 4 passes no file list)."""
    name = getattr(config, "_name_or_path", None) or getattr(config, "name_or_path", None)
    if not name:
        return []
    local = os.path.isdir(name)
    folder = name if local else None
    if not local:
        try:
            from huggingface_hub import try_to_load_from_cache
        except Exception:
            return []
        rev = getattr(config, "_commit_hash", None)
        for file in ("config.json", "model.safetensors", "model.safetensors.index.json"):
            hit = try_to_load_from_cache(name, file, revision = rev)
            if isinstance(hit, str):
                folder = os.path.dirname(hit)
                break
        else:
            return []
    from ._weight_file import checkpoint_file_taken

    file = checkpoint_file_taken(folder, config)
    if file is None:
        return sorted(glob.glob(os.path.join(folder, "*.safetensors"))) if local else []
    paths = [os.path.join(folder, file)]
    if file.endswith(".index.json") and os.path.isfile(paths[0]):
        with open(paths[0], encoding = "utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        paths = [os.path.join(folder, shard) for shard in shards]
    return paths if all(map(os.path.isfile, paths)) else []


def _global_scale_index(
    files,
    suffix = ".weight_scale_2",
    dtype = None,
) -> dict:
    """{checkpoint module prefix: (file, key, shape)} for every ModelOpt ``weight_scale_2`` (or another scale)."""
    out = {}
    for path in files:
        path = str(path)
        if not path.endswith(".safetensors"):
            return {}
        for key, shape in _header_shapes(path, dtype).items():
            if key.endswith(suffix):
                out[key[: -len(suffix)]] = (path, key, shape)
    return out


def _lookup(name, index, tails):
    if name in index:
        return index[name]
    if not tails:
        for prefix in index:
            parts = prefix.split(".")
            for i in range(len(parts)):
                tails.setdefault(".".join(parts[i:]), []).append(prefix)
    parts = name.split(".")
    for i in range(len(parts)):
        hits = tails.get(".".join(parts[i:]), [])
        if "mtp" not in parts:
            # The checkpoint's prediction layers count from 0 again.
            hits = [h for h in hits if "mtp" not in h.split(".")]
        if len(hits) == 1:
            return index[hits[0]]
        if hits:
            return None
    return None


def _quantized_linears(model):
    for name, module in model.named_modules():
        if getattr(module, "quantization_scheme", None) is None:
            continue
        params = module._parameters
        if "weight_packed" in params and "weight_global_scale" in params:
            yield name, module


def _swap_in_fp8_tables(model, names) -> int:
    """A plain Embedding would take the e4m3 codes unscaled; Linears are scaled after the load (_scale_fp8_linears)."""
    renames = _rename_sets(model.config)
    wanted = {}
    for name in names:
        for v in _variants(name, renames):
            wanted[v] = name
    swapped = 0
    found = {}
    resident = []
    linears = []
    for mod_name, module in list(model.named_modules()):
        hit = _name_hit(mod_name, wanted)
        if hit is None:
            continue
        found[mod_name] = hit
        # UnslothFrozenTableEmbedding decodes fp8 rows itself and saves them decoded: not recorded as an FP8 table.
        if type(module).__name__ == "FP8Embedding":
            resident.append(mod_name)
            continue
        if type(module).__name__ == "UnslothFrozenTableEmbedding":
            continue
        if type(module) is torch.nn.Linear:
            linears.append((mod_name, module, hit))
            continue
        if type(module) is not torch.nn.Embedding:
            raise RuntimeError(
                f"Unsloth: the ModelOpt checkpoint stores `{hit}` ({type(module).__name__}) in FP8; only FP8 "
                "Linears and embedding tables are supported in a MIXED_PRECISION NVFP4 checkpoint."
            )
        try:
            from transformers.integrations.finegrained_fp8 import FP8Embedding
        except Exception as e:
            raise RuntimeError(
                f"Unsloth: `{hit}` is an FP8 embedding table and this transformers version has no FP8Embedding; "
                "upgrade transformers to load this ModelOpt checkpoint."
            ) from e
        with torch.device("meta"):
            new = FP8Embedding(module.num_embeddings, module.embedding_dim, module.padding_idx)
        parent_name, _, child = mod_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, new)
        resident.append(mod_name)
        swapped += 1
    if linears:
        model.__dict__[_FP8_LINEARS_ATTR] = linears
        _ignore_unexpected(model, _DROPPED)
    missing = sorted(set(names) - set(found.values()))
    if missing:
        import logging
        logging.getLogger(__name__).warning(
            "Unsloth: FP8 layers %s of the ModelOpt checkpoint match no module of this model; if their weights "
            "still load, they load without their scale.",
            missing,
        )
    try:
        if resident:
            setattr(model.config, FP8_TABLES_SAVED_ATTR, sorted(resident))
        elif hasattr(model.config, FP8_TABLES_SAVED_ATTR):
            # A record read from a saved base must not outlive a load that kept no FP8 table (RAM store).
            delattr(model.config, FP8_TABLES_SAVED_ATTR)
    except Exception:
        pass
    return swapped


def _ignore_unexpected(model, patterns) -> None:
    current = getattr(model, "_keys_to_ignore_on_load_unexpected", None)
    if isinstance(current, set):
        current.update(patterns)
    else:
        model._keys_to_ignore_on_load_unexpected = list(current or []) + list(patterns)


def _expect_fp8_scales(model, files) -> None:
    """Give each FP8 Linear a `weight_scale` while it loads: the scale is then a tensor the model uses, not a leftover."""
    linears = model.__dict__.get(_FP8_LINEARS_ATTR)
    if not linears:
        return
    files = [str(f) for f in files or _files_from_name(model.config)]
    index = _global_scale_index(files, ".weight_scale")
    tails, plan = {}, []
    for name, module, hit in linears:
        where = index.get(hit) or _lookup(name, index, tails)
        shape = None if where is None else where[2]
        if shape not in ((), (1,)):
            raise RuntimeError(
                f"Unsloth: the ModelOpt checkpoint stores `{hit}` in FP8, but not with one scale for the layer "
                f"(found {shape}), so its weights cannot be read."
            )
        scale = torch.empty(shape, dtype = torch.float32, device = module.weight.device)
        module.register_parameter("weight_scale", torch.nn.Parameter(scale, requires_grad = False))
        plan.append((name, module, where))
    model.__dict__[_FP8_LINEARS_ATTR] = plan


def _loaded(data):
    param = torch.nn.Parameter(data, requires_grad = False)
    # A layer finished mid-load: transformers must not take it for a weight the checkpoint lacks.
    param._is_hf_initialized = True
    return param


def _take(model, attr, layer):
    if layer is None:
        return model.__dict__.pop(attr, None) or []
    plan = model.__dict__.get(attr)
    if not plan:
        return []
    inside = {id(m) for m in layer.modules()}
    model.__dict__[attr] = [entry for entry in plan if id(entry[1]) not in inside]
    return [entry for entry in plan if id(entry[1]) in inside]


def _scale_fp8_linears(model, layer = None) -> int:
    """FP8 Linears of a MIXED_PRECISION export: their weight holds the bare e4m3 values, multiply by `weight_scale`."""
    linears = _take(model, _FP8_LINEARS_ATTR, layer)
    if not linears:
        return 0
    from safetensors import safe_open

    handles = {}
    with torch.no_grad():
        for name, module, (path, key, _) in linears:
            # The loaded copy was rounded to the model's dtype: read the exact one again.
            module._parameters.pop("weight_scale", None)
            weight = module.weight
            if weight.device.type == "meta":
                raise RuntimeError(
                    f"Unsloth: `{name}` is stored in FP8 and the device_map offloads it to disk before its scale is "
                    "applied. Keep the whole model on the GPU, or load a 16-bit version."
                )
            if path not in handles:
                handles[path] = safe_open(path, framework = "pt", device = "cpu")
            values = weight.data.float().mul_(handles[path].get_tensor(key).float().item())
            if weight.dtype == torch.float8_e4m3fn:
                module.weight = _loaded(values.to(torch.bfloat16))
            else:
                weight.data.copy_(values)
    return len(linears)


def _expect_blocks(model, nvfp4_names, mxfp8_names, files) -> None:
    """Load the MXFP8 Linears and NVFP4 embedding tables in their stored form; `_decode_blocks` turns them into 16 bit."""
    renames = _rename_sets(model.config)
    nvfp4, mxfp8 = (
        {v: name for name in names for v in _variants(name, renames)}
        for names in (nvfp4_names, mxfp8_names)
    )
    files = [str(f) for f in files or _files_from_name(model.config)]
    scales = {}
    tails = {}

    def scale_of(
        name,
        hit,
        suffix,
        dtype = None,
    ):
        if suffix not in scales:
            scales[suffix] = _global_scale_index(files, suffix, dtype)
        return scales[suffix].get(hit) or _lookup(
            name, scales[suffix], tails.setdefault(suffix, {})
        )

    def same_layer(name, where):
        # `_lookup` matches the end of a name, which may be that of another layer.
        return re.findall(r"\.(\d+)\.", name) == re.findall(r"\.(\d+)\.", where[1])

    def expect(module, name, dtype, shape):
        empty = torch.empty(shape, dtype = dtype, device = module.weight.device)
        module.register_parameter(name, torch.nn.Parameter(empty, requires_grad = False))

    plan, found = [], set()
    for name, module in model.named_modules():
        hit = _name_hit(name, mxfp8) if mxfp8 else None
        if hit is not None:
            found.add(hit)
            # Exports of ModelOpt write `weight_scale_inv`, others `weight_scale`: the same exponents.
            scale_name = "weight_scale_inv"
            where = scale_of(name, hit, ".weight_scale_inv")
            if where is None or not same_layer(name, where):
                scale_name = "weight_scale"
                where = scale_of(name, hit, ".weight_scale", "U8")
                if where is not None and not same_layer(name, where):
                    where = None
            if type(module) is not torch.nn.Linear:
                raise RuntimeError(
                    f"Unsloth: the ModelOpt checkpoint stores `{hit}` ({type(module).__name__}) in MXFP8, which is "
                    "supported for Linears only."
                )
            rows, cols = module.weight.shape
            want = (rows, -(-cols // _MXFP8_BLOCK))
            if where is None or where[2] != want:
                raise RuntimeError(
                    f"Unsloth: the ModelOpt checkpoint stores `{hit}` in MXFP8 with scales of shape "
                    f"{where and where[2]} instead of {want}, so its weights cannot be read."
                )
            expect(module, scale_name, torch.uint8, want)
            plan.append((name, module, None))
            continue
        table = type(module).__name__ == "UnslothFrozenTableEmbedding"
        if not table and not isinstance(module, torch.nn.Embedding):
            continue
        hit = _name_hit(name, nvfp4) if nvfp4 else None
        if hit is None:
            continue
        if table and getattr(module, "reads_block_scales", False):
            continue  # kept on the disk or in RAM: rows are decoded as they are read
        where = scale_of(name, hit, ".weight_scale_2")
        rows, cols = (0, 0) if table else module.weight.shape
        if (
            table
            or where is None
            or cols % 16
            or getattr(model.config.get_text_config(), "tie_word_embeddings", False)
        ):
            raise RuntimeError(
                f"Unsloth: the ModelOpt checkpoint stores the embedding table `{hit}` in NVFP4, which is supported "
                "only for a table that is kept on the GPU and not shared with the output layer."
            )
        dtype = module.weight.dtype
        expect(module, "weight_scale_2", torch.float32, where[2])
        expect(module, "weight_scale", torch.float32, (rows, cols // 16))
        expect(module, "weight", torch.uint8, (rows, cols // 2))
        plan.append((name, module, (where, dtype)))
    missing = sorted(set(mxfp8_names) - found)
    if missing:
        import logging
        logging.getLogger(__name__).warning(
            "Unsloth: MXFP8 layers %s of the ModelOpt checkpoint match no module of this model.",
            missing[:8],
        )
    if plan:
        model.__dict__[_BLOCKS_ATTR] = plan


def _decode_blocks(
    model,
    layer = None,
    rows = 8192,
) -> tuple:
    plan = _take(model, _BLOCKS_ATTR, layer)
    if not plan:
        return 0, 0
    from safetensors import safe_open
    from ..kernels.nvfp4 import nvfp4_dequantize

    with torch.no_grad():
        for name, module, table in plan:
            params = module._parameters
            weight = module.weight
            if weight.device.type == "meta":
                raise RuntimeError(
                    f"Unsloth: `{name}` is stored in 8 or 4 bit and the device_map offloads it to disk before it is "
                    "decoded. Keep the whole model on the GPU, or load a 16-bit version."
                )
            if table is None:
                # E8M0: the code is the exponent of a power of two, 255 is NaN (no weight uses it).
                name = "weight_scale_inv" if "weight_scale_inv" in params else "weight_scale"
                scale = torch.exp2(params.pop(name).float() - 127.0)
                scale = scale.repeat_interleave(_MXFP8_BLOCK, 1)[:, : weight.shape[1]]
                values = scale.mul_(weight.float())
                if weight.dtype.is_floating_point and weight.element_size() > 1:
                    weight.data.copy_(values)
                else:
                    module.weight = _loaded(values.to(torch.bfloat16))
                continue
            (path, key, _), dtype = table
            scale = params.pop("weight_scale")
            params.pop("weight_scale_2")
            # The loaded copy may have been rounded to the model's dtype: read the exact one.
            with safe_open(path, framework = "pt", device = "cpu") as f:
                total = f.get_tensor(key).to(device = weight.device, dtype = torch.float32).reshape(1)
            total = torch.reciprocal(total)
            out = torch.empty(
                (weight.shape[0], weight.shape[1] * 2), dtype = dtype, device = weight.device
            )
            for i in range(0, len(out), rows):
                part = weight.data[i : i + rows], scale[i : i + rows].float()
                out[i : i + rows] = nvfp4_dequantize(*part, total, dtype = dtype)
            module.weight = _loaded(out)
    tables = sum(table is not None for *_, table in plan)
    return len(plan) - tables, tables


def arm_saved_fp8_tables(config) -> bool:
    """A compressed-tensors checkpoint saved from a MIXED_PRECISION load: swap its FP8 tables in again."""
    tables = getattr(config, FP8_TABLES_SAVED_ATTR, None)
    if not tables or not isinstance(tables, (list, tuple)) or not install_modelopt_nvfp4_loading():
        return False
    try:
        setattr(config, _FP8_TABLES_ATTR, [str(t) for t in tables])
    except Exception:
        return False
    return True


def _refuse_compressed_scales(model, files):
    """Only the joined experts of transformers 5 read compressed scales: a Linear would keep random ones."""

    def tail(name):
        return name[max(name.find("layers."), 0) :]

    files = files or _files_from_name(model.config)
    index = _global_scale_index(files, ".weight_scale.nvfp4_csf_fixed")
    stored = {tail(name) for name in index if "mtp" not in name.split(".")}
    for name, _ in _quantized_linears(model) if stored else ():
        if tail(name) in stored:
            raise RuntimeError(
                f"Unsloth: the checkpoint stores the NVFP4 scales of `{name}` compressed, which is supported only "
                "for experts that transformers 5 joins. Load a 16-bit version of the model."
            )


def _before_loading(model, checkpoint_files):
    config = getattr(model, "config", None)
    if config is None:
        return
    not_read = config.__dict__.pop(_NOT_READ_ATTR, None)
    if not_read:
        wanted = {v: name for name in not_read for v in _variants(name, _rename_sets(config))}
        for name, module in model.named_modules():
            if "mtp" in name.split(".") and (
                _name_hit(name, wanted) is not None
                or (module._parameters and any(v.startswith(name + ".") for v in wanted))
            ):
                raise RuntimeError(
                    f"Unsloth: this model loads `{name}`, which the ModelOpt checkpoint stores in a format that "
                    "cannot be read. Load a 16-bit version of the model."
                )
    nvfp4_names = config.__dict__.pop(_NVFP4_NAMES_ATTR, None)
    mxfp8_names = config.__dict__.pop(_MXFP8_NAMES_ATTR, None)
    if nvfp4_names or mxfp8_names:
        _expect_blocks(model, nvfp4_names or [], mxfp8_names or [], checkpoint_files)
    tables = config.__dict__.pop(_FP8_TABLES_ATTR, None)
    if not tables:
        # Loads that re-read config.json (no `config =`) only carry the serialized record.
        saved = getattr(config, FP8_TABLES_SAVED_ATTR, None)
        tables = [str(t) for t in saved] if isinstance(saved, (list, tuple)) else None
    if tables:
        _swap_in_fp8_tables(model, tables)
        _expect_fp8_scales(model, checkpoint_files)
    if not config.__dict__.pop(MODELOPT_NVFP4_ATTR, False):
        return
    index = _global_scale_index(checkpoint_files) if checkpoint_files else None
    if checkpoint_files and not index:
        return
    _refuse_compressed_scales(model, checkpoint_files)
    renamed = []
    tails = {}
    for name, module in _quantized_linears(model):
        where = _lookup(name, index, tails) if index else None
        params = module._parameters
        packed = params.pop("weight_packed")
        glob_scale = params.pop("weight_global_scale")
        module.register_parameter("weight", torch.nn.Parameter(packed, requires_grad = False))
        module.register_parameter(
            "weight_scale_2",
            torch.nn.Parameter(
                # Mostly a scalar; some exports store one value in a list.
                torch.empty(
                    where[2] if where else (), dtype = torch.float32, device = glob_scale.device
                ),
                requires_grad = False,
            ),
        )
        renamed.append((name, module))
    _ignore_unexpected(model, _DROPPED)
    model.__dict__[_PLAN_ATTR], model.__dict__[_INDEX_ATTR] = renamed, index


def _after_loading(model, layer = None):
    done = model.__dict__.setdefault(_DECODED_ATTR, [0, 0, 0])
    counts = (_scale_fp8_linears(model, layer), *_decode_blocks(model, layer))
    done[:] = [a + b for a, b in zip(done, counts)]
    _rename_packed(model, layer)
    if layer is not None:
        return
    fp8, mxfp8, tables = model.__dict__.pop(_DECODED_ATTR)
    if fp8:
        print(f"Unsloth: decoded {fp8} ModelOpt FP8 Linears to 16 bit.")
    if mxfp8 or tables:
        print(
            f"Unsloth: decoded {mxfp8} ModelOpt MXFP8 Linears and {tables} NVFP4 embedding tables to 16 bit."
        )


def _rename_packed(model, layer = None):
    modules = _take(model, _PLAN_ATTR, layer)
    index = model.__dict__.pop(_INDEX_ATTR, None)
    if modules and index is None:
        files = _files_from_name(model.config)
        index = _global_scale_index(files) if files else {}
    if layer is not None:
        model.__dict__[_INDEX_ATTR] = index
    if not modules:
        return
    tails = {}
    handles = {}
    from safetensors import safe_open

    with torch.no_grad():
        for name, module in modules:
            params = module._parameters
            packed = params.pop("weight")
            loaded = params.pop("weight_scale_2")
            where = _lookup(name, index, tails) if index else None
            if where is not None:
                path, key, _ = where
                if path not in handles:
                    handles[path] = safe_open(path, framework = "pt", device = "cpu")
                ws2 = handles[path].get_tensor(key)
            elif loaded.dtype == torch.float32 and loaded.device.type != "meta":
                ws2 = loaded.data
            else:
                raise RuntimeError(
                    f"Unsloth: could not read the fp32 weight_scale_2 of `{name}` from the ModelOpt NVFP4 "
                    "checkpoint shards; refusing to load it with a rounded global scale."
                )
            ws2 = ws2.to(device = packed.device, dtype = torch.float32).reshape(1)
            params["weight_packed"] = _loaded(packed.data)
            params["weight_global_scale"] = _loaded(torch.reciprocal(ws2))


_INSTALLED = False


def install_modelopt_nvfp4_loading() -> bool:
    """Wrap the compressed-tensors quantizer's before / after weight loading hooks; idempotent."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from transformers.quantizers.quantizer_compressed_tensors import (
            CompressedTensorsHfQuantizer,
        )
    except Exception:
        return False
    from .compressed_tensors_bnb import finish_layer_before_spill

    before = CompressedTensorsHfQuantizer._process_model_before_weight_loading
    after = CompressedTensorsHfQuantizer._process_model_after_weight_loading

    @functools.wraps(before)
    def _process_model_before_weight_loading(self, model, **kwargs):
        result = before(self, model, **kwargs)
        _before_loading(model, kwargs.get("checkpoint_files"))
        if any(attr in model.__dict__ for attr in (_PLAN_ATTR, _FP8_LINEARS_ATTR, _BLOCKS_ATTR)):
            finish_layer_before_spill(model, "modelopt", functools.partial(_after_loading, model))
        return result

    @functools.wraps(after)
    def _process_model_after_weight_loading(self, model, **kwargs):
        finish_layer_before_spill(model, "modelopt", None)
        _after_loading(model)
        return after(self, model, **kwargs)

    CompressedTensorsHfQuantizer._process_model_before_weight_loading = (
        _process_model_before_weight_loading
    )
    CompressedTensorsHfQuantizer._process_model_after_weight_loading = (
        _process_model_after_weight_loading
    )
    _INSTALLED = True
    return True


def _source_is_modelopt_nvfp4(name, token = None) -> bool:
    from .modelopt_fp8 import _hf_quant_config_path, _modelopt_block_from_hf_quant_config

    if not name:
        return False
    try:
        if os.path.isdir(name):
            path = os.path.join(name, "config.json")
            quant = None
            if os.path.isfile(path):
                with open(path, encoding = "utf-8") as f:
                    quant = json.load(f).get("quantization_config")
        else:
            from huggingface_hub import hf_hub_download
            with open(hf_hub_download(name, "config.json", token = token), encoding = "utf-8") as f:
                quant = json.load(f).get("quantization_config")
    except Exception:
        quant = None
    if quant is None:
        path = _hf_quant_config_path(name, token = token)
        quant = _modelopt_block_from_hf_quant_config(path) if path else None
    return is_modelopt_nvfp4_config(quant)


def refuse_modelopt_nvfp4_merged_save() -> None:
    """unsloth_zoo merges have no ModelOpt NVFP4 decode (uint8 codes would read as 16-bit weights): refuse."""
    try:
        import unsloth_zoo.saving_utils as zoo_saving
    except Exception:
        return
    determine = getattr(zoo_saving, "determine_base_model_source", None)
    if determine is None or getattr(determine, "_unsloth_modelopt_nvfp4", False):
        return

    @functools.wraps(determine)
    def determine_base_model_source(
        model_name,
        token = None,
        *args,
        **kwargs,
    ):
        result = determine(model_name, token, *args, **kwargs)
        source = result[0] if isinstance(result, tuple) and result else model_name
        if _source_is_modelopt_nvfp4(str(source), token):
            raise RuntimeError(
                f"Unsloth: `{source}` is a ModelOpt NVFP4 checkpoint, and merging LoRA into it is not supported "
                "yet (the merge would read its packed 4-bit codes as 16-bit weights). Save the LoRA adapter "
                'instead (`save_method = "lora"` / `model.save_pretrained`), or merge into the original '
                "16-bit model."
            )
        return result

    determine_base_model_source._unsloth_modelopt_nvfp4 = True
    zoo_saving.determine_base_model_source = determine_base_model_source
