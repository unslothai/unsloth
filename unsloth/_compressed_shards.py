# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.
"""Layer-by-layer FP8/FP4/INT8/INT4 export; loaded by path, as the loading process must not import unsloth."""

import json
import math
import os
import re
import shutil

SHARD_BYTES = 4 << 30
_COPY_BYTES = 8 << 20
_DISK_HEADROOM_BYTES = 2 << 30
# The limit of the safetensors library.
MAX_HEADER_BYTES = 100_000_000


class CannotStream(Exception):
    """This checkpoint has to go through the loaded model; the message says why."""


class MergeIsGone(OSError):
    """Files of the temporary merge were deleted: no other way to export can read it anymore."""


_DTYPES = {
    "BF16": "bfloat16",
    "F16": "float16",
    "F32": "float32",
    "F64": "float64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "I8": "int8",
    "U8": "uint8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "BOOL": "bool",
}


def _inside(folder, name):
    """The path of `name`, a plain name of a file in `folder`. A link to a place outside is refused too."""
    path = os.path.join(folder, str(name))
    if (
        re.fullmatch(r"[^/\\:\0]+", str(name)) is None
        or os.path.dirname(os.path.realpath(path)) != os.path.realpath(folder)
        or not os.path.isfile(path)
    ):
        raise CannotStream(f"{name!r} is not a file of the merged checkpoint's folder")
    return path


def _entries(path):
    """[(name, dtype, shape, first byte, bytes)] in file order; refuses a misfit header before allocating."""
    import torch

    damaged = CannotStream(f"{path} is damaged: its header does not fit the file")
    total, entries, last = os.path.getsize(path), [], 0
    with open(path, "rb") as file:
        size = int.from_bytes(file.read(8), "little")
        if not 2 <= size <= min(total - 8, MAX_HEADER_BYTES):
            raise damaged
        header = file.read(size)
    try:
        header = json.loads(header)
        header.pop("__metadata__", None)
        for name, entry in sorted(header.items(), key = lambda x: x[1]["data_offsets"]):
            (start, end), shape, dtype = (
                entry["data_offsets"],
                tuple(entry["shape"]),
                entry["dtype"],
            )
            if any(type(x) is not int or x < 0 for x in (start, end, *shape)) or start != last:
                raise damaged
            if dtype not in _DTYPES:
                raise CannotStream(f"{name} is stored as {dtype}")
            if end - start != math.prod(shape) * getattr(torch, _DTYPES[dtype]).itemsize:
                raise damaged
            entries.append((name, dtype, shape, 8 + size + start, end - start))
            last = end
    except (AttributeError, KeyError, RecursionError, TypeError, ValueError):
        raise damaged from None
    if 8 + size + last != total:
        raise damaged
    return entries


class _Files:
    """Reads model.safetensors or indexed shards, as Transformers does; no mmap, whose pages count as our memory."""

    def __init__(self, folder):
        self.where, self.shapes, self.at, self.parts, self.open = {}, {}, {}, {}, None
        places = {}
        if os.path.lexists(os.path.join(folder, "model.safetensors")):
            shards = ["model.safetensors"]
        elif os.path.lexists(os.path.join(folder, "model.safetensors.index.json")):
            with open(_inside(folder, "model.safetensors.index.json"), encoding = "utf-8") as file:
                index = json.load(file)
            places = index.get("weight_map") if isinstance(index, dict) else None
            if not isinstance(places, dict) or not all(isinstance(x, str) for x in places.values()):
                raise CannotStream("the index of the merged checkpoint is damaged")
            shards = sorted(set(places.values()))
        else:
            raise CannotStream("the merged checkpoint has no safetensors files")
        paths = {shard: _inside(folder, shard) for shard in shards}
        for shard, path in paths.items():
            for name, dtype, shape, start, size in _entries(path):
                if places.get(name, shard) == shard:
                    self.where[name], self.shapes[name] = path, shape
                    self.at[name] = (start, size, dtype, shape)
        if places.keys() - self.where.keys():
            raise CannotStream(
                "the index of the merged checkpoint names tensors its files do not have"
            )

    def replace(self, key, parts):
        """Offer {name: (shape, index of the first dimension, part of the matrix, stored turned)} in place of the stack `key`."""
        self.parts.update({name: (key, *part[1:]) for name, part in parts.items()})
        self.shapes = {
            new: shape
            for old, old_shape in self.shapes.items()
            for new, shape in (
                {name: part[0] for name, part in parts.items()} if old == key else {old: old_shape}
            ).items()
        }
        path = self.where[key]
        self.where = {name: self.where.get(name, path) for name in self.shapes}

    def close(self):
        if self.open is not None:
            self.open[1].close()
            self.open = None

    def read_into(self, name, start, view):
        path = self.where[name]
        if self.open is None or self.open[0] != path:
            self.close()
            self.open = (path, open(path, "rb", buffering = 0))
        size, done = len(view), 0
        self.open[1].seek(start)
        while done < size:
            got = self.open[1].readinto(view[done:])
            if not got:
                raise OSError(f"{path} ends before {name}")
            done += got

    def read(
        self,
        name,
        max_rows = None,
    ):
        import torch

        key, index, part, turned = self.parts.get(name, (name, None, None, False))
        start, size, dtype, shape = self.at[key]
        if index is not None:
            size, shape = size // shape[0], shape[1:]
            start += index * size
        if max_rows is not None and shape[0] and not turned:
            first, last, _ = (part or slice(None)).indices(shape[0])
            stride = size // shape[0]
            start += first * stride
            count = min(max_rows, last - first)
            size, shape, part = count * stride, (count, *shape[1:]), None
        data = torch.empty(size, dtype = torch.uint8)
        self.read_into(name, start, memoryview(data.numpy()))
        tensor = data.view(getattr(torch, _DTYPES[dtype])).reshape(shape)
        if part is not None:
            tensor = tensor[part]
        return tensor.t()[:max_rows].contiguous() if turned else tensor


class _Writer:
    """The header goes in front, so `header` bytes are left there; the format allows unused ones to stay blank."""

    def __init__(
        self,
        folder,
        variant,
        header,
        limit = None,
    ):
        self.folder, self.variant, self.left = folder, variant, header
        self.limit = min(limit or SHARD_BYTES, SHARD_BYTES)
        self.file, self.total, self.parts = None, 0, []
        os.makedirs(folder, exist_ok = True)

    def add(self, name, tensor):
        import torch

        tensor = tensor.detach().cpu().contiguous()
        size = tensor.nbytes
        dtype = {v: k for k, v in _DTYPES.items()}[str(tensor.dtype).removeprefix("torch.")]
        self._begin(name, size, dtype, tensor.shape)
        if size:
            self.file.write(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))

    def copy_tensor(self, name, files):
        """Keep large unquantized tables off the heap. Expert slices still go through read()."""
        import torch

        if name in files.parts or files.at[name][1] <= _COPY_BYTES:
            tensor = files.read(name)
            self.add(name, tensor.bfloat16() if tensor.dtype == torch.float16 else tensor)
            return
        start, size, dtype, shape = files.at[name]
        self._begin(name, size, "BF16" if dtype == "F16" else dtype, shape)
        buffer = torch.empty(_COPY_BYTES, dtype = torch.uint8)
        view = memoryview(buffer.numpy())
        for offset in range(0, size, _COPY_BYTES):
            chunk = view[: min(size - offset, _COPY_BYTES)]
            files.read_into(name, start + offset, chunk)
            if dtype == "F16":
                half = buffer[: len(chunk)].view(torch.float16)
                chunk = memoryview(half.bfloat16().view(torch.uint8).numpy())
            self.file.write(chunk)

    def _begin(self, name, size, dtype, shape):
        if self.file is not None and self.size and self.size + size > self.limit:
            self.flush()
        if self.file is None:
            path = os.path.join(self.folder, f"unfinished-{len(self.parts)}.safetensors")
            self.parts.append((path, []))
            self.file, self.size, self.entries = open(path, "wb"), 0, {}
            self.room = (self.left + 7) // 8 * 8
            self.file.seek(8 + self.room)
        entry = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [self.size, self.size + size],
        }
        self.entries[name] = entry
        self.parts[-1][1].append(name)
        self.left -= len(json.dumps({name: entry}))
        self.size += size

    def flush(self):
        header = json.dumps(
            {"__metadata__": {"format": "pt"}, **self.entries}, separators = (",", ":")
        ).encode()
        if len(header) > self.room:
            raise ValueError("the header does not fit")
        with self.file as file:
            file.truncate(8 + self.room + self.size)
            file.seek(0)
            file.write(self.room.to_bytes(8, "little") + header.ljust(self.room))
        self.total += self.size
        self.file = None

    def finish(self):
        self.flush()
        base = f"model.{self.variant}" if self.variant else "model"
        places = {}
        for i, (path, names) in enumerate(self.parts, 1):
            many = f"-{i:05d}-of-{len(self.parts):05d}" if len(self.parts) > 1 else ""
            final = f"{base}{many}.safetensors"
            os.replace(path, os.path.join(self.folder, final))
            places.update(dict.fromkeys(names, final))
        index = "model.safetensors.index" + (f".{self.variant}" if self.variant else "") + ".json"
        # An earlier export into this folder can have had another number of files, and vLLM reads every one it finds.
        for name in os.listdir(self.folder):
            ours = re.fullmatch(re.escape(base) + r"(-\d{5}-of-\d{5})?\.safetensors", name)
            if name == index or ours and name not in places.values():
                os.remove(os.path.join(self.folder, name))
        if len(self.parts) > 1:
            with open(os.path.join(self.folder, index), "w", encoding = "utf-8") as file:
                json.dump(
                    {"metadata": {"total_size": self.total}, "weight_map": places},
                    file,
                    indent = 2,
                    sort_keys = True,
                )

    def abandon(self):
        if self.file is not None:
            self.file.close()
        for path, _ in self.parts:
            if os.path.exists(path):
                os.remove(path)


def transforms(model):
    """How Transformers 5 renames and joins the tensors of the files. Kept on the model: llm-compressor changes the table."""
    known = model.__dict__.get("_unsloth_transforms")
    if known is None:
        try:
            from transformers.conversion_mapping import get_model_conversion_mapping
            known = list(get_model_conversion_mapping(model))
        except Exception:
            known = []
        model.__dict__["_unsloth_transforms"] = known
    return known


def _loaded_names(model, keys):
    """{name in the model: name in the files}; experts stay apart: `mlp.experts.0.w1` for `block_sparse_moe.experts.0.w1`."""
    renames = [x for x in transforms(model) if not hasattr(x, "operations")]
    if not renames:
        return {}
    try:
        from transformers.core_model_loading import rename_source_key
        own = model.state_dict()
        return {
            rename_source_key(key, renames, [], model.base_model_prefix, own)[0]: key
            for key in sorted(keys)
        }
    except Exception:
        return {}


def _loads_single_experts(model, name, params):
    """True if Transformers joins the stacks `params` from one matrix per expert on loading."""
    for transform in transforms(model):
        if not any(
            type(x).__name__ == "MergeModulelist" for x in getattr(transform, "operations", ())
        ):
            continue
        try:
            back = transform.reverse_transform()
            if any(back.rename_source_key(f"{name}.{x}")[1] is not None for x in params):
                return True
        except Exception:
            return True
    return False


class _Names:
    """Maps live module names to file names: older checkpoints keep other prefixes. `loaded`: what Transformers knows."""

    def __init__(
        self,
        keys,
        loaded = (),
    ):
        self.keys, self.prefixes, self.tails, self.loaded = set(keys), {}, {}, loaded
        for key in keys:
            parts = key.split(".")
            for i in range(1, len(parts) - 1):
                self.tails.setdefault(".".join(parts[i:]), []).append(key)

    def find(self, name):
        if name in self.loaded:
            return self.loaded[name]
        if name in self.keys:
            return name
        for prefix, other in self.prefixes.items():
            if name.startswith(prefix) and other + name[len(prefix) :] in self.keys:
                return other + name[len(prefix) :]
        parts = name.split(".")
        for i in range(1, len(parts) - 1):
            tail = ".".join(parts[i:])
            found = self.tails.get(tail)
            if not found:
                continue
            # A vision tower can share the tail; its prefix has less in common with `name`.
            shared = [len(set(parts[:i]) & set(key.split("."))) for key in found]
            best = max(shared)
            if shared.count(best) != 1:
                return None
            key = found[shared.index(best)]
            self.prefixes[name[: -len(tail)]] = key[: -len(tail)]
            return key
        return None


# Classes checked against llm-compressor's output, and whether the files keep their matrices turned (hidden size first).
# The gate's half of `gate_up_proj` comes first.
_STACKS = {
    "Gemma4TextExperts": (False,),
    "Llama4TextExperts": (True,),
    "Qwen3VLMoeTextExperts": (False, True),
    "Qwen4ExpTextExperts": (False,),
    "Qwen4MoeTextExperts": (False,),
}


def _unstack(files, names, name, module):
    """Offers expert stacks as one matrix per expert; returns the new prefix, or None without such stacks."""
    both, down = (names.find(f"{name}.{x}") for x in ("gate_up_proj", "down_proj"))
    if both is None or down is None or f"{both}_bias" in files.shapes:
        return None
    (count, *gate_up), (_, *back) = files.shapes[both], files.shapes[down]
    for turned in _STACKS.get(type(module).__name__, ()):
        outer, inner = back[::-1] if turned else back
        if gate_up == ([outer, 2 * inner] if turned else [2 * inner, outer]):
            break
    else:
        return None
    prefix = both.removesuffix(".gate_up_proj")
    halves = {"gate_proj": slice(0, inner), "up_proj": slice(inner, 2 * inner)}
    if turned:
        halves = {x: (slice(None), half) for x, half in halves.items()}
    files.replace(
        both,
        {
            f"{prefix}.{i}.{x}.weight": ((inner, outer), i, half, turned)
            for i in range(count)
            for x, half in halves.items()
        },
    )
    files.replace(
        down,
        {
            f"{prefix}.{i}.down_proj.weight": ((outer, inner), i, slice(None), turned)
            for i in range(count)
        },
    )
    return prefix


def expert_stacks(model):
    """[(name, module)] of the experts this model class keeps as 3-D stacks."""
    return [
        (name, module)
        for name, module in model.named_modules()
        # A convolution or a position table has three dimensions too.
        if "expert" in f"{name.rpartition('.')[2]} {type(module).__name__}".lower()
        and any(p.dim() == 3 for p in module.parameters(recurse = False))
    ]


def _stay_stacks(model, name, module):
    """True if Transformers loads the experts `name` only as stacks: they stay in 16 bits."""
    if type(module).__name__ == "GptOssExperts":
        return True
    if type(module).__name__ in _STACKS or not hasattr(model, "base_model_prefix"):
        return False
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping  # noqa: F401
    except ImportError:
        return False  # Transformers 4
    params = {x for x, _ in module.named_parameters(recurse = False)} | {"gate_up_proj", "down_proj"}
    return not _loads_single_experts(model, name, params)


def experts_that_stay(model):
    """The experts of a loaded model, with or without a LoRA, that an export leaves in 16 bits."""
    model = model.get_base_model() if hasattr(model, "get_base_model") else model
    names = {}
    for name, module in model.named_modules():
        if "Experts" in type(module).__name__ and not isinstance(module, (list, tuple)):
            names.setdefault(name.replace(".base_layer", ""), module)
    return [name for name, module in names.items() if _stay_stacks(model, name, module)]


def _add_experts(model, files):
    """Gives the meta model one linear layer per expert, as llm-compressor does; returns the stacks that stay."""
    import torch

    stored, loaded = {}, _loaded_names(model, files.where)
    for name, key in (loaded or dict.fromkeys(files.where)).items():
        key = key or name
        found, shape = re.fullmatch(r"(.+)\.(\d+)\.(\w+)\.weight", name), files.shapes[key]
        if found and len(shape) == 2:
            bias = f"{key.removesuffix('.weight')}.bias" in files.shapes
            stored.setdefault(found[1], []).append((int(found[2]), found[3], shape, bias))
    names, tensors = _Names([f"{prefix}.weight" for prefix in stored]), _Names(files.where, loaded)
    kept = []
    for name, module in expert_stacks(model):
        key = names.find(f"{name}.weight")
        prefix = key and key.removesuffix(".weight")
        if key is None and _stay_stacks(model, name, module):
            kept.append(name)
            continue
        if key is None:
            prefix = _unstack(files, tensors, name, module)
            if prefix is None:
                raise CannotStream(
                    f"the files keep the experts of {name} ({type(module).__name__}) as one tensor"
                )
            stored[prefix] = [
                (i, x, files.shapes[f"{prefix}.{i}.{x}.weight"], False)
                for i in range(next(iter(module.parameters(recurse = False))).shape[0])
                for x in ("gate_proj", "up_proj", "down_proj")
            ]
        for index, layer, (rows, cols), bias in stored[prefix]:
            if str(index) not in module._modules:
                module.add_module(str(index), torch.nn.Module())
            module._modules[str(index)].add_module(
                layer, torch.nn.Linear(cols, rows, bias = bias, device = "meta")
            )
    if kept:
        gpt_oss = type(model.get_submodule(kept[0])).__name__ == "GptOssExperts"
        print(
            "Unsloth: the experts of "
            + (
                "GPT-OSS stay in 16 bits in this format. `save_pretrained_gguf` writes its own 4-bit format."
                if gpt_oss
                else "this model stay in 16 bits in this format: Transformers only loads them as one tensor per layer."
            ),
            flush = True,
        )
    return kept


def _scheme_on(model, modifier):
    """Attach the export's scheme to the same layers `oneshot` would quantize."""
    from compressed_tensors.quantization import apply_quantization_config

    if hasattr(modifier, "resolved_config"):
        config = modifier.resolved_config
    else:
        config = modifier.resolve_quantization_config(has_calibration_data = False)
    apply_quantization_config(model, config)


def _groups(names, scheme):
    """The weights that share one scale over the whole tensor (NVFP4: q, k and v of a layer), as lists of names."""
    from llmcompressor.entrypoints.model_free.microscale import (
        get_fused_names,
        is_microscale_scheme,
    )
    from llmcompressor.observers import helpers

    if not is_microscale_scheme(scheme):
        return []
    siblings = getattr(helpers, "FUSED_LAYER_NAMES", None)
    if siblings is None:
        found = get_fused_names([f"{name}.weight" for name in names])
        return [[x.removesuffix(".weight") for x in one.values()] for one in found]
    # Up to 0.13 `get_fused_names` leaves out experts, which `oneshot` does not.
    parents = {name.rpartition(".")[0] for name in names}
    groups = [[f"{parent}.{x}" for x in group] for parent in parents for group in siblings]
    return [group for group in groups if all(name in names for name in group)]


def _fuse(modules):
    from llmcompressor import observers
    if hasattr(observers, "FusionHandler"):
        observers.FusionHandler.fuse([(module.weight_observer, module) for module in modules])
    else:
        observers.Observer.fuse([module.weight_observer for module in modules])


def plan(model, files):
    """({name in the files: module's name}, {module's name: (key, scheme)}, extra ignores)"""
    names = _Names(files.where, _loaded_names(model, files.where))
    todo, taken = {}, {}
    for name, module in model.named_modules():
        scheme = getattr(module, "quantization_scheme", None)
        if scheme is None or scheme.weights is None:
            continue
        key = names.find(f"{name}.weight")
        if key is None:
            raise CannotStream(f"the files have no weight for {name}")
        if key in taken:
            raise CannotStream(f"{key} belongs to {taken[key]} and {name}")
        shape = files.shapes[key]
        if shape != tuple(module.weight.shape):
            raise CannotStream(f"{key} is {shape}, the model has {tuple(module.weight.shape)}")
        taken[key] = name
        todo[name] = (key, scheme)
    if not todo:
        raise CannotStream("no layer to quantize was found")
    # A layer the model class does not have (an MTP head) stays in 16 bits: whoever loads the files has to know.
    known = {names.find(x) for x, _ in model.named_parameters()} | {None}
    ignore = [
        key.removesuffix(".weight")
        for key, shape in files.shapes.items()
        if key.endswith(".weight") and len(shape) == 2 and key not in known and key not in taken
    ]
    return taken, todo, ignore


def _quantize(names, todo, files, device, keep_lora):
    """The packed tensors of `names`, which share a scale if there are several, and how many kept a LoRA."""
    import torch
    from compressed_tensors.compressors import compress_module
    from compressed_tensors.quantization import initialize_module_for_quantization
    from llmcompressor.modifiers.quantization.calibration import (
        apply_calibration_status,
        freeze_module_quantization,
        initialize_observer,
        observe,
        update_qparams,
    )

    modules, kept = {}, 0
    for name in names:
        key, scheme = todo[name]
        weight = files.read(key).to(device = device, dtype = torch.bfloat16)
        modules[name] = module = torch.nn.Linear(*weight.T.shape, bias = False, device = "meta")
        module.weight = torch.nn.Parameter(weight, requires_grad = False)
        initialize_module_for_quantization(module, scheme, force_zero_point = False)
        initialize_observer(module, "weight")
        apply_calibration_status(module)
    if len(modules) > 1:
        _fuse(modules.values())
    for module in modules.values():
        observe(module, base_name = "weight")
    out = {}
    for module in modules.values():
        update_qparams(module, base_name = "weight")
    for name, module in modules.items():
        freeze_module_quantization(module)
        kept += keep_lora(name, module)
        compress_module(module)
        prefix = todo[name][0].removesuffix("weight")
        out.update({prefix + k: v.cpu() for k, v in module.state_dict().items()})
    return out, kept


def _header_bytes(files, taken, todo):
    """Upper bound of the header size; a small layer shows how many tensors this format makes of one."""
    import types

    import torch

    any_layer = types.SimpleNamespace(read = lambda key: torch.ones(256, 256))
    one, _ = _quantize(
        ["x"],
        {"x": ("weight", next(iter(todo.values()))[1])},
        any_layer,
        torch.device("cpu"),
        lambda *_: 0,
    )
    # Per tensor 120 for the rest of its entry: types, sizes and offsets of up to 13 digits.
    return 1024 + sum(
        sum(len(key) + len(name) + 120 for name in (one if key in taken else ("",)))
        for key in files.where
    )


def _in_bf16(config):
    """The weights are written in bf16, whatever the base model's config says for one of its parts."""
    for key, value in config.items():
        if isinstance(value, dict):
            _in_bf16(value)
        elif key in ("dtype", "torch_dtype") and value in ("float32", "float16"):
            config[key] = "bfloat16"
    return config


def _is_plain(kind):
    """True if this subclass of `Linear` computes what `Linear` does, as Falcon's; routers and grouped layers do not."""
    import torch

    if kind.forward is torch.nn.Linear.forward:
        return True
    try:
        with torch.random.fork_rng(devices = []), torch.no_grad():
            layer = torch.nn.Linear(3, 2, device = "cpu", dtype = torch.bfloat16)
            x = torch.randn(4, 3, device = "cpu", dtype = torch.bfloat16)
            want = layer(x)
            layer.__class__ = kind
            got = layer(x)
        return got.dtype == want.dtype and torch.allclose(got, want, atol = 0.05)
    except Exception:
        return False


def own_linears(model):
    """Subclasses of `Linear` that compute something else: loaders only know quantized plain ones."""
    import torch

    kinds = {type(m) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    own = {kind for kind in kinds if not _is_plain(kind)}
    return [name for name, module in model.named_modules() if type(module) in own]


def _in_16_bits(model, quantized):
    """compressed-tensors only lists layers of a class it quantized: not Llama 4's router, nor `lm_head` beside FalconLinear."""
    import torch
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and not quantized(name)
    ]


def _both_names(names, live):
    """File names for vLLM and model names for Transformers."""
    out = []
    for name in live:
        out += [(names.find(f"{name}.weight") or name).removesuffix(".weight"), name]
    return out


def model_files(out):
    """The weights of the export; a LoRA may lie beside them."""
    return [
        os.path.join(out, x)
        for x in sorted(os.listdir(out))
        if x.startswith("model") and x.endswith(".safetensors")
    ]


def _names_in(folder):
    """The merge is a pickle with `safe_serialization = False`, and on machines with 2 CPUs or fewer."""
    files = [x for x in sorted(os.listdir(folder)) if re.fullmatch(r"pytorch_model.*\.bin", x)]
    if not files or model_files(folder):
        return _Files(folder).where
    import torch

    read = dict(map_location = "meta", weights_only = True, mmap = True)
    return [key for x in files for key in torch.load(_inside(folder, x), **read)]


def names_of_the_source(model, folder, out):
    """`oneshot` always writes gate_proj, up_proj and down_proj: gives experts in `out` the source's names (w1, w3, w2)."""
    from safetensors.torch import load_file, save_file

    leaves = {}
    for transform in transforms(model):
        if not any(
            type(x).__name__ == "MergeModulelist" for x in getattr(transform, "operations", ())
        ):
            continue
        stored = [x.split(".")[-2] for x in transform.source_patterns]
        merged = transform.target_patterns[0].rpartition(".")[2]
        ours = ["gate_proj", "up_proj"] if merged == "gate_up_proj" else [merged]
        leaves.update(zip(ours, stored) if len(ours) == len(stored) else ())
    if all(ours == stored for ours, stored in leaves.items()):
        return
    source = _loaded_names(model, _names_in(folder))
    new = {}
    paths = model_files(out)
    for path in paths:
        for name, key in _loaded_names(model, [entry[0] for entry in _entries(path)]).items():
            found = re.fullmatch(r"(.+\.\d+)\.(\w+)\.(\w+)", name)
            there = found and source.get(f"{found[1]}.{leaves.get(found[2])}.weight")
            if there:
                new[key] = there.removesuffix("weight") + found[3]
    for path in paths:
        tensors = {new.get(key, key): x for key, x in load_file(path).items()}
        save_file(tensors, f"{path}.new", metadata = {"format": "pt"})
        del tensors
        os.replace(f"{path}.new", path)
    # With a variant: model.safetensors.index.<variant>.json
    indexes = [x for x in os.listdir(out) if re.fullmatch(r"model.*\.index(\..+)?\.json", x)]
    for path in (os.path.join(out, x) for x in indexes):
        with open(path, encoding = "utf-8") as file:
            index = json.load(file)
        index["weight_map"] = {new.get(k, k): v for k, v in index["weight_map"].items()}
        with open(path, "w", encoding = "utf-8") as file:
            json.dump(index, file, indent = 2, sort_keys = True)


def complete_ignore(model, folder, out):
    """Adds the model's names, and layers compressed-tensors does not list, to what stays in 16 bits in `out`."""
    path = os.path.join(out, "config.json")
    with open(path, encoding = "utf-8") as file:
        config = json.load(file)
    ignore = config.get("quantization_config", {}).get("ignore")
    if not isinstance(ignore, list):
        return
    keys = _names_in(folder)
    names = [f"{x}.weight" for x in ignore if not x.startswith("re:")]
    more = [name.removesuffix(".weight") for name in _loaded_names(model, names)]
    names = _Names(keys, _loaded_names(model, keys))
    scales = [entry[0] for file in model_files(out) for entry in _entries(file)]
    scales = {x for x in scales if x.endswith(".weight_scale")}
    scales |= _loaded_names(model, scales).keys()
    quantized = lambda name: any(
        f"{x}_scale" in scales for x in (f"{name}.weight", names.find(f"{name}.weight"))
    )
    more += _both_names(names, _in_16_bits(model, quantized))
    config["quantization_config"]["ignore"] = list(dict.fromkeys([*ignore, *more]))
    with open(path, "w", encoding = "utf-8") as file:
        json.dump(config, file, indent = 2)


def lost_experts(model, out):
    """The expert stacks of `model` that nothing in `out` fills: a loader would leave random numbers in them."""
    keys = [entry[0] for path in model_files(out) for entry in _entries(path)]
    filled = set(_loaded_names(model, keys) or keys)
    joins = [x for x in transforms(model) if hasattr(x, "operations")]
    prefix = getattr(model, "base_model_prefix", "")
    for name in [x for x in filled if re.search(r"\.0\.\w+\.weight(_packed)?$", x)]:
        for transform in joins:
            new, hit = transform.rename_source_key(name.removesuffix("_packed"))
            if hit is not None:
                # Files without the prefix, as DeepSeek-V4.1's: Transformers adds it after the join.
                filled.update((new, f"{prefix}.{new}"))
                break
    # Transformers splits the stacks of Llama 4 itself for these files.
    lost = [
        (kind, f"{name}.{param}")
        for name, module in expert_stacks(model)
        if (kind := type(module).__name__) != "Llama4TextExperts"
        for param, _ in module.named_parameters(recurse = False)
        if f"{name}.{param}" not in filled
    ]
    if any(kind in _STACKS for kind, _ in lost):
        print(
            "Unsloth: vLLM and Unsloth load the experts of this export. Transformers without Unsloth does not: it would fill "
            "them with random numbers.",
            flush = True,
        )
    return [name for kind, name in lost if kind not in _STACKS]


def _write_config(model, files, folder, out, todo, more_ignore):
    from compressed_tensors.compressors import ModelCompressor
    from compressed_tensors.quantization import QuantizationStatus

    with open(os.path.join(folder, "config.json"), encoding = "utf-8") as file:
        config = _in_bf16(json.load(file))
    with open(os.path.join(out, "config.json"), "w", encoding = "utf-8") as file:
        json.dump(config, file, indent = 2)
    for name, module in model.named_modules():
        if name in todo:
            module.quantization_status = QuantizationStatus.COMPRESSED
    compressor = ModelCompressor.from_pretrained_model(model)
    names = _Names(files.where, _loaded_names(model, files.where))
    ignore = list(compressor.quantization_config.ignore or ())
    ignore += _in_16_bits(model, todo.__contains__)
    compressor.quantization_config.ignore = list(
        dict.fromkeys([*_both_names(names, ignore), *more_ignore])
    )
    compressor.update_config(out)


def _bytes_left(files, taken):
    size, left = 0, {}
    for key in reversed(list(files.where)):
        size += math.prod(files.shapes[key]) * (1 if key in taken else 2)
        left[files.where[key]] = size
    return left


def _free_read_file(files, path, out, needed):
    if files.open is not None and files.open[0] == path:
        files.close()
    try:
        if (
            os.path.islink(path)
            or shutil.disk_usage(out).free > needed * 1.05 + _DISK_HEADROOM_BYTES
        ):
            return 0
        size = os.path.getsize(path)
        os.remove(path)
    except OSError:
        return 0  # Windows: a virus scanner has it open. The rest may still fit.
    return size


def export(
    auto_model,
    folder,
    out,
    recipe,
    keep_lora,
    out_of_memory,
    trust_remote_code = False,
    variant = "",
    folder_is_temporary = False,
    max_shard_size = None,
):
    """Quantizes `folder` into `out`; returns how many layers `keep_lora` changed. `CannotStream`: nothing written."""
    import torch
    import transformers

    try:
        import compressed_tensors.compressors as compressors
        from compressed_tensors.compressors import ModelCompressor  # noqa: F401

        compressors.compress_module
        import llmcompressor.entrypoints.model_free.microscale  # noqa: F401
    except (ImportError, AttributeError) as e:
        raise CannotStream(f"this llm-compressor cannot do it ({e})")
    files = _Files(folder)
    config = transformers.AutoConfig.from_pretrained(folder, trust_remote_code = trust_remote_code)
    if getattr(config, "quantization_config", None) is not None:
        raise CannotStream("the checkpoint is quantized already")
    try:
        with torch.device("meta"):
            model = auto_model.from_config(config, trust_remote_code = trust_remote_code)
    except Exception as e:
        raise CannotStream(f"the model class cannot be built empty ({type(e).__name__}: {e})")
    # Before Transformers 5 experts are linear layers already, other than those of GPT-OSS.
    stacks = _add_experts(model, files)

    def samples():
        names = _Names(files.where, _loaded_names(model, files.where))
        try:
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    key = names.find(f"{name}.weight")
                    if key and files.shapes[key] == tuple(module.weight.shape):
                        yield name, files.read(key, max_rows = 64).bfloat16()
        finally:
            files.close()

    _scheme_on(model, recipe(model, samples()))
    taken, todo, more_ignore = plan(model, files)
    # vLLM asks for one name per expert.
    names = _Names(files.where)
    for name in stacks:
        both = names.find(f"{name}.down_proj") or f"{name}.down_proj"
        for x in dict.fromkeys((name, both.removesuffix(".down_proj"))):
            more_ignore.append(f"re:{re.escape(x)}(\\..*)?$")

    partners = {}
    for group in _groups(todo, next(iter(todo.values()))[1]):
        partners.update(dict.fromkeys(group, group))
    accelerator = getattr(torch, "accelerator", None)
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif accelerator is not None and accelerator.is_available():
        current = accelerator.current_accelerator()
        device = current if current.type == "xpu" else device
    print(f"Unsloth: quantizing {len(todo)} layers one at a time from the files.", flush = True)

    header = _header_bytes(files, taken, todo)
    writer, done, kept, on_cpu, full = _Writer(out, variant, header, max_shard_size), set(), 0, 0, 0
    left, reading, freed = _bytes_left(files, taken) if folder_is_temporary else {}, None, 0
    try:
        with torch.no_grad():
            for key, path in files.where.items():
                # The keys are in file order, and a group is read at its first key.
                if left and reading not in (None, path):
                    freed += _free_read_file(files, reading, out, left[path])
                reading = path
                name = taken.get(key)
                if name is None:
                    writer.copy_tensor(key, files)
                    continue
                if name in done:
                    continue
                names = partners.get(name, [name])
                try:
                    if full == 3:
                        raise torch.OutOfMemoryError("out of memory")
                    tensors, changed = _quantize(names, todo, files, device, keep_lora)
                    full = 0
                except Exception as e:
                    if device.type == "cpu" or not out_of_memory(e):
                        raise
                    e.__traceback__ = None
                    tensors = None
                if tensors is None:
                    # The card is full: the CPU gives the same bytes. After three layers in a row the card is left alone.
                    if full < 3:
                        full += 1
                        torch.cuda.empty_cache()
                    on_cpu += len(names)
                    tensors, changed = _quantize(names, todo, files, torch.device("cpu"), keep_lora)
                kept += changed
                done.update(names)
                for k, v in tensors.items():
                    writer.add(k, v)
        _write_config(model, files, folder, out, todo, more_ignore)
        copies = ["generation_config.json"]
        if trust_remote_code:
            copies += [name for name in os.listdir(folder) if name.endswith(".py")]
        for name in copies:
            path = os.path.join(folder, name)
            if os.path.isfile(path) and not os.path.islink(path):
                shutil.copyfile(path, os.path.join(out, name))
        writer.finish()
    except Exception as e:
        writer.abandon()
        if freed:
            raise MergeIsGone(
                f"the export stopped after the disk was too full to keep the 16-bit files: {type(e).__name__}: {e}"
            ) from e
        raise
    except BaseException:
        writer.abandon()
        raise
    finally:
        files.close()
    if freed:
        print(
            f"Unsloth: little free disk, so {freed / 1024**3:.1f} GB of the temporary 16-bit model were deleted "
            "as soon as they were read.",
            flush = True,
        )
    if on_cpu:
        print(
            f"Unsloth: the card was full, so {on_cpu} of {len(todo)} layers were quantized on the CPU.",
            flush = True,
        )
    return kept
