# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.
"""FP8 / FP4 / INT8 / INT4 export of a merged 16-bit checkpoint without building the model: one layer at a time is read,
quantized by llm-compressor's own functions and written, so the RAM and the card hold one layer. The layers come
from the model class on the meta device, so the files are those of an export of the loaded model.

Loaded by path from `_compressed_quantize.py`, whose process must not import unsloth."""

import json
import math
import os
import re
import shutil

SHARD_BYTES = 4 << 30
_COPY_BYTES = 8 << 20
# The limit of the safetensors library.
MAX_HEADER_BYTES = 100_000_000


class CannotStream(Exception):
    """This checkpoint has to go through the loaded model; the message says why."""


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
    """[(name, dtype, shape, first byte, bytes)] of a safetensors file, in the order of the file. A header that does not
    describe exactly the bytes of this file is refused before anything is allocated."""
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
    """The tensors of a checkpoint folder, read one at a time. As Transformers does, it takes `model.safetensors` or what the
    index names: an adapter or an older shard can lie beside them. Plain reads, no mapped file: its pages would count as
    this process's memory."""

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
        """Offer {name: (shape, index of the first dimension, rows)} in place of the stack `key`."""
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

        key, index, rows = self.parts.get(name, (name, None, None))
        start, size, dtype, shape = self.at[key]
        if index is not None:
            size, shape = size // shape[0], shape[1:]
            start += index * size
        if max_rows is not None and shape[0]:
            first, last, _ = (rows or slice(None)).indices(shape[0])
            stride = size // shape[0]
            start += first * stride
            count = min(max_rows, last - first)
            size, shape, rows = count * stride, (count, *shape[1:]), None
        data = torch.empty(size, dtype = torch.uint8)
        self.read_into(name, start, memoryview(data.numpy()))
        tensor = data.view(getattr(torch, _DTYPES[dtype])).reshape(shape)
        return tensor if rows is None else tensor[rows]


class _Writer:
    """Writes tensors to files of at most `SHARD_BYTES` as they come. The header goes in front, so room for `header` bytes is
    left there; what is not used stays blank, which the format allows."""

    def __init__(self, folder, variant, header):
        self.folder, self.variant, self.left = folder, variant, header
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
        if self.file is not None and self.size and self.size + size > SHARD_BYTES:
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


class _Names:
    """From the name of a module's tensor in the live model to its name in the files. Older checkpoints keep other
    prefixes, for example `language_model.model.` for `model.language_model.`."""

    def __init__(self, keys):
        self.keys, self.prefixes, self.tails = set(keys), {}, {}
        for key in keys:
            parts = key.split(".")
            for i in range(1, len(parts) - 1):
                self.tails.setdefault(".".join(parts[i:]), []).append(key)

    def find(self, name):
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


# Classes whose stacks were compared with what llm-compressor makes of them: the gate's half of `gate_up_proj` comes first.
_STACKS = ("Gemma4TextExperts", "Qwen4MoeTextExperts", "Qwen4ExpTextExperts")
# GPT-OSS is only loaded with its experts as stacks, by Transformers, Unsloth and vLLM alike: they stay in 16 bits.
_KEEP_STACKS = ("GptOssExperts",)


def _unstack(files, names, name, module):
    """Offer the expert stacks of `module` in the files as one matrix per expert, as llm-compressor saves them. Returns the
    prefix of the new names, or None if the files have no such stacks."""
    both, down = (names.find(f"{name}.{x}") for x in ("gate_up_proj", "down_proj"))
    if both is None or down is None or type(module).__name__ not in _STACKS:
        return None
    (count, a, b), (_, c, d) = files.shapes[both], files.shapes[down]
    if (a, b) != (2 * d, c) or f"{both}_bias" in files.shapes:
        return None
    prefix, inner, outer = both.removesuffix(".gate_up_proj"), d, c
    halves = {"gate_proj": slice(0, inner), "up_proj": slice(inner, 2 * inner)}
    files.replace(
        both,
        {
            f"{prefix}.{i}.{x}.weight": ((inner, outer), i, half)
            for i in range(count)
            for x, half in halves.items()
        },
    )
    files.replace(
        down,
        {f"{prefix}.{i}.down_proj.weight": ((outer, inner), i, slice(None)) for i in range(count)},
    )
    return prefix


def _add_experts(model, files):
    """Transformers 5 keeps the experts of a layer as stacks, the files keep one matrix per expert and llm-compressor
    makes one linear layer of each: give the model on the meta device those layers too. Some files keep the stacks. Returns
    the names of the stacks that stay as they are."""
    import torch

    stored = {}
    for key, shape in files.shapes.items():
        found = re.fullmatch(r"(.+)\.(\d+)\.(\w+)\.weight", key)
        if found and len(shape) == 2:
            stored.setdefault(found[1], []).append((int(found[2]), found[3], shape))
    names, tensors = _Names([f"{prefix}.weight" for prefix in stored]), _Names(files.where)
    kept = []
    for name, module in list(model.named_modules()):
        # A convolution or a position table has three dimensions too.
        if "expert" not in f"{name.rpartition('.')[2]} {type(module).__name__}".lower() or not any(
            p.dim() == 3 for p in module.parameters(recurse = False)
        ):
            continue
        if type(module).__name__ in _KEEP_STACKS:
            if not kept:
                print(
                    "Unsloth: the experts of GPT-OSS stay in 16 bits in this format. "
                    "`save_pretrained_gguf` writes its own 4-bit format.",
                    flush = True,
                )
            kept.append(name)
            continue
        key = names.find(f"{name}.weight")
        prefix = key and key.removesuffix(".weight")
        if key is None:
            prefix = _unstack(files, tensors, name, module)
            if prefix is None:
                raise CannotStream(
                    f"the files keep the experts of {name} ({type(module).__name__}) as one tensor"
                )
            stored[prefix] = [
                (i, x, files.shapes[f"{prefix}.{i}.{x}.weight"])
                for i in range(next(iter(module.parameters(recurse = False))).shape[0])
                for x in ("gate_proj", "up_proj", "down_proj")
            ]
        for index, layer, (rows, cols) in stored[prefix]:
            if str(index) not in module._modules:
                module.add_module(str(index), torch.nn.Module())
            bias = f"{prefix}.{index}.{layer}.bias" in files.shapes
            module._modules[str(index)].add_module(
                layer, torch.nn.Linear(cols, rows, bias = bias, device = "meta")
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
    """What to do with every tensor: ({name in the files: module's name}, {module's name: (key, scheme)}, extra ignores)."""
    names = _Names(files.where)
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
    """The packed tensors of the layers `names`, which share a scale if there are several, and how many kept a LoRA."""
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
    """At most what the names, types and shapes of all tensors take in the headers. A small layer shows into how many
    tensors this format turns one."""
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


def _write_config(model, files, folder, out, todo, more_ignore):
    from compressed_tensors.compressors import ModelCompressor
    from compressed_tensors.quantization import QuantizationStatus, quant_config

    with open(os.path.join(folder, "config.json"), encoding = "utf-8") as file:
        config = _in_bf16(json.load(file))
    with open(os.path.join(out, "config.json"), "w", encoding = "utf-8") as file:
        json.dump(config, file, indent = 2)
    for name, module in model.named_modules():
        if name in todo:
            module.quantization_status = QuantizationStatus.COMPRESSED
    compressor = ModelCompressor.from_pretrained_model(model)
    ignore = compressor.quantization_config.ignore
    if hasattr(quant_config, "_map_to_checkpoint_names"):
        # It writes the names of the files, which it only knows for a model that was loaded.
        names = _Names(files.where)
        ignore = [
            (names.find(f"{x}.weight") or f"{x}.weight").removesuffix(".weight") for x in ignore
        ]
    compressor.quantization_config.ignore = [*ignore, *more_ignore]
    compressor.update_config(out)


def export(
    auto_model,
    folder,
    out,
    recipe,
    keep_lora,
    out_of_memory,
    trust_remote_code = False,
    variant = "",
):
    """Quantize the checkpoint one layer at a time. `CannotStream` means nothing was written."""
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
        names = _Names(files.where)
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
    more_ignore += [f"re:{re.escape(name)}(\\..*)?$" for name in stacks]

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
    writer, done, kept, on_cpu, full = _Writer(out, variant, header), set(), 0, 0, 0
    try:
        with torch.no_grad():
            for key in files.where:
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
    except BaseException:
        writer.abandon()
        raise
    finally:
        files.close()
    if on_cpu:
        print(
            f"Unsloth: the card was full, so {on_cpu} of {len(todo)} layers were quantized on the CPU.",
            flush = True,
        )
    return kept
