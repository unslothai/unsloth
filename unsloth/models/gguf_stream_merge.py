# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Merged GGUF export of a LoRA trained on a packed GGUF base, GGUF to GGUF.

The general route dequantizes the whole base to a 16-bit checkpoint, merges into a second 16-bit checkpoint,
converts that to a 16-bit GGUF and quantizes it: three 16-bit writes of the model. Here the source GGUF is copied
once: tensors without a LoRA go over byte for byte, and each adapted tensor is decoded, gets `W + scaling * B @ A`
and is quantized back to its own GGUF type on the device the model sits on, one tensor at a time. No 16-bit copy
touches the disk and host memory holds one tensor's blocks.

Taken only when the result is the same file the general route would aim for: one requested quantization equal to
the source's file type, plain LoRA on packed Linear layers, no imatrix. Anything else (and
`UNSLOTH_GGUF_STREAM_MERGE=0`) keeps the general route."""

import os
import struct

import torch

__all__ = [
    "STREAM_MERGE_ENV",
    "plan_stream_merge",
    "write_stream_merged_gguf",
    "read_gguf_layout",
]

STREAM_MERGE_ENV = "UNSLOTH_GGUF_STREAM_MERGE"

# llama.cpp's LLAMA_FTYPE for each quantization_method name save_pretrained_gguf takes.
_METHOD_FTYPE = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q8_0": 7,
    "q5_0": 8,
    "q5_1": 9,
    "q2_k": 10,
    "q3_k_s": 11,
    "q3_k_m": 12,
    "q3_k_l": 13,
    "q4_k_s": 14,
    "q4_k_m": 15,
    "q4_k": 15,
    "q5_k_s": 16,
    "q5_k_m": 17,
    "q5_k": 17,
    "q6_k": 18,
    "bf16": 32,
}

# GGUF metadata value types: fixed sizes; 8 = string, 9 = array.
_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_UINT32 = 4
_CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
# String arrays read in full; every other array is skipped.
_TOKENS_KEY = "tokenizer.ggml.tokens"


class StreamMergeFallback(RuntimeError):
    """The streamed merge found something it does not handle; the general route runs instead."""


def stream_merge_enabled():
    return os.environ.get(STREAM_MERGE_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


# ------------------------------------------------------------------------------------------------------------
# GGUF layout (header only; tensor data is never parsed here)
# ------------------------------------------------------------------------------------------------------------


def read_gguf_layout(path):
    """Byte layout of a GGUF file: metadata entries with their byte spans, tensor infos, alignment, data start."""
    with open(path, "rb") as f:
        head = f.read(24)
        if len(head) < 24 or head[:4] != b"GGUF":
            raise StreamMergeFallback(f"{path} is not a GGUF file")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", head, 4)
        if version < 2:
            raise StreamMergeFallback(f"GGUF version {version} is not supported")
        buffer = bytearray(head)
        position = [24]

        def need(n):
            while len(buffer) < position[0] + n:
                chunk = f.read(max(n, 1 << 20))
                if not chunk:
                    raise StreamMergeFallback(f"{path} ends inside its header")
                buffer.extend(chunk)

        def take(fmt):
            size = struct.calcsize(fmt)
            need(size)
            value = struct.unpack_from(fmt, buffer, position[0])
            position[0] += size
            return value[0]

        def string():
            n = take("<Q")
            need(n)
            value = bytes(buffer[position[0] : position[0] + n])
            position[0] += n
            return value.decode("utf-8", errors = "replace")

        def string_array():
            element = take("<I")
            count = take("<Q")
            if element != _GGUF_STRING:
                need(_SCALAR_SIZE[element] * count)
                position[0] += _SCALAR_SIZE[element] * count
                return None
            return [string() for _ in range(count)]

        def skip_value(kind):
            if kind == _GGUF_STRING:
                n = take("<Q")
                need(n)
                position[0] += n
                return None
            if kind == _GGUF_ARRAY:
                element = take("<I")
                count = take("<Q")
                if element == _GGUF_STRING:
                    for _ in range(count):
                        n = take("<Q")
                        need(n)
                        position[0] += n
                else:
                    size = _SCALAR_SIZE[element] * count
                    need(size)
                    position[0] += size
                return None
            size = _SCALAR_SIZE[kind]
            need(size)
            fmt = {
                0: "<B",
                1: "<b",
                2: "<H",
                3: "<h",
                4: "<I",
                5: "<i",
                6: "<f",
                7: "<?",
                10: "<Q",
                11: "<q",
                12: "<d",
            }[kind]
            value = struct.unpack_from(fmt, buffer, position[0])[0]
            position[0] += size
            return value

        kvs = []
        values = {}
        for _ in range(n_kv):
            start = position[0]
            key = string()
            kind = take("<I")
            if kind == _GGUF_STRING:
                value = string()
            elif kind == _GGUF_ARRAY and key == _TOKENS_KEY:
                value = string_array()
            else:
                value = skip_value(kind)
            kvs.append((key, kind, start, position[0]))
            values[key] = value
        tensor_info_start = position[0]
        tensors = []
        for _ in range(n_tensors):
            name = string()
            n_dims = take("<I")
            dims = [take("<Q") for _ in range(n_dims)]
            ggml_type = take("<I")
            offset = take("<Q")
            tensors.append({"name": name, "ne": dims, "type": ggml_type, "offset": offset})
        tensor_info_end = position[0]
        header = bytes(buffer[:tensor_info_end])
    alignment = int(values.get("general.alignment") or 32)
    data_start = -(-tensor_info_end // alignment) * alignment
    return {
        "path": os.fspath(path),
        "version": version,
        "kvs": kvs,
        "values": values,
        "tensors": tensors,
        "alignment": alignment,
        "tensor_info_start": tensor_info_start,
        "tensor_info_end": tensor_info_end,
        "data_start": data_start,
        "header": header,
        "file_size": os.path.getsize(path),
    }


def _tensor_nbytes(info):
    from ..kernels import gguf_reference as _ref

    block_elems, block_bytes = _ref.GGML_BLOCK[info["type"]]
    count = 1
    for dim in info["ne"]:
        count *= int(dim)
    return count // block_elems * block_bytes


def _string_kv(key, value):
    key_bytes, value_bytes = key.encode("utf-8"), value.encode("utf-8")
    return (
        struct.pack("<Q", len(key_bytes))
        + key_bytes
        + struct.pack("<I", _GGUF_STRING)
        + struct.pack("<Q", len(value_bytes))
        + value_bytes
    )


def _rewritten_header(layout, chat_template):
    """The source header with `tokenizer.chat_template` set to `chat_template` (None: unchanged)."""
    header = layout["header"]
    if chat_template is None or layout["values"].get(_CHAT_TEMPLATE_KEY) == chat_template:
        return header
    encoded = _string_kv(_CHAT_TEMPLATE_KEY, chat_template)
    for key, _, start, end in layout["kvs"]:
        if key == _CHAT_TEMPLATE_KEY:
            return header[:start] + encoded + header[end:]
    kv_end = layout["tensor_info_start"]
    n_kv = len(layout["kvs"]) + 1
    return header[:16] + struct.pack("<Q", n_kv) + header[24:kv_end] + encoded + header[kv_end:]


# ------------------------------------------------------------------------------------------------------------
# Planning
# ------------------------------------------------------------------------------------------------------------


def _normalized_methods(quantization_method):
    if quantization_method is None:
        return ["q8_0"]
    methods = (
        [quantization_method] if isinstance(quantization_method, str) else list(quantization_method)
    )
    out = []
    for method in methods:
        method = "q8_0" if method is None else str(method).lower()
        method = {"not_quantized": "f16", "fast_quantized": "q8_0", "quantized": "q4_k_m"}.get(
            method, method
        )
        out.append(method)
    return list(dict.fromkeys(out))


def _source_gguf_path(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    path = base.__dict__.get("_unsloth_gguf_source")
    identity = base.__dict__.get("_unsloth_gguf_base") or {}
    if not path or not os.path.isfile(path):
        return None, "the source GGUF file is not on disk"
    if identity.get("size") is not None and os.path.getsize(path) != identity["size"]:
        return None, "the source GGUF file changed since the load"
    return path, None


def _lora_layers(model):
    from peft.tuners.lora import LoraLayer
    prefix = "base_model.model."
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            yield (name[len(prefix) :] if name.startswith(prefix) else name), module


def _llama_row_orders(rows, config):
    """Candidate GGUF row orders for a weight with `rows` rows: identity, and llama.cpp's rotary permutation for the
    attention head counts (the converters store llama-style q / k that way). Index r of an order holds the model row
    that GGUF row r stores."""
    orders = [None]
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    for heads in {
        getattr(text, "num_attention_heads", None),
        getattr(text, "num_key_value_heads", None),
    }:
        if not heads or rows % (2 * heads):
            continue
        index = (
            torch.arange(rows).reshape(heads, 2, rows // heads // 2).transpose(1, 2).reshape(rows)
        )
        orders.append(index)
    return orders


def _tokenizer_mismatch(tokenizer, values):
    """Why the tokenizer is not the source GGUF's vocabulary (the copied header keeps that), or None. Chat template
    edits such as `map_eos_token` rename tokens without changing the vocabulary size."""
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    tokens = values.get(_TOKENS_KEY)
    if not isinstance(tokens, list):
        return "the source GGUF has no vocabulary to compare the tokenizer with"
    n = len(tokenizer)
    if n > len(tokens):
        return "the tokenizer has tokens the GGUF does not"
    try:
        live = tokenizer.convert_ids_to_tokens(list(range(n)))
    except Exception as error:
        return f"the tokenizer's vocabulary could not be read ({type(error).__name__})"
    # SentencePiece pieces: the GGUF may spell the word boundary "\u2581" as a space (Gemma's runs of spaces).
    if [str(t).replace("\u2581", " ") for t in live] != [
        t.replace("\u2581", " ") for t in tokens[:n]
    ]:
        return "the tokenizer's vocabulary differs from the source GGUF's"
    for key, attribute in (
        ("bos", "bos_token_id"),
        ("eos", "eos_token_id"),
        ("padding", "pad_token_id"),
    ):
        source = values.get(f"tokenizer.ggml.{key}_token_id")
        current = getattr(tokenizer, attribute, None)
        if source is not None and current is not None and int(source) != int(current):
            return f"the tokenizer's {attribute} differs from the source GGUF's"
    return None


def _f32_equal(a, b):
    return struct.pack("<f", float(a)) == struct.pack("<f", float(b))


def _llama3_rope_factors(params, theta, dim):
    """The rope_freqs llama.cpp's converter writes for a llama3 rope configuration."""
    import math

    factor = params.get("factor", 8.0)
    low = params.get("low_freq_factor", 1.0)
    high = params.get("high_freq_factor", 4.0)
    old_context = params.get("original_max_position_embeddings", 8192)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype = torch.float32) / dim))
    factors = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < old_context / high:
            factors.append(1)
        elif wavelen > old_context / low:
            factors.append(factor)
        else:
            smooth = (old_context / wavelen - low) / (high - low)
            factors.append(1 / ((1 - smooth) / factor + smooth))
    return torch.tensor(factors, dtype = torch.float32)


def _read_f32_tensor(layout, info):
    count = 1
    for dim in info["ne"]:
        count *= int(dim)
    with open(layout["path"], "rb") as f:
        f.seek(layout["data_start"] + info["offset"])
        raw = f.read(4 * count)
    if len(raw) != 4 * count:
        return None
    return torch.frombuffer(bytearray(raw), dtype = torch.float32)


def _rope_mismatch(config, layout):
    """Why the model's context length or RoPE differs from the source GGUF's (the copied header keeps the source's),
    or None. A `rope_scaling` or a `max_seq_length` past the native window changes them at load."""
    values = layout["values"]
    arch = values.get("general.architecture")
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    context = values.get(f"{arch}.context_length")
    live_context = getattr(text, "max_position_embeddings", None)
    if context is not None and live_context is not None and int(context) != int(live_context):
        return "the context length differs from the source GGUF's"
    params = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {}
    params = dict(params) if isinstance(params, dict) else {}
    if isinstance(params.get("full_attention"), dict):
        params = dict(params["full_attention"])
    theta = params.get("rope_theta", getattr(text, "rope_theta", None))
    base = values.get(f"{arch}.rope.freq_base")
    if theta is not None and base is not None and not _f32_equal(theta, base):
        return "rope_theta differs from the source GGUF's"
    rope_type = str(params.get("rope_type") or params.get("type") or "default").lower()
    if rope_type == "default":
        return None
    scaling = str(values.get(f"{arch}.rope.scaling.type") or "none").lower()
    if rope_type in ("linear", "yarn"):
        factor = values.get(f"{arch}.rope.scaling.factor")
        if (
            scaling != rope_type
            or factor is None
            or not _f32_equal(params.get("factor", 1.0), factor)
        ):
            return f"the {rope_type} RoPE scaling differs from the source GGUF's"
        original = params.get("original_max_position_embeddings")
        source_original = values.get(f"{arch}.rope.scaling.original_context_length")
        if rope_type == "yarn" and original is not None and source_original != original:
            return "the yarn RoPE window differs from the source GGUF's"
        return None
    if rope_type == "llama3" and theta is not None:
        info = next((t for t in layout["tensors"] if t["name"] == "rope_freqs.weight"), None)
        dim = getattr(text, "head_dim", None) or text.hidden_size // text.num_attention_heads
        stored = None if info is None or info["type"] != 0 else _read_f32_tensor(layout, info)
        expected = _llama3_rope_factors(params, float(theta), int(dim))
        if stored is not None and stored.shape == expected.shape and torch.equal(stored, expected):
            return None
        return "the llama3 RoPE factors differ from the source GGUF's"
    return f"{rope_type} RoPE is not checked against the source GGUF"


def plan_stream_merge(
    model,
    tokenizer,
    quantization_method,
    imatrix_file = None,
    first_conversion = None,
):
    """(plan, None) when the streamed GGUF to GGUF merge applies, else (None, reason)."""
    if not stream_merge_enabled():
        return None, f"{STREAM_MERGE_ENV}=0"
    try:
        from peft import PeftModel
    except Exception:
        return None, "peft is not installed"
    if not isinstance(model, PeftModel):
        return None, "not a PEFT model"
    from .gguf_packed import (
        UnslothGGUFLinear,
        _gguf_param_names,
        _merge_densified_bases,
        gguf_split_paths,
        is_gguf_packed_model,
    )
    from .gguf_requant import REQUANT_TYPES

    if not is_gguf_packed_model(model):
        return None, "not a packed GGUF model"
    if imatrix_file:
        return None, "an imatrix requantizes every tensor"
    if first_conversion is not None:
        return None, "first_conversion asks for a 16-bit intermediate"
    path, reason = _source_gguf_path(model)
    if path is None:
        return None, reason
    if len(gguf_split_paths(path)) != 1:
        return None, "split GGUF source"
    layout = read_gguf_layout(path)
    values = layout["values"]
    methods = _normalized_methods(quantization_method)
    if len(methods) != 1:
        return None, "several quantizations requested"
    method = methods[0]
    if (
        _METHOD_FTYPE.get(method) is None
        or values.get("general.file_type") != _METHOD_FTYPE[method]
    ):
        return None, f"{method} differs from the source's file type"
    base = model.get_base_model()
    if _merge_densified_bases(base):
        return None, "densified packed layers"
    for config in model.peft_config.values():
        if getattr(config, "modules_to_save", None) or getattr(
            config, "trainable_token_indices", None
        ):
            return None, "modules_to_save / trainable tokens"
        if getattr(config, "use_dora", False) or getattr(config, "lora_bias", False):
            return None, "DoRA / LoRA bias"
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and "lora_" not in name:
            return None, f"trainable non-LoRA parameter {name}"
    for module in model.modules():
        if getattr(module, "_unsloth_initial_lora", None):
            return None, "LoRA relative to a rewritten base"
    infos = {info["name"]: info for info in layout["tensors"]}
    header = type("H", (), {})()
    header.architecture = values.get("general.architecture")
    header.tensors = [type("T", (), {"name": name})() for name in infos]
    names = _gguf_param_names(header, base.config)
    by_param = {}
    for gguf_name, param_name in names.items():
        by_param.setdefault(param_name, []).append(gguf_name)
    targets = []
    for name, layer in _lora_layers(model):
        base_layer = layer.get_base_layer()
        if not isinstance(base_layer, UnslothGGUFLinear):
            return None, f"{name} is not a packed GGUF Linear"
        if base_layer.input_permutation is not None:
            return None, f"{name} has permuted input columns"
        if getattr(layer, "merged", False) or getattr(layer, "merged_adapters", None):
            return None, f"{name} is already merged"
        if getattr(layer, "fan_in_fan_out", False):
            return None, f"{name} is fan_in_fan_out"
        adapters = [a for a in layer.active_adapters if a in layer.lora_A]
        if any(layer.use_dora.get(a) for a in adapters) or any(
            getattr(layer, "lora_bias", {}).get(a) for a in adapters
        ):
            return None, f"{name} uses DoRA / LoRA bias"
        if not adapters:
            continue
        candidates = by_param.get(f"{name}.weight", [])
        if len(candidates) != 1:
            return None, f"{name} maps to {len(candidates)} GGUF tensors"
        info = infos[candidates[0]]
        stem = info["name"][: -len(".weight")] if info["name"].endswith(".weight") else info["name"]
        if f"{stem}.scale" in infos or f"{stem}.input_scale" in infos:
            return None, f"{info['name']} carries a weight scale"
        if info["type"] != base_layer.ggml_type or info["type"] not in REQUANT_TYPES:
            return None, f"{info['name']} type {info['type']} cannot be requantized here"
        if [int(d) for d in info["ne"]] != [base_layer.in_features, base_layer.out_features]:
            return None, f"{info['name']} shape differs from {name}"
        targets.append((info, name, layer, adapters))
    if not targets:
        return None, "no LoRA layer to merge"
    if len({info["name"] for info, *_ in targets}) != len(targets):
        return None, "two LoRA layers share one GGUF tensor"
    embed = infos.get("token_embd.weight")
    embedding = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None
    if embed is not None and embedding is not None and getattr(embedding, "num_embeddings", None):
        if int(embed["ne"][-1]) != int(embedding.num_embeddings):
            return None, "the embedding was resized"
    if tokenizer is not None and embed is not None and len(tokenizer) > int(embed["ne"][-1]):
        return None, "the tokenizer has tokens the GGUF does not"
    if tokenizer is not None:
        reason = _tokenizer_mismatch(tokenizer, values)
        if reason is not None:
            return None, reason
    reason = _rope_mismatch(base.config, layout)
    if reason is not None:
        return None, reason
    return {
        "layout": layout,
        "method": method,
        "targets": sorted(targets, key = lambda t: t[0]["offset"]),
        "config": base.config,
    }, None


# ------------------------------------------------------------------------------------------------------------
# Writing
# ------------------------------------------------------------------------------------------------------------


def _copy_range(src, dst, offset, count):
    """Copy `count` bytes of `src` from `offset` to `dst`'s position: kernel side where the OS can."""
    src.seek(offset)
    remaining = count
    copy_file_range = getattr(os, "copy_file_range", None)
    if copy_file_range is not None:
        dst.flush()
        out_position = dst.tell()
        try:
            out_fd, in_fd = dst.fileno(), src.fileno()
            while remaining:
                done = copy_file_range(in_fd, out_fd, min(remaining, 1 << 30), offset, out_position)
                if done <= 0:
                    break
                offset += done
                out_position += done
                remaining -= done
        except OSError:
            pass
        # copy_file_range leaves both file positions alone; the loop below resumes after what it copied.
        dst.seek(out_position)
        src.seek(offset)
    while remaining:
        chunk = src.read(min(remaining, 64 << 20))
        if not chunk:
            raise StreamMergeFallback("the source GGUF ended early")
        dst.write(chunk)
        remaining -= len(chunk)


def _lora_delta(layer, adapters, device):
    delta = None
    for adapter in adapters:
        A = layer.lora_A[adapter].weight.detach().to(device = device, dtype = torch.float32)
        B = layer.lora_B[adapter].weight.detach().to(device = device, dtype = torch.float32)
        term = (B @ A) * float(layer.scaling[adapter])
        delta = term if delta is None else delta + term
    return delta


def _merged_tensor_bytes(src, info, layer, adapters, config):
    """The adapted tensor's new GGUF bytes (host uint8), checked against the source bytes first."""
    from .gguf_packed import _resident_packed
    from .gguf_requant import quantize_rows

    base_layer = layer.get_base_layer()
    packed = _resident_packed(base_layer)
    device = packed.device
    nbytes = _tensor_nbytes(info)
    rows = int(info["ne"][1])
    src.seek(info["offset"])
    raw = bytearray(nbytes)
    if src.readinto(raw) != nbytes:
        raise StreamMergeFallback(f"{info['name']} is cut short in the source GGUF")
    source = torch.frombuffer(raw, dtype = torch.uint8).reshape(rows, nbytes // rows).to(device)
    order = None
    for candidate in _llama_row_orders(rows, config):
        stored = packed if candidate is None else packed[candidate.to(device)]
        if stored.shape == source.shape and torch.equal(stored, source):
            order = candidate
            break
    else:
        raise StreamMergeFallback(
            f"{info['name']}: the loaded blocks are not the source tensor's rows"
        )
    del source, raw
    weight = base_layer.dequantize_weight(torch.float32)
    weight += _lora_delta(layer, adapters, device)
    blocks = quantize_rows(weight, info["type"])
    del weight
    if order is not None:
        blocks = blocks[order.to(device)]
    return blocks.cpu().numpy().tobytes()


def write_stream_merged_gguf(
    plan,
    output_path,
    chat_template = None,
):
    """Write the merged GGUF to `output_path`: the source with every planned tensor merged and requantized."""
    layout = plan["layout"]
    header = _rewritten_header(layout, chat_template)
    alignment = layout["alignment"]
    data_start = -(-len(header) // alignment) * alignment
    with open(layout["path"], "rb") as src, open(output_path, "wb") as dst:
        dst.write(header)
        dst.write(b"\0" * (data_start - len(header)))
        cursor = 0  # relative to the source's data section
        data_size = layout["file_size"] - layout["data_start"]
        with torch.no_grad():
            for info, name, layer, adapters in plan["targets"]:
                offset = info["offset"]
                if offset < cursor:
                    raise StreamMergeFallback(f"{info['name']} overlaps another tensor")
                _copy_range(src, dst, layout["data_start"] + cursor, offset - cursor)
                payload = _merged_tensor_bytes(
                    src,
                    dict(info, offset = layout["data_start"] + offset),
                    layer,
                    adapters,
                    plan["config"],
                )
                if len(payload) != _tensor_nbytes(info):
                    raise StreamMergeFallback(f"{info['name']} requantized to a different size")
                dst.write(payload)
                cursor = offset + len(payload)
        _copy_range(src, dst, layout["data_start"] + cursor, data_size - cursor)
    return output_path
