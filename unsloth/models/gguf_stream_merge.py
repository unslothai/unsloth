# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import math
import os
import shutil
import struct
from functools import partial
from types import SimpleNamespace

import torch

from .._gguf_load import drop_padded_dims

__all__ = [
    "STREAM_MERGE_ENV",
    "plan_stream_merge",
    "write_stream_merged_gguf",
    "read_gguf_layout",
]

STREAM_MERGE_ENV = "UNSLOTH_GGUF_STREAM_MERGE"

# llama.cpp LLAMA_FTYPE per quantization_method name.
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
    # Low-bit files: IQ / Q2 tensors are copied and only adapted ones requantized, so no imatrix is needed.
    "iq2_xxs": 19,
    "iq2_xs": 20,
    "q2_k_s": 21,
    "iq3_xs": 22,
    "iq3_xxs": 23,
    "iq1_s": 24,
    "iq4_nl": 25,
    "iq3_s": 26,
    "iq3_m": 27,
    "iq2_s": 28,
    "iq2_m": 29,
    "iq4_xs": 30,
    "iq1_m": 31,
    "q2_0": 41,
}
_FTYPE_METHOD = {
    ftype: method for method, ftype in _METHOD_FTYPE.items() if method not in ("q4_k", "q5_k")
}

_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_UINT32 = 4
_GGUF_BOOL = 7
_CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
_TOKENS_KEY = "tokenizer.ggml.tokens"
_MERGES_KEY = "tokenizer.ggml.merges"


class StreamMergeFallback(RuntimeError):
    """The streamed merge found something it does not handle; the general route runs instead."""


def stream_merge_enabled():
    return os.environ.get(STREAM_MERGE_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def read_gguf_layout(path):
    with open(path, "rb") as f:
        head = f.read(24)
        if len(head) < 24 or head[:4] != b"GGUF":
            raise StreamMergeFallback(f"{path} is not a GGUF file")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", head, 4)
        if version < 2:
            raise StreamMergeFallback(f"GGUF version {version} is not supported")
        buffer = bytearray(head + f.read(32 << 20))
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

        def skip_strings(count):
            pos = position[0]
            unpack = struct.unpack_from
            lengths = []
            add = lengths.append
            for _ in range(count):
                if pos + 8 > len(buffer):
                    position[0] = pos
                    need(8)
                (n,) = unpack("<Q", buffer, pos)
                add(n)
                pos += 8 + n
            position[0] = pos
            need(0)
            return lengths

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
                    start = position[0]
                    lengths = skip_strings(count)
                    arrays[current_key[0]] = (count, start, position[0], lengths)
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
        arrays = {}
        current_key = [None]
        for _ in range(n_kv):
            start = position[0]
            key = string()
            current_key[0] = key
            kind = take("<I")
            if kind == _GGUF_STRING:
                value = string()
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
        for info, dims in zip(tensors, drop_padded_dims([info["ne"] for info in tensors])):
            info["ne"] = list(dims)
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
        "arrays": arrays,
        "file_size": os.path.getsize(path),
    }


def _tensor_nbytes(info, ggml_type = None):
    from ..kernels import gguf_reference as _ref

    block_elems, block_bytes = _ref.GGML_BLOCK[info["type"] if ggml_type is None else ggml_type]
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


def _bool_kv(key, value):
    key_bytes = key.encode("utf-8")
    return (
        struct.pack("<Q", len(key_bytes))
        + key_bytes
        + struct.pack("<I", _GGUF_BOOL)
        + struct.pack("<?", bool(value))
    )


def _added_kvs(layout, flags):
    """Encoded boolean keys the header lacks (keys it already has are left alone)."""
    present = {key for key, *_ in layout["kvs"]}
    return [_bool_kv(key, value) for key, value in (flags or {}).items() if key not in present]


def _rewritten_header(
    layout,
    chat_template,
    flags = None,
):
    header = layout["header"]
    added = _added_kvs(layout, flags)
    if chat_template is not None and layout["values"].get(_CHAT_TEMPLATE_KEY) != chat_template:
        encoded = _string_kv(_CHAT_TEMPLATE_KEY, chat_template)
        for key, _, start, end in layout["kvs"]:
            if key == _CHAT_TEMPLATE_KEY:
                header = header[:start] + encoded + header[end:]
                break
        else:
            added.append(encoded)
    if not added:
        return header
    # Appended after the last key: the tensor table starts where the keys end, so it moves by the added bytes.
    kv_end = layout["tensor_info_start"] + len(header) - len(layout["header"])
    n_kv = len(layout["kvs"]) + len(added)
    return (
        header[:16]
        + struct.pack("<Q", n_kv)
        + header[24:kv_end]
        + b"".join(added)
        + header[kv_end:]
    )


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
    mtime = base.__dict__.get("_unsloth_gguf_source_mtime")
    # Untargeted tensors are copied from disk unchecked: any rewrite since the load, same size or not, falls back.
    if mtime is None or os.stat(path).st_mtime_ns != mtime:
        return None, "the source GGUF file changed since the load"
    shards = base.__dict__.get("_unsloth_gguf_shard_identities")
    if shards is not None:
        for shard, recorded in shards:
            if not os.path.isfile(shard) or _file_identity(os.stat(shard)) != recorded:
                return None, "the source GGUF file changed since the load"
        size = sum(recorded[2] for _, recorded in shards)
    else:
        size = os.path.getsize(path)
    if identity.get("size") is not None and size != identity["size"]:
        return None, "the source GGUF file changed since the load"
    return path, None


_SPLIT_KEY_PREFIX = "split."


def _read_source_layout(paths):
    """Split keys are dropped from the output: the unsplit header is written from the first shard's metadata."""
    if len(paths) == 1:
        layout = read_gguf_layout(paths[0])
        _refuse_duplicate_tensors(layout["tensors"])
        return layout
    shards = [read_gguf_layout(path) for path in paths]
    first = shards[0]
    tensors = []
    for index, shard in enumerate(shards):
        if shard["alignment"] != first["alignment"]:
            raise StreamMergeFallback("the GGUF shards use different alignments")
        for info in shard["tensors"]:
            tensors.append(dict(info, shard = index))
    _refuse_duplicate_tensors(tensors)
    return dict(first, tensors = tensors, shards = shards)


def _refuse_duplicate_tensors(tensors):
    # GGUF readers reject a file naming one tensor twice; the copy would write every record it reads.
    seen = set()
    for info in tensors:
        if info["name"] in seen:
            raise StreamMergeFallback(f"the source GGUF holds {info['name']} more than once")
        seen.add(info["name"])


def _file_identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _check_open_source(handle, identity):
    """Checked on the open descriptor, not the path, so a file replaced after planning is caught too."""
    if identity is not None and _file_identity(os.fstat(handle.fileno())) != identity:
        raise StreamMergeFallback("the source GGUF file changed since the load")


# Decoded float weights are copied from the GGUF, not the model: a load-time fingerprint catches edits (`.data` too).
def _tensor_fingerprint(
    tensor,
    dtype,
    method = None,
):
    value = tensor.detach()
    if value.dtype != dtype:
        value = value.to(dtype)
    method = method or ("crc32" if value.device.type == "cpu" else "weighted")
    if value.numel() == 0:
        return "empty", ()
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[value.element_size()]
    value = value.contiguous().view(bits)
    if method == "crc32":
        import zlib
        return method, zlib.crc32(value.cpu().numpy().reshape(-1).view("u1"))
    if method != "weighted":
        raise ValueError(f"unknown fingerprint {method!r}")
    # Column sums of the bit patterns, and row sums with each element weighted by a pseudo-random odd multiplier
    # of its column. Plain row and column sums both miss a balanced edit (+d, -d / -d, +d in a 2 x 2 block); the
    # weighted row sums change unless an edit cancels against these 64-bit multipliers. int64 wraps the same on
    # every device, so chunking and the reduction order do not change the result. One in-place multiply over the
    # plain sums: about the same memory traffic.
    value = value.reshape(value.shape[0], -1) if value.dim() > 1 else value.reshape(1, -1)
    step = max(1, (1 << 22) // max(1, value.shape[1]))
    column_weights = _fingerprint_weights(0, value.shape[1], value.device)
    columns = torch.zeros(value.shape[1], dtype = torch.int64, device = value.device)
    rows = []
    for start in range(0, value.shape[0], step):
        # copy = True: 8-byte weights view as int64 already, and the multiply below must not write into them.
        part = value[start : start + step].to(torch.int64, copy = True)
        columns += part.sum(0)
        part *= column_weights
        rows.append(part.sum(1))
        del part
    return method, (columns.cpu(), torch.cat(rows).cpu())


_FINGERPRINT_MIX = -7046029254386353131  # 0x9E3779B97F4A7C15 as a signed int64


def _fingerprint_weights(start, count, device):
    """Odd int64 multipliers for positions start .. start + count - 1 (a SplitMix64-style mix of the position)."""
    x = (
        torch.arange(start, start + count, dtype = torch.int64, device = device) + 1
    ) * _FINGERPRINT_MIX
    x = x ^ (x >> 31)
    x = x * -4658895280553007687  # 0xBF58476D1CE4E5B9 as a signed int64
    x = x ^ (x >> 29)
    return x | 1


def _same_fingerprint(a, b):
    if a[0] != b[0]:
        return False
    if a[0] in ("crc32", "empty"):
        return a[1] == b[1]
    return all(torch.equal(x, y) for x, y in zip(a[1], b[1]))


def _dense_parameters(base):
    """(name, live tensor) per decoded float parameter; use each before advancing, as offloaded layers are released."""
    from .gguf_packed import _ResidentLayers

    resident = _ResidentLayers(base)
    seen = set()
    try:
        for owner_name, module in base.named_modules():
            for leaf in list(module._parameters):
                name = f"{owner_name}.{leaf}" if owner_name else leaf
                if "lora_" in name:
                    continue
                resident.hold(owner_name)
                parameter = module._parameters.get(leaf)
                if (
                    parameter is None
                    or id(parameter) in seen
                    or not parameter.is_floating_point()
                    or parameter.device.type == "meta"
                ):
                    continue
                seen.add(id(parameter))
                yield name.replace(".base_layer", ""), parameter
    finally:
        resident.close()


# A decoded embedding is far larger and does not get a second pass.
_FP16_FINGERPRINT_ELEMENTS = 1 << 22


def _fingerprints(p):
    """Of `p`; a load that casts bf16 to float16 afterwards also records the values after that rounding."""
    found = (_tensor_fingerprint(p, p.dtype),)
    if (
        p.dtype == torch.bfloat16
        and p.numel() <= _FP16_FINGERPRINT_ELEMENTS
        and os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    ):
        rounded = p.detach().to(torch.float16).to(torch.bfloat16)
        if not torch.equal(rounded, p.detach()):
            found += (_tensor_fingerprint(rounded, p.dtype),)
    return found


def dense_fingerprints(base):
    return {
        name: (p.dtype, tuple(p.shape), _fingerprints(p)) for name, p in _dense_parameters(base)
    }


def _holds(dtype, p):
    """False when `p` has values that `dtype` would round: an edit that the fingerprint in `dtype` cannot see."""
    parts = p.detach().reshape(-1).split(1 << 24)
    return all(torch.equal(part.to(dtype).to(part.dtype), part) for part in parts)


def _dense_edit(base):
    """First decoded parameter edited since the load (or missing), a reason if none was recorded, else None."""
    recorded = base.__dict__.get("_unsloth_gguf_dense_fingerprints")
    if recorded is None:
        error = base.__dict__.get("_unsloth_gguf_dense_fingerprint_error")
        return "no load-time fingerprint of the decoded weights" + (f" ({error})" if error else "")
    missing = set(recorded)
    for name, parameter in _dense_parameters(base):
        if name not in recorded:
            continue
        missing.discard(name)
        dtype, shape, fingerprints = recorded[name]
        if tuple(parameter.shape) != shape:
            return name
        if parameter.dtype != dtype and not _holds(dtype, parameter):
            return name
        now = _tensor_fingerprint(parameter, dtype, fingerprints[0][0])
        if not any(_same_fingerprint(now, known) for known in fingerprints):
            return name
    return next(iter(sorted(missing)), None)


def _lora_layers(model):
    from peft.tuners.lora import LoraLayer
    prefix = "base_model.model."
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            yield (name[len(prefix) :] if name.startswith(prefix) else name), module


def _cfg_attr(
    config,
    name,
    default = None,
):
    real = getattr(config, "_real", config)
    data = getattr(real, "__dict__", None)
    if isinstance(data, dict) and name in data:
        return data[name]
    try:
        return getattr(config, name, default)
    except Exception:
        return default


def _llama_row_orders(rows, config):
    """None or llama.cpp's rotary row permutation; order[r] is the model row stored at GGUF row r."""
    orders = [None]
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    head_counts = {
        _cfg_attr(text, "num_attention_heads"),
        _cfg_attr(text, "num_key_value_heads"),
        _cfg_attr(text, "num_global_key_value_heads"),
    }
    for layer_cfg in _cfg_attr(text, "per_layer_config") or ():
        head_counts.add(_cfg_attr(layer_cfg, "num_attention_heads"))
        head_counts.add(_cfg_attr(layer_cfg, "num_key_value_heads"))
    for heads in head_counts:
        if not heads or rows % (2 * heads):
            continue
        index = (
            torch.arange(rows, device = "cpu")
            .reshape(heads, 2, rows // heads // 2)
            .transpose(1, 2)
            .reshape(rows)
        )
        orders.append(index)
    return orders


def _tokenizer_mismatch(
    tokenizer,
    values,
    layout = None,
):
    """Why the tokenizer differs from the GGUF's vocabulary, or None; renames keep the size, so compare tokens."""
    for owner in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        template = getattr(owner, "chat_template", None)
        # Named variants need their own header keys; only one string is rewritten here.
        if template is not None and not isinstance(template, str):
            return "the chat template has named variants"
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    tokens = values.get(_TOKENS_KEY)
    span = None if layout is None else layout.get("arrays", {}).get(_TOKENS_KEY)
    if not isinstance(tokens, list) and span is None:
        return "the source GGUF has no vocabulary to compare the tokenizer with"
    n = len(tokenizer)
    if n > (len(tokens) if isinstance(tokens, list) else span[0]):
        return "the tokenizer has tokens the GGUF does not"
    try:
        live = [str(t) for t in tokenizer.convert_ids_to_tokens(list(range(n)))]
    except Exception as error:
        return f"the tokenizer's vocabulary could not be read ({type(error).__name__})"
    # Byte equality first; the slow path also takes SentencePiece's "\u2581" and a space as equal (Gemma's space runs).
    if tokens is None and _header_strings_match(layout, _TOKENS_KEY, live):
        tokens = live
    elif tokens is None:
        tokens = _header_strings(layout, _TOKENS_KEY, n)
    if live is not tokens and [t.replace("\u2581", " ") for t in live] != [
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
    # llama.cpp adds BOS / EOS from these keys; the header is copied, so the tokenizer must agree with it.
    try:
        adds = _automatic_special_tokens(tokenizer)
    except Exception as error:
        return f"the tokenizer could not be run ({type(error).__name__})"
    for key in ("bos", "eos"):
        source = values.get(f"tokenizer.ggml.add_{key}_token")
        if source is None:
            # Without the key llama.cpp picks a per-vocabulary default, so a tokenizer adding the token falls back.
            if adds[key]:
                return f"the tokenizer adds {key.upper()} and the source GGUF does not say so"
        elif bool(source) != adds[key]:
            # llama.cpp's converter writes add_bos_token for every Gemma 4; its tokenizer leaves BOS to the template.
            if key == "bos" and source and values.get("tokenizer.ggml.model") == "gemma4":
                continue
            return f"the tokenizer's automatic {key.upper()} differs from the source GGUF's"
    merges = values.get(_MERGES_KEY)
    if merges is not None and _bpe_merges(tokenizer) != merges:
        return "the tokenizer's BPE merges differ from the source GGUF's"
    span = None if layout is None else layout.get("arrays", {}).get(_MERGES_KEY)
    if merges is None and span is not None:
        lines = _bpe_merge_lines(tokenizer)
        if lines is None or not _header_merges_match(layout, lines):
            # Gemma 4 merges newlines, which the line format above cannot hold.
            merges = _bpe_merges(tokenizer)
            lines = None if merges is None else [merge.encode("utf-8") for merge in merges]
        if lines is None or not _header_merges_match(layout, lines):
            return "the tokenizer's BPE merges differ from the source GGUF's"
    return None


def _automatic_special_tokens(tokenizer):
    """Whether the tokenizer prepends BOS / appends EOS on its own: {"bos": bool, "eos": bool}."""
    plain = tokenizer("a", add_special_tokens = False)["input_ids"]
    special = tokenizer("a", add_special_tokens = True)["input_ids"]
    longer = len(special) > len(plain)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    return {
        "bos": longer and bos_id is not None and special[0] == bos_id and plain[:1] != special[:1],
        "eos": longer
        and eos_id is not None
        and special[-1] == eos_id
        and plain[-1:] != special[-1:],
    }


def _header_flags(tokenizer, values):
    """Boolean keys to add: an absent add_bos / add_eos key, for a tokenizer that adds neither, is written as false."""
    if tokenizer is None:
        return {}
    missing = [
        key for key in ("bos", "eos") if values.get(f"tokenizer.ggml.add_{key}_token") is None
    ]
    if not missing:
        return {}
    adds = _automatic_special_tokens(getattr(tokenizer, "tokenizer", tokenizer))
    return {f"tokenizer.ggml.add_{key}_token": False for key in missing if not adds[key]}


def _header_strings(
    layout,
    key,
    limit = None,
):
    span = layout.get("arrays", {}).get(key)
    if span is None:
        return None
    count, position = span[0], span[1]
    header = layout["header"]
    out = []
    for _ in range(count if limit is None else min(limit, count)):
        (n,) = struct.unpack_from("<Q", header, position)
        out.append(header[position + 8 : position + 8 + n].decode("utf-8", errors = "replace"))
        position += 8 + n
    return out


def _header_merges(layout):
    return _header_strings(layout, _MERGES_KEY)


def _header_strings_match(layout, key, strings):
    return _header_bytes_match(layout, key, [text.encode("utf-8") for text in strings])


def _header_bytes_match(layout, key, encoded):
    import numpy as np

    span = layout.get("arrays", {}).get(key)
    if span is None or len(encoded) > span[0]:
        return False
    count, start, _, lengths = span
    k = len(encoded)
    if [len(e) for e in encoded] != lengths[:k]:
        return False
    if k == 0:
        return True
    sizes = np.asarray(lengths[:k], dtype = np.int64) + 8
    total = int(sizes.sum())
    region = np.frombuffer(layout["header"], dtype = np.uint8, count = total, offset = start)
    prefixes = np.concatenate(([0], np.cumsum(sizes)[:-1]))[:, None] + np.arange(8)
    keep = np.ones(total, dtype = bool)
    keep[prefixes.ravel()] = False
    return region[keep].tobytes() == b"".join(encoded)


def _header_merges_match(layout, lines):
    return len(lines) == layout["arrays"][_MERGES_KEY][0] and _header_bytes_match(
        layout, _MERGES_KEY, lines
    )


def _bpe_merge_lines(tokenizer):
    import tempfile

    backend = getattr(tokenizer, "backend_tokenizer", None)
    model = getattr(backend, "model", None)
    if model is None or type(model).__name__ != "BPE":
        return None
    shm = "/dev/shm"
    folder = shm if os.path.isdir(shm) and os.access(shm, os.W_OK) else None
    try:
        with tempfile.TemporaryDirectory(dir = folder) as directory:
            model.save(directory)
            with open(os.path.join(directory, "merges.txt"), "rb") as f:
                data = f.read()
    except Exception:
        return None
    lines = data.split(b"\n")
    if lines and lines[0].startswith(b"#version"):
        lines = lines[1:]
    if lines and lines[-1] == b"":
        lines = lines[:-1]
    return lines


def _bpe_merges(tokenizer):
    import json

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    try:
        model = json.loads(backend.to_str()).get("model", {})
    except Exception:
        return None
    if model.get("type") != "BPE":
        return None
    return [m if isinstance(m, str) else " ".join(m) for m in model.get("merges", [])]


def _f32_equal(a, b):
    return struct.pack("<f", float(a)) == struct.pack("<f", float(b))


def _llama3_rope_factors(params, theta, dim):
    """The rope_freqs llama.cpp's converter writes for a llama3 rope configuration."""
    import math

    factor = params.get("factor", 8.0)
    low = params.get("low_freq_factor", 1.0)
    high = params.get("high_freq_factor", 4.0)
    old_context = params.get("original_max_position_embeddings", 8192)
    # On the CPU like the stored rope_freqs they are compared with, whatever the default device.
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype = torch.float32, device = "cpu") / dim))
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
    return torch.tensor(factors, dtype = torch.float32, device = "cpu")


def _read_f32_tensor(layout, info):
    if "shard" in info:
        layout = layout["shards"][info["shard"]]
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
    """Why the context length or RoPE differs from the source GGUF's (the copied header keeps it), or None."""
    values = layout["values"]
    arch = values.get("general.architecture")
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    context = values.get(f"{arch}.context_length")
    live_context = getattr(text, "max_position_embeddings", None)
    if context is not None and live_context is not None and int(context) != int(live_context):
        return "the context length differs from the source GGUF's"
    raw_params = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {}
    raw_params = dict(raw_params) if isinstance(raw_params, dict) else {}
    if not raw_params and hasattr(text, "rope_yarn_original_max_position_embeddings"):
        compress_theta = getattr(text, "compress_rope_theta", None)
        compress_base = values.get(f"{arch}.attention.compress_rope_freq_base")
        if (
            compress_theta is not None
            and compress_base is not None
            and not _f32_equal(compress_theta, compress_base)
        ):
            return "compress_rope_theta differs from the source GGUF's"
        dims, source_dims = getattr(text, "qk_rope_head_dim", None), f"{arch}.rope.dimension_count"
        if source_dims in values and dims != values[source_dims]:
            return "the rotary dimensions differ from the source GGUF's"
        if int(text.rope_yarn_original_max_position_embeddings or 0) > 0:
            raw_params = {
                "rope_type": "yarn",
                "factor": text.rope_yarn_factor,
                "original_max_position_embeddings": text.rope_yarn_original_max_position_embeddings,
                "beta_fast": text.rope_yarn_beta_fast,
                "beta_slow": text.rope_yarn_beta_slow,
            }
    if isinstance(raw_params.get("sliding_attention"), dict):
        if raw_params["sliding_attention"].get("rope_type", "default") != "default":
            return "the source GGUF does not scale the sliding layers' RoPE and the model does"
        swa_theta = raw_params["sliding_attention"].get("rope_theta")
        swa_base = values.get(f"{arch}.rope.freq_base_swa")
        if swa_theta is not None and swa_base is not None and not _f32_equal(swa_theta, swa_base):
            return "sliding rope_theta differs from the source GGUF's"
    params = (
        dict(raw_params["full_attention"])
        if isinstance(raw_params.get("full_attention"), dict)
        else raw_params
    )
    theta = params.get("rope_theta", getattr(text, "rope_theta", None))
    base = values.get(f"{arch}.rope.freq_base")
    if theta is not None and base is not None and not _f32_equal(theta, base):
        return "rope_theta differs from the source GGUF's"
    rope_type = str(params.get("rope_type") or params.get("type") or "default").lower()
    raw_scaling = values.get(f"{arch}.rope.scaling.type")
    if (
        raw_scaling is None
        and arch == "deepseek41"
        and values.get(f"{arch}.rope.scaling.factor") is not None
    ):
        raw_scaling = "yarn"
    scaling = str(raw_scaling or "none").lower()
    if rope_type == "default":
        has_freqs = any(t["name"] == "rope_freqs.weight" for t in layout["tensors"])
        if scaling != "none" or has_freqs:
            return "the source GGUF scales RoPE and the model does not"
        return None
    if rope_type == "proportional":
        if scaling != "none":
            return "the source GGUF scales RoPE and the model does not"
        info = next((t for t in layout["tensors"] if t["name"] == "rope_freqs.weight"), None)
        stored = None if info is None or info["type"] != 0 else _read_f32_tensor(layout, info)
        dim = (
            _cfg_attr(text, "global_head_dim")
            or values.get(f"{arch}.attention.key_length")
            or _cfg_attr(text, "head_dim")
            or _cfg_attr(text, "hidden_size") // _cfg_attr(text, "num_attention_heads")
        )
        factor = float(params.get("partial_rotary_factor", 1.0))
        want = int(int(dim) * factor / 2)
        if (
            stored is not None
            and float(params.get("factor") or 1.0) == 1.0
            and stored.numel() == int(dim) // 2
            and int((stored == 1).sum()) == want
            and bool((stored[:want] == 1).all() and (stored[want:] > 1e20).all())
        ):
            return None
        return "the proportional RoPE factors differ from the source GGUF's"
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
        if rope_type == "yarn":
            # Missing keys mean llama.cpp's defaults, as in the GGUF loader.
            for key, gguf_key, absent in (
                ("attention_factor", "attn_factor", None),
                ("beta_fast", "yarn_beta_fast", 32.0),
                ("beta_slow", "yarn_beta_slow", 1.0),
                ("truncate", "yarn_truncate", None),
            ):
                live = params.get(key)
                source = values.get(f"{arch}.rope.scaling.{gguf_key}", absent)
                if live is not None and (source is None or not _f32_equal(live, source)):
                    return f"the yarn {key} differs from the source GGUF's"
        return None
    if rope_type == "llama3" and theta is not None:
        info = next((t for t in layout["tensors"] if t["name"] == "rope_freqs.weight"), None)
        dim = _cfg_attr(text, "head_dim") or (
            _cfg_attr(text, "hidden_size") // _cfg_attr(text, "num_attention_heads")
        )
        stored = None if info is None or info["type"] != 0 else _read_f32_tensor(layout, info)
        expected = _llama3_rope_factors(params, float(theta), int(dim))
        if stored is not None and stored.shape == expected.shape and torch.equal(stored, expected):
            return None
        return "the llama3 RoPE factors differ from the source GGUF's"
    return f"{rope_type} RoPE is not checked against the source GGUF"


def _conversion_ops_by_tensor(header, config):
    if config is None:
        return {}, {}
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    from .gguf_packed import _arch_mapping

    mapping = _arch_mapping(header, config)
    if mapping is None:
        return {}, {}
    mapping = copy.deepcopy(mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    by_pattern = {
        pattern: converter for converter in converters for pattern in converter.source_patterns
    }
    names, convs = {}, {}
    for info in header.tensors:
        param, pattern = rename_source_key(info.name, renamings, converters)
        names[info.name] = param
        convs[info.name] = (by_pattern.get(pattern), pattern)
    return names, convs


def _expert_lora_b_layout(layer, adapter):
    try:
        from unsloth_zoo.temporary_patches.moe_utils import moe_lora_b_layout_for_wrapper
        return moe_lora_b_layout_for_wrapper(layer, adapter)
    except Exception:
        return None  # a guess would merge the wrong weights; None sends the caller to 16-bit


def _expert_lora_factors(
    layer,
    packed,
    adapters,
    experts,
    rows_total,
    cols,
    row_slice = None,
):
    out = []
    for adapter in adapters:
        A_raw = layer.lora_A[adapter].weight.detach()
        B_raw = layer.lora_B[adapter].weight.detach()
        if A_raw.dim() != 2 or B_raw.dim() != 2:
            return None, f"unexpected {A_raw.dim()}D / {B_raw.dim()}D expert LoRA factors"
        total_rank, dim_A = int(A_raw.shape[0]), int(A_raw.shape[1])
        dim_B, total_rank_B = int(B_raw.shape[0]), int(B_raw.shape[1])
        if total_rank != total_rank_B or total_rank <= 0 or total_rank % experts != 0:
            return (
                None,
                f"expert LoRA rank {total_rank} / {total_rank_B} is not divisible by {experts}",
            )
        rank = total_rank // experts
        A = A_raw.reshape(experts, rank, dim_A)
        layout = _expert_lora_b_layout(layer, adapter)
        if layout == "grouped_by_expert":
            B = B_raw.reshape(dim_B, experts, rank).permute(1, 0, 2)
        elif layout == "rank_major":
            B = B_raw.reshape(dim_B, rank, experts).permute(2, 0, 1)
        else:
            return None, f"unknown expert lora_B layout {layout!r}"
        got = (dim_B, dim_A)
        if rows_total == cols:
            oriented = bool(getattr(layer, "_did_swap_in_out_features", False)) != bool(
                packed.packed_transposed
            )
        else:
            oriented = got == (rows_total, cols)
        if oriented and got == (rows_total, cols):
            pass
        elif not oriented and got == (cols, rows_total):
            A, B = B.transpose(1, 2), A.transpose(1, 2)
        else:
            return (
                None,
                f"expert LoRA factors {tuple(A_raw.shape)} / {tuple(B_raw.shape)} do not fit ({experts}, {rows_total}, {cols})",
            )
        if row_slice is not None:
            B = B[:, row_slice, :]
        out.append((A, B, float(layer.scaling[adapter])))
    return out, None


def _has_weight_scale(stem, infos, parameter_scales):
    """A `.scale` that is a parameter of the model (Gemma 4's router) is copied as it is and does not count."""
    if f"{stem}.input_scale" in infos:
        return True
    name = f"{stem}.scale"
    return name in infos and not (parameter_scales and parameter_scales.search(name))


def plan_stream_merge(
    model,
    tokenizer,
    quantization_method,
    imatrix_file = None,
    first_conversion = None,
):
    if not stream_merge_enabled():
        return None, f"{STREAM_MERGE_ENV}=0"
    try:
        from peft import PeftModel
    except Exception:
        return None, "peft is not installed"
    if not isinstance(model, PeftModel):
        return None, "not a PEFT model"
    from .gguf_packed import (
        _FSDP2_PRELOAD,
        UnslothGGUFLinear,
        _arch_parameter_scales,
        _gguf_row_order,
        _merge_densified_bases,
        _merge_densified_expert_params,
        _type_halves,
        gguf_split_paths,
        is_gguf_packed_model,
    )
    from .gguf_requant import REQUANT_TYPES
    from .grouped_linear_lora import is_grouped_linear

    if not is_gguf_packed_model(model):
        return None, "not a packed GGUF model"
    if imatrix_file is not None and imatrix_file is not False:
        return None, "an imatrix requantizes every tensor"
    if first_conversion is not None:
        return None, "first_conversion asks for a 16-bit intermediate"
    path, reason = _source_gguf_path(model)
    if path is None:
        return None, reason
    try:
        layout = _read_source_layout(gguf_split_paths(path))
    except StreamMergeFallback as error:
        return None, str(error)
    values = layout["values"]
    methods = _normalized_methods(quantization_method)
    if len(methods) != 1:
        return None, "several quantizations requested"
    method = methods[0]
    file_type = values.get("general.file_type")
    if _METHOD_FTYPE.get(method) is None or file_type != _METHOD_FTYPE[method]:
        reason = f"{method} differs from the source's file type"
        same = _FTYPE_METHOD.get(file_type)
        if same is not None:
            reason += (
                f'; quantization_method = "{same}" would merge into a copy of the source instead'
            )
        return None, reason
    base = model.get_base_model()
    if _merge_densified_bases(base) or _merge_densified_expert_params(base):
        return None, "densified packed layers"
    for config in model.peft_config.values():
        if getattr(config, "modules_to_save", None) or getattr(
            config, "trainable_token_indices", None
        ):
            return None, "modules_to_save / trainable tokens"
        if getattr(config, "use_dora", False) or getattr(config, "lora_bias", False):
            return None, "DoRA / LoRA bias"
        # bias = "all" / "lora_only" trains base biases, which the copied GGUF would not carry.
        if str(getattr(config, "bias", "none") or "none") != "none":
            return None, f"bias = {config.bias!r} trains the base biases"
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and "lora_" not in name:
            return None, f"trainable non-LoRA parameter {name}"
    for module in model.modules():
        if getattr(module, "_unsloth_initial_lora", None):
            return None, "LoRA relative to a rewritten base"
    infos = {info["name"]: info for info in layout["tensors"]}
    # Qwen4's loader exposes two packed linears over consecutive rows of one GGUF tensor.
    pairs = {}
    if values.get("general.architecture") == "qwen4exp":
        from .gguf_packed import _FUSED_ROW_SPLITS, _block_leaf
        identity = getattr(base, "_unsloth_gguf_base", None) or {}
        for source, rows in identity.get("fused", {}).items():
            index, leaf = _block_leaf(source)
            if leaf != "attn_qkv_gate.weight" or source not in infos:
                continue
            info = infos[source]
            stem = source.removesuffix(".weight")
            if f"{stem}.scale" in infos or f"{stem}.input_scale" in infos:
                continue
            if len(rows) != 2 or min(rows) <= 0 or info["ne"][1:] != [sum(rows)]:
                continue
            halves = tuple(f"blk.{index}.{key}" for key in _FUSED_ROW_SPLITS[leaf][:2])
            if any(key in infos for key in halves):
                return None, f"{source} overlaps an unfused tensor"
            for key, count in zip(halves, rows):
                infos[key] = dict(info, name = key, ne = [info["ne"][0], count])
            pairs[source] = halves
    header = type("H", (), {})()
    header.architecture = values.get("general.architecture")
    header.tensors = [type("T", (), {"name": name})() for name in infos]
    names, conv_of = _conversion_ops_by_tensor(header, base.config)
    parameter_scales = _arch_parameter_scales(header.architecture)
    by_param = {}
    for gguf_name, param_name in names.items():
        by_param.setdefault(param_name, []).append(gguf_name)
    embedding = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None
    recorded_dense = base.__dict__.get("_unsloth_gguf_dense_fingerprints") or {}
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except Exception:
        ParamWrapper = ()
    targets = []
    for name, layer in _lora_layers(model):
        base_layer = layer.get_base_layer()
        is_expert_wrapper = (
            isinstance(layer, ParamWrapper) or type(layer).__name__ == "ParamWrapper"
        )
        is_packed_linear = not is_expert_wrapper and isinstance(base_layer, UnslothGGUFLinear)
        is_dense_linear = (
            not is_expert_wrapper
            and not is_packed_linear
            and (type(base_layer) is torch.nn.Linear or is_grouped_linear(base_layer))
            and f"{name}.weight" in recorded_dense
        )
        if not (is_expert_wrapper or is_packed_linear or is_dense_linear):
            return None, f"{name} is not a packed GGUF Linear"
        if getattr(layer, "merged", False) or getattr(layer, "merged_adapters", None):
            return None, f"{name} is already merged"
        if getattr(layer, "fan_in_fan_out", False):
            return None, f"{name} is fan_in_fan_out"
        adapters = [a for a in layer.active_adapters if a in layer.lora_A]
        if any(
            layer.use_dora.get(a)
            or a in getattr(layer, "lora_variant", ())
            or getattr(layer, "lora_bias", {}).get(a)
            for a in adapters
        ):
            return None, f"{name} uses DoRA, another LoRA variant or LoRA bias"
        if not adapters:
            continue
        if is_expert_wrapper:
            owner_name = name.replace(".base_layer", "")
            param_name = getattr(layer, "parameter_name", None)
            param_key = f"{owner_name}.{param_name}" if param_name else owner_name
            packed = base_layer._parameters.get(param_name) if param_name else None
            if getattr(packed, "packed_format", None) != "gguf":
                return None, f"{param_key} is not a packed GGUF expert stack"
            if hasattr(packed, _FSDP2_PRELOAD) or any("preload" in k for k in packed.__dict__):
                return None, f"{param_key} is sharded across ranks"
            if packed.packed_scales.numel():
                return None, f"{param_key} carries a weight scale"
            experts, rows_total, cols = packed.packed_dims()
            if experts <= 0 or int(getattr(layer, "num_experts", experts)) != experts:
                return None, f"{param_key} expert count differs from {owner_name}"
            factors, factor_reason = _expert_lora_factors(
                layer, packed, adapters, experts, rows_total, cols
            )
            if factors is None:
                return None, f"{param_key}: {factor_reason}"
            candidates = by_param.get(param_key, [])
            halves = _type_halves(packed.ggml_type)
            if len(candidates) == 1 and halves is None:
                converter, _ = conv_of.get(candidates[0], (None, None))
                if getattr(converter, "operations", ()):
                    return None, f"{candidates[0]} uses a conversion op"
                slices = [(candidates[0], packed.ggml_type, rows_total, (0, rows_total))]
            elif len(candidates) == 2 and rows_total % 2 == 0:
                from transformers.integrations.gguf.gguf_conversion_mapping import ConcatenateRows

                (c0, p0), (c1, p1) = (
                    conv_of.get(candidates[0], (None, None)),
                    conv_of.get(candidates[1], (None, None)),
                )
                if (
                    c0 is None
                    or c0 is not c1
                    or p0 == p1
                    or len(c0.source_patterns) != 2
                    or [type(op) for op in c0.operations] != [ConcatenateRows]
                    or c0.operations[0].dim != 1
                ):
                    return None, f"{param_key} GGUF sources are not row-concatenated"
                ordered = (
                    [candidates[0], candidates[1]]
                    if list(c0.source_patterns).index(p0) == 0
                    else [candidates[1], candidates[0]]
                )
                half = rows_total // 2
                types = halves if halves is not None else (packed.ggml_type, packed.ggml_type)
                slices = [(ordered[i], types[i], half, (i * half, (i + 1) * half)) for i in (0, 1)]
            else:
                return None, f"{param_key} maps to {len(candidates)} GGUF tensors"
            for gguf_name, expected_type, rows_per_exp, expert_slice in slices:
                info = infos[gguf_name]
                stem = (
                    info["name"][: -len(".weight")]
                    if info["name"].endswith(".weight")
                    else info["name"]
                )
                if _has_weight_scale(stem, infos, parameter_scales):
                    return None, f"{info['name']} carries a weight scale"
                if info["type"] != expected_type or info["type"] not in REQUANT_TYPES:
                    return None, f"{info['name']} type {info['type']} cannot be requantized here"
                expected_ne = [[cols, rows_per_exp, experts]] + (
                    [[cols, rows_per_exp]] if experts == 1 else []
                )
                if [int(d) for d in info["ne"]] not in expected_ne:
                    return None, f"{info['name']} shape differs from {param_key}"
                targets.append((dict(info, expert_slice = expert_slice), owner_name, layer, adapters))
            continue
        candidates = by_param.get(f"{name}.weight", [])
        if len(candidates) != 1:
            return None, f"{name} maps to {len(candidates)} GGUF tensors"
        info = infos[candidates[0]]
        stem = info["name"][: -len(".weight")] if info["name"].endswith(".weight") else info["name"]
        if _has_weight_scale(stem, infos, parameter_scales):
            return None, f"{info['name']} carries a weight scale"
        if is_dense_linear:
            if embedding is not None and base_layer.weight is getattr(embedding, "weight", None):
                return None, f"{name} shares the input embedding"
            converter, _ = conv_of.get(candidates[0], (None, None))
            if getattr(converter, "operations", ()):
                return None, f"{candidates[0]} uses a conversion op"
            if info["name"].endswith(_ROTARY_TENSORS):
                return None, f"{info['name']} is a decoded rotary tensor"
            if info["type"] not in REQUANT_TYPES:
                return None, f"{info['name']} type {info['type']} cannot be requantized here"
            ne = [int(d) for d in info["ne"]]
            valid_2d = ne == [base_layer.in_features, base_layer.out_features]
            valid_grouped_3d = (
                is_grouped_linear(base_layer)
                and len(ne) == 3
                and ne[0] == base_layer.in_features
                and ne[2] == base_layer.n_groups
                and ne[1] * ne[2] == base_layer.out_features
            )
            if not (valid_2d or valid_grouped_3d):
                return None, f"{info['name']} shape differs from {name}"
            targets.append((dict(info, dense_linear = True), name, layer, adapters))
            continue
        if info["type"] != base_layer.ggml_type or info["type"] not in REQUANT_TYPES:
            return None, f"{info['name']} type {info['type']} cannot be requantized here"
        if [int(d) for d in info["ne"]] != [base_layer.in_features, base_layer.out_features]:
            return None, f"{info['name']} shape differs from {name}"
        if not info["name"].endswith(_ROTARY_TENSORS):
            # Linear attention's qkv rows: the write compares loaded blocks with the file in this order.
            order = _gguf_row_order(header, base.config, info["name"], base_layer.out_features)
            if order is not None:
                info = dict(info, model_rows = torch.argsort(order))
        targets.append((info, name, layer, adapters))
    if not targets:
        return None, "no LoRA layer to merge"
    if len({info["name"] for info, *_ in targets}) != len(targets):
        return None, "two LoRA layers share one GGUF tensor"
    if pairs:
        by_name = {t[0]["name"]: t for t in targets}
        for source, (first, second) in pairs.items():
            if first not in by_name and second not in by_name:
                continue
            if first not in by_name or second not in by_name:
                return None, f"only one half of {source} is adapted"
            parts = (by_name.pop(first), by_name.pop(second))
            info = dict(infos[source], parts = parts)
            if sum(_tensor_nbytes(t[0]) for t in parts) != _tensor_nbytes(info):
                return None, f"{source} is not split on block boundaries"
            by_name[source] = (info, *parts[0][1:])
        targets = list(by_name.values())
    embed = infos.get("token_embd.weight")
    if embed is not None and embedding is not None and getattr(embedding, "num_embeddings", None):
        if int(embed["ne"][-1]) != int(embedding.num_embeddings):
            return None, "the embedding was resized"
    if tokenizer is not None and embed is not None and len(tokenizer) > int(embed["ne"][-1]):
        return None, "the tokenizer has tokens the GGUF does not"
    header_flags = {}
    if tokenizer is not None:
        reason = _tokenizer_mismatch(tokenizer, values, layout)
        if reason is not None:
            return None, reason
        header_flags = _header_flags(tokenizer, values)
    reason = _rope_mismatch(base.config, layout)
    if reason is not None:
        return None, reason
    edited = _dense_edit(base)
    if edited is not None:
        return None, f"{edited} changed since the load (the GGUF copy would drop the edit)"
    wide = _widen_targets(layout, targets)
    if wide is not None:
        layout, targets, added = wide
    return {
        "layout": layout,
        "method": method,
        "added_bytes": None if wide is None else added,
        "targets": sorted(targets, key = lambda t: t[0]["offset"]),
        "config": base.config,
        "base": base,
        "header_flags": header_flags,
        "source_identity": base.__dict__.get("_unsloth_gguf_source_identity"),
        "shard_identities": [
            recorded for _, recorded in base.__dict__.get("_unsloth_gguf_shard_identities") or ()
        ],
    }, None


_COPY_CHUNK = 64 << 20


def _copy_range(src, dst, offset, count):
    src.seek(offset)
    remaining = count
    copy_file_range = getattr(os, "copy_file_range", None)
    if remaining and copy_file_range is not None:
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
        # copy_file_range leaves file positions alone; sync them to where it stopped.
        dst.seek(out_position)
        src.seek(offset)
    if not remaining:
        return
    # Reuse one buffer: a fresh read() per chunk would briefly hold two chunks in memory.
    buffer = memoryview(bytearray(min(remaining, _COPY_CHUNK)))
    while remaining:
        done = src.readinto(buffer[:remaining])
        if not done:
            raise StreamMergeFallback("the source GGUF ended early")
        dst.write(buffer[:done])
        remaining -= done


# Devices whose matmul runs in float64 (MPS has no float64; some XPUs emulate it slowly).
_FLOAT64_DELTA_DEVICES = ("cpu", "cuda")


# Minimum float64 budget (elements, 4 MiB) for an adapter's blocks: max(full tile elements, this), else float32.
_FLOAT64_DELTA_FLOOR = 1 << 19


def _delta_dtype(device):
    return torch.float64 if torch.device(device).type in _FLOAT64_DELTA_DEVICES else torch.float32


def _lora_delta(
    layer,
    adapters,
    device,
    rows = None,
    cols = None,
):
    """Float64 terms: a float32 matmul rounds differently by shape, so a few rows would not match the whole matrix."""
    dtype = _delta_dtype(device)
    delta = None
    for adapter in adapters:
        A = layer.lora_A[adapter].weight.detach()
        if cols is not None:
            A = A[:, cols]
        A = A.to(device = device, dtype = dtype)
        B = layer.lora_B[adapter].weight.detach()
        if rows is not None:
            B = B[rows]
        B = B.to(device = device, dtype = dtype)
        term = (B @ A).mul_(float(layer.scaling[adapter])).to(torch.float32)
        delta = term if delta is None else delta.add_(term)
        del term
    return delta


def _add_lora_delta(
    weight,
    layer,
    adapters,
    device,
    rows,
    tile_rows = None,
    columns = None,
):
    """Adds the LoRA delta in float64; an adapter whose blocks outgrow `tile_rows` (the full tile) uses float32."""
    n, cols = weight.shape
    budget = max((tile_rows or n) * cols, _FLOAT64_DELTA_FLOOR)
    # Several adapters sum their float32 terms first, so `weight` sees one addition, as with `_lora_delta`.
    total = weight if len(adapters) <= 1 else torch.empty_like(weight)
    for index, adapter in enumerate(adapters):
        B = layer.lora_B[adapter].weight.detach()[rows].to(device = device)
        A = layer.lora_A[adapter].weight.detach().to(device = device)
        if columns is not None:
            A = A.index_select(1, columns)
        scaling = float(layer.scaling[adapter])
        col_block = min(cols, max(256, n * cols // (16 * max(1, int(A.shape[0])))))
        row_block = max(1, min(n, (n * cols // 8) // col_block))
        rank = int(A.shape[0])
        dtype = _delta_dtype(device)
        full = tile_rows or n
        full_col = min(cols, max(256, full * cols // (16 * max(1, rank))))
        full_row = max(1, min(full, (full * cols // 8) // full_col))
        if rank * full_col + full_row * (rank + full_col) > budget:
            dtype = torch.float32
        for col in range(0, cols, col_block):
            col_part = slice(col, min(col + col_block, cols))
            A_part = A[:, col_part].to(dtype)
            for start in range(0, n, row_block):
                stop = min(start + row_block, n)
                term = (B[start:stop].to(dtype) @ A_part).mul_(scaling)
                if total is weight or index:
                    total[start:stop, col_part] += term.to(torch.float32)
                else:
                    total[start:stop, col_part] = term
                del term
            del A_part
        del A, B
    if total is not weight:
        weight += total


def _float32_math(device):
    """No autocast: under the caller's bf16 / fp16 autocast `B @ A` would run in 16 bits (no_grad keeps autocast)."""
    try:
        return torch.autocast(device_type = device.type, enabled = False)
    except (RuntimeError, ValueError):
        return contextlib.nullcontext()


_MERGE_CHUNK_ELEMENTS = 1 << 24
# Block types keep scales and minimums in float16, so its maximum bounds |weight|; 30 is bfloat16.
_FP16_MAX = 65504.0
_ENCODABLE_MAGNITUDE = {0: math.inf, 30: 3.3895313892515355e38}


_ROTARY_TENSORS = ("attn_q.weight", "attn_k.weight")


def _row_candidates(rows, config, info, device):
    if info.get("model_rows") is not None:
        return [info["model_rows"].to(device)]
    name = info["name"]
    candidates = []
    seen = []
    # llama.cpp's converters reorder only the query and key rows; every other tensor is stored in model order.
    rotary = name.endswith(_ROTARY_TENSORS)
    for candidate in _llama_row_orders(rows, config) if rotary else [None]:
        key = None if candidate is None else candidate.tolist()
        if key == list(range(rows)):
            key = None
        if key in seen:
            continue
        seen.append(key)
        candidates.append(None if key is None else candidate.to(device))
    return candidates


def _eliminate_row_orders(candidates, tiles, packed, name):
    """The one candidate matching every tile, else fallback; repeated rows (e.g. all zeros) can match several."""
    alive = list(candidates)
    for start, source in tiles:
        stop = start + source.shape[0]
        alive = [
            candidate
            for candidate in alive
            if torch.equal(
                packed[start:stop] if candidate is None else packed[candidate[start:stop]], source
            )
        ]
        if not alive:
            break
    if not alive:
        raise StreamMergeFallback(f"{name}: the loaded blocks are not the source tensor's rows")
    if len(alive) > 1:
        raise StreamMergeFallback(f"{name}: the loaded blocks match several row orders")
    return alive[0]


def _row_order(packed, source, rows, config, name):
    if packed.shape != source.shape:
        raise StreamMergeFallback(f"{name}: the loaded blocks are not the source tensor's shape")
    candidates = _row_candidates(rows, config, {"name": name}, packed.device)
    return _eliminate_row_orders(candidates, [(0, source.to(packed.device))], packed, name)


# Rows that show whether a tensor's LoRA survives round to nearest, as in unsloth_zoo's 16-bit merge.
_SAMPLE_ROWS = 256


def _may_round_away(info):
    from .lora_rounding import GGUF_16BIT_TYPES, GGUF_CODE_TYPES, keep_lora_enabled

    ggml_type = info["type"]
    on_grid = ggml_type in GGUF_CODE_TYPES or ggml_type in GGUF_16BIT_TYPES
    return on_grid and _out_type(info) == ggml_type and keep_lora_enabled()


def _rounds_by_chance(
    packed,
    info,
    layer,
    adapters,
    columns = None,
):
    """A base in its own type sits on the grid, so round to nearest would drop a LoRA below half a step."""
    from . import lora_rounding

    ggml_type = info["type"]
    if not _may_round_away(info):
        return False
    device, rows = packed.device, packed.shape[0]
    index = torch.arange(0, rows, max(1, rows // _SAMPLE_ROWS), device = device)
    with _float32_math(device):
        delta = _lora_delta(
            layer, adapters, device, index.to(layer.lora_B[adapters[0]].weight.device)
        )
        if columns is not None:
            delta = delta.index_select(1, columns)
        return not lora_rounding.nearest_keeps_gguf(packed[index], ggml_type, delta)


def _merged_rows(packed, info, add_delta, first_row, cols, by_chance):
    from .gguf_packed import _effective_weight
    from .gguf_requant import quantize_rows
    from .lora_rounding import GGUF_16BIT_TYPES, chance_16bit, merge_gguf_rows

    shape, ggml_type = (packed.shape[0], cols), info["type"]
    dtype = GGUF_16BIT_TYPES.get(ggml_type)
    if by_chance and dtype is None:
        delta = torch.zeros(shape, dtype = torch.float32, device = packed.device)
        add_delta(delta)
        _check_encodable(delta, info)
        return merge_gguf_rows(packed, ggml_type, delta, info["name"], first_row)
    weight = _effective_weight(packed, ggml_type, shape, torch.float32, None)
    add_delta(weight)
    _check_encodable(weight, info)
    if by_chance:
        return chance_16bit(weight, dtype, info["name"], first_row).view(torch.uint8)
    return quantize_rows(weight, _out_type(info))


def _write_rotary_tensor(
    dst,
    src,
    info,
    layer,
    adapters,
    config,
    resident = None,
    owner = None,
):
    from .gguf_packed import _resident_packed

    if resident is not None:
        resident.hold(owner)
    base_layer = layer.get_base_layer()
    packed = _resident_packed(base_layer)
    device = packed.device
    nbytes = _tensor_nbytes(info)
    rows = int(info["ne"][1])
    cols = int(info["ne"][0])
    row_bytes = nbytes // rows
    if row_bytes * rows != nbytes or tuple(packed.shape) != (rows, row_bytes):
        raise StreamMergeFallback(
            f"{info['name']}: the loaded blocks are not the source tensor's shape"
        )
    out_type = _out_type(info)
    out_nbytes = _tensor_nbytes(info, out_type)
    out_row_bytes = out_nbytes // rows
    step = max(1, _MERGE_CHUNK_ELEMENTS // cols)
    buffer = bytearray(min(step, rows) * row_bytes)

    def file_tiles():
        src.seek(info["offset"])
        for start in range(0, rows, step):
            n = min(step, rows - start)
            view = memoryview(buffer)[: n * row_bytes]
            if src.readinto(view) != len(view):
                raise StreamMergeFallback(f"{info['name']} is cut short in the source GGUF")
            yield start, torch.frombuffer(view, dtype = torch.uint8).reshape(n, row_bytes).to(device)

    candidates = _row_candidates(rows, config, info, device)
    order = _eliminate_row_orders(candidates, file_tiles(), packed, info["name"])
    del candidates, buffer
    inverse = None
    if order is not None:
        order = order.cpu()
        inverse = torch.empty_like(order)
        # Named devices: under torch.set_default_device("cuda") a bare factory call lands on the card.
        inverse[order] = torch.arange(rows, dtype = order.dtype, device = order.device)
        del order
    base = dst.tell()
    by_chance = _rounds_by_chance(packed, info, layer, adapters)
    with _float32_math(device):
        for start in range(0, rows, step):
            part = slice(start, min(start + step, rows))
            n = part.stop - part.start
            add = partial(
                _add_lora_delta,
                layer = layer,
                adapters = adapters,
                device = device,
                rows = part,
                tile_rows = min(step, rows),
            )
            blocks = _merged_rows(packed[part], info, add, start, cols, by_chance)
            if tuple(blocks.shape) != (n, out_row_bytes):
                raise StreamMergeFallback(f"{info['name']} requantized to a different size")
            blocks = blocks.cpu()
            if inverse is None:
                dst.write(blocks.numpy())
                continue
            targets, by_target = torch.sort(inverse[part])
            blocks = blocks[by_target].numpy()
            breaks = (torch.nonzero(targets[1:] - targets[:-1] != 1).flatten() + 1).tolist()
            for first, last in zip([0] + breaks, breaks + [n]):
                dst.seek(base + int(targets[first]) * out_row_bytes)
                dst.write(blocks[first:last])
            del blocks
    dst.seek(base + out_nbytes)
    return out_nbytes


def _check_encodable(weight, info):
    low, high = torch.aminmax(weight)
    magnitude = max(-float(low), float(high))
    if not math.isfinite(magnitude):
        raise StreamMergeFallback(f"{info['name']}: the merged weight is not finite")
    if magnitude > _ENCODABLE_MAGNITUDE.get(_out_type(info), _FP16_MAX):
        raise StreamMergeFallback(
            f"{info['name']}: the merged weight ({magnitude:.3g}) overflows its GGUF type's scales"
        )


def _expert_rounds_by_chance(codes, row_lo, rows_per_exp, row_bytes, info, factors, device):
    from . import lora_rounding

    ggml_type = info["type"]
    if not _may_round_away(info):
        return False
    total_rows = int(codes.shape[0]) * rows_per_exp
    index = torch.arange(0, total_rows, max(1, total_rows // _SAMPLE_ROWS), device = device)
    exp_idx = torch.div(index, rows_per_exp, rounding_mode = "floor")
    local_row = index - exp_idx * rows_per_exp
    sample_packed = codes[exp_idx, row_lo + local_row, :row_bytes]
    dtype = _delta_dtype(device)
    with _float32_math(device):
        delta = None
        for A, B, scale in factors:
            # Each sampled row needs its expert's whole A.
            batch = max(1, _MERGE_CHUNK_ELEMENTS // A[0].numel())
            term = []
            for e, r in zip(exp_idx.to(B.device).split(batch), local_row.to(B.device).split(batch)):
                b_s = B[e, r, :].to(device = device, dtype = dtype).unsqueeze(1)
                a_s = A[e, :, :].to(device = device, dtype = dtype)
                term.append(torch.bmm(b_s, a_s).squeeze(1).mul_(scale).to(torch.float32))
                del b_s, a_s
            term = torch.cat(term)
            delta = term if delta is None else delta.add_(term)
            del term
        return not lora_rounding.nearest_keeps_gguf(sample_packed, ggml_type, delta)


def _add_expert_lora_delta(weight, factors, device, start, rows_per_exp, tile_rows):
    done, n = 0, weight.shape[0]
    while done < n:
        expert, row = divmod(start + done, rows_per_exp)
        count = min(rows_per_exp - row, n - done)
        one = SimpleNamespace(
            lora_A = [SimpleNamespace(weight = A[expert]) for A, _, _ in factors],
            lora_B = [SimpleNamespace(weight = B[expert]) for _, B, _ in factors],
            scaling = [scale for _, _, scale in factors],
        )
        part, rows = weight[done : done + count], slice(row, row + count)
        _add_lora_delta(part, one, range(len(factors)), device, rows, tile_rows)
        done += count


def _write_merged_expert_tensor(
    dst,
    src,
    info,
    layer,
    adapters,
    resident = None,
    owner = None,
):
    if resident is not None:
        resident.hold(owner)
    experts_module = layer.get_base_layer()
    packed = experts_module._parameters.get(getattr(layer, "parameter_name", None))
    if getattr(packed, "packed_format", None) != "gguf":
        raise StreamMergeFallback(f"{info['name']}: expert stack is not packed GGUF")
    experts, rows_total, cols = packed.packed_dims()
    codes = packed.as_subclass(torch.Tensor)
    row_lo, row_hi = info["expert_slice"]
    rows_per_exp = row_hi - row_lo
    total_rows = experts * rows_per_exp
    nbytes = _tensor_nbytes(info)
    row_bytes = nbytes // total_rows
    if (
        row_bytes * total_rows != nbytes
        or codes.dim() != 3
        or tuple(codes.shape[:2]) != (experts, rows_total)
        or codes.shape[2] < row_bytes
        or int(info["ne"][0]) != cols
        or int(info["ne"][1]) != rows_per_exp
    ):
        raise StreamMergeFallback(
            f"{info['name']}: the loaded expert blocks are not the source tensor's shape"
        )
    factors, factor_reason = _expert_lora_factors(
        layer,
        packed,
        adapters,
        experts,
        rows_total,
        cols,
        row_slice = slice(row_lo, row_hi),
    )
    if factors is None:
        raise StreamMergeFallback(f"{info['name']}: {factor_reason}")
    device = codes.device
    out_nbytes = _tensor_nbytes(info, _out_type(info))
    step = max(1, _MERGE_CHUNK_ELEMENTS // cols)
    buffer = bytearray(min(step, total_rows) * row_bytes)
    src.seek(info["offset"])
    by_chance = _expert_rounds_by_chance(
        codes, row_lo, rows_per_exp, row_bytes, info, factors, device
    )
    contiguous_all = row_lo == 0 and row_hi == rows_total and codes.shape[2] == row_bytes
    with _float32_math(device):
        for start in range(0, total_rows, step):
            stop = min(start + step, total_rows)
            n = stop - start
            view = memoryview(buffer)[: n * row_bytes]
            if src.readinto(view) != len(view):
                raise StreamMergeFallback(f"{info['name']} is cut short in the source GGUF")
            source = torch.frombuffer(view, dtype = torch.uint8).reshape(n, row_bytes)
            if contiguous_all:
                packed_chunk = codes.reshape(total_rows, row_bytes)[start:stop]
            else:
                e0, r0 = divmod(start, rows_per_exp)
                e1, _ = divmod(stop - 1, rows_per_exp)
                packed_chunk = (
                    codes[e0 : e1 + 1, row_lo:row_hi, :row_bytes]
                    .contiguous()
                    .reshape(-1, row_bytes)[r0 : r0 + n]
                )
            same = torch.equal(packed_chunk, source.to(device))
            del source
            if not same:
                raise StreamMergeFallback(
                    f"{info['name']}: the loaded blocks are not the source tensor's rows"
                )
            add = partial(
                _add_expert_lora_delta,
                factors = factors,
                device = device,
                start = start,
                rows_per_exp = rows_per_exp,
                tile_rows = min(step, total_rows),
            )
            blocks = _merged_rows(packed_chunk, info, add, start, cols, by_chance)
            if tuple(blocks.shape) != (n, out_nbytes // total_rows):
                raise StreamMergeFallback(f"{info['name']} requantized to a different size")
            dst.write(blocks.cpu().numpy())
            del blocks, packed_chunk
    return out_nbytes


def _write_merged_dense_linear_tensor(
    dst,
    src,
    info,
    layer,
    adapters,
    resident = None,
    owner = None,
):
    from . import lora_rounding

    if resident is not None:
        resident.hold(owner)
    base_layer = layer.get_base_layer()
    device = base_layer.weight.device
    nbytes = _tensor_nbytes(info)
    cols = int(info["ne"][0])
    rows = 1
    for dim in info["ne"][1:]:
        rows *= int(dim)
    row_bytes = nbytes // rows
    if row_bytes * rows != nbytes or (rows, cols) != (
        base_layer.out_features,
        base_layer.in_features,
    ):
        raise StreamMergeFallback(f"{info['name']}: the source tensor's shape differs from {owner}")
    out_nbytes = _tensor_nbytes(info, _out_type(info))
    by_chance = False
    if _may_round_away(info):
        stride = max(1, rows // _SAMPLE_ROWS)
        sample_indices = list(range(0, rows, stride))
        sample_buf = bytearray(len(sample_indices) * row_bytes)
        for pos, row_idx in enumerate(sample_indices):
            src.seek(info["offset"] + row_idx * row_bytes)
            part_view = memoryview(sample_buf)[pos * row_bytes : (pos + 1) * row_bytes]
            if src.readinto(part_view) != row_bytes:
                raise StreamMergeFallback(f"{info['name']} is cut short in the source GGUF")
        sample_packed = (
            torch.frombuffer(sample_buf, dtype = torch.uint8)
            .reshape(len(sample_indices), row_bytes)
            .to(device)
        )
        index = torch.tensor(
            sample_indices, dtype = torch.long, device = layer.lora_B[adapters[0]].weight.device
        )
        with _float32_math(device):
            delta = _lora_delta(layer, adapters, device, index)
            by_chance = not lora_rounding.nearest_keeps_gguf(sample_packed, info["type"], delta)
        del sample_packed, sample_buf
    step = max(1, _MERGE_CHUNK_ELEMENTS // cols)
    buffer = bytearray(min(step, rows) * row_bytes)
    src.seek(info["offset"])
    with _float32_math(device):
        for start in range(0, rows, step):
            part = slice(start, min(start + step, rows))
            n = part.stop - part.start
            view = memoryview(buffer)[: n * row_bytes]
            if src.readinto(view) != len(view):
                raise StreamMergeFallback(f"{info['name']} is cut short in the source GGUF")
            source = (
                torch.frombuffer(view, dtype = torch.uint8)
                .reshape(n, row_bytes)
                .to(device, copy = True)
            )
            add = partial(
                _add_lora_delta,
                layer = layer,
                adapters = adapters,
                device = device,
                rows = part,
                tile_rows = min(step, rows),
            )
            blocks = _merged_rows(source, info, add, start, cols, by_chance)
            if tuple(blocks.shape) != (n, out_nbytes // rows):
                raise StreamMergeFallback(f"{info['name']} requantized to a different size")
            dst.write(blocks.cpu().numpy())
            del blocks, source
    return out_nbytes


def _write_merged_tensor(
    dst,
    src,
    info,
    layer,
    adapters,
    config,
    resident = None,
    owner = None,
):
    if "expert_slice" in info:
        return _write_merged_expert_tensor(dst, src, info, layer, adapters, resident, owner)
    if info.get("dense_linear"):
        return _write_merged_dense_linear_tensor(dst, src, info, layer, adapters, resident, owner)
    if "parts" in info:
        offset, written = info["offset"], 0
        for part, name, sublayer, active in info["parts"]:
            # Input offsets advance by the packed size even when out_type is widened.
            piece = dict(part, offset = offset, out_type = _out_type(info))
            written += _write_merged_tensor(
                dst, src, piece, sublayer, active, config, resident, f"{name}.base_layer"
            )
            offset += _tensor_nbytes(part)
        return written
    nbytes = _tensor_nbytes(info)
    if info["name"].endswith(_ROTARY_TENSORS) or info.get("model_rows") is not None:
        if layer.get_base_layer().input_permutation is not None:
            raise StreamMergeFallback(f"{info['name']}: permuted rows and columns")
        return _write_rotary_tensor(dst, src, info, layer, adapters, config, resident, owner)
    from .gguf_packed import _resident_packed

    if resident is not None:
        resident.hold(owner)
    base_layer = layer.get_base_layer()
    packed = _resident_packed(base_layer)
    device = packed.device
    rows = int(info["ne"][1])
    cols = int(info["ne"][0])
    row_bytes = nbytes // rows
    if row_bytes * rows != nbytes or tuple(packed.shape) != (rows, row_bytes):
        raise StreamMergeFallback(
            f"{info['name']}: the loaded blocks are not the source tensor's shape"
        )
    # Linear attention's out_proj: the file stores its input columns in another order.
    columns = base_layer.input_permutation
    columns = None if columns is None else columns.to(device)
    out_type = _out_type(info)
    out_nbytes = _tensor_nbytes(info, out_type)
    step = max(1, _MERGE_CHUNK_ELEMENTS // cols)
    buffer = bytearray(min(step, rows) * row_bytes)
    src.seek(info["offset"])
    by_chance = _rounds_by_chance(packed, info, layer, adapters, columns)
    with _float32_math(device):
        for start in range(0, rows, step):
            part = slice(start, min(start + step, rows))
            n = part.stop - part.start
            view = memoryview(buffer)[: n * row_bytes]
            if src.readinto(view) != len(view):
                raise StreamMergeFallback(f"{info['name']} is cut short in the source GGUF")
            source = torch.frombuffer(view, dtype = torch.uint8).reshape(n, row_bytes)
            same = torch.equal(packed[part], source.to(device))
            del source
            if not same:
                raise StreamMergeFallback(
                    f"{info['name']}: the loaded blocks are not the source tensor's rows"
                )
            add = partial(
                _add_lora_delta,
                layer = layer,
                adapters = adapters,
                device = device,
                rows = part,
                tile_rows = min(step, rows),
                columns = columns,
            )
            blocks = _merged_rows(packed[part], info, add, start, cols, by_chance)
            if tuple(blocks.shape) != (n, out_nbytes // rows):
                raise StreamMergeFallback(f"{info['name']} requantized to a different size")
            dst.write(blocks.cpu().numpy())
            del blocks
    return out_nbytes


def _pad(n, alignment):
    return -(-n // alignment) * alignment


def _gguf_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


# A mixture of experts gets its adapted tensors in 16 bit when that adds at most this share to the file.
_WIDE_TARGETS_SHARE = 0.1


def _out_type(info):
    return info.get("out_type", info["type"])


def _widen_targets(layout, targets):
    """Requantizing base + LoRA rounds a small LoRA away; 16 bit costs little in a mixture of experts."""
    if not any("_exps." in info["name"] for info in layout["tensors"]):
        return None
    adapted = {info["name"] for info, *_ in targets if info["type"] not in (0, 1, 30)}
    if not adapted:
        return None
    tensors = [
        dict(
            info, shard = info.get("shard", 0), **({"out_type": 1} if info["name"] in adapted else {})
        )
        for info in layout["tensors"]
    ]
    before = sum(_tensor_nbytes(info) for info in tensors)
    after = sum(_tensor_nbytes(info, _out_type(info)) for info in tensors)
    if after - before > _WIDE_TARGETS_SHARE * before:
        return None
    wide = dict(layout, tensors = tensors, shards = layout.get("shards") or [layout])
    targets = [
        (dict(info, out_type = 1) if info["name"] in adapted else info, *rest)
        for info, *rest in targets
    ]
    return wide, targets, after - before


def _unsplit_header(
    layout,
    chat_template,
    flags = None,
):
    header = layout["header"]
    kvs = []
    seen_template = False
    for key, _, start, end in layout["kvs"]:
        if key.startswith(_SPLIT_KEY_PREFIX):
            continue
        if key == _CHAT_TEMPLATE_KEY and chat_template is not None:
            seen_template = True
            if layout["values"].get(key) != chat_template:
                kvs.append(_string_kv(key, chat_template))
                continue
        kvs.append(header[start:end])
    if chat_template is not None and not seen_template:
        kvs.append(_string_kv(_CHAT_TEMPLATE_KEY, chat_template))
    kvs.extend(_added_kvs(layout, flags))
    infos = []
    offsets = []
    offset = 0
    for info in layout["tensors"]:
        infos.append(
            _gguf_string(info["name"])
            + struct.pack("<I", len(info["ne"]))
            + b"".join(struct.pack("<Q", int(d)) for d in info["ne"])
            + struct.pack("<IQ", _out_type(info), offset)
        )
        offsets.append(offset)
        offset += _pad(_tensor_nbytes(info, _out_type(info)), layout["alignment"])
    head = b"GGUF" + struct.pack("<IQQ", layout["version"], len(infos), len(kvs))
    return head + b"".join(kvs) + b"".join(infos), offsets


def _check_stream_merge_disk(output_path, required):
    if os.environ.get("UNSLOTH_DISK_PREFLIGHT", "1").strip().lower() in ("0", "false", "off", "no"):
        return
    # Overwriting a partial file gives its space back.
    if os.path.lexists(output_path):
        return
    directory = os.path.dirname(os.fspath(output_path)) or "."
    try:
        usage = shutil.disk_usage(directory)
    except OSError:
        return
    free = usage.free
    # ext4 reserves blocks that only root can fill; `free` leaves them out.
    if getattr(os, "geteuid", lambda: 1)() == 0:
        free = max(free, usage.total - usage.used)
    # Network drives can report 0; a disk that is really full fails on the first write.
    if 0 < free < required:
        # StreamMergeFallback would retry via a much larger dense checkpoint.
        raise RuntimeError(
            f"Unsloth: the merged GGUF needs {required / 2**30:.1f} GiB in {directory}, and {free / 2**30:.1f} GiB are free. "
            "Save the LoRA adapter instead, or save to a larger disk. UNSLOTH_DISK_PREFLIGHT=0 skips this check."
        )


def _write_split_source(plan, output_path, chat_template):
    layout = plan["layout"]
    shards = layout["shards"]
    alignment = layout["alignment"]
    header, offsets = _unsplit_header(layout, chat_template, plan.get("header_flags"))
    required = _pad(len(header), alignment)
    if offsets:
        last = layout["tensors"][-1]
        required += offsets[-1] + _pad(_tensor_nbytes(last, _out_type(last)), alignment)
    _check_stream_merge_disk(output_path, required)
    targets = {
        info["name"]: (info, layer, adapters, name)
        for info, name, layer, adapters in plan["targets"]
    }
    resident = _resident_layers(plan)
    identities = plan.get("shard_identities") or [None] * len(shards)
    if len(shards) == 1:
        identities = [plan.get("source_identity")]
    handles = []
    try:
        for shard, identity in zip(shards, identities):
            handles.append(open(shard["path"], "rb"))
            _check_open_source(handles[-1], identity)
        with open(output_path, "wb") as dst, torch.no_grad():
            dst.write(header)
            dst.write(b"\0" * (_pad(len(header), alignment) - len(header)))
            for info, offset in zip(layout["tensors"], offsets):
                shard = shards[info["shard"]]
                src = handles[info["shard"]]
                nbytes = _tensor_nbytes(info)
                start = shard["data_start"] + info["offset"]
                if start + nbytes > shard["file_size"]:
                    raise StreamMergeFallback(f"{info['name']} is cut short in its GGUF shard")
                target = targets.get(info["name"])
                if target is None:
                    _copy_range(src, dst, start, nbytes)
                    written = nbytes
                else:
                    written = _write_merged_tensor(
                        dst,
                        src,
                        dict(target[0], offset = start),
                        target[1],
                        target[2],
                        plan["config"],
                        resident,
                        f"{target[3]}.base_layer",
                    )
                dst.write(b"\0" * (_pad(written, alignment) - written))
        for handle, identity in zip(handles, identities):
            _check_open_source(handle, identity)
    finally:
        if resident is not None:
            resident.close()
        for handle in handles:
            handle.close()


def _resident_layers(plan):
    from .gguf_packed import _ResidentLayers
    base = plan.get("base")
    return None if base is None else _ResidentLayers(base)


def write_stream_merged_gguf(
    plan,
    output_path,
    chat_template = None,
):
    layout = plan["layout"]
    if layout.get("shards"):
        _write_split_source(plan, output_path, chat_template)
        return output_path
    header = _rewritten_header(layout, chat_template, plan.get("header_flags"))
    alignment = layout["alignment"]
    data_start = -(-len(header) // alignment) * alignment
    _check_stream_merge_disk(output_path, data_start + layout["file_size"] - layout["data_start"])
    identity = plan.get("source_identity")
    resident = _resident_layers(plan)
    with contextlib.ExitStack() as stack:
        if resident is not None:
            stack.callback(resident.close)
        _write_single_source(plan, layout, header, data_start, identity, output_path, resident)
    return output_path


def _write_single_source(plan, layout, header, data_start, identity, output_path, resident):
    with open(layout["path"], "rb") as src, open(output_path, "wb") as dst:
        _check_open_source(src, identity)
        dst.write(header)
        dst.write(b"\0" * (data_start - len(header)))
        cursor = 0
        data_size = layout["file_size"] - layout["data_start"]
        with torch.no_grad():
            for info, name, layer, adapters in plan["targets"]:
                offset = info["offset"]
                if offset < cursor:
                    raise StreamMergeFallback(f"{info['name']} overlaps another tensor")
                _copy_range(src, dst, layout["data_start"] + cursor, offset - cursor)
                written = _write_merged_tensor(
                    dst,
                    src,
                    dict(info, offset = layout["data_start"] + offset),
                    layer,
                    adapters,
                    plan["config"],
                    resident,
                    f"{name}.base_layer",
                )
                cursor = offset + written
        _copy_range(src, dst, layout["data_start"] + cursor, data_size - cursor)
        _check_open_source(src, identity)
