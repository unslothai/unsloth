# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""GGUF metadata reads for transformers' loaders that return the same values, minus the per-element parsing.

The gguf package's `GGUFReader` makes two numpy views per vocabulary entry and transformers decodes each one in
Python; its own `read_gguf_metadata` slices the memory map once per string. On a 151k-entry vocabulary (tokens,
token types, merges) that is tens of seconds on a slow CPU. Here arrays of `BULK_MIN` or more entries are read in
one pass: numbers with `numpy.frombuffer(...).tolist()`, strings with a `struct` walk over a `memoryview`. Shorter
arrays, scalars and anything unusual (a big-endian file, an array of arrays) take the stock code, and any error
falls back to it so the caller sees transformers' own exception."""

import builtins
import contextlib
import contextvars
import copy
import struct
import sys
import types

__all__ = [
    "fast_load_gguf_checkpoint",
    "fast_read_metadata",
    "copy_parsed",
    "noting_metadata",
    "complete_gguf_config",
]

BULK_MIN = 64
_U64 = struct.Struct("<Q")
_STRING, _ARRAY = 8, 9
# GGUF value type -> little-endian numpy dtype; the same widths both readers use.
_FIXED = {
    0: "<u1",
    1: "<i1",
    2: "<u2",
    3: "<i2",
    4: "<u4",
    5: "<i4",
    6: "<f4",
    7: "?",
    10: "<u8",
    11: "<i8",
    12: "<f8",
}


def _read_strings(
    view,
    pos,
    count,
    keep = True,
):
    """`count` length-prefixed UTF-8 strings from `pos`: (list or None, end offset)."""
    unpack = _U64.unpack_from
    if not keep:
        for _ in range(count):
            pos += 8 + unpack(view, pos)[0]
        values = None
    else:
        values = [None] * count
        for index in range(count):
            (length,) = unpack(view, pos)
            pos += 8
            values[index] = str(view[pos : pos + length], "utf-8")
            pos += length
    if pos > len(view):  # a slice past the end is short, not an error
        raise ValueError("GGUF string array runs past the end of the file")
    return values, pos


def _read_bulk_array(
    view,
    pos,
    keep_strings = True,
):
    """An array value at `pos` (just past its value type), read whole: (element type, count, values, end), or None
    when it is short or of a type the stock reader should handle."""
    element_type, count = struct.unpack_from("<IQ", view, pos)
    if count < BULK_MIN:
        return None
    start = pos + 12
    if element_type == _STRING:
        values, end = _read_strings(view, start, count, keep_strings)
        return element_type, count, values, end
    dtype = _FIXED.get(element_type)
    if dtype is None:
        return None
    import numpy as np

    array = np.frombuffer(view, dtype = dtype, count = count, offset = start)
    return element_type, count, array.tolist(), start + array.nbytes


# ----------------------------------------------------------------------------------------------------------------
# transformers >= 5.18: integrations.gguf.reader._read_metadata (read_gguf_metadata, GgufHeader.from_file)
# ----------------------------------------------------------------------------------------------------------------


def fast_read_metadata(stock, reader):
    """`reader._read_metadata` with bulk arrays; `stock` is the original."""

    def _read_metadata(
        blob,
        gguf_path,
        string_arrays = (),
        *args,
        **kwargs,
    ):
        if args or kwargs or sys.byteorder != "little":
            return stock(blob, gguf_path, string_arrays, *args, **kwargs)
        try:
            return _fast(blob, gguf_path, string_arrays)
        except Exception:
            pass
        return stock(blob, gguf_path, string_arrays)

    def _fast(blob, gguf_path, string_arrays):
        view = memoryview(blob)
        if view.ndim != 1 or view.itemsize != 1 or bytes(view[:4]) != b"GGUF":
            raise ValueError
        version, tensor_count, metadata_count = struct.unpack_from("<IQQ", view, 4)
        if version not in reader._GGUF_VERSIONS:
            raise ValueError
        pos = 24
        metadata = {}
        read_string, read_value = reader._read_string, reader._read_value
        for _ in range(metadata_count):
            key, pos = read_string(blob, pos)
            (value_type,) = struct.unpack_from("<I", view, pos)
            pos += 4
            keep = key in string_arrays
            bulk = _read_bulk_array(view, pos, keep) if value_type == _ARRAY else None
            if bulk is None:
                metadata[key], pos = read_value(blob, pos, value_type, keep)
            else:
                element_type, count, values, pos = bulk
                # The stock reader leaves a string array nobody asked for as its length.
                metadata[key] = count if element_type == _STRING and not keep else values
        if "general.architecture" not in metadata:
            raise ValueError
        return metadata, tensor_count, pos

    _read_metadata.__wrapped__ = stock
    _read_metadata._unsloth_fast_gguf = True
    return _read_metadata


# ----------------------------------------------------------------------------------------------------------------
# transformers' load_gguf_checkpoint over gguf.GGUFReader
# ----------------------------------------------------------------------------------------------------------------


class _Bulk:
    """Element type of a field read whole: its one data part is already the list of values."""

    def __repr__(self):
        return "BULK"


_BULK = _Bulk()


class _BulkValues(list):
    # ReaderField.contents() reads numeric parts with .tolist(): keep it working on a bulk field.
    __slots__ = ()

    def tolist(self):
        return list(self)


_FAST_READER = []
_NAME_MAP = []


def _fast_reader_class():
    if _FAST_READER:
        return _FAST_READER[0]
    import numpy as np
    from gguf import GGUFValueType

    # The class where it is defined: `gguf.GGUFReader` itself may be replaced (a test, a profiler).
    from gguf.gguf_reader import GGUFReader, ReaderField

    class FastGGUFReader(GGUFReader):
        """`GGUFReader` whose large array fields are read whole; scalars, strings, tensors are the stock ones."""

        def _build_fields(self, offs, count):
            if self.byte_order != "I" or sys.byteorder != "little":
                return super()._build_fields(offs, count)
            view = memoryview(self.data)
            for _ in range(count):
                orig_offs = offs
                kv_klen, kv_kdata = self._get_str(offs)
                offs += int(kv_klen.nbytes + kv_kdata.nbytes)
                raw_kv_type = self._get(offs, np.uint32)
                offs += int(raw_kv_type.nbytes)
                parts = [kv_klen, kv_kdata, raw_kv_type]
                bulk = _read_bulk_array(view, offs) if int(raw_kv_type[0]) == _ARRAY else None
                if bulk is None:
                    size, field_parts, field_idxs, field_types = self._get_field_parts(
                        offs, raw_kv_type[0]
                    )
                    data = [index + len(parts) for index in field_idxs]
                    parts += field_parts
                else:
                    _, _, values, end = bulk
                    size = end - offs
                    raw_itype = self._get(offs, np.uint32)
                    alen = self._get(offs + 4, np.uint64)
                    parts += [raw_itype, alen, _BulkValues(values)]
                    data, field_types = [len(parts) - 1], [GGUFValueType.ARRAY, _BULK]
                self._push_field(
                    ReaderField(
                        orig_offs,
                        str(bytes(kv_kdata), encoding = "utf-8"),
                        parts,
                        data,
                        field_types,
                    ),
                    skip_sum = True,
                )
                offs += size
            return offs

    _FAST_READER.append(FastGGUFReader)
    return FastGGUFReader


def _open_reader(path, *args, **kwargs):
    from gguf import GGUFReader

    fast = _fast_reader_class()
    if fast.__base__ is not GGUFReader:  # someone replaced gguf.GGUFReader: theirs is used
        return _noted(GGUFReader(path, *args, **kwargs))
    try:
        return _noted(fast(path, *args, **kwargs))
    except Exception:
        # The stock reader raises the error a caller expects, or reads what this one could not.
        return _noted(GGUFReader(path, *args, **kwargs))


_NOTES = contextvars.ContextVar("_unsloth_gguf_metadata_notes", default = None)


@contextlib.contextmanager
def noting_metadata():
    """Within: the readers that open leave what `complete_gguf_config` needs in the dict this yields, so that it does
    not parse the file a second time."""
    notes = {}
    token = _NOTES.set(notes)
    try:
        yield notes
    finally:
        _NOTES.reset(token)


def _noted(reader):
    notes = _NOTES.get()
    if notes is not None:
        for key, field in reader.fields.items():
            if key == "general.architecture" or (
                not key.startswith(("general.", "tokenizer.")) and len(field.data) == 1
            ):
                value = field.parts[field.data[0]]
                notes[key] = (
                    str(bytes(value), encoding = "utf-8") if field.types[0] == _STRING else value[0]
                )
        for tensor in reader.tensors:
            if tensor.name in _PHI3_ROPE_TENSORS:
                notes[tensor.name] = [float(x) for x in tensor.data.reshape(-1)]
    return reader


_PHI3_ROPE_TENSORS = ("rope_factors_short.weight", "rope_factors_long.weight")
# llama.cpp tells the 27B by its layers: only there the scores are divided by sqrt(width / heads).
_GEMMA_27B_LAYERS = {"gemma2": 46, "gemma3": 62}


def complete_gguf_config(config, notes):
    """Adds to `config` (transformers' reading of a GGUF) what the file or llama.cpp knows and transformers leaves out,
    which would train on wrong positions or attention scores: linear and YaRN RoPE scaling (Gemma 3 4B / 12B / 27B:
    8), the attention scale of Gemma 2 / 3 27B, and the partial rotary width and longrope factors of Phi-4-mini."""
    arch = notes.get("general.architecture")

    def get(name):
        return notes.get(f"{arch}.{name}")

    width, heads, head_dim = (
        get("embedding_length"),
        get("attention.head_count"),
        get("attention.key_length"),
    )
    if arch in _GEMMA_27B_LAYERS and "query_pre_attn_scalar" not in config:
        if get("block_count") == _GEMMA_27B_LAYERS[arch] and width and heads:
            config["query_pre_attn_scalar"] = int(width // heads)
        elif head_dim:
            config["query_pre_attn_scalar"] = int(head_dim)
    if "rope_scaling" in config:
        return config
    # As llama.cpp reads them: no type means linear, and files of 2023 state the factor as `rope.scale_linear`.
    kind = str(get("rope.scaling.type") or "linear").lower()
    factor = get("rope.scaling.factor") or get("rope.scale_linear")
    window = get("rope.scaling.original_context_length")
    if kind == "linear" and factor:
        config["rope_scaling"] = {"rope_type": "linear", "factor": float(factor)}
    elif kind == "yarn" and factor and (window or get("context_length")):
        config["rope_scaling"] = {
            "rope_type": "yarn",
            "factor": float(factor),
            "original_max_position_embeddings": int(window or get("context_length")),
        }
        for beta in ("beta_fast", "beta_slow"):
            if get(f"rope.scaling.yarn_{beta}") is not None:
                config["rope_scaling"][beta] = float(get(f"rope.scaling.yarn_{beta}"))
    elif arch == "phi3" and width and heads:
        rotary, head_dim = get("rope.dimension_count"), width // heads
        if rotary and rotary < head_dim:
            config["partial_rotary_factor"] = float(rotary / head_dim)
        short, long = (notes.get(name) for name in _PHI3_ROPE_TENSORS)
        if short and long and window:
            config["original_max_position_embeddings"] = int(window)
            config["rope_scaling"] = {
                "type": "longrope",
                "short_factor": short,
                "long_factor": long,
            }
    return config


class _GgufWithFastReader:
    def __getattr__(self, name):
        import gguf
        return getattr(gguf, name)

    GGUFReader = staticmethod(_open_reader)

    @staticmethod
    def dequantize(data, qtype):
        from .gguf_fast_dequant import dequantize_fast
        return dequantize_fast(data, qtype)

    @staticmethod
    def get_tensor_name_map(arch, n_blocks):
        # transformers asks for the same map once per submodule; building it goes over every name of every block.
        import gguf
        if _NAME_MAP[:1] != [(arch, n_blocks)]:
            _NAME_MAP[:] = (arch, n_blocks), gguf.get_tensor_name_map(arch, n_blocks)
        return _NAME_MAP[1]


_GGUF_VIEW = _GgufWithFastReader()


class _NumpyWithoutSpareCopies:
    """numpy for transformers' tensor loop, which copies every decoded tensor once more before torch takes it."""

    def __getattr__(self, name):
        import numpy as np
        return getattr(np, name)

    @staticmethod
    def copy(array, *args, **kwargs):
        import numpy as np
        from .gguf_fast_dequant import HalfArray

        if type(array) is HalfArray:
            return array
        owner = array
        while isinstance(owner, np.ndarray) and owner.base is not None:
            owner = owner.base
        if (
            args
            or kwargs
            or type(array) is not np.ndarray
            or type(owner) is not np.ndarray  # a view of the memory-mapped file
            or not array.flags.c_contiguous
            or not array.flags.writeable
        ):
            return np.copy(array, *args, **kwargs)
        return array


_NUMPY_VIEW = _NumpyWithoutSpareCopies()


class _TorchTakesHalfArrays:
    """torch for transformers' tensor loop: `from_numpy` also takes values decoded straight to 16 bit."""

    def __getattr__(self, name):
        import torch
        return getattr(torch, name)

    @staticmethod
    def from_numpy(array):
        import torch
        from .gguf_fast_dequant import HalfArray
        return array.to_torch() if type(array) is HalfArray else torch.from_numpy(array)


# These only reshape the large tensors; the others hand them to torch themselves (experts) or do sums on them.
_PLAIN_PROCESSORS = frozenset(
    (
        "TensorProcessor",
        "LlamaTensorProcessor",
        "Gemma2TensorProcessor",
        "NemotronTensorProcessor",
        "Lfm2TensorProcessor",
    )
)


class _Processors:
    """transformers' table of tensor processors, asked once per load right before its loop."""

    def __init__(self, table, dtype):
        self.table, self.dtype = table, dtype

    def __getattr__(self, name):
        return getattr(self.table, name)

    def get(
        self,
        architecture,
        default = None,
    ):
        from .gguf_fast_dequant import _WANTED

        found = self.table.get(architecture, default)
        plain = getattr(found, "__name__", None) in _PLAIN_PROCESSORS
        _WANTED.set(self.dtype if plain else None)
        return found


def _import_with_fast_reader(
    name,
    globals = None,
    locals = None,
    fromlist = (),
    level = 0,
):
    if (
        name == "gguf"
        and level == 0
        and ("GGUFReader" in (fromlist or ()) or "get_tensor_name_map" in (fromlist or ()))
    ):
        return _GGUF_VIEW
    return builtins.__import__(name, globals, locals, fromlist, level)


_FAST_BUILTINS = None


def fast_load_gguf_checkpoint(original):
    """`original` (transformers' load_gguf_checkpoint) running over FastGGUFReader, or None when it is not the
    function this expects. Its body and module globals are the stock ones; only what it imports from gguf and
    `_gguf_parse_value` (bulk fields) differ."""
    global _FAST_BUILTINS
    code = getattr(original, "__code__", None)
    if (
        code is None
        or getattr(original, "__module__", None) != "transformers.modeling_gguf_pytorch_utils"
        or "GGUFReader" not in code.co_names
        or not callable(getattr(original, "__globals__", {}).get("_gguf_parse_value"))
    ):
        return None
    try:
        from gguf import GGUFReader
        if not all(
            callable(getattr(GGUFReader, name, None))
            for name in ("_build_fields", "_get_field_parts", "_get_str", "_get", "_push_field")
        ):
            return None
    except Exception:
        return None
    if _FAST_BUILTINS is None:
        _FAST_BUILTINS = dict(vars(builtins))
        _FAST_BUILTINS["__import__"] = _import_with_fast_reader

    def load_gguf_checkpoint(*args, **kwargs):
        from .gguf_fast_dequant import NeedsFloat32

        dtype = kwargs.get("torch_dtype", args[3] if len(args) > 3 else None)
        if dtype is not None:
            try:
                out = load(dtype, *args, **kwargs)
                import torch
                if not any(t.dtype == torch.uint16 for t in (out.get("tensors") or {}).values()):
                    return out
            except NeedsFloat32:
                pass
        return load(None, *args, **kwargs)

    def load(dtype, /, *args, **kwargs):
        from .gguf_fast_dequant import decode_to

        namespace = dict(original.__globals__)  # per call: later rebinds in the module are seen
        stock_parse = namespace["_gguf_parse_value"]

        def _gguf_parse_value(value, data_type):
            if isinstance(data_type, list) and data_type and data_type[-1] is _BULK:
                return list(value)
            return stock_parse(value, data_type)

        namespace["_gguf_parse_value"] = _gguf_parse_value
        namespace["__builtins__"] = _FAST_BUILTINS
        if "np" in namespace:
            namespace["np"] = _NUMPY_VIEW
            if dtype is not None and "torch" in namespace and "TENSOR_PROCESSORS" in namespace:
                namespace["torch"] = _TorchTakesHalfArrays()
                namespace["TENSOR_PROCESSORS"] = _Processors(namespace["TENSOR_PROCESSORS"], dtype)
        names = namespace.get("get_gguf_hf_weights_map")
        if type(names) is types.FunctionType and names.__globals__ is original.__globals__:
            # It calls itself by name: in this namespace that is this copy, whose imports are the ones above.
            namespace["get_gguf_hf_weights_map"] = copied = types.FunctionType(
                names.__code__, namespace, names.__name__, names.__defaults__, names.__closure__
            )
            copied.__kwdefaults__ = names.__kwdefaults__
        function = types.FunctionType(
            code, namespace, code.co_name, original.__defaults__, original.__closure__
        )
        function.__kwdefaults__ = original.__kwdefaults__
        try:
            with decode_to(None):
                return function(*args, **kwargs)
        finally:
            _NAME_MAP.clear()

    load_gguf_checkpoint.__wrapped__ = original
    return load_gguf_checkpoint


# ----------------------------------------------------------------------------------------------------------------
# Memo copies
# ----------------------------------------------------------------------------------------------------------------

_LEAVES = frozenset((str, int, float, bool, bytes, type(None)))


def copy_parsed(value, memo = None):
    """`copy.deepcopy` for a parsed GGUF: dicts, lists and tuples are rebuilt (shared ones stay shared), immutable
    leaves are reused as deepcopy reuses them, and anything else goes through deepcopy. A list of leaves (a
    vocabulary) is copied in one C call instead of one deepcopy dispatch per entry."""
    kind = type(value)
    if kind in _LEAVES:
        return value
    if memo is None:
        memo = {}
    found = memo.get(id(value))
    if found is not None:
        return found
    if kind is list:
        if all(type(item) in _LEAVES for item in value):
            out = value.copy()
            memo[id(value)] = out
        else:
            out = []
            memo[id(value)] = out
            out.extend(copy_parsed(item, memo) for item in value)
    elif kind is dict:
        out = {}
        memo[id(value)] = out
        for key, item in value.items():
            out[copy_parsed(key, memo)] = copy_parsed(item, memo)
    elif kind is tuple and all(type(item) in _LEAVES for item in value):
        out = value  # deepcopy returns a tuple of immutables itself
    else:
        out = copy.deepcopy(value)
        memo[id(value)] = out
    return out
