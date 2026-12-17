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
import copy
import struct
import sys
import types

__all__ = [
    "fast_load_gguf_checkpoint",
    "fast_read_metadata",
    "copy_parsed",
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
        return GGUFReader(path, *args, **kwargs)
    try:
        return fast(path, *args, **kwargs)
    except Exception:
        # The stock reader raises the error a caller expects, or reads what this one could not.
        return GGUFReader(path, *args, **kwargs)


class _GgufWithFastReader:
    def __getattr__(self, name):
        import gguf
        return getattr(gguf, name)

    GGUFReader = staticmethod(_open_reader)


_GGUF_VIEW = _GgufWithFastReader()


def _import_with_fast_reader(
    name,
    globals = None,
    locals = None,
    fromlist = (),
    level = 0,
):
    if name == "gguf" and level == 0 and fromlist and "GGUFReader" in fromlist:
        return _GGUF_VIEW
    return builtins.__import__(name, globals, locals, fromlist, level)


_FAST_BUILTINS = None


def fast_load_gguf_checkpoint(original):
    """`original` (transformers' load_gguf_checkpoint) running over FastGGUFReader, or None when it is not the
    function this expects. Its body and module globals are the stock ones; only `from gguf import GGUFReader` and
    `_gguf_parse_value` see the bulk fields."""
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
        namespace = dict(original.__globals__)  # per call: later rebinds in the module are seen
        stock_parse = namespace["_gguf_parse_value"]

        def _gguf_parse_value(value, data_type):
            if isinstance(data_type, list) and data_type and data_type[-1] is _BULK:
                return list(value)
            return stock_parse(value, data_type)

        namespace["_gguf_parse_value"] = _gguf_parse_value
        namespace["__builtins__"] = _FAST_BUILTINS
        function = types.FunctionType(
            code, namespace, code.co_name, original.__defaults__, original.__closure__
        )
        function.__kwdefaults__ = original.__kwdefaults__
        return function(*args, **kwargs)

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
