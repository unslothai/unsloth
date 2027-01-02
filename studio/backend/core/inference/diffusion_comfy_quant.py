# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ComfyUI quantized DiTs: the stock loader drops scales and renders noise."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from .diffusion_comfy_block import BLOCK_SIZES, MXFP8, NVFP4, tiled_scale_numel
from .diffusion_fp8_dequant import chunk_rows, dequant_rows, fused_dequant_enabled, prewarm_triton
from .diffusion_grouped_int8 import (
    GROUPED_BITS,
    grouped_conf,
    grouped_layer_problem,
    plain_int4_group,
)
from .diffusion_init_buffers import is_fp32_init_table
from .diffusion_load_stop import raise_if_load_stopped
from .diffusion_nvfp4_flag import nvfp4_blocked, nvfp4_checkpoint_disabled_message
from .diffusion_single_file_converters import host_ram_budget_scope
from .diffusion_small_host import FP8_STORAGE_HOST_RESERVE_MIB

COMFY_QUANT_SUFFIX = ".comfy_quant"
QUANT_METADATA_KEY = "_quantization_metadata"
LEGACY_SCALED_FP8_KEY = "scaled_fp8"
COMFY_INT8_ENV = "UNSLOTH_DIFFUSION_COMFY_INT8"
COMFY_FP8_ENV = "UNSLOTH_DIFFUSION_COMFY_FP8"
# 1 loads plain fp8 files as unit-scale fp8 layers; off as it is further from bf16 than widening.
PLAIN_FP8_ENV = "UNSLOTH_DIFFUSION_PLAIN_FP8_NATIVE"
# fp8 storage for layers no fp8 GEMM takes: unset = only if widening strains memory, 1 always, 0 never.
FP8_STORAGE_ENV = "UNSLOTH_DIFFUSION_FP8_STORAGE"
CONVERSION_RECORD_KEY = "unsloth_comfy_conversion"
# 1 keeps full_precision_matrix_mult layers a runtime takes compact; off: compiled bf16 matmul loses to fp8.
FULL_PRECISION_MM_ENV = "UNSLOTH_DIFFUSION_COMFY_FULL_PRECISION_MM"
FULL_PRECISION_MM_KEY = "full_precision_matrix_mult"
FULL_PRECISION_ATTR = "_unsloth_full_precision_mm"

INT8_TENSORWISE = "int8_tensorwise"
# Unpacked ConvRot W4A4 is an int8_tensorwise ConvRot layer, run with int8 activations, not int4.
CONVROT_W4A4 = "convrot_w4a4"
FP8_E4M3 = "float8_e4m3fn"
FP8_FORMATS = {"float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2"}

# Companion tensors of a ComfyUI quant layer; an unconsumed suffix is refused, not dropped.
_SCALE_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_2",
    ".input_scale",
    ".pre_quant_scale",
    ".weight_s_rel",
    ".weight_s_channel",
    ".weight_codebook",
    ".scale_weight",
    ".scale_input",
)
_CONSUMED = {
    INT8_TENSORWISE: (".weight_scale",),
    "float8_e4m3fn": (".weight_scale", ".input_scale"),
    "float8_e5m2": (".weight_scale", ".input_scale"),
    NVFP4: (".weight_scale", ".weight_scale_2", ".input_scale", ".pre_quant_scale"),
    MXFP8: (".weight_scale", ".input_scale"),
}
_LEGACY_RENAME = {".scale_weight": ".weight_scale", ".scale_input": ".input_scale"}
# Container prefixes a declaration may omit while its weight carries one.
_DECLARATION_PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def without_container_prefix(key: str) -> str:
    for prefix in _DECLARATION_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


# Row tag: key index * 2**24 + row, exact in float64 for any real checkpoint.
_TAG = float(1 << 24)
# Fast-pass tag width: enough columns to see a splice, none of the real width.
_NARROW_TAG_COLUMNS = 4
_MAX_HEADER_BYTES = 256 * 1024 * 1024


@dataclass(frozen = True)
class ComfyQuantLayer:
    name: str
    format: str
    convrot: bool = False
    group: int = 0
    packed_int4: bool = False
    # Grouped packed codes, decoded to int8 ConvRot unless kept packed.
    packed_bits: int = 0
    group_size: int = 0
    packed_format: str = ""
    # Plain fp8 file: no scale tensor, the codes are the weights (scale 1.0).
    unit_scale: bool = False
    # Declared full_precision_matrix_mult: matmul runs in compute dtype on the widened weight.
    full_precision_mm: bool = False


@dataclass
class ComfyQuantScan:
    layers: dict = field(default_factory = dict)
    legacy_scaled_fp8: bool = False
    # .scale_weight on every fp8 weight without a scaled_fp8 marker: read as legacy.
    unmarked_scaled_fp8: bool = False
    # fp8 weights without scales, read as scale 1.0 (only with plain_fp8 = True).
    plain_fp8: bool = False
    unquantized: list = field(default_factory = list)
    problems: list = field(default_factory = list)

    def counts(self) -> dict:
        out: dict = {}
        for layer in self.layers.values():
            key = layer.packed_format or (layer.format + ("+convrot" if layer.convrot else ""))
            out[key] = out.get(key, 0) + 1
        return out


def _read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError(f"{os.path.basename(path)} is not a safetensors file")
        size = struct.unpack("<Q", raw)[0]
        if size <= 0 or size > _MAX_HEADER_BYTES:
            raise ValueError(f"{os.path.basename(path)} has an implausible safetensors header")
        return json.loads(handle.read(size)), 8 + size


# A file can claim any span for a comfy_quant declaration, so never read a large one.
_MAX_COMFY_QUANT_BYTES = 1 << 20


def _read_small_tensor(path: str, entry: dict, base: int) -> bytes:
    start, end = entry["data_offsets"]
    if int(start) < 0 or not 0 <= int(end) - int(start) <= _MAX_COMFY_QUANT_BYTES:
        raise ValueError(f"comfy_quant declaration spans {int(end) - int(start)} bytes")
    with open(path, "rb") as handle:
        handle.seek(base + int(start))
        return handle.read(int(end) - int(start))


def _floats(raw: bytes, dtype: Any) -> Optional[list]:
    if dtype == "BF16":
        raw = b"".join(b"\0\0" + raw[i : i + 2] for i in range(0, len(raw), 2))
    code = {"BF16": "f", "F32": "f", "F16": "e", "F64": "d"}.get(dtype)
    if code is None or len(raw) % struct.calcsize("<" + code):
        return None
    return [value for (value,) in struct.iter_unpack("<" + code, raw)]


def _read_json_tensor(path: str, entry: dict, base: int) -> Any:
    raw = _read_small_tensor(path, entry, base)
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError:
        # A converter that casts every tensor turned the text's bytes into numbers.
        numbers = _floats(raw, entry.get("dtype"))
        if numbers is None:
            raise
        return json.loads(bytes(map(_byte, numbers)).decode("utf-8"))


def _byte(number: float) -> int:
    if not number.is_integer():
        raise ValueError("not a byte")
    return int(number)


def _w4a4_group(raw: Any) -> int:
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    group = raw.get("convrot_groupsize", params.get("convrot_groupsize", 256))
    return int(group) if isinstance(group, (int, float)) else 0


def _w4a4_layer_problem(
    name: str, raw: Any, weight: Optional[dict], header: dict, keys: set
) -> Optional[str]:
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    linear = raw.get("linear_dtype", params.get("linear_dtype", "int4"))
    group = _w4a4_group(raw)
    if linear not in ("int4", "int8"):
        return f"{CONVROT_W4A4} with linear_dtype {linear!r}"
    if weight is None:
        return f"{CONVROT_W4A4} declared but there is no {name}.weight"
    shape = weight.get("shape") or ()
    if len(shape) != 2 or weight.get("dtype") != "I8":
        return (
            f"{CONVROT_W4A4} weight {weight.get('dtype')} {list(shape)} (expected packed 2-D int8)"
        )
    if not _is_power_of_four(group):
        return f"ConvRot group {group!r} is not a power of 4"
    if (2 * int(shape[1])) % group:
        return f"in_features {2 * int(shape[1])} not divisible by ConvRot group {group}"
    scale = header.get(name + ".weight_scale")
    if scale is None or _numel(scale) != int(shape[0]):
        return f"{CONVROT_W4A4} needs one weight_scale per row ({shape[0]})"
    leftover = [s for s in _SCALE_SUFFIXES if name + s in keys and s != ".weight_scale"]
    if leftover:
        return f"{CONVROT_W4A4} layer carries {', '.join(leftover)}, which this format does not use"
    return None


def unpack_int4_rows(packed: Any) -> Any:
    """Signed int4, two per byte, low nibble first: (N, K / 2) -> (N, K) int8."""
    import torch

    from .diffusion_single_file_converters import charge_host_ram

    charge_host_ram(packed.numel() * 10)
    x = packed.to(torch.int16)
    lo = x & 0x0F
    hi = (x >> 4) & 0x0F
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack((lo, hi), dim = -1).reshape(packed.shape[0], -1).to(torch.int8)


def full_precision_mm_honored() -> bool:
    return (os.environ.get(FULL_PRECISION_MM_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    )


def _full_precision_mm(raw: Any) -> bool:
    return isinstance(raw, dict) and bool(raw.get(FULL_PRECISION_MM_KEY, False))


_UNQUANTIZED_DTYPES = ("BF16", "F16", "F32", "F64")


def _stored_unquantized(path: str, name: str, header: dict, base: int) -> bool:
    entry = header.get(name + ".weight") or header.get(name) or {}
    if entry.get("dtype") not in _UNQUANTIZED_DTYPES:
        return False
    for suffix in _SCALE_SUFFIXES:
        scale = header.get(name + suffix)
        if scale is None or suffix in (".input_scale", ".scale_input"):
            continue
        if suffix not in (".weight_scale", ".scale_weight"):
            return False
        try:
            values = _floats(_read_small_tensor(path, scale, base), scale.get("dtype"))
        except Exception:  # noqa: BLE001
            return False
        if not values or any(value != 1.0 for value in values):
            return False
    return True


def _formatless_int8(raw: Any, weight: Optional[dict]) -> Any:
    if (
        isinstance(raw, dict)
        and raw.get("format") is None
        and isinstance(raw.get("convrot"), bool)
        and (weight or {}).get("dtype") == "I8"
    ):
        return {**raw, "format": INT8_TENSORWISE}
    return raw


def _layer_conf(raw: Any) -> tuple[Optional[str], bool, int]:
    """Uses ComfyUI's own defaults (params nesting, group 256)."""
    if not isinstance(raw, dict):
        return None, False, 0
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    fmt = raw.get("format")
    convrot = bool(raw.get("convrot", params.get("convrot", False)))
    group = raw.get("convrot_groupsize", params.get("convrot_groupsize", 256)) if convrot else 0
    return (fmt if isinstance(fmt, str) else None), convrot, group


# ROCm float8 tags: every loader widens them; fp8 storage keeps only OCP formats.
FP8_FNUZ_TAGS = ("F8_E4M3FNUZ", "F8_E5M2FNUZ")


def header_has_fp8_weights(path: Optional[str], *, fnuz_only: bool = False) -> Optional[bool]:
    """None if the header is unreadable."""
    if not path or not os.path.isfile(path):
        return None
    try:
        header, _base = _read_header(str(path))
    except Exception:  # noqa: BLE001
        return None
    tags = FP8_FNUZ_TAGS if fnuz_only else (*FP8_FORMATS.values(), *FP8_FNUZ_TAGS)
    return any(
        key.endswith(".weight") and isinstance(entry, dict) and entry.get("dtype") in tags
        for key, entry in header.items()
    )


_UNMARKED_HINT = (
    "a single-file fp8 checkpoint without a scaled_fp8 marker loads only when every fp8 weight matrix is "
    "float8_e4m3fn or float8_e5m2 with its own .scale_weight, all in one format"
)
# The legacy marker, bare or under the container prefix its weights carry.
_LEGACY_MARKER_KEYS = (LEGACY_SCALED_FP8_KEY,) + tuple(
    p + LEGACY_SCALED_FP8_KEY for p in _DECLARATION_PREFIXES
)


def legacy_marker_key(keys: Any) -> Optional[str]:
    return next((k for k in _LEGACY_MARKER_KEYS if k in keys), None)


def has_comfy_quant_marks(
    keys: Any,
    metadata: Any = None,
    *,
    plain_fp8: bool = False,
) -> bool:
    key_set = set(keys or ())
    raw_meta = metadata.get(QUANT_METADATA_KEY) if isinstance(metadata, dict) else None
    if raw_meta:
        try:
            if json.loads(raw_meta).get("layers"):
                return True
        except Exception:  # noqa: BLE001
            return True
    if not raw_meta and legacy_marker_key(key_set) is not None:
        return True
    if any(k.endswith(COMFY_QUANT_SUFFIX) or k.endswith(_SCALE_SUFFIXES) for k in key_set):
        return True
    if not plain_fp8 or not isinstance(keys, dict):
        return False
    dtypes: set[str] = set()
    has_2d_weight = False
    fp8_tags = (*FP8_FORMATS.values(), *FP8_FNUZ_TAGS)
    for name, entry in keys.items():
        if isinstance(entry, dict):
            dtype, shape = entry.get("dtype"), entry.get("shape")
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            dtype, shape = entry[0], entry[1]
        else:
            continue
        if dtype in fp8_tags:
            dtypes.add(str(dtype))
            if str(name).endswith(".weight") and len(shape or ()) == 2:
                has_2d_weight = True
    return has_2d_weight and len(dtypes) == 1 and not (dtypes & set(FP8_FNUZ_TAGS))


def header_stores_quantized_weights(
    header: Any,
    metadata: Any = None,
    *,
    plain_fp8: bool = False,
) -> Optional[bool]:
    if not isinstance(header, dict):
        return None
    if not has_comfy_quant_marks(header, metadata, plain_fp8 = plain_fp8):
        return False
    saw_weight = False
    for name, entry in header.items():
        if not str(name).endswith(".weight"):
            continue
        if isinstance(entry, dict):
            dtype, shape = entry.get("dtype"), entry.get("shape")
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            dtype, shape = entry[0], entry[1]
        else:
            continue
        if not dtype:
            continue
        saw_weight = True
        if len(shape or ()) == 2 and dtype not in _UNQUANTIZED_DTYPES:
            return True
    return False if saw_weight else None


def _unmarked_scaled_fp8(header: dict, keys: set) -> tuple[Optional[str], list]:
    """Unmarked .scale_weight is accepted only if every fp8 matrix has one, all one format; never guess."""
    names = sorted(k[: -len(".scale_weight")] for k in keys if k.endswith(".scale_weight"))
    problems = []
    formats = set()
    for name in names:
        weight = header.get(name + ".weight")
        dtype = (weight or {}).get("dtype")
        fmt = next((f for f, d in FP8_FORMATS.items() if d == dtype), None)
        if weight is None:
            problems.append(f"{name}.scale_weight has no {name}.weight to scale")
        elif fmt is None:
            problems.append(f"{name}.scale_weight scales a {dtype} weight, not an fp8 one")
        elif len(weight.get("shape") or ()) != 2:
            problems.append(
                f"{name}.weight is fp8 of shape {weight.get('shape')}, not a 2-D matrix"
            )
        else:
            formats.add(fmt)
    scaled = set(names)
    unscaled = sorted(
        key
        for key, entry in header.items()
        if key.endswith(".weight")
        and isinstance(entry, dict)
        and entry.get("dtype") in (*FP8_FORMATS.values(), *FP8_FNUZ_TAGS)
        and len(entry.get("shape") or ()) == 2
        and key[: -len(".weight")] not in scaled
    )
    if unscaled:
        problems.append(
            f"{len(unscaled)} fp8 weight matrix(es) without a .scale_weight next to scaled ones "
            f"(e.g. {unscaled[0]}), so their scale is unknown"
        )
    if len(formats) > 1:
        problems.append(f"scaled weights in both {' and '.join(sorted(formats))}")
    if problems:
        return None, [f"{p}; {_UNMARKED_HINT}" for p in problems[:3]]
    return formats.pop(), []


def _plain_fp8_scan(header: dict) -> Optional[ComfyQuantScan]:
    fp8 = {
        key: entry
        for key, entry in header.items()
        if isinstance(entry, dict) and entry.get("dtype") in (*FP8_FORMATS.values(), *FP8_FNUZ_TAGS)
    }
    dtypes = {entry.get("dtype") for entry in fp8.values()}
    if len(dtypes) != 1 or dtypes & set(FP8_FNUZ_TAGS):
        return None
    fmt = next(f for f, d in FP8_FORMATS.items() if d in dtypes)
    scan = ComfyQuantScan(plain_fp8 = True)
    for key, entry in sorted(fp8.items()):
        if key.endswith(".weight") and len(entry.get("shape") or ()) == 2:
            name = key[: -len(".weight")]
            scan.layers[name] = ComfyQuantLayer(name, fmt, unit_scale = True)
    return scan if scan.layers else None


def scan_comfy_quant(
    path: Optional[str],
    *,
    plain_fp8: bool = False,
    resolved_component: bool = False,
) -> Optional[ComfyQuantScan]:
    """Torch-free, never raises; None for a plain checkpoint (plain_fp8: unscaled fp8 reads as unit-scale layers)."""
    # Cache blobs have no suffix; the component spec was suffix-checked before resolution.
    if not path or (not resolved_component and not str(path).lower().endswith(".safetensors")):
        return None
    if not os.path.isfile(path):
        return None
    try:
        header, base = _read_header(str(path))
    except Exception:  # noqa: BLE001 -- not ours to diagnose; from_single_file will
        return None
    metadata = header.pop("__metadata__", None) or {}
    keys = set(header)
    declared: dict = {}
    tabled: set = set()
    unreadable: list = []
    scan = ComfyQuantScan()
    for key, entry in header.items():
        if not key.endswith(COMFY_QUANT_SUFFIX):
            continue
        name = key[: -len(COMFY_QUANT_SUFFIX)]
        try:
            declared[name] = _read_json_tensor(str(path), entry, base)
        except Exception:  # noqa: BLE001
            unreadable.append(name)
    raw_meta = metadata.get(QUANT_METADATA_KEY) if isinstance(metadata, dict) else None
    if raw_meta:
        # ComfyUI lets the header's table win over per-layer tensors.
        try:
            table = json.loads(raw_meta).get("layers") or {}
            declared.update({str(k): v for k, v in table.items()})
            tabled = set(map(str, table))
        except Exception:  # noqa: BLE001
            scan.problems.append(f"unreadable {QUANT_METADATA_KEY} header")
    marker_key = legacy_marker_key(keys)
    if marker_key is not None and not raw_meta:
        scan.legacy_scaled_fp8 = True
        marker = str(header[marker_key].get("dtype", ""))
        fmt = "float8_e5m2" if marker == "F8_E5M2" else "float8_e4m3fn"
        legacy = {"format": fmt}
        if _numel(header[marker_key]) == 2:
            # legacy convention: a 2-element marker declares every layer of the file full precision
            legacy[FULL_PRECISION_MM_KEY] = True
        for key in keys:
            if key.endswith(".scale_weight"):
                declared.setdefault(key[: -len(".scale_weight")], dict(legacy))
    elif not declared and not raw_meta and any(k.endswith(".scale_weight") for k in keys):
        fmt, problems = _unmarked_scaled_fp8(header, keys)
        if problems:
            scan.problems.extend(problems)
            return scan
        scan.unmarked_scaled_fp8 = True
        for key in keys:
            if key.endswith(".scale_weight"):
                declared[key[: -len(".scale_weight")]] = {"format": fmt}

    for name in [n for n in declared if n + ".weight" not in keys]:
        for prefix in _DECLARATION_PREFIXES:
            full = prefix + name
            # Only the header's table replaces a layer's own mark; two marks of one kind stay refused.
            if full + ".weight" in keys and (
                full not in declared or (name in tabled and full not in tabled)
            ):
                declared[full] = declared.pop(name)
                if name in tabled:
                    tabled.add(full)
                break
    scan.problems.extend(
        f"{name}: unreadable comfy_quant declaration" for name in unreadable if name not in tabled
    )
    scaled = {
        key[: -len(suffix)] for key in keys for suffix in _SCALE_SUFFIXES if key.endswith(suffix)
    }
    for name in sorted(scaled - set(declared)):
        # Undeclared scales: only an fp8 weight with a plain weight_scale has one meaning.
        weight = header.get(name + ".weight") or {}
        dtype = weight.get("dtype")
        fmt = next((f for f, d in FP8_FORMATS.items() if d == dtype), None)
        extra = [
            s
            for s in _SCALE_SUFFIXES
            if name + s in keys and s not in (".weight_scale", ".input_scale")
        ]
        if fmt is not None and name + ".weight_scale" in keys and not extra:
            declared[name] = {"format": fmt}
        else:
            scan.problems.append(
                f"{name}: scale tensors with no quantization format declared (weight {dtype})"
            )
    if not declared and not scan.problems and not scan.legacy_scaled_fp8:
        return _plain_fp8_scan(header) if plain_fp8 else None

    unsupported: dict = {}
    for name, raw in sorted(declared.items()):
        weight = header.get(name + ".weight")
        raw = _formatless_int8(raw, weight)
        fmt, convrot, group = _layer_conf(raw)
        why = None
        if (
            fmt in FP8_FORMATS
            and not convrot
            and _stored_unquantized(str(path), name, header, base)
        ):
            scan.unquantized.append(name)
            continue
        if fmt in GROUPED_BITS:
            why = grouped_layer_problem(name, raw, header, _SCALE_SUFFIXES)
            if why:
                scan.problems.append(f"{name}: {why}")
            else:
                bits, group, rotation = grouped_conf(raw)
                scan.layers[name] = ComfyQuantLayer(
                    name,
                    INT8_TENSORWISE,
                    True,
                    int(rotation),
                    packed_bits = int(bits),
                    group_size = int(group),
                    packed_format = fmt,
                    full_precision_mm = _full_precision_mm(raw),
                )
            continue
        if fmt == CONVROT_W4A4:
            why = _w4a4_layer_problem(name, raw, weight, header, keys)
            if why:
                scan.problems.append(f"{name}: {why}")
            else:
                scan.layers[name] = ComfyQuantLayer(
                    name,
                    INT8_TENSORWISE,
                    True,
                    _w4a4_group(raw),
                    packed_int4 = True,
                    packed_bits = 4,
                    group_size = plain_int4_group(2 * int(weight["shape"][1])),
                    full_precision_mm = _full_precision_mm(raw),
                )
            continue
        if fmt is None:
            why = "no format"
        elif fmt not in _CONSUMED:
            unsupported[fmt] = unsupported.get(fmt, 0) + 1
            continue
        elif weight is None:
            why = f"{fmt} declared but there is no {name}.weight"
        elif len(weight.get("shape") or ()) != 2:
            why = f"{fmt} weight of shape {weight.get('shape')} (only 2-D linears are supported)"
        elif fmt in BLOCK_SIZES:
            why = (
                f"ConvRot on {fmt}" if convrot else _block_layer_problem(name, fmt, weight, header)
            )
        elif fmt == INT8_TENSORWISE and weight.get("dtype") != "I8":
            why = f"int8_tensorwise weight stored as {weight.get('dtype')}"
        elif fmt in FP8_FORMATS and weight.get("dtype") not in ("U8", FP8_FORMATS[fmt]):
            why = f"{fmt} weight stored as {weight.get('dtype')}"
        elif convrot and fmt != INT8_TENSORWISE:
            why = f"ConvRot on {fmt}"
        elif convrot and not _is_power_of_four(group):
            why = f"ConvRot group {group!r} is not a power of 4"
        elif convrot and int(weight["shape"][1]) % int(group):
            why = f"in_features {weight['shape'][1]} not divisible by ConvRot group {group}"
        else:
            scale = header.get(name + ".weight_scale") or header.get(name + ".scale_weight")
            rows = int(weight["shape"][0])
            n = 1
            for d in (scale or {}).get("shape") or ():
                n *= int(d)
            if scale is None:
                why = f"{fmt} declared but {name}.weight_scale is missing"
            elif n not in (1, rows):
                why = f"weight_scale of shape {scale.get('shape')} for {rows} rows (block scales)"
            else:
                leftover = [
                    s
                    for s in _SCALE_SUFFIXES
                    if name + s in keys and _LEGACY_RENAME.get(s, s) not in _CONSUMED[fmt]
                ]
                if leftover:
                    why = (
                        f"{fmt} layer carries {', '.join(leftover)}, which this format does not use"
                    )
        if why:
            scan.problems.append(f"{name}: {why}")
            continue
        scan.layers[name] = ComfyQuantLayer(
            name,
            fmt,
            convrot,
            int(group) if convrot else 0,
            full_precision_mm = _full_precision_mm(raw),
        )
    for fmt, count in sorted(unsupported.items()):
        scan.problems.append(f"{count} layer(s) in ComfyUI format {fmt!r}")
    return scan


_DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2FNUZ": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "BOOL": 1,
}


# Original-layout names of fp32-kept modules (Wan's time_embedding loads as time_embedder).
_KEEP_FP32_ORIGINAL_ALIASES = {"time_embedder": ("time_embedding",)}


def keeps_fp32(name: str, keep_fp32: Any = ()) -> bool:
    keep = tuple(keep_fp32 or ())
    tokens = str(name).split(".")
    return any(t in tokens for m in keep for t in (m, *_KEEP_FP32_ORIGINAL_ALIASES.get(m, ())))


def keep_fp32_modules_for(fam: Any) -> tuple:
    try:
        import diffusers
        cls = getattr(diffusers, getattr(fam, "transformer_class", None) or "", None)
        keep = getattr(cls, "_keep_in_fp32_modules", None) or ()
    except Exception:  # noqa: BLE001 -- unknown class: nothing excluded
        return ()
    return (keep,) if isinstance(keep, str) else tuple(keep)


def fp8_stored_by_header(
    fmt: str,
    shape: Any,
    name: str = "",
    keep_fp32: Any = (),
) -> bool:
    """RAM estimate and planner share this rule; the loader only widens, charged live."""
    return fmt in FP8_FORMATS and len(shape or ()) == 2 and not keeps_fp32(name, keep_fp32)


def _packed_runs(fmt: str, target: Any) -> bool:
    from .diffusion_packed_block import packed_block_runs_on
    return packed_block_runs_on(fmt, target)


def packed_block_by_header(
    fmt: str,
    shape: Any,
    name: str = "",
    keep_fp32: Any = (),
) -> bool:
    """Whether fp8 storage may keep nvfp4/mxfp8 packed if no native runtime; key-mapped, mixed-smoothing splits widen."""
    from .diffusion_packed_block import packed_block_enabled
    return (
        fmt in BLOCK_SIZES
        and len(shape or ()) == 2
        and not keeps_fp32(name, keep_fp32)
        and packed_block_enabled()
    )


def comfy_resident_mib(
    path: Optional[str],
    scan: Optional[ComfyQuantScan] = None,
    *,
    keep_int8: bool,
    keep_fp8: bool,
    fp8_stored: bool = False,
    keep_nvfp4: bool = False,
    keep_mxfp8: bool = False,
    compute_bytes: int = 2,
    keep_key: Any = None,
    exclude_tokens: Any = (),
    min_features: int = 0,
    fp8_divisible: int = 0,
    block_divisible: Optional[dict] = None,
    key_map: Any = None,
    keep_fp32: Any = (),
    keep_fp32_bytes: Optional[int] = None,
    target: Any = None,
    grouped_packed: bool = False,
    widened: Any = None,
) -> Optional[int]:
    """Header-only estimate of resident bytes after load; the file name is no guide. None if unreadable."""
    fp32_bytes = compute_bytes if keep_fp32_bytes is None else int(keep_fp32_bytes)
    try:
        scan = scan if scan is not None else scan_comfy_quant(path)
        if scan is None:
            return None
        header, _base = _read_header(str(path))
    except Exception:  # noqa: BLE001 -- unknown size: the caller keeps its own estimate
        return None
    header.pop("__metadata__", None)

    def _fits(shape: Any, divisible: int) -> bool:
        if len(shape or ()) != 2:
            return False
        out_f, in_f = (int(d) for d in shape)
        if min(out_f, in_f) < min_features:
            return False
        return not divisible or not (out_f % divisible or in_f % divisible)

    def _names(key: str, shape: Any) -> list:
        # Loader names lack the prefix: with it, "diffusion_model" would match the excluded "_mod".
        names = [without_container_prefix(key)]
        if key_map is not None:
            try:
                names = [k for k, _rows in key_map(key, tuple(shape or ()))] or names
            except ValueError:
                pass
        return names

    def _excluded(key: str, shape: Any) -> bool:
        return any(t in n for n in _names(key, shape) for t in exclude_tokens)

    def _bytes(key: str, shape: Any) -> int:
        if keep_fp32 and any(keeps_fp32(n, keep_fp32) for n in _names(key, shape)):
            return fp32_bytes
        return compute_bytes

    def _logical(fmt: str, shape: Any) -> Any:
        if fmt == NVFP4 and len(shape or ()) == 2:
            return (int(shape[0]), int(shape[1]) * 2)
        return shape

    kept = {}
    for name, layer in scan.layers.items():
        shape = (header.get(name + ".weight") or {}).get("shape")
        if layer.packed_bits and len(shape or ()) == 2:
            shape = (int(shape[0]), int(shape[1]) * 8 // layer.packed_bits)
        if widened is not None and widened(name + ".weight"):
            kept[name + ".weight"] = False
            continue
        kept[name + ".weight"] = (
            layer.format == INT8_TENSORWISE
            # a forced packed load keeps W4A8 / W6A8 packed without an int8 runtime
            and (keep_int8 or bool(grouped_packed and layer.packed_bits))
            and not _excluded(name + ".weight", shape)
            and _fits(shape, 0)
        ) or (
            (layer.format == FP8_E4M3 and keep_fp8 and _fits(shape, fp8_divisible))
            or (
                fp8_stored
                and all(
                    fp8_stored_by_header(layer.format, shape, n, keep_fp32)
                    for n in _names(name + ".weight", shape)
                )
            )
            or (
                fp8_stored
                and key_map is None
                and packed_block_by_header(layer.format, shape, name + ".weight", keep_fp32)
                and _packed_runs(layer.format, target)
            )
            or (
                {NVFP4: keep_nvfp4, MXFP8: keep_mxfp8}.get(layer.format, False)
                # input smoothing has no runtime Linear: the loader dequantizes such a layer
                and name + ".pre_quant_scale" not in header
                and _fits(
                    _logical(layer.format, shape), (block_divisible or {}).get(layer.format, 0)
                )
            )
        )
    packed = {name + ".weight" for name, layer in scan.layers.items() if layer.format == NVFP4}
    # Plain int4 has no step tensors in the file; a packed load makes them.
    made_steps = {
        name + ".weight": 2 / layer.group_size
        for name, layer in scan.layers.items()
        if layer.packed_int4
    }
    grouped = {
        name + ".weight": 8 / layer.packed_bits
        for name, layer in scan.layers.items()
        if layer.packed_bits
    }
    total = 0
    for key, entry in header.items():
        if keep_key is not None and not keep_key(key):
            continue
        shape = entry.get("shape") or ()
        numel = 1
        for d in shape:
            numel *= int(d)
        dtype = str(entry.get("dtype", ""))
        stored = numel * _DTYPE_BYTES.get(dtype, 2)
        if key in grouped:
            if kept[key]:
                total += (
                    stored + int(stored * made_steps.get(key, 0))
                    if grouped_packed
                    else int(stored * grouped[key])
                )
            else:
                total += int(numel * grouped[key]) * _bytes(key, shape)
        elif key in kept:
            if kept[key]:
                total += stored
            else:
                total += numel * _bytes(key, shape) * (2 if key in packed else 1)
        elif key.endswith(COMFY_QUANT_SUFFIX) or any(key.endswith(s) for s in _SCALE_SUFFIXES):
            total += stored
        elif dtype.startswith(("F", "BF")):
            total += numel * _bytes(key, shape)
        else:
            total += stored
    return -(-total // (1024 * 1024)) if total > 0 else None


def _numel(entry: Optional[dict]) -> int:
    n = 1
    for d in (entry or {}).get("shape") or ():
        n *= int(d)
    return n


def _block_layer_problem(name: str, fmt: str, weight: dict, header: dict) -> Optional[str]:
    rows, stored = (int(d) for d in weight["shape"])
    if fmt == NVFP4:
        if weight.get("dtype") != "U8":
            return f"nvfp4 weight stored as {weight.get('dtype')}"
        cols = stored * 2
    else:
        if weight.get("dtype") not in ("F8_E4M3", "U8"):
            return f"mxfp8 weight stored as {weight.get('dtype')}"
        cols = stored
    block = BLOCK_SIZES[fmt]
    if cols % block:
        return f"{fmt} weight with {cols} columns (not a multiple of {block})"
    scale = header.get(name + ".weight_scale")
    want = ("F8_E4M3", "U8") if fmt == NVFP4 else ("F8_E8M0", "U8")
    if scale is None:
        return f"{fmt} declared but {name}.weight_scale is missing"
    if scale.get("dtype") not in want:
        return f"{fmt} block scales stored as {scale.get('dtype')}"
    if _numel(scale) != tiled_scale_numel(rows, cols // block):
        return f"{fmt} block scales of shape {scale.get('shape')} for a {rows}x{cols} weight (not the 128x4 tiled layout)"
    if fmt == NVFP4:
        second = header.get(name + ".weight_scale_2")
        if second is None or _numel(second) != 1:
            return f"nvfp4 needs a scalar {name}.weight_scale_2"
        smooth = header.get(name + ".pre_quant_scale")
        if smooth is not None and _numel(smooth) != cols:
            return f"pre_quant_scale of shape {smooth.get('shape')} for {cols} input features"
    entry = header.get(name + ".input_scale")
    if entry is not None and _numel(entry) != 1:
        return f"input_scale of shape {entry.get('shape')} (only a per-tensor scale is supported)"
    leftover = [
        s
        for s in _SCALE_SUFFIXES
        if name + s in header and _LEGACY_RENAME.get(s, s) not in _CONSUMED[fmt]
    ]
    if leftover:
        return f"{fmt} layer carries {', '.join(leftover)}, which this format does not use"
    return None


def _is_power_of_four(size: Any) -> bool:
    from .diffusion_convrot import is_power_of_four
    return is_power_of_four(size)


def _hosted_file_error(filename: str, metadata: Any) -> Optional[str]:
    from .prequant_safetensors import UNSLOTH_FORMAT_KEY, UNSLOTH_METADATA_KEY

    if not metadata.get(UNSLOTH_FORMAT_KEY):
        return None
    try:
        stated = json.loads(metadata.get(UNSLOTH_METADATA_KEY) or "{}")
        if nvfp4_blocked(stated["scheme"]):
            return nvfp4_checkpoint_disabled_message()
        base, scheme = stated["base_model_id"], str(stated["scheme"]).upper()
    except (KeyError, TypeError, ValueError):
        return None
    part = str(stated.get("component") or "transformer").replace("_", " ")
    knob = "Text encoder precision" if part.startswith("text encoder") else "Precision"
    return (
        f"{filename or 'This checkpoint'} is Unsloth's own {scheme} {part} for {base}, which Unsloth loads by itself "
        f"and not as a file. Pick {base} and set {knob} to {scheme} instead."
    )


def foreign_quant_format(keys: Any) -> Optional[str]:
    ends = {key.rsplit(".", 1)[-1] for key in keys}
    if "SCB" in ends:
        return "bitsandbytes INT8"
    if any(".quant_state.bitsandbytes__" in key for key in keys):
        return "bitsandbytes 4-bit"
    if any(end.startswith("_weight_") for end in ends):
        return "TorchAO"
    if {"qweight", "wscales"} <= ends or {"svdq_l1", "svdq_l2"} <= ends:
        return "SVDQuant"
    if {"scales", "biases"} <= ends:
        return "MLX"
    if any(key.endswith(".weight._data") for key in keys):
        return "Quanto"
    return None


def foreign_quant_error(
    keys: Any,
    filename: str = "",
    metadata: Any = None,
) -> Optional[str]:
    own = _hosted_file_error(filename, metadata or {})
    if own:
        return own
    fmt = foreign_quant_format(keys)
    if fmt is None:
        return None
    return (
        f"{filename or 'This checkpoint'} is quantized in the {fmt} format, which Unsloth cannot load from a "
        "single file. Pick a GGUF, FP8, INT8 or BF16 file of this model instead."
    )


def comfy_quant_error(scan: Optional[ComfyQuantScan], filename: str = "") -> Optional[str]:
    if scan is None or not scan.problems:
        return None
    shown = "; ".join(scan.problems[:4])
    more = f" (and {len(scan.problems) - 4} more)" if len(scan.problems) > 4 else ""
    return (
        f"{filename or 'This checkpoint'} is a ComfyUI-quantized checkpoint Unsloth cannot run "
        f"faithfully: {shown}{more}. Supported ComfyUI formats are int8_tensorwise (with or "
        "without ConvRot), convrot_w4a4, asym_w4a8_int8, w6a8_int8, float8_e4m3fn, float8_e5m2, nvfp4 and mxfp8; use the bf16 file, a GGUF, "
        "or Unsloth's own int8 / fp8 transformer quantization instead."
    )


def _header_of(path: Optional[str]) -> dict:
    try:
        return _read_header(str(path))[0]
    except Exception:  # noqa: BLE001 -- not ours to diagnose; from_single_file will report it
        return {}


def refuse_comfy_quant(path: Optional[str], *, plain_fp8: bool = False) -> Optional[ComfyQuantScan]:
    name = os.path.basename(str(path or ""))
    scan = scan_comfy_quant(path, plain_fp8 = plain_fp8)
    header = _header_of(path)
    problem = foreign_quant_error(header, name, header.get("__metadata__")) or comfy_quant_error(
        scan, name
    )
    if problem:
        raise ValueError(problem)
    return scan


def _nbytes(tensors: Any) -> int:
    return sum(int(t.numel()) * int(t.element_size()) for t in tensors)


def _charge_contiguous(tensor: Any) -> None:
    if not tensor.is_contiguous():
        from .diffusion_single_file_converters import charge_host_ram
        charge_host_ram(_nbytes([tensor]))


def _dequant(codes: Any, scale: Any, group: int, dtype: Any) -> Any:
    """codes * scale in float32, ConvRot rotation undone, cast to dtype."""
    import torch

    from .diffusion_single_file_converters import charge_host_ram

    rows = codes.shape[0]
    out_size = torch.empty((), dtype = dtype).element_size()
    if not group and codes.dim() == 2 and rows and fused_dequant_enabled():
        cols = codes.shape[1]
        step = chunk_rows(rows, cols, codes.device)
        if step:
            # Row chunks into the output: the output plus one float32 chunk is the peak.
            charge_host_ram(codes.numel() * out_size + step * cols * 4)
            return dequant_rows(
                codes,
                scale.to(torch.float32).reshape(-1).expand(rows),
                dtype,
                lambda c: c.to(torch.float32, copy = True),
                triton_ok = False,
            )
    # Peak host bytes per element: the larger of 8 (12 for ConvRot) and 4 plus the output element size.
    charge_host_ram(codes.numel() * max(12 if group else 8, 4 + out_size))
    weight = codes.to(torch.float32) * scale.to(torch.float32).reshape(-1, 1).expand(rows, 1)
    if group:
        from .diffusion_convrot import build_convrot_hadamard

        # The file holds W @ blockdiag(H).T; H is symmetric and orthogonal, so W = that @ H.
        h = build_convrot_hadamard(group, device = weight.device, dtype = torch.float32)
        cols = weight.shape[1]
        weight = (weight.reshape(rows, cols // group, group) @ h).reshape(rows, cols)
    return weight.to(dtype)


@dataclass
class _BlockWeight:
    """Row segments (codes, plain scales, extras) from one or more layers."""

    fmt: str
    parts: list


def _dequant_parts(fmt: str, parts: list, dtype: Any) -> Any:
    import torch

    from .diffusion_comfy_block import dequant_block

    dense = [
        dequant_block(
            fmt,
            codes,
            scale,
            tensor_scale = extra.get("tensor_scale"),
            pre_quant_scale = extra.get("pre_quant_scale"),
            dtype = dtype,
        )
        for codes, scale, extra in parts
    ]
    if len(dense) == 1:
        return dense[0]
    from .diffusion_single_file_converters import charge_host_ram

    charge_host_ram(_nbytes(dense))
    return torch.cat(dense)


def _block_runtime_args(value: "_BlockWeight") -> Optional[tuple]:
    """Segments share input: take the largest static input_scale (none clips); any missing means dynamic."""
    import torch

    extras = [extra for _c, _s, extra in value.parts]
    if len(value.parts) > 1:
        from .diffusion_single_file_converters import charge_host_ram
        charge_host_ram(
            _nbytes([c for c, _s, _e in value.parts]) + _nbytes([s for _c, s, _e in value.parts])
        )
    codes = (
        torch.cat([c for c, _s, _e in value.parts]) if len(value.parts) > 1 else value.parts[0][0]
    )
    scale = (
        torch.cat([s for _c, s, _e in value.parts]) if len(value.parts) > 1 else value.parts[0][1]
    )
    if value.fmt == MXFP8:
        return codes, scale, None, None
    tensor_scales = {e.get("tensor_scale") for e in extras}
    input_scales = [e.get("input_scale") for e in extras]
    if len(tensor_scales) != 1 or None in tensor_scales:
        return None
    if any(e.get("pre_quant_scale") is not None for e in extras):
        return None
    return codes, scale, tensor_scales.pop(), None if None in input_scales else max(input_scales)


def _int8_tensor(name: str, codes: Any, scale: Any, dtype: Any) -> Optional[Any]:
    import torch

    from .prequant_native import native_unflatten

    rows, cols = codes.shape
    dtype_name = str(dtype).replace("torch.", "")
    entry = {
        "_type": "Int8Tensor",
        "_data": {
            "act_quant_kwargs": {
                "_type": "QuantizeTensorToInt8Kwargs",
                "_data": {
                    "granularity": {"_type": "PerRow", "_data": {"dim": -1}},
                    "mapping_type": {"_type": "MappingType", "_data": "SYMMETRIC"},
                    "reduce_range": False,
                },
            },
            "reduce_range": False,
            "block_size": [1, cols],
            "dtype": {"_type": "torch.dtype", "_data": dtype_name},
        },
        "_tensor_data_names": ["zero_point", "qdata", "scale"],
    }
    stem = name.rsplit(".", 1)[0]
    _charge_contiguous(codes)
    tensors = {
        f"{stem}._weight_qdata": codes.contiguous(),
        f"{stem}._weight_scale": scale.to(torch.float32).reshape(rows, 1).contiguous(),
        f"{stem}._weight_zero_point": torch.zeros((rows, 1), dtype = torch.int8),
    }
    raw = {"tensor_names": json.dumps([name]), name: json.dumps(entry)}
    rebuilt = native_unflatten(tensors, raw)
    return None if rebuilt is None else rebuilt[name]


def _fp8_tensor(
    name: str,
    codes: Any,
    scale: Any,
    dtype: Any,
    fast_accum: Optional[bool] = None,
) -> Optional[Any]:
    """Torchao per-row Float8Tensor, dynamic per-row fp8 activations (1e-12 floor); per-tensor scales repeat per row."""
    import torch

    from .diffusion_transformer_quant import _resolve_fast_accum
    from .prequant_native import native_unflatten

    rows, cols = codes.shape
    dtype_name = str(dtype).replace("torch.", "")
    kernel = {"_type": "KernelPreference", "_data": "TORCH"}
    entry = {
        "_type": "Float8Tensor",
        "_data": {
            "block_size": [1, cols],
            "mm_config": {
                "_type": "Float8MMConfig",
                "_data": {
                    "emulate": False,
                    "use_fast_accum": bool(_resolve_fast_accum(fast_accum)),
                    "pad_inner_dim": False,
                },
            },
            "act_quant_kwargs": {
                "_type": "QuantizeTensorToFloat8Kwargs",
                "_data": {
                    "float8_dtype": {"_type": "torch.dtype", "_data": FP8_E4M3},
                    "granularity": {"_type": "PerRow", "_data": {"dim": -1}},
                    "mm_config": None,
                    "hp_value_lb": 1e-12,
                    "hp_value_ub": None,
                    "kernel_preference": kernel,
                },
            },
            "kernel_preference": kernel,
            "dtype": {"_type": "torch.dtype", "_data": dtype_name},
        },
        "_tensor_data_names": ["qdata", "scale"],
    }
    stem = name.rsplit(".", 1)[0]
    _charge_contiguous(codes)
    tensors = {
        f"{stem}._weight_qdata": codes.contiguous(),
        f"{stem}._weight_scale": scale.to(torch.float32)
        .reshape(-1, 1)
        .expand(rows, 1)
        .contiguous(),
    }
    raw = {"tensor_names": json.dumps([name]), name: json.dumps(entry)}
    rebuilt = native_unflatten(tensors, raw)
    return None if rebuilt is None else rebuilt[name]


def _mapping(transformer_cls: Any) -> tuple[Any, Any]:
    from diffusers.loaders import single_file_model as sfm

    from .diffusion_single_file_converters import CONVERTERS

    # Ahead of diffusers' own: its Krea 2 converter (0.41) strips only model.diffusion_model.
    own = CONVERTERS.get(getattr(transformer_cls, "__name__", ""))
    if own is not None:
        return own, sfm
    name = sfm._get_single_file_loadable_mapping_class(transformer_cls)
    entry = sfm.SINGLE_FILE_LOADABLE_CLASSES.get(name or "")
    if not entry:
        # Registers Studio's converters for classes diffusers lacks; the hosted prequant route skips that step.
        try:
            from .diffusion import _register_unregistered_single_file_classes
            _register_unregistered_single_file_classes()
        except Exception:  # noqa: BLE001 -- nothing more to register: refused below
            pass
        name = sfm._get_single_file_loadable_mapping_class(transformer_cls)
        entry = sfm.SINGLE_FILE_LOADABLE_CLASSES.get(name or "")
    if not entry:
        raise ValueError(f"{transformer_cls.__name__} has no single-file converter")
    if getattr(transformer_cls, "__name__", "") == "Flux3Transformer2DModel":
        return _flux3_split_fused_qkv(entry["checkpoint_mapping_fn"]), sfm
    return entry["checkpoint_mapping_fn"], sfm


def _flux3_split_fused_qkv(mapping_fn: Any) -> Any:
    """Splits ComfyUI's fused FLUX.3 qkv into equal row thirds (no GQA); per-row int8 scales split too."""
    import functools

    @functools.wraps(mapping_fn)
    def convert(checkpoint, **kwargs):
        for key in [k for k in checkpoint if k.endswith(".qkv.weight")]:
            value = checkpoint.pop(key)
            rows = value.shape[0] // 3
            if rows * 3 != value.shape[0]:
                raise ValueError(f"{key}: {value.shape[0]} rows do not split into q, k and v")
            stem = key[: -len("qkv.weight")]
            for index, part in enumerate(("q_proj", "k_proj", "v_proj")):
                checkpoint[f"{stem}{part}.weight"] = value[index * rows : (index + 1) * rows]
        for key in [k for k in checkpoint if k.endswith(".comfy_attention.config")]:
            del checkpoint[key]  # ComfyUI's attention-backend hint, not a weight
        return mapping_fn(checkpoint, **kwargs)

    return convert


def _decode_rows(
    name: str,
    tagged: Any,
    sources: list,
    width: Optional[int] = None,
) -> list:
    """``[(source index, first row, n rows)]`` for a converted int8 weight; raises if values were transformed."""
    import torch

    if tagged.dtype != torch.float64 or tagged.dim() != 2 or tagged.numel() == 0:
        raise ValueError(f"{name}: the converter changed an int8 weight's dtype or rank")
    col = tagged[:, 0]
    for j in (tagged.shape[1] // 2, tagged.shape[1] - 1):
        if not torch.equal(col, tagged[:, j]):
            raise ValueError(f"{name}: the converter mixed columns of an int8 weight")
    # Pure Python on one list: per-weight tensor ops each wake the intra-op pool and cost more than the decode.
    segments: list = []
    for value in col.tolist():
        if value < 0 or value != int(value):
            raise ValueError(f"{name}: the converter transformed int8 weight values")
        i, r = divmod(int(value), int(_TAG))
        if i >= len(sources) or r >= sources[i][1].shape[0]:
            raise ValueError(f"{name}: an int8 row does not decode to a source row")
        if segments and segments[-1][0] == i and segments[-1][1] + segments[-1][2] == r:
            segments[-1][2] += 1
        else:
            segments.append([i, r, 1])
    if any(
        tagged.shape[1] != (sources[i][1].shape[1] if width is None else width)
        for i, _r, _n in segments
    ):
        raise ValueError(f"{name}: the converter changed an int8 weight's column count")
    return segments


def original_layout(transformer_cls: Any, path: str) -> Optional[dict]:
    """The key map / prepare / dtype hooks for a class with no diffusers single-file converter, or None."""
    name = getattr(transformer_cls, "__name__", "")
    if name == "HunyuanVideo15Transformer3DModel":
        from .video_hv15_comfy import comfy_layout
    elif name == "MiniMaxH3Transformer3DModel":
        from .video_minimax_h3_comfy import comfy_layout
    else:
        return None
    return comfy_layout(path)


def _apply_key_map(
    state: dict,
    kept: list,
    key_map: Any,
    grouped_src: Optional[dict] = None,
    grouped_conv: Optional[dict] = None,
    source_dtype: Optional[dict] = None,
    dense_dtype: Optional[dict] = None,
    full_precision: Optional[set] = None,
    full_precision_sources: Any = (),
    lazy_rows: Optional[dict] = None,
) -> dict:
    """Rename and row-split ``state`` by ``key_map``; kept layers become ``(codes, scale, group, format)``."""
    import torch

    sources = {
        layer.name + ".weight": (codes, scale, layer.group, layer.format)
        for layer, codes, scale, *_extra in kept
    }
    index_of = {layer.name + ".weight": i for i, (layer, *_rest) in enumerate(kept)}

    def take(value: Any, rows: Any) -> Any:
        if rows is None:
            return value
        if isinstance(value, tuple):
            codes, scale, group, fmt = value
            scale = scale.reshape(-1, 1).expand(codes.shape[0], 1)
            return (take(codes, rows), take(scale, rows), group, fmt)
        if value.dtype not in (torch.int8, torch.uint8) and value.element_size() == 1:
            # Concatenation goes through uint8: it is not implemented for float8 on every torch.
            return take(value.view(torch.uint8), rows).view(value.dtype)
        parts = [value[int(r) : int(r) + int(n)] for r, n in rows]
        if len(parts) == 1:
            return parts[0]
        from .diffusion_single_file_converters import charge_host_ram

        charge_host_ram(_nbytes(p for p in parts if not p.is_meta))
        return torch.cat(parts)

    converted: dict = {}
    for key in list(state):
        value = state.pop(key)
        if value is None:
            value = sources.pop(key)
        data = value[0] if isinstance(value, tuple) else value
        rows_total = data.shape[0] if data.dim() else 0
        for new_key, rows in key_map(key, tuple(data.shape)):
            if rows is not None and any(r < 0 or n <= 0 or r + n > rows_total for r, n in rows):
                raise ValueError(f"{key}: row selection {rows} outside its {rows_total} rows")
            converted[new_key] = take(value, rows)
            index = index_of.get(key)
            if lazy_rows is not None and isinstance(value, tuple) and value[0].is_meta:
                lazy_rows[new_key] = [
                    (index, int(r), int(n)) for r, n in (rows or [(0, rows_total)])
                ]
            if full_precision is not None and index in full_precision_sources:
                full_precision.add(new_key)
            if dense_dtype is not None and source_dtype and source_dtype.get(index) is not None:
                dense_dtype[new_key] = source_dtype[index]
            if grouped_conv is not None and grouped_src and index in grouped_src:
                selection = (
                    [slice(0, rows_total)]
                    if rows is None
                    else [slice(int(r), int(r) + int(n)) for r, n in rows]
                )
                rows_packed = _grouped_rows([(index, sl) for sl in selection], kept, grouped_src)
                if rows_packed is not None:
                    grouped_conv[new_key] = rows_packed
    return converted


def _grouped_rows(selection: list, sources: list, grouped_src: dict) -> Optional[tuple]:
    """``(packed, steps, codebook, bits, group)`` for the selected rows, or None if one packed weight cannot hold them."""
    import torch

    if not selection or any(i not in grouped_src for i, _sl in selection):
        return None
    kinds = {(sources[i][0].packed_bits, sources[i][0].group_size) for i, _sl in selection}
    if len(kinds) != 1:
        return None
    books = [grouped_src[i][2] for i, _sl in selection]
    first = books[0]
    for other in books[1:]:
        if (first is None) != (other is None) or (
            first is not None and not torch.equal(first, other)
        ):
            return None
    bits, group = kinds.pop()
    qdata = [grouped_src[i][0][sl] for i, sl in selection]
    steps = [grouped_src[i][1][sl] for i, sl in selection]
    if len(selection) > 1:
        from .diffusion_single_file_converters import charge_host_ram
        charge_host_ram(_nbytes(qdata) + _nbytes(steps))
    return (
        qdata[0] if len(qdata) == 1 else torch.cat(qdata),
        steps[0] if len(steps) == 1 else torch.cat(steps),
        first,
        bits,
        group,
    )


def comfy_torchao_quantized(model: Any) -> bool:
    info = getattr(model, "_unsloth_comfy_quant", None) or {}
    return "torchao" in (info.get("backend"), info.get("fp8_backend"))


def comfy_int8_backend(
    target: Any,
    family: Optional[str],
    base_repo: Optional[str] = None,
    *,
    offload: bool = False,
    lora: bool = False,
) -> Optional[str]:
    """int8: torchao if resident, native if offloaded or for storage if neither runs (never with LoRA), None=bf16."""
    if (os.environ.get(COMFY_INT8_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    try:
        from .diffusion_transformer_quant import (
            TQ_INT8,
            int8_storage_scheme,
            native_quant_scheme,
            select_transformer_quant_scheme,
        )

        if native_quant_scheme(target, TQ_INT8, family = family, offload = offload) == TQ_INT8:
            return "native"
        if not offload and (
            select_transformer_quant_scheme(target, TQ_INT8, family = family, base_repo = base_repo)
            == TQ_INT8
        ):
            return "torchao"
        if not lora and int8_storage_scheme(target, family, offload = offload) == TQ_INT8:
            return "native"
    except Exception:  # noqa: BLE001 -- an unanswerable probe takes the exact dense path
        pass
    return None


def comfy_fp8_backend(
    target: Any,
    family: Optional[str],
    base_repo: Optional[str] = None,
    *,
    offload: bool = False,
    torchao_offload: bool = False,
) -> Optional[str]:
    """fp8 runtime "torchao", "native" or None (e.g. torchao under model offload, or UNSLOTH_DIFFUSION_COMFY_FP8=0)."""
    if (os.environ.get(COMFY_FP8_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    try:
        import torch

        from .diffusion_transformer_quant import (
            TQ_FP8,
            native_quant_scheme,
            select_transformer_quant_scheme,
        )

        if native_quant_scheme(target, TQ_FP8, family = family, offload = offload) == TQ_FP8:
            return "native"
        if (
            (not offload or torchao_offload)
            and getattr(target, "dtype", None) is torch.bfloat16
            and select_transformer_quant_scheme(target, TQ_FP8, family = family, base_repo = base_repo)
            == TQ_FP8
        ):
            return "torchao"
    except Exception:  # noqa: BLE001 -- an unanswerable probe takes the exact dense path
        pass
    return None


FP8_STORED_ATTR = "_unsloth_fp8_stored"
# On a denoiser whose stored layers were checked with a LoRA beside them.
FP8_STORED_TAKES_LORA_ATTR = "_unsloth_fp8_stored_takes_lora"


def fp8_stored_layers(model: Any) -> int:
    """Count of fp8-stored Linears."""
    try:
        return int(getattr(model, FP8_STORED_ATTR, 0) or 0)
    except (TypeError, ValueError):
        return 0


def full_precision_layers(model: Any) -> int:
    """Count of full_precision_matrix_mult layers kept compact (they cannot carry a LoRA)."""
    try:
        return int(getattr(model, FULL_PRECISION_ATTR, 0) or 0)
    except (TypeError, ValueError):
        return 0


def pipe_fp8_stored_layers(pipe: Any) -> int:
    from .diffusion_grouped_int8 import grouped_packed_layers
    from .diffusion_packed_block import packed_block_layers
    return sum(
        fp8_stored_layers(getattr(pipe, attr, None))
        + packed_block_layers(getattr(pipe, attr, None))
        + grouped_packed_layers(getattr(pipe, attr, None))
        for attr in ("transformer", "transformer_2")
    )


def fp8_storage_disabled() -> bool:
    return (os.environ.get(FP8_STORAGE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def fp8_storage_forced() -> bool:
    return (os.environ.get(FP8_STORAGE_ENV) or "").strip().lower() in ("1", "on", "true", "yes")


def fp8_storage_wanted(
    target: Any = None,
    *,
    lora: bool = False,
    offload: bool = False,
    widened_mib: Optional[int] = None,
    host_available_mib: Optional[int] = None,
) -> bool:
    """Store fp8 only if widening would offload (MPS: overrun the resident margin) or eat the host reserve."""
    if not comfy_fp8_storage(target, lora = lora):
        return False
    if fp8_storage_forced() or offload:
        return True
    if widened_mib is None or host_available_mib is None:
        return False
    return int(widened_mib) + FP8_STORAGE_HOST_RESERVE_MIB > int(host_available_mib)


def fp8_widen_chosen(
    target: Any = None,
    *,
    lora: bool = False,
    offload: bool = False,
    widened_mib: Optional[int] = None,
    host_available_mib: Optional[int] = None,
) -> bool:
    """True if widened because it fits with the host reserve free; only such loads are refused against that reserve."""
    if not comfy_fp8_storage(target, lora = lora) or fp8_storage_forced() or offload:
        return False
    if widened_mib is None or host_available_mib is None:
        return False
    return not fp8_storage_wanted(
        target, lora = lora, widened_mib = widened_mib, host_available_mib = host_available_mib
    )


def comfy_fp8_storage(target: Any = None, *, lora: bool = False) -> bool:
    """fp8 storage; off for a LoRA (needs dense Linears), when disabled, or without torch float8 types."""
    if lora or fp8_storage_disabled():
        return False
    try:
        import torch
        return hasattr(torch, "float8_e4m3fn") and hasattr(torch, "float8_e5m2")
    except Exception:  # noqa: BLE001 -- no torch: nothing to store
        return False


def comfy_conversion_record(path: Optional[str]) -> dict:
    """The header record our converter writes, or {} for any other file; never raises."""
    try:
        header, _base = _read_header(str(path))
        raw = (header.get("__metadata__") or {}).get(CONVERSION_RECORD_KEY)
        record = json.loads(raw) if raw else {}
        return record if isinstance(record, dict) else {}
    except Exception:  # noqa: BLE001 -- no record is not an error
        return {}


PREQUANT_SCHEME_FORMATS = {"int8": (INT8_TENSORWISE,), "fp8": (FP8_E4M3,)}


def comfy_prequant_scheme(scan: Optional[ComfyQuantScan]) -> Optional[str]:
    if scan is None or scan.problems or not scan.layers:
        return None
    formats = {layer.packed_format or layer.format for layer in scan.layers.values()}
    for scheme, allowed in PREQUANT_SCHEME_FORMATS.items():
        if formats <= set(allowed):
            return scheme
    return None


def load_comfy_prequant(
    transformer_cls: Any,
    path: str,
    *,
    scheme: str,
    base: str,
    family: Optional[str],
    dtype: Any,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    fast_accum: Optional[bool] = None,
    min_features: Optional[int] = None,
    config_subfolder: str = "transformer",
    logger: Any = None,
) -> Any:
    """Rebuild a ComfyUI prequant on the CPU as Studio's scheme; ValueError for formats it cannot run."""
    name = os.path.basename(str(path))
    scan = scan_comfy_quant(path)
    if scan is None:
        raise ValueError(f"{name} is not a ComfyUI-quantized checkpoint")
    problem = comfy_quant_error(scan, name)
    if problem:
        raise ValueError(problem)
    found = comfy_prequant_scheme(scan)
    if found != scheme:
        raise ValueError(
            f"{name} holds {', '.join(f'{k} x{v}' for k, v in sorted(scan.counts().items()))}, "
            f"not a {scheme} checkpoint"
        )
    if not family:
        raise ValueError(f"{name}: a ComfyUI checkpoint needs the model family to pick its layers")
    record = comfy_conversion_record(path)
    recorded_base = record.get("base_model_id")
    if recorded_base and base:
        from .diffusion_prequant import _same_base_model
        if not _same_base_model(str(recorded_base), str(base)):
            raise ValueError(f"{name} was converted from {recorded_base}, not {base}")
    kwargs = {
        "config": base,
        "subfolder": config_subfolder,
        "torch_dtype": dtype,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
    }
    if hf_token:
        kwargs["token"] = hf_token
    import torch

    if scheme == "fp8" and dtype is not torch.bfloat16:
        raise ValueError(f"{name}: Unsloth's fp8 runtime needs a bfloat16 pipeline, not {dtype}")
    model = load_comfy_quant_transformer(
        transformer_cls,
        path,
        scan,
        kwargs,
        int8_backend = "torchao" if scheme == "int8" else None,
        fp8_backend = "torchao" if scheme == "fp8" else None,
        family = family,
        fast_accum = fast_accum,
        min_features = min_features,
        finalize = False,
        # a prequant runs its scheme's runtime: full-precision layers are not stored here
        full_precision_storage = False,
        logger = logger,
    )
    kept = (getattr(model, "_unsloth_comfy_quant", None) or {}).get(scheme, 0)
    if not kept:
        # never a dense model under a prequant label: the caller falls back to its own quantize path
        raise ValueError(f"{name}: no layer could be rebuilt as a {scheme} weight on this install")
    return model


def _take_layer(state: dict, layer: ComfyQuantLayer, grouped_packed: bool) -> tuple:
    import torch

    from .diffusion_comfy_block import decode_layer
    from .diffusion_single_file_converters import charge_host_ram

    codes = state.pop(layer.name + ".weight")
    packed_parts = None
    if layer.packed_int4:
        scale = state.pop(layer.name + ".weight_scale")
        if grouped_packed:
            from .diffusion_grouped_int8 import plain_int4_parts
            packed_parts = plain_int4_parts(codes)
            codes = torch.empty(
                (int(codes.shape[0]), int(codes.shape[1]) * 2), dtype = torch.int8, device = "meta"
            )
        else:
            codes = unpack_int4_rows(codes)
    elif layer.packed_bits:
        from .diffusion_grouped_int8 import decode_int8_torch

        s_rel = state.pop(layer.name + ".weight_s_rel")
        scale = state.pop(layer.name + ".weight_s_channel").to(torch.float32)
        codebook = state.pop(layer.name + ".weight_codebook", None)
        if codebook is not None:
            codebook = codebook.to(torch.float32)
        packed_parts = (codes, s_rel.view(torch.uint8), codebook)
        if grouped_packed:
            codes = torch.empty(
                (int(codes.shape[0]), int(s_rel.shape[1]) * layer.group_size),
                dtype = torch.int8,
                device = "meta",
            )
        else:
            from .diffusion_grouped_int8 import decode_host_bytes
            charge_host_ram(
                decode_host_bytes(int(codes.shape[0]), int(s_rel.shape[1]) * layer.group_size)
            )
            codes = decode_int8_torch(codes, s_rel, codebook, layer.group_size, layer.packed_bits)
    elif layer.unit_scale:
        scale = torch.ones(1, dtype = torch.float32, device = codes.device)
    else:
        scale = state.pop(layer.name + ".weight_scale")
    input_scale = state.pop(layer.name + ".input_scale", None)
    extra = None
    if layer.format in BLOCK_SIZES:
        tensor_scale = state.pop(layer.name + ".weight_scale_2", None)
        extra = {
            "tensor_scale": None
            if tensor_scale is None
            else float(tensor_scale.float().reshape(-1)[0]),
            "input_scale": None
            if input_scale is None
            else float(input_scale.float().reshape(-1)[0]),
            "pre_quant_scale": state.pop(layer.name + ".pre_quant_scale", None),
        }
        codes, scale = decode_layer(layer.format, codes, scale)
    elif layer.format in FP8_FORMATS and codes.dtype == torch.uint8:
        codes = codes.view(getattr(torch, layer.format))
    return codes, scale, extra, packed_parts


def widen_component(
    state: dict,
    path: Any,
    scan: Optional[ComfyQuantScan],
    keep: Any,
    dtype: Any,
    logger: Any = None,
) -> int:
    from .diffusion_single_file_converters import HostRamBudget, converted_host_bytes

    layers = (
        [layer for layer in scan.layers.values() if keep(layer.name + ".weight")] if scan else []
    )
    for name in scan.unquantized if scan else ():
        if keep(name + ".weight"):
            for suffix in (COMFY_QUANT_SUFFIX, *_SCALE_SUFFIXES):
                state.pop(name + suffix, None)
    if not layers:
        return 0
    per_stored = {layer.name + ".weight": _widened_per_stored(layer) for layer in layers}
    budget = HostRamBudget(
        path, f"expanding its quantized layers to {str(dtype).replace('torch.', '')}", logger
    )
    if state[layers[0].name + ".weight"].device.type != "cpu":
        budget.available_mib = None  # widened on the card: no host RAM to charge
    budget.check(
        converted_host_bytes(
            path, dtype, dequantized = per_stored.get, keep_key = per_stored.__contains__
        )
    )
    with budget:
        for layer in layers:
            raise_if_load_stopped()
            for old, new in _LEGACY_RENAME.items():
                if layer.name + old in state:
                    state[layer.name + new] = state.pop(layer.name + old)
            codes, scale, extra, _packed = _take_layer(state, layer, False)
            state[layer.name + ".weight"] = (
                _dequant(codes, scale, layer.group, dtype)
                if extra is None
                else _dequant_parts(layer.format, [(codes, scale, extra)], dtype)
            )
            state.pop(layer.name + COMFY_QUANT_SUFFIX, None)
    return len(layers)


def drop_quant_marks(state: dict, scan: ComfyQuantScan) -> None:
    for key in _LEGACY_MARKER_KEYS:
        state.pop(key, None)
    for key in [k for k in state if k.endswith(COMFY_QUANT_SUFFIX)]:
        del state[key]
    for name in scan.unquantized:
        for suffix in _SCALE_SUFFIXES:
            state.pop(name + suffix, None)


def _widened_per_stored(layer: ComfyQuantLayer) -> float:
    if layer.format == NVFP4:
        return 2
    return 8 / layer.packed_bits if layer.packed_bits else 1


def scan_part(scan: ComfyQuantScan, keep: Any) -> ComfyQuantScan:
    return replace(scan, layers = {k: v for k, v in scan.layers.items() if keep(k + ".weight")})


@host_ram_budget_scope
def load_comfy_quant_transformer(
    transformer_cls: Any,
    path: str,
    scan: ComfyQuantScan,
    sf_kwargs: dict,
    *,
    int8_backend: Optional[str],
    fp8_backend: Optional[str] = None,
    nvfp4_backend: Optional[str] = None,
    mxfp8_backend: Optional[str] = None,
    family: Optional[str] = None,
    target: Any = None,
    fast_accum: Optional[bool] = None,
    min_features: Optional[int] = None,
    finalize: bool = True,
    logger: Any = None,
    keep_key: Any = None,
    pre_convert: Any = None,
    key_map: Any = None,
    prepare_model: Any = None,
    keep_dtype: Any = None,
    fp8_storage: Optional[bool] = None,
    fp8_widen_chosen: bool = False,
    grouped_packed: Optional[bool] = None,
    grouped_reason: Optional[str] = None,
    full_precision_storage: Optional[bool] = None,
) -> Any:
    """Build from a ComfyUI-quantized file; with ``finalize=False`` the caller applies small-M padding after placement."""
    import torch

    from .diffusion_comfy_block import (
        build_runtime_linear,
        decode_layer,
        dequant_block,
        logical_cols,
    )
    from .diffusion_transformer_quant import (
        DEFAULT_MIN_LINEAR_FEATURES,
        TQ_FP8,
        TQ_INT8,
        TQ_MXFP8,
        TQ_NVFP4,
        divisible_for_scheme,
        exclude_tokens_for_scheme,
        make_filter_fn,
        native_int8_act,
    )

    problem = comfy_quant_error(scan, os.path.basename(path))
    if problem:
        raise ValueError(problem)
    if key_map is None:
        layout = original_layout(transformer_cls, path)
        if layout:
            key_map = layout.get("key_map")
            prepare_model = prepare_model or layout.get("prepare_model")
            keep_dtype = keep_dtype or layout.get("keep_dtype")
    kwargs = dict(sf_kwargs)
    dtype = kwargs.pop("torch_dtype", None) or kwargs.pop("dtype", None) or torch.bfloat16
    if dtype is not torch.bfloat16:
        # Studio's fp8 runtime asserts bf16 weights.
        fp8_backend = None
        mxfp8_backend = None
    if fp8_storage is None:
        fp8_storage = fp8_storage_forced() and comfy_fp8_storage(target)
    if grouped_packed is None:
        from .diffusion_grouped_int8 import grouped_packed_choice
        grouped_packed, grouped_reason = grouped_packed_choice(target, int8_backend)
    grouped_any = any(l.packed_bits for l in scan.layers.values())
    grouped_packed = bool(grouped_packed) and grouped_any
    from .diffusion_packed_block import (
        PACKED_BLOCK_ATTR,
        packed_block_args,
        packed_block_enabled,
        packed_block_linear_class,
        packed_block_runs_on,
    )

    # fp8 storage also keeps nvfp4 / mxfp8 layers without a native runtime packed.
    packed = bool(fp8_storage) and key_map is None and packed_block_enabled()
    from .prequant_safetensors import load_tensors, open_tensors

    if keep_key is None:
        state = load_tensors(str(path))
    else:
        with open_tensors(str(path)) as handle:
            state = {k: handle.get_tensor(k) for k in handle.keys() if keep_key(k)}
        stray = [n for n in scan.layers if n + ".weight" not in state]
        if stray:
            raise ValueError(
                f"{os.path.basename(path)}: ComfyUI-quantized layers outside the denoiser "
                f"({stray[0]}) are not supported"
            )
    drop_quant_marks(state, scan)
    for key in list(state):
        for old, new in _LEGACY_RENAME.items():
            if key.endswith(old):
                state[key[: -len(old)] + new] = state.pop(key)
    if scan.unquantized and logger is not None:
        logger.info(
            "diffusion.comfy_quant: %d tensor(s) marked fp8 are stored unquantized and load as they are",
            len(scan.unquantized),
        )

    keep_fp32 = getattr(transformer_cls, "_keep_in_fp32_modules", None) or []
    if isinstance(keep_fp32, str):
        keep_fp32 = [keep_fp32]
    # _keep_in_fp32_modules names diffusers keys, so fp16 dtypes are decided on the converted names.
    fp16_keep = dtype == torch.float16 and bool(keep_fp32)

    def _dtype_for(key: str) -> Any:
        return torch.float32 if fp16_keep and any(m in key.split(".") for m in keep_fp32) else dtype

    backends = {
        INT8_TENSORWISE: int8_backend,
        FP8_E4M3: fp8_backend,
        NVFP4: nvfp4_backend,
        MXFP8: mxfp8_backend,
    }
    if full_precision_storage is None:
        full_precision_storage = comfy_fp8_storage(target)
    honor_full_precision = full_precision_mm_honored() and bool(full_precision_storage)

    def _full_precision(layer: Any) -> bool:
        # Without a runtime the layer widens at load anyway; where no compact form runs, the runtime keeps it.
        if not (honor_full_precision and layer.full_precision_mm and backends.get(layer.format)):
            return False
        if layer.format in FP8_FORMATS:
            return True
        return (
            layer.format in BLOCK_SIZES
            and key_map is None
            and packed_block_enabled()
            and packed_block_runs_on(layer.format, target)
        )

    def _runtime(layer: Any) -> Optional[str]:
        return None if _full_precision(layer) else backends.get(layer.format)

    # Without a runtime, layers widen to ``dtype`` in host RAM: refuse before an OOM.
    from .diffusion_single_file_converters import (
        HostRamBudget,
        HostRamShortfallError,
        charge_cast,
        charge_host_ram,
        converted_host_bytes,
    )

    # Must mirror the source loop below; nvfp4 headers describe packed uint8 (K / 2 columns), not N x K.
    header_shapes = {}
    if fp8_storage or any(_full_precision(layer) for layer in scan.layers.values()):
        try:
            _hdr, _ = _read_header(str(path))
            header_shapes = {
                k: (v or {}).get("shape") for k, v in _hdr.items() if k != "__metadata__"
            }
        except Exception:  # noqa: BLE001 -- the estimate then prices them widened (conservative)
            header_shapes = {}

    def _stored(layer: Any) -> bool:
        shape = header_shapes.get(layer.name + ".weight")
        return (
            (bool(fp8_storage) or (_full_precision(layer) and layer.format in FP8_FORMATS))
            and shape is not None
            and fp8_stored_by_header(layer.format, shape, layer.name, keep_fp32)
        )

    def _packed(layer: Any) -> bool:
        shape = header_shapes.get(layer.name + ".weight")
        return (
            (packed or (_full_precision(layer) and layer.format in BLOCK_SIZES))
            and shape is not None
            and not _runtime(layer)
            and packed_block_runs_on(layer.format, target)
            and packed_block_by_header(layer.format, shape, layer.name, keep_fp32)
        )

    _widened = {
        layer.name + ".weight": (
            _widened_per_stored(layer)
            if not (
                _runtime(layer)
                or _stored(layer)
                or _packed(layer)
                or (layer.packed_bits and grouped_packed)
            )
            or (layer.format in BLOCK_SIZES and key_map is not None)
            else 0
        )
        for layer in scan.layers.values()
    }
    _stored_scale_bytes = sum(
        4 * int(header_shapes[layer.name + ".weight"][0])
        for layer in scan.layers.values()
        if (_stored(layer) or _packed(layer)) and not _runtime(layer)
    )
    # Allocating helpers charge this budget too, so layers the estimate cannot see still cannot OOM the host.
    budget = HostRamBudget(
        path,
        f"expanding its quantized weights to {str(dtype).replace('torch.', '')}",
        logger,
        # If the fp8-storage rule chose to widen, refuse against its reserve, only when fp8 layers widen.
        fp8_widen_chosen = bool(fp8_widen_chosen)
        and not fp8_storage
        and any(
            layer.format in FP8_FORMATS and _widened.get(layer.name + ".weight")
            for layer in scan.layers.values()
        ),
    )
    budget.check(
        converted_host_bytes(
            path,
            dtype,
            keep_fp32 = keep_fp32 if fp16_keep else (),
            dequantized = _widened.get,
            keep_key = keep_key,
        )
        + _stored_scale_bytes
    )
    budget.activate()
    sources: list = []  # (layer, codes, scale, block extras or None) kept for a runtime
    # source index -> (packed codes, fp8 step bytes, codebook) of a W4A8 / W6A8 source
    grouped_src: dict = {}
    source_dtype: dict = {}  # source index -> the dtype ``keep_dtype`` names, if any
    lazy_rows: dict = {}
    lazy_src: dict = {}
    lazy_refs: dict = {}

    def _decode_lazy(index: int, first: int, n: int) -> Any:
        from .diffusion_grouped_int8 import decode_host_bytes, decode_int8_torch

        layer, qdata, steps, codebook = lazy_src[index]
        charge_host_ram(decode_host_bytes(n, int(steps.shape[1]) * layer.group_size))
        return decode_int8_torch(
            qdata[first : first + n],
            steps[first : first + n],
            codebook,
            layer.group_size,
            layer.packed_bits,
        )

    def _release_lazy(name: str) -> Optional[list]:
        segments = lazy_rows.pop(name, None)
        for index in {i for i, _r, _n in segments or ()}:
            lazy_refs[index] -= 1
            if not lazy_refs[index]:
                del lazy_refs[index], lazy_src[index]
        return segments

    def _lazy_codes(name: str) -> Any:
        segments = lazy_rows[name]
        parts = [_decode_lazy(i, r, n) for i, r, n in segments]
        _release_lazy(name)
        if len(parts) == 1:
            return parts[0]
        charge_host_ram(_nbytes(parts))
        return torch.cat(parts)

    dequantized = 0
    for layer in scan.layers.values():
        raise_if_load_stopped()
        codes, scale, extra, packed_parts = _take_layer(state, layer, grouped_packed)
        # A key-mapped family moves rows whole, which the tiled block scales do not survive.
        if (
            backends.get(layer.format)
            or fp16_keep
            or (fp8_storage and layer.format in FP8_FORMATS)
            or (packed and extra is not None and packed_block_runs_on(layer.format, target))
            or (packed_parts is not None and grouped_packed)
        ) and not (extra is not None and key_map is not None):
            if packed_parts is not None and grouped_packed:
                grouped_src[len(sources)] = packed_parts
                lazy_src[len(sources)] = (layer, *packed_parts)
            if keep_dtype is not None:
                # a quantized layer the family keeps at full precision (H3's fp32 heads) widens to that dtype
                source_dtype[len(sources)] = keep_dtype(layer.name + ".weight")
            sources.append((layer, codes, scale, extra))
            state[layer.name + ".weight"] = None  # placeholder, tagged below
        elif extra is not None:
            state[layer.name + ".weight"] = _dequant_parts(
                layer.format, [(codes, scale, extra)], dtype
            )
            dequantized += 1
        else:
            # straight to a dtype the family keeps (H3's fp32 heads), never rounded through the compute dtype
            wide = (keep_dtype(layer.name + ".weight") if keep_dtype is not None else None) or dtype
            state[layer.name + ".weight"] = _dequant(codes, scale, layer.group, wide)
            dequantized += 1

    for key, value in list(state.items()):
        if value is None or not value.is_floating_point():
            continue
        wanted_dtype = keep_dtype(key) if keep_dtype is not None else None
        if wanted_dtype is not None:
            charge_cast(value, wanted_dtype)
            state[key] = value.to(wanted_dtype)
            continue
        if fp16_keep or value.dtype == dtype:
            continue
        charge_cast(value, dtype)
        state[key] = value.to(dtype)
    from accelerate import init_empty_weights

    mapping_fn, sfm = _mapping(transformer_cls) if key_map is None else (None, None)
    config_repo = kwargs.pop("config", None)
    subfolder = kwargs.pop("subfolder", None)
    token = kwargs.pop("token", None)
    cache_dir = kwargs.pop("cache_dir", None)
    local_files_only = bool(kwargs.pop("local_files_only", False))
    if not isinstance(config_repo, str):
        raise ValueError("a ComfyUI-quantized single file needs the base repo's transformer config")
    from .diffusion_families import pinned_revision_kwargs

    kwargs.pop("revision", None)  # the pin below is keyed on config_repo itself
    config = transformer_cls.load_config(
        config_repo,
        subfolder = subfolder,
        token = token,
        cache_dir = cache_dir,
        local_files_only = local_files_only,
        **pinned_revision_kwargs(config_repo),
    )
    expected, optional = transformer_cls._get_signature_keys(transformer_cls)
    config.update({k: v for k, v in kwargs.items() if k in expected or k in optional})
    with init_empty_weights():
        model = transformer_cls.from_config(config)
    if prepare_model is not None:
        prepare_model(model)
    wanted = model.state_dict()

    def _convert_tagged(width: Optional[int]) -> dict:
        # float64 row tags: converted tags name each output's source rows (width None: real width).
        for index, (layer, codes, *_rest) in enumerate(sources):
            rows = torch.arange(codes.shape[0], dtype = torch.float64) + index * _TAG
            cols = codes.shape[1] if width is None else width
            state[layer.name + ".weight"] = rows.view(-1, 1).expand(codes.shape[0], cols)
        checkpoint = pre_convert(dict(state)) if pre_convert is not None else state
        if sfm._should_convert_state_dict_to_diffusers(wanted, checkpoint):
            out = mapping_fn(
                config = config,
                checkpoint = dict(checkpoint),
                **sfm._get_mapping_function_kwargs(mapping_fn, **kwargs),
            )
        else:
            out = dict(checkpoint)
        for name in [k for k, v in out.items() if torch.is_tensor(v) and v.dtype == torch.float64]:
            segments = _decode_rows(name, out[name], sources, width = width)
            kinds = {(sources[i][0].format, sources[i][0].group) for i, _r, _n in segments}
            if len(kinds) != 1:
                raise ValueError(f"{name}: rows from layers of different formats or ConvRot groups")
            fmt, group = kinds.pop()
            if any(_full_precision(sources[i][0]) for i, _r, _n in segments):
                # rows of a full-precision layer make the whole weight they land in full precision
                full_precision.add(name)
            if fmt in BLOCK_SIZES:
                blocks = [
                    (sources[i][1][r : r + n], sources[i][2][r : r + n], sources[i][3])
                    for i, r, n in segments
                ]
                logical = (sum(n for _i, _r, n in segments), logical_cols(fmt, blocks[0][0]))
                if name in wanted and tuple(wanted[name].shape) != logical:
                    raise ValueError(
                        f"{name}: rebuilt as {logical}, the model expects {tuple(wanted[name].shape)}"
                    )
                out[name] = _BlockWeight(fmt, blocks)
                continue
            parts = [sources[i][1][r : r + n] for i, r, n in segments]
            if any(p.is_meta for p in parts):
                if all(p.is_meta for p in parts):
                    lazy_rows[name] = [(i, r, n) for i, r, n in segments]
                else:
                    parts = [
                        _decode_lazy(i, r, n) if p.is_meta else p
                        for p, (i, r, n) in zip(parts, segments)
                    ]
            scale_parts = [
                sources[i][2].reshape(-1, 1).expand(sources[i][1].shape[0], 1)[r : r + n]
                for i, r, n in segments
            ]
            charge_host_ram(
                (_nbytes(p for p in parts if not p.is_meta) if len(parts) > 1 else 0)
                + _nbytes(scale_parts)
            )
            codes = parts[0] if len(parts) == 1 else torch.cat(parts)
            scale = torch.cat(scale_parts)
            if name in wanted and tuple(wanted[name].shape) != tuple(codes.shape):
                raise ValueError(
                    f"{name}: rebuilt as {tuple(codes.shape)}, the model expects {tuple(wanted[name].shape)}"
                )
            out[name] = (codes, scale, group, fmt)
            rows_packed = _grouped_rows(
                [(i, slice(r, r + n)) for i, r, n in segments], sources, grouped_src
            )
            if rows_packed is not None:
                grouped_conv[name] = rows_packed
            kept_dtypes = {source_dtype.get(i) for i, _r, _n in segments}
            if len(kept_dtypes) == 1 and None not in kept_dtypes:
                dense_dtype[name] = kept_dtypes.pop()
        return out

    grouped_conv: dict = {}  # converted weight name -> GroupedInt8Linear buffers for a packed keep
    dense_dtype: dict = {}  # converted weight name -> the full-precision dtype its dequant widens to
    full_precision: set = (
        set()
    )  # converted weight names declared full precision, compact form available
    honored = 0
    if key_map is not None:
        # Rows move whole: float64 tags would need several times the file size.
        converted = _apply_key_map(
            state,
            sources,
            key_map,
            grouped_src,
            grouped_conv,
            source_dtype,
            dense_dtype,
            full_precision,
            {i for i, (layer, *_rest) in enumerate(sources) if _full_precision(layer)},
            lazy_rows,
        )
        for name, value in converted.items():
            if isinstance(value, tuple) and name in wanted:
                if tuple(wanted[name].shape) != tuple(value[0].shape):
                    raise ValueError(
                        f"{name}: rebuilt as {tuple(value[0].shape)}, the model expects {tuple(wanted[name].shape)}"
                    )
    else:
        try:
            # Narrow tags first (full width is slow on a large DiT); anything unproven reruns at full width.
            converted = _convert_tagged(_NARROW_TAG_COLUMNS if sources else None)
        except HostRamShortfallError:
            raise  # a refusal, not an unproven tag: the full-width retry would only allocate more
        except Exception:  # noqa: BLE001 -- the full-width pass raises the real refusal
            # A converter that joins or splits rows materializes the float64 tags (8 bytes per weight element).
            charge_host_ram(8 * sum(int(codes.numel()) for _layer, codes, *_rest in sources))
            grouped_conv.clear()
            full_precision.clear()
            lazy_rows.clear()
            converted = _convert_tagged(None)
    del state
    for segments in lazy_rows.values():
        for index in {i for i, _r, _n in segments}:
            lazy_refs[index] = lazy_refs.get(index, 0) + 1
    for index in [i for i in lazy_src if i not in lazy_refs]:
        del lazy_src[index]
    sources.clear()
    grouped_src.clear()
    if fp16_keep:
        for key, value in list(converted.items()):
            if torch.is_tensor(value) and value.is_floating_point():
                charge_cast(value, _dtype_for(key))
                converted[key] = value.to(_dtype_for(key))

    min_features = DEFAULT_MIN_LINEAR_FEATURES if min_features is None else int(min_features)
    schemes = {INT8_TENSORWISE: TQ_INT8, FP8_E4M3: TQ_FP8, NVFP4: TQ_NVFP4, MXFP8: TQ_MXFP8}
    filters = {
        fmt: make_filter_fn(
            min_features,
            exclude_name_tokens = exclude_tokens_for_scheme(scheme, family, baked = True),
            require_divisible = divisible_for_scheme(scheme),
        )
        for fmt, scheme in schemes.items()
    }
    modules = dict(model.named_modules())
    rotations: dict = {}
    native: dict = {}
    stored: dict = {}  # fqn -> (codes, scale)
    block_native: dict = {}  # fqn -> (fmt, codes, scale, tensor_scale, input_scale, bias)
    block_packed: dict = {}  # fqn -> (fmt, codes, scale, row_scale, pre_quant, bias)
    grouped_keep: dict = {}  # fqn -> (packed, steps, channel scale, codebook, bits, group, rotation, bias)
    built = {TQ_INT8: 0, TQ_FP8: 0, TQ_NVFP4: 0, TQ_MXFP8: 0}
    for name, value in list(converted.items()):
        raise_if_load_stopped()
        if isinstance(value, _BlockWeight):
            fmt = value.fmt
            fqn = name[: -len(".weight")] if name.endswith(".weight") else name
            module = modules.get(fqn)
            runtime = _block_runtime_args(value)
            packable = (
                (packed or name in full_precision)
                and packed_block_runs_on(fmt, target)
                and isinstance(module, torch.nn.Linear)
                and name.endswith(".weight")
                and _dtype_for(name) == dtype
                and not any(m in fqn.split(".") for m in keep_fp32)
            )
            if (
                backends.get(fmt) is not None
                and not (name in full_precision and packable)
                and runtime is not None
                and isinstance(module, torch.nn.Linear)
                and name.endswith(".weight")
                and filters[fmt](module, fqn)
                and not any(m in fqn.split(".") for m in keep_fp32)
            ):
                codes, scale, tensor_scale, input_scale = runtime
                bias = converted.get(fqn + ".bias")
                if torch.is_tensor(bias):
                    bias = bias.to(dtype)
                block_native[fqn] = (fmt, codes, scale, tensor_scale, input_scale, bias)
                del converted[name]
                built[schemes[fmt]] += 1
            else:
                args = packed_block_args(value.parts) if packable else None
                if args is not None:
                    bias = converted.get(fqn + ".bias")
                    if torch.is_tensor(bias):
                        bias = bias.to(dtype)
                    block_packed[fqn] = (fmt, *args, bias)
                    del converted[name]
                    honored += name in full_precision
                    continue
                converted[name] = _dequant_parts(fmt, value.parts, _dtype_for(name))
                dequantized += 1
            continue
        if not isinstance(value, tuple):
            continue
        codes, scale, group, fmt = value
        scheme = schemes.get(fmt)
        backend = backends.get(fmt)
        fqn = name[: -len(".weight")] if name.endswith(".weight") else name
        module = modules.get(fqn)
        weight = None
        storable = (
            fmt in FP8_FORMATS
            and not group
            and isinstance(module, torch.nn.Linear)
            and name.endswith(".weight")
            and _dtype_for(name) == dtype
            and not any(m in fqn.split(".") for m in keep_fp32)
        )
        # a declared full-precision fp8 layer is stored and widened per forward instead of the fp8 GEMM
        marked = name in full_precision and storable
        keep = (
            backend is not None
            and not marked
            and module is not None
            and name.endswith(".weight")
            and filters[fmt](module, fqn)
            # Studio's fp8 quant leaves the Linears a DiT keeps in fp32 at full precision.
            and not (scheme == TQ_FP8 and any(m in fqn.split(".") for m in keep_fp32))
        )
        if (
            name in grouped_conv
            and isinstance(module, torch.nn.Linear)
            and name.endswith(".weight")
            # no int8 runtime (a forced packed load on CPU / MPS): the layers the int8 filter would keep
            and (keep or (backend is None and filters[fmt](module, fqn)))
        ):
            qdata, s_rel, codebook, bits, group_size = grouped_conv[name]
            bias = converted.get(fqn + ".bias")
            if torch.is_tensor(bias):
                bias = bias.to(dtype)
            grouped_keep[fqn] = (qdata, s_rel, scale, codebook, bits, group_size, group, bias)
            del converted[name]
            _release_lazy(name)
            built[scheme] += 1
            continue
        if codes.is_meta:
            codes = _lazy_codes(name)
        if keep:
            if backend == "native":
                native[fqn] = (codes, scale, group, scheme)
                del converted[name]
                built[scheme] += 1
                continue
            if scheme == TQ_INT8:
                weight = _int8_tensor(name, codes, scale, dtype)
            else:
                weight = _fp8_tensor(name, codes, scale, dtype, fast_accum)
        if weight is None and (fp8_storage or marked) and storable:
            # forward widen must match ``_dequant``
            stored[fqn] = (codes, scale.reshape(-1, 1).expand(codes.shape[0], 1))
            honored += marked
            del converted[name]
            continue
        if weight is None:
            converted[name] = _dequant(
                codes, scale, group, dense_dtype.get(name) or _dtype_for(name)
            )
            dequantized += 1
            continue
        converted[name] = weight
        built[scheme] += 1
        if group:
            rotations.setdefault(group, []).append(fqn)
    if len(rotations) > 1:
        raise ValueError(f"ConvRot groups {sorted(rotations)} in one checkpoint")

    def _install_native(model: Any) -> None:
        from .diffusion_native_quant import native_linear_class

        cls = native_linear_class()
        act_int8 = native_int8_act(target) if target is not None else False
        for fqn, (codes, scale, group, scheme) in native.items():
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            linear = getattr(parent, leaf).to(dtype)
            layer = cls(
                linear,
                scheme,
                act_int8 = act_int8 and scheme == TQ_INT8,
                rot_group = group,
                codes = codes,
                scale = scale,
            )
            setattr(parent, leaf, layer)
            converted[fqn + ".weight_q"] = layer.weight_q
            converted[fqn + ".weight_scale"] = layer.weight_scale
        # Charge the fp32 row scales once: each charge reads live host memory.
        charge_host_ram(4 * sum(int(codes.shape[0]) for codes, _scale in stored.values()))
        for fqn, (codes, scale) in stored.items():
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            layer = cls(getattr(parent, leaf).to(dtype), TQ_FP8, codes = codes, scale = scale)
            setattr(parent, leaf, layer)
            converted[fqn + ".weight_q"] = layer.weight_q
            converted[fqn + ".weight_scale"] = layer.weight_scale
        for fqn, (fmt, codes, scale, tensor_scale, input_scale, bias) in block_native.items():
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            layer = build_runtime_linear(
                fmt,
                getattr(parent, leaf),
                codes,
                scale,
                tensor_scale = tensor_scale,
                input_scale = input_scale,
                bias = bias,
            )
            setattr(parent, leaf, layer)
            for buffer_name, buffer in layer.named_buffers(recurse = False):
                converted[f"{fqn}.{buffer_name}"] = buffer
        tuned_index = None
        if grouped_keep:
            from .diffusion_grouped_int8 import decide_on_card, grouped_linear_class

            grouped_cls = grouped_linear_class()
            place = (
                getattr(target, "torch_device", None) or getattr(target, "device", None) or "cpu"
            )
            device = torch.device(place)
            if device.type == "cuda" and torch.cuda.is_available():
                tuned_index = (
                    device.index if device.index is not None else torch.cuda.current_device()
                )
        for fqn, (
            qdata,
            s_rel,
            scale,
            codebook,
            bits,
            group_size,
            rotation,
            bias,
        ) in grouped_keep.items():
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            linear = getattr(parent, leaf)
            layer = grouped_cls(
                linear.in_features,
                linear.out_features,
                qdata = qdata,
                s_rel = s_rel,
                s_channel = scale.reshape(-1),
                codebook = codebook,
                bits = bits,
                group_size = group_size,
                rotation = rotation,
                bias = bias,
                compute_dtype = dtype,
            )
            if tuned_index is not None:
                # Decided in eager: an offloaded / streamed load may never call ``.to()`` on the layer.
                decide_on_card(layer, tuned_index)
            setattr(parent, leaf, layer)
            for buffer_name, buffer in layer.named_buffers(recurse = False):
                if buffer_name != "rot_h":
                    converted[f"{fqn}.{buffer_name}"] = buffer
        if block_packed:
            packed_cls = packed_block_linear_class()
        for fqn, (fmt, codes, scale, row_scale, pre_quant, bias) in block_packed.items():
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            linear = getattr(parent, leaf)
            layer = packed_cls(
                fmt,
                linear.in_features,
                linear.out_features,
                codes = codes,
                scale = scale,
                row_scale = row_scale,
                pre_quant = pre_quant,
                bias = bias,
                compute_dtype = dtype,
            )
            setattr(parent, leaf, layer)
            for buffer_name, buffer in layer.named_buffers(recurse = False):
                converted[f"{fqn}.{buffer_name}"] = buffer

    _install_native(model)
    missing, unexpected = model.load_state_dict(converted, strict = False, assign = True)
    ignore = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or []
    if ignore:
        import re
        unexpected = [k for k in unexpected if not any(re.search(p, k) for p in ignore)]
    if missing:
        raise ValueError(
            f"{os.path.basename(path)} is missing {len(missing)} weight(s) of "
            f"{transformer_cls.__name__} after conversion (e.g. {missing[0]!r})"
        )
    if any(p.device.type == "meta" for p in model.parameters()) or any(
        b.device.type == "meta" for b in model.buffers()
    ):
        model = transformer_cls.from_config(config)
        if prepare_model is not None:
            prepare_model(model)
        _install_native(model)
        model.load_state_dict(converted, strict = False, assign = True)
    loaded = set(converted)
    del converted
    for module_name, module in model.named_modules():
        if (
            module_name in block_native
            or module_name in block_packed
            or module_name in grouped_keep
        ):
            continue  # the block kernels need fp32 scales / alpha
        for buffer_name, buffer in list(module._buffers.items()):
            if (f"{module_name}.{buffer_name}" if module_name else buffer_name) in loaded:
                continue
            if is_fp32_init_table(module, buffer_name, buffer):
                continue
            if buffer is not None and buffer.is_floating_point():
                want = _dtype_for(f"{module_name}.{buffer_name}")
                if buffer.dtype != want:
                    module._buffers[buffer_name] = buffer.to(want)
    if unexpected and logger is not None:
        logger.warning(
            "diffusion.comfy_quant: %d checkpoint key(s) unused by %s (e.g. %s)",
            len(unexpected),
            transformer_cls.__name__,
            unexpected[0],
        )

    rotated: tuple = ()
    if rotations:
        from .diffusion_convrot import apply_activation_rotation, rotation_metadata

        group, fqns = next(iter(rotations.items()))
        rotated = apply_activation_rotation(model, rotation_metadata(group, fqns), logger = logger)
        device = getattr(target, "torch_device", None) or getattr(target, "device", None)
        if device is not None:
            try:
                from .diffusion_convrot import warm_rotation_cache
                warm_rotation_cache(model, device, dtype)
            except Exception:  # noqa: BLE001 -- only saves one recompile
                pass
    if built[TQ_INT8]:
        from .diffusion_int8_text_input import unpack_float_inputs
        unpack_float_inputs(model, TQ_INT8, family, logger = logger)
    native_schemes = {v[3] for v in native.values()} | {
        schemes[v[0]] for v in block_native.values()
    }
    on_torchao = {s for s, count in built.items() if count and s not in native_schemes}
    if TQ_FP8 in on_torchao:
        # Bypasses _make_quant_config: cards without row-wise fp8 _scaled_mm fail at step 1 without it.
        from .diffusion_transformer_quant import _install_fp8_unit_scale, _resolve_fast_accum
        _install_fp8_unit_scale(fast_accum = _resolve_fast_accum(fast_accum))
    if finalize:
        from .diffusion_transformer_quant import apply_small_m_padding, apply_zero_row_guard
        for scheme in sorted(on_torchao):
            apply_small_m_padding(model, scheme, family, logger = logger)
            apply_zero_row_guard(model, scheme, family, logger = logger)
    if any(built.values()):
        try:
            model._unsloth_runtime_quant = max(built, key = lambda s: built[s])
        except Exception:  # noqa: BLE001 -- marker is best-effort
            pass
    if built[TQ_NVFP4]:
        try:
            model._unsloth_nvfp4_backend = nvfp4_backend
        except Exception:  # noqa: BLE001 -- marker is best-effort
            pass
        from .diffusion_nvfp4_protect import attach_own_controller
        attach_own_controller(model)
    model.eval()
    convrot = len(rotated) + sum(1 for v in native.values() if v[2]) + len(grouped_keep)
    if stored:
        prewarm_triton(
            getattr(target, "torch_device", None) or getattr(target, "device", None) or "cpu",
            dtype,
            {str(codes.dtype).replace("torch.", "") for codes, _scale in stored.values()},
        )
    if honored and logger is not None:
        logger.info(
            "diffusion.comfy_quant: %d layer(s) declared full_precision_matrix_mult kept compact, matmul in %s "
            "(%s=1)",
            honored,
            str(dtype).replace("torch.", ""),
            FULL_PRECISION_MM_ENV,
        )
    if logger is not None:
        logger.info(
            "diffusion.comfy_quant: %s loaded from a ComfyUI checkpoint (%s): %d int8 layers kept as "
            "int8 (%s, %d ConvRot), %d fp8 layers kept as fp8 (%s), %d nvfp4 layers kept as nvfp4 (%s), "
            "%d mxfp8 layers kept as mxfp8 (%s), %d fp8 layers stored as fp8 and widened per layer to %s, "
            "%d nvfp4 / mxfp8 layers kept packed and widened per layer, %d W4A8 / W6A8 layers kept packed, "
            "%d layers dequantized to %s",
            transformer_cls.__name__,
            ", ".join(f"{k} x{v}" for k, v in sorted(scan.counts().items())),
            built[TQ_INT8],
            f"{int8_backend} runtime" if built[TQ_INT8] else "no int8 runtime",
            convrot,
            built[TQ_FP8],
            f"{fp8_backend} runtime" if built[TQ_FP8] else "no fp8 runtime",
            built[TQ_NVFP4],
            f"{nvfp4_backend} runtime" if built[TQ_NVFP4] else "no nvfp4 runtime",
            built[TQ_MXFP8],
            f"{mxfp8_backend} runtime" if built[TQ_MXFP8] else "no mxfp8 runtime",
            len(stored),
            str(dtype).replace("torch.", ""),
            len(block_packed),
            len(grouped_keep),
            dequantized,
            str(dtype).replace("torch.", ""),
        )
    try:
        info = {
            "backend": int8_backend if built[TQ_INT8] else None,
            "int8": built[TQ_INT8],
            "convrot": convrot,
            "fp8_backend": fp8_backend if built[TQ_FP8] else None,
            "fp8": built[TQ_FP8],
            "dequantized": dequantized,
        }
        if stored:
            info["fp8_stored"] = len(stored)
            setattr(model, FP8_STORED_ATTR, len(stored))
        if honored:
            info["full_precision_mm"] = honored
            setattr(model, FULL_PRECISION_ATTR, honored)
        if grouped_keep:
            from .diffusion_grouped_int8 import GROUPED_PACKED_ATTR
            info["grouped_packed"] = len(grouped_keep)
            setattr(model, GROUPED_PACKED_ATTR, len(grouped_keep))
        if grouped_any:
            from .diffusion_grouped_int8 import GROUPED_FORM_ATTR

            form = {
                "form": "packed"
                if grouped_keep
                else "decoded_at_load"
                if int8_backend is not None
                else "dequantized",
                "formats": sorted(
                    {l.packed_format or CONVROT_W4A4 for l in scan.layers.values() if l.packed_bits}
                ),
                "layers": len(grouped_keep)
                if grouped_keep
                else sum(1 for l in scan.layers.values() if l.packed_bits),
                "reason": grouped_reason or ("requested" if grouped_packed else "decode requested"),
            }
            info["grouped_form"] = form["form"]
            setattr(model, GROUPED_FORM_ATTR, form)
        packed_formats = sorted({l.packed_format for l in scan.layers.values() if l.packed_format})
        if packed_formats:
            info["packed_formats"] = packed_formats
        if block_packed:
            for fmt in (NVFP4, MXFP8):
                count = sum(1 for v in block_packed.values() if v[0] == fmt)
                if count:
                    info[f"{fmt}_packed"] = count
            setattr(model, PACKED_BLOCK_ATTR, len(block_packed))
        for fmt, backend in ((NVFP4, nvfp4_backend), (MXFP8, mxfp8_backend)):
            if scan.counts().get(fmt):
                info[f"{fmt}_backend"] = backend if built[schemes[fmt]] else None
                info[fmt] = built[schemes[fmt]]
        model._unsloth_comfy_quant = info
    except Exception:  # noqa: BLE001 -- diagnostic marker only
        pass
    return model
