# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""transformers 5 mis-scales NVFP4 and fails on MXFP8 when fusing experts, so fill packed stacks after loading."""

import contextlib
import functools
import inspect
import math
import os
import re
import sys
from typing import Optional

import torch

__all__ = [
    "install_packed_expert_loading",
    "packed_experts_enabled",
    "quantize_moe_experts_if_requested",
    "PACKED_EXPERTS_ENV",
]

PACKED_EXPERTS_ENV = "UNSLOTH_PACKED_EXPERTS"
_PLAN_ATTR = "_unsloth_packed_expert_plan"
_PLACEHOLDER = "unsloth_packed_"
# unsloth_zoo may leave the stacks of layers that load into host RAM on meta.
FILLS_HOST_LAYERS = True

_EXPERT_KEY = re.compile(
    r"^(?P<prefix>.+)\.experts\.(?P<idx>\d+)\.(?P<proj>[A-Za-z0-9_]+)\."
    r"(?P<suffix>weight_packed|weight_scale_2|weight_scale|weight_global_scale|weight|input_scale|weight_shape)$"
)
# NVIDIA's FP4-Local checkpoints compress the NVFP4 scales ("weight_scale_encoding": "csf").
_CSF_KEY = re.compile(
    r"^(?P<prefix>.+)\.experts\.(?P<idx>\d+)\.(?P<proj>[A-Za-z0-9_]+)\."
    r"weight_scale\.nvfp4_csf_(?P<part>fixed|exceptions)$"
)
_CSF_EXCEPTIONS = "weight_scale_exceptions"
# Muse-Spark: a whole layer's experts in one packed tensor, its scales beside it (gate_up_proj holds gate, then up).
_FUSED_KEY = re.compile(
    r"^(?P<prefix>.+)\.experts\.(?P<stack>gate_up_proj|down_proj)"
    r"(?P<suffix>_weight_scale_2|_weight_scale|_input_scale)?$"
)
_FUSED_PARTS = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
_ST_DTYPES = {
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "I64": torch.int64,
    "I32": torch.int32,
}


_FP8_ROW_SCALE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# What one model may hold; fp8_row alone goes to transformers where it can join the experts.
_MODEL_FORMATS = ({"nvfp4"}, {"nvfp4_modelopt"}, {"mxfp8"}, {"nvfp4", "fp8_row"}, {"fp8_row"})


def packed_experts_enabled() -> bool:
    """Packed by default; 0 or full finetuning installs them dequantized to 16 bit."""
    if os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1":
        return False
    return os.environ.get(PACKED_EXPERTS_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _zoo():
    try:
        from unsloth_zoo import packed_experts
    except Exception:
        return None
    return packed_experts


def _runs_row_scaled_fp8() -> bool:
    """An unsloth_zoo whose FP8 grouped GEMM takes one scale per row; else those layers go in dequantized."""
    try:
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import FP8_ROW_SCALES
    except Exception:
        return False
    return bool(FP8_ROW_SCALES)


def _runs_packed(module, stacks) -> bool:
    if stacks is _GATED:
        return True
    try:
        from unsloth_zoo.temporary_patches.moe_experts_interface import runs_packed_ungated_experts
    except ImportError:
        return False
    return runs_packed_ungated_experts(module)


def _scan(checkpoint_files) -> dict:
    """{ckpt prefix: {(idx, proj, suffix): (file, shape, dtype, key[, part])}}; empty entry: transformers loads it."""
    from safetensors import safe_open

    found: dict = {}
    fused: dict = {}
    for path in checkpoint_files or []:
        path = str(path)
        if not path.endswith(".safetensors"):
            return {}
        with safe_open(path, framework = "pt") as f:
            for key in f.keys():
                m = _EXPERT_KEY.match(key)
                one = m or _FUSED_KEY.match(key)
                if one is None:
                    csf = _CSF_KEY.match(key) if ".nvfp4_csf_" in key else None
                    if csf is not None:
                        shape, dtype = tuple(f.get_slice(key).get_shape()), None
                        kind = _CSF_EXCEPTIONS
                        if csf["part"] == "fixed" and len(shape) == 2:
                            shape, dtype = _csf_shape(shape), torch.float8_e4m3fn
                            kind = "weight_scale"
                        slot = (int(csf["idx"]), csf["proj"], kind)
                        found.setdefault(csf["prefix"], {})[slot] = (path, shape, dtype, key)
                    continue
                piece = f.get_slice(key)
                dtype = _ST_DTYPES.get(piece.get_dtype())
                if m is None:
                    fused.setdefault(one["prefix"], {})[(one["stack"], one["suffix"] or "")] = (
                        path,
                        tuple(piece.get_shape()),
                        dtype,
                        key,
                    )
                    continue
                found.setdefault(m["prefix"], {})[(int(m["idx"]), m["proj"], m["suffix"])] = (
                    path,
                    tuple(piece.get_shape()),
                    dtype,
                    key,
                )
    for prefix, stacks in fused.items():
        if prefix not in found:
            found[prefix] = _entries_of_fused(stacks)
    return found


def _csf_shape(shape):
    """Shape of the NVFP4 scales in a CSF stream: 16 rows each hold a base byte and 4 bits per scale."""
    return (shape[0] * 16, (shape[1] // 16 - 1) * 2)


def _csf_scales(fixed, exceptions):
    import numpy as np

    rows, cols = _csf_shape(tuple(fixed.shape))
    raw = fixed.numpy()
    base, codes = raw[:, :16].reshape(rows, 1), raw[:, 16:].reshape(rows, cols // 2)
    out = np.empty((rows, cols), dtype = np.uint8)
    out[:, 0::2] = base + (codes & 15)
    out[:, 1::2] = base + (codes >> 4)
    words = exceptions.numpy().astype(np.int64).reshape(-1)
    out.reshape(-1)[words & 0xFFFFFF] = words >> 24
    return torch.from_numpy(out)


def _entries_of_fused(stacks) -> dict:
    """The per-expert entries of a layer whose experts are packed together; empty if they are 16-bit weights."""
    out = {}
    for stack, projs in _FUSED_PARTS.items():
        weight = stacks.get((stack, ""))
        if weight is None or len(weight[1]) != 3:
            return {}
        if weight[2] is not None and weight[2].is_floating_point and weight[2].itemsize > 1:
            continue
        E, rows = weight[1][0], weight[1][1] // len(projs)
        for (name, suffix), (path, shape, dtype, key) in stacks.items():
            if name != stack:
                continue
            per_row = len(shape) == 3
            if per_row and shape[:2] != weight[1][:2]:
                return {}
            if not per_row and tuple(shape) not in {(E, len(projs))} | (
                {(E,)} if len(projs) == 1 else set()
            ):
                return {}
            for e in range(E):
                for p, proj in enumerate(projs):
                    part = (e, slice(p * rows, (p + 1) * rows)) if per_row else (e, p)[: len(shape)]
                    out[(e, proj, suffix[1:] or "weight")] = (
                        path,
                        (rows, shape[2]) if per_row else (),
                        dtype,
                        key,
                        part,
                    )
    return out


def _expert_keys(checkpoint_files) -> list:
    """The checkpoint's per-expert names, from the shard headers."""
    from safetensors import safe_open

    keys = []
    for path in checkpoint_files or []:
        if not str(path).endswith(".safetensors"):
            return []
        with safe_open(str(path), framework = "pt") as f:
            keys.extend(key for key in f.keys() if _EXPERT_KEY.match(key))
    return keys


def _format_of(entries) -> Optional[str]:
    """None unless every expert projection of the layer is packed alike."""
    by_proj: dict = {}
    for (idx, proj, suffix), (_, shape, dtype, *_) in entries.items():
        by_proj.setdefault((idx, proj), {})[suffix] = (shape, dtype)
    kinds = set()
    for parts in by_proj.values():
        if (
            "weight_packed" in parts
            and parts["weight_packed"][1] == torch.uint8
            and parts.get("weight_scale", (None, None))[1] == torch.float8_e4m3fn
            and "weight_global_scale" in parts
        ):
            kinds.add("nvfp4")
        elif (
            parts.get("weight", (None, None))[1] == torch.uint8
            and "weight_scale_2" in parts
            and parts.get("weight_scale", (None, None))[1] == torch.float8_e4m3fn
        ):
            kinds.add("nvfp4_modelopt")
        elif (
            parts.get("weight", (None, None))[1] == torch.float8_e4m3fn
            and parts.get("weight_scale", (None, None))[1] == torch.uint8
        ):
            shape, _ = parts["weight"]
            sshape, _ = parts["weight_scale"]
            kinds.add(
                "mxfp8"
                if len(shape) == 2 and tuple(sshape) == (shape[0], shape[1] // 32)
                else "other"
            )
        elif (
            parts.get("weight", (None, None))[1] == torch.float8_e4m3fn
            and parts.get("weight_scale", (None, None))[1] in _FP8_ROW_SCALE_DTYPES
        ):
            rows, scales = parts["weight"][0], parts["weight_scale"][0]
            kinds.add("fp8_row" if len(rows) == 2 and tuple(scales) == (rows[0], 1) else "other")
        else:
            kinds.add("other")
    return kinds.pop() if len(kinds) == 1 and "other" not in kinds else None


def _tails(name):
    parts = name.split(".")
    return [".".join(parts[i:]) for i in range(len(parts))]


def _match_prefix(module_name, prefixes):
    """Checkpoint prefix of an experts module (``a.b.experts`` vs ``x.a.b`` / ``a.b``), via the longest shared tail."""
    if not module_name.endswith(".experts"):
        return None
    if "mtp" not in module_name.split("."):
        # The checkpoint's prediction layers count from 0 again; a model without them must not see two candidates.
        prefixes = [p for p in prefixes if "mtp" not in p.split(".")]
    for tail in _tails(module_name[: -len(".experts")]):
        hits = [p for p in prefixes if p == tail or p.endswith("." + tail)]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            continue
        return None
    return _match_renamed_block(module_name, prefixes)


def _match_renamed_block(module_name, prefixes):
    """Mixtral and MiniMax files say ``layers.0.block_sparse_moe`` where transformers 5 says ``layers.0.mlp``."""
    layer = module_name.rsplit(".", 2)[0]
    if not layer.rpartition(".")[2].isdigit():
        return None
    for tail in _tails(layer)[:-1]:
        hits = [p for p in prefixes if ("." + p.rpartition(".")[0]).endswith("." + tail)]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def _renamed(item):
    return item["prefix"].rpartition(".")[2] != item["name"].split(".")[-2]


_GATED = ("gate_up_proj", "down_proj")
_UNGATED = ("up_proj", "down_proj")  # NemotronH: two stacks, no gate


def _stacks_of(module):
    """The names of a module's fused expert stacks, else None."""
    params = module._parameters
    for stacks in (_GATED, _UNGATED):
        if all(params.get(s) is not None and params[s].dim() == 3 for s in stacks):
            return stacks if stacks is _GATED or params.get("gate_proj") is None else None
    return None


def _fused_experts(model):
    return [(name, m) for name, m in model.named_modules() if _stacks_of(m) is not None]


def _orientation(module):
    """True if transposed (gate_up (E, H, 2I)), False if F.linear layout (gate_up (E, 2I, H)), None if unknown."""
    pe = _zoo()
    if pe is None:
        return None
    try:
        gate_up = pe.stack_rows_are_transposed(module, "gate_up_proj", "gate_up")
        down = pe.stack_rows_are_transposed(module, "down_proj", "down")
    except Exception:
        return None
    if not isinstance(gate_up, bool) or gate_up is not down:
        return None
    return gate_up


def _placeholder_shapes(fmt, E, N, K, parts):
    if fmt == "mxfp8":
        return {"codes": ((E, N, K), torch.uint8), "scales": ((E, N, K // 32), torch.uint8)}
    if fmt == "fp8_row":
        return {"codes": ((E, N, K), torch.uint8), "scales": ((E, N, 1), torch.float32)}
    return {
        "codes": ((E, N, K // 2), torch.uint8),
        "scales": ((E, N, K // 16), torch.uint8),
        "global": ((E, parts), torch.float32),
    }


def _plan(model, checkpoint_files):
    """All-or-nothing: every fused experts module maps to a complete packed per-expert set of a known format."""
    if _zoo() is None or not hasattr(_zoo(), "Nvfp4ExpertParam"):
        return None
    experts = _fused_experts(model)
    if not experts:
        return None
    try:
        scanned = _scan(checkpoint_files)
    except Exception:
        return None
    if not scanned:
        return None
    plan = []
    for name, module in experts:
        prefix = _match_prefix(name, list(scanned))
        if prefix is None:
            return None
        entries = scanned[prefix]
        if not entries:
            continue
        fmt = _format_of(entries)
        stacks = _stacks_of(module)
        first = module._parameters[stacks[0]].shape
        # The ungated forward indexes its stacks one expert at a time, F.linear layout.
        transposed = _orientation(module) if stacks is _GATED else False
        if fmt is None or transposed is None:
            return None
        E, rows, H = (first[0], first[2], first[1]) if transposed else tuple(first)
        width = rows // 2 if stacks is _GATED else rows
        want_down = (E, width, H) if transposed else (E, H, width)
        if tuple(module._parameters["down_proj"].shape) != want_down:
            return None
        idxs = {idx for idx, _, _ in entries}
        if idxs != set(range(E)):
            return None
        fused = len(next(iter(entries.values()))) > 4
        if fused and (transposed or stacks is not _GATED):
            return None
        plan.append(
            {
                "name": name,
                "module": module,
                "prefix": prefix,
                "entries": entries,
                "fmt": fmt,
                "transposed": transposed,
                "stacks": stacks,
                "runs_packed": _runs_packed(module, stacks),
                "plain": set(module._parameters) == set(stacks),
            }
        )
    if (
        len({item["stacks"] for item in plan}) != 1
        or len({item["prefix"] for item in plan}) != len(plan)
        or {item["fmt"] for item in plan} not in _MODEL_FORMATS
    ):
        return None
    return plan


def _ep_cut(model, module):
    """(lo, hi, mark): expert parallel loading reads only this rank's experts [lo, hi) of `module`, else None."""
    import sys

    tpn = sys.modules.get(__name__.rpartition(".")[0] + ".tp_native")
    cut = getattr(tpn, "ep_packed_load_cut", None)
    return cut(model, module) if callable(cut) else None


def _swap_in_placeholders(plan, model = None):
    for item in plan:
        module = item["module"]
        # Under expert parallel loading the placeholders and the fill hold this rank's experts only.
        item["cut"] = _ep_cut(model, module) if model is not None else None
        originals = {}
        for stack in item["stacks"]:
            param = module._parameters.pop(stack)
            originals[stack] = param
            E, N, K = param.shape
            if item.get("transposed"):
                N, K = K, N
            if item["cut"] is not None:
                E = item["cut"][1] - item["cut"][0]
            parts = 2 if stack == "gate_up_proj" else 1
            for kind, (shape, dtype) in _placeholder_shapes(item["fmt"], E, N, K, parts).items():
                module.register_parameter(
                    f"{_PLACEHOLDER}{stack}_{kind}",
                    torch.nn.Parameter(
                        torch.empty(shape, dtype = dtype, device = param.device), requires_grad = False
                    ),
                )
            module.__dict__[stack] = torch.empty(0, dtype = param.dtype, device = "meta")
        item["originals"] = originals
        item["dtype"] = originals["down_proj"].dtype


def _restore(plan, model = None):
    if model is not None:
        for attr, value in model.__dict__.pop("_unsloth_packed_ignore_backup", {}).items():
            if value is _UNSET:
                model.__dict__.pop(attr, None)
            else:
                setattr(model, attr, value)
    for item in plan:
        module = item["module"]
        for stack, param in item.get("originals", {}).items():
            module.__dict__.pop(stack, None)
            for key in [k for k in module._parameters if k.startswith(f"{_PLACEHOLDER}{stack}_")]:
                del module._parameters[key]
            module._parameters[stack] = param


_UNSET = object()


def _ignore_keys(model):
    backup = model.__dict__.setdefault("_unsloth_packed_ignore_backup", {})
    for attr, pattern in (
        ("_keys_to_ignore_on_load_missing", rf"\.{_PLACEHOLDER}"),
        (
            "_keys_to_ignore_on_load_unexpected",
            r"\.experts\.(\d+\.|(gate_up|down)_proj(_weight_scale(_2)?|_input_scale)?$)",
        ),
    ):
        current = getattr(model, attr, None)
        backup.setdefault(
            attr, model.__dict__.get(attr, _UNSET) if not isinstance(current, set) else set(current)
        )
        if isinstance(current, set):
            current.add(pattern)
        else:
            setattr(model, attr, list(current or []) + [pattern])


def _converter_order(conversions, stack):
    """(kept conversions, projection order of the fused ``stack``) or None when its converter is not a plain merge."""
    kept, order = [], None
    for conv in conversions:
        targets = list(
            getattr(conv, "_original_target_patterns", None)
            or getattr(conv, "target_patterns", None)
            or []
        )
        if any(str(t).rstrip("$").endswith("experts." + stack) for t in targets):
            sources = list(
                getattr(conv, "_original_source_patterns", None)
                or getattr(conv, "source_patterns", None)
                or []
            )
            if not any(re.search(r"experts\.(\*|\d)", str(src)) for src in sources):
                # A fused stack's own converter (Qwen3-VL-MoE's Transpose) reads no per-expert key: keep it.
                kept.append(conv)
                continue
            ops = [type(op).__name__ for op in getattr(conv, "operations", None) or []]
            if any(
                op
                not in (
                    "MergeModulelist",
                    "Concatenate",
                    "CompressedTensorsDequantize",
                    "DecompressExperts",
                )
                for op in ops
            ):
                return None
            projs = []
            for src in sources:
                m = re.search(r"experts\.\*\.([A-Za-z0-9_]+)\.weight", str(src))
                if m and m.group(1) not in projs:
                    projs.append(m.group(1))
            if not projs:
                return None
            order = projs
            continue
        kept.append(conv)
    return kept, order


class _Shards:
    def __init__(self):
        self.files = {}

    def get(self, entries, idx, proj, suffix):
        from safetensors import safe_open

        from ._windows_safetensors import pread_backend_kwargs

        path, _, _, key, *part = entries[(idx, proj, suffix)]
        if key.endswith(".nvfp4_csf_fixed") and suffix == "weight_scale":
            csf = {
                (idx, proj, "fixed"): entries[(idx, proj, suffix)],
                (idx, proj, "rest"): entries[(idx, proj, _CSF_EXCEPTIONS)],
            }
            return _csf_scales(self.get(csf, idx, proj, "fixed"), self.get(csf, idx, proj, "rest"))
        if path not in self.files:
            # each expert is read once into a preallocated buffer: pread where mmap -> GPU is slow
            self.files[path] = safe_open(
                path, framework = "pt", device = "cpu", **pread_backend_kwargs()
            )
        if part:
            return self.files[path].get_slice(key)[part[0]]
        return self.files[path].get_tensor(key)


def _fill(
    item,
    shards,
    to_host = False,
    card = None,
):
    pe = _zoo()
    module, entries, fmt = item["module"], item["entries"], item["fmt"]
    keep = (
        packed_experts_enabled()
        and item["runs_packed"]
        and (fmt != "fp8_row" or _runs_row_scaled_fp8())
    )
    transposed = bool(item.get("transposed"))
    cut = item.get("cut")
    lo = cut[0] if cut is not None else 0
    code_key = "weight_packed" if fmt == "nvfp4" else "weight"
    glob_key = "weight_global_scale" if fmt == "nvfp4" else "weight_scale_2"
    for stack in item["stacks"]:
        projs = item["order"][stack]
        holders = {
            k: module._parameters.pop(f"{_PLACEHOLDER}{stack}_{k}")
            for k in ("codes", "scales", "global")
            if f"{_PLACEHOLDER}{stack}_{k}" in module._parameters
        }
        device = holders["codes"].device
        if to_host:
            # Unpacking to 16 bit is the card's work; the result goes to host RAM below.
            device = torch.device("cpu") if keep or card is None else card
        if device.type == "meta":
            raise RuntimeError(
                f"Unsloth: the packed experts of {item['name']} were offloaded to disk; packed expert stacks "
                "need a GPU or CPU device map. Load with an explicit device_map that keeps the experts off disk."
            )
        # offload_layers swaps the codes only: the scales belong on the card.
        side = card if to_host and card is not None else device
        # Fresh buffers in the storage dtypes: a load-time cast of the placeholders must not round the scales.
        codes = torch.empty(tuple(holders["codes"].shape), dtype = torch.uint8, device = device)
        scale_dtype = torch.float32 if fmt == "fp8_row" else torch.uint8
        scales = torch.empty(tuple(holders["scales"].shape), dtype = scale_dtype, device = side)
        glob = (
            torch.empty(tuple(holders["global"].shape), dtype = torch.float32, device = side)
            if "global" in holders
            else None
        )
        del holders
        E, rows = codes.shape[0], codes.shape[1] // len(projs)
        if cut is not None:
            _check_headers(
                item, projs, rows, codes.shape[2], scales.shape[2], code_key, glob_key, glob
            )

        def _exact(tensor, target, what):
            # copy_ would broadcast a malformed (rows, 1) scale over the whole slice.
            if tuple(tensor.shape) != tuple(target.shape):
                raise RuntimeError(
                    f"Unsloth: {item['name']} expert {what} has shape {tuple(tensor.shape)}, expected "
                    f"{tuple(target.shape)}; the checkpoint does not match the model."
                )
            target.copy_(tensor)

        # Expert parallel: only this rank's experts [lo, lo + E) are read; another rank's are never touched.
        for i, e in enumerate(range(lo, lo + E)):
            for p, proj in enumerate(projs):
                rs = slice(p * rows, (p + 1) * rows)
                _exact(
                    shards.get(entries, e, proj, code_key).view(torch.uint8),
                    codes[i, rs],
                    f"{e}.{proj} codes",
                )
                scale = shards.get(entries, e, proj, "weight_scale")
                _exact(
                    scale if fmt == "fp8_row" else scale.view(torch.uint8),
                    scales[i, rs],
                    f"{e}.{proj} scales",
                )
                if glob is not None:
                    g = shards.get(entries, e, proj, glob_key)
                    if g.numel() != 1:
                        raise RuntimeError(
                            f"Unsloth: {item['name']} expert {e}.{proj} has {g.numel()} global scales, expected 1."
                        )
                    glob[i, p] = g.to(torch.float32).reshape(())
        dtype = item["dtype"]
        if fmt == "mxfp8":
            param = pe.Mxfp8ExpertParam(
                codes,
                packed_scales = scales,
                packed_dtype = dtype,
                packed_transposed = transposed,
            )
        elif fmt == "fp8_row":
            param = pe.Fp8BlockExpertParam(
                codes,
                packed_scales = scales,
                packed_block = (1, codes.shape[2]),
                packed_dtype = dtype,
                packed_transposed = transposed,
            )
        else:
            param = pe.Nvfp4ExpertParam(
                codes,
                packed_scales = scales,
                packed_global = glob,
                packed_dtype = dtype,
                packed_global_mode = "multiply" if fmt == "nvfp4_modelopt" else "divide",
                packed_transposed = transposed,
            )
        module.__dict__.pop(stack, None)
        if keep:
            module._parameters[stack] = param
        else:
            dense = param.dequantize(dtype)
            if to_host:
                dense = dense.cpu()
            module._parameters[stack] = torch.nn.Parameter(dense, requires_grad = False)
        if cut is not None:
            _mark_cut(module, stack, param, cut)
    module._unsloth_packed_expert_format = fmt if keep else None


def _check_headers(item, projs, rows, code_cols, scale_cols, code_key, glob_key, glob):
    """Every rank checks all experts, so a malformed checkpoint fails on every rank alike."""
    want = {code_key: (rows, code_cols), "weight_scale": (rows, scale_cols)}
    if glob is not None:
        want[glob_key] = None
    for e in range(item["cut"][2][0]):
        for proj in projs:
            for suffix, shape in want.items():
                entry = item["entries"].get((e, proj, suffix))
                got = None if entry is None else tuple(entry[1])
                if got is None or (got != shape if shape is not None else math.prod(got) != 1):
                    raise RuntimeError(
                        f"Unsloth: {item['name']} expert {e}.{proj}.{suffix} has shape {got}, expected "
                        f"{shape if shape is not None else 'one element'}; the checkpoint does not match the model."
                    )


def _mark_cut(module, stack, packed, cut):
    """The logical shape stays the whole stack: PEFT sizes the expert LoRA for every expert."""
    tpn = sys.modules[__name__.rpartition(".")[0] + ".tp_native"]
    new = module._parameters[stack]
    mark = cut[2]
    if new is packed:
        new._original_shape = torch.Size((mark[0],) + tuple(new._original_shape)[1:])
    else:  # UNSLOTH_PACKED_EXPERTS=0: a plain 16-bit stack, sized for PEFT by the preload wrapper
        tpn._patch_param_wrapper_preloaded_shape()
    setattr(new, _EXPERT_PRELOAD, mark)
    kept = packed.nbytes_packed() if new is packed else new.numel() * new.element_size()
    tpn.ep_packed_load_count(packed.nbytes_packed(), kept)


def _drop_idle_decompress_hook(model):
    """With nothing left to decompress, newer compressed-tensors' hook still breaks sharded stacks and offloaded layers."""
    hook = getattr(model, "ct_decompress_hook", None)
    if hook is None:
        return
    for module in model.modules():
        status = getattr(module, "quantization_status", None)
        if str(getattr(status, "value", status)).lower() == "compressed":
            return
    hook.remove()
    try:
        delattr(model, "ct_decompress_hook")
    except AttributeError:
        pass


@contextlib.contextmanager
def _threads_within_cpu_limit():
    """torch takes a thread per core it sees: above a container's CPU limit they wait for each other at every copy."""
    from ..dataset_num_proc import _usable_cpus

    threads = torch.get_num_threads()
    usable = _usable_cpus() or threads
    if threads <= usable:
        yield
        return
    torch.set_num_threads(usable)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _card_of_host_layers(model):
    """The output layer's card: with several GPUs, finish_block_swap_load runs the layers in RAM there."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    weights = (getattr(head, "weight", None), *model.parameters())
    return next((w.device for w in weights if w is not None and w.device.type == "cuda"), None)


def finalize_packed_experts(model) -> int:
    plan = model.__dict__.pop(_PLAN_ATTR, None)
    if not plan:
        return 0
    if any("order" not in item for item in plan):
        _restore(plan, model)
        _refuse_random_experts({item["fmt"] for item in plan})
        return 0
    model.__dict__.pop("_unsloth_packed_ignore_backup", None)
    shards = _Shards()
    swap = sys.modules.get("unsloth_zoo.block_swap")
    loads_to_host = getattr(swap, "loads_to_host", None)
    card = _card_of_host_layers(model)
    hosted = False
    with torch.no_grad():
        for item in plan:
            to_host = loads_to_host is not None and loads_to_host(model, item["name"])
            with _threads_within_cpu_limit() if to_host else contextlib.nullcontext():
                _fill(item, shards, to_host, card)
                if to_host:
                    swap.packed_experts_filled(model, item["name"])
                    hosted = True
    # The merge converters were dropped above: a 16-bit export needs them back.
    model._unsloth_per_expert_checkpoint = True
    if hosted or any(p.device.type == "cuda" for i in plan for p in i["module"].parameters()):
        restore_expert_merges(model)
    names = {
        "nvfp4": "NVFP4",
        "nvfp4_modelopt": "ModelOpt NVFP4",
        "mxfp8": "MXFP8",
        "fp8_row": "FP8",
    }
    kind = " and ".join(names[fmt] for fmt in dict.fromkeys(item["fmt"] for item in plan))
    if not plan[0]["runs_packed"]:
        print(f"Unsloth: decoded {2 * len(plan)} {kind} routed-expert stacks to 16 bit.")
    elif packed_experts_enabled():
        print(
            f"Unsloth: kept {2 * len(plan)} {kind} routed-expert stacks packed"
            + (f": {plan[0]['why']}" if "why" in plan[0] else "")
            + f" ({PACKED_EXPERTS_ENV}=0 dequantizes them to 16 bit)."
        )
    return len(plan)


def restore_expert_merges(model) -> None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    conversions = vars(base).get("_weight_conversions")
    if conversions is None or not getattr(base, "_unsloth_per_expert_checkpoint", False):
        return
    from .quantized_base_export import with_expert_merges

    base._weight_conversions = with_expert_merges(base, conversions)


def _offloads(device_map, names) -> bool:
    if not isinstance(device_map, dict):
        return False
    offloaded = {"disk", "meta"}
    # accelerate dispatches cpu modules only when the map also has an accelerator
    if {str(v) for v in device_map.values()} - {"cpu", "disk", "meta"}:
        offloaded.add("cpu")
    for key, value in device_map.items():
        if str(value) not in offloaded:
            continue
        for name in names:
            if key == "" or name == key or name.startswith(key + ".") or key.startswith(name + "."):
                return True
    return False


class _ExpertsWouldBeRandom(RuntimeError):
    pass


def _refuse_random_experts(formats):
    """transformers has no converter for ModelOpt's per-expert names: experts not read here would start random."""
    if "nvfp4_modelopt" in formats:
        raise _ExpertsWouldBeRandom(
            "Unsloth: the routed experts of this ModelOpt NVFP4 checkpoint cannot be loaded into this model here; "
            "they would be random. Keep the whole model on the GPU, or load a 16-bit or bitsandbytes 4-bit version."
        )


def _refuse_unscaled_experts(entries):
    """Before 5.13 transformers joins the codes of experts that are not read here and drops their scales."""
    if _transformers_release() >= (5, 13):
        return
    if any(kind == "weight_scale" and (e, proj, "weight") in entries for e, proj, kind in entries):
        raise _ExpertsWouldBeRandom(
            "Unsloth: this transformers release drops the scales of this checkpoint's routed experts, so they "
            "would be wrong. Update transformers, or load a 16-bit version of this model."
        )


def _refuse_unscaled_layers(model, checkpoint_files):
    if _transformers_release() >= (5, 13):
        return
    scanned = _scan(checkpoint_files)
    layers = [p for p in scanned if "mtp" not in p.split(".")]
    for name, _ in _fused_experts(model):
        prefix = _match_prefix(name, list(scanned))
        # A layer not found by name can still be one that transformers renames and joins.
        for found in [prefix] if prefix is not None else layers:
            _refuse_unscaled_experts(scanned[found])


def _checkpoint_formats(checkpoint_files):
    try:
        return {_format_of(entries) for entries in _scan(checkpoint_files).values()}
    except Exception:
        return set()


def _transformers_joins_experts(
    model,
    stack,
    since = (5, 15),
) -> bool:
    """Without a rule in transformers (Gemma 4) per-expert weights find no stack, which stays random."""
    if _transformers_release() < since:
        return False
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        found = _converter_order(get_model_conversion_mapping(model), stack)
    except Exception:
        return True
    return found is None or found[1] is not None


def _transformers_scales_experts() -> bool:
    """Before 5.13 transformers joins bare FP8 codes without their scales; 5.13 and 5.14 fail without a base prefix."""
    return _transformers_release() >= (5, 15)


def _transformers_release() -> tuple:
    import transformers
    from packaging.version import Version
    return Version(transformers.__version__).release


# RTX 5060 Ti: packed FP8 is as fast or faster with 128 experts per layer, 2 to 11% slower with Mixtral's 8.
_FP8_ROWS_MIN_EXPERTS = 64
_FREE_AFTER_LOADING = 0.2


def _target_cards(device_map) -> list:
    if isinstance(device_map, str):
        return list(range(torch.cuda.device_count()))
    cards = set()
    for place in device_map.values() if isinstance(device_map, dict) else ():
        try:
            device = torch.device("cuda", place) if isinstance(place, int) else torch.device(place)
        except (RuntimeError, TypeError, ValueError):
            return []
        if device.type != "cuda":
            return []
        cards.add(torch.cuda.current_device() if device.index is None else device.index)
    return sorted(cards)


def _sizes_in_16bit_and_packed(plan, model) -> tuple:
    dense = sum(p.numel() * max(p.element_size(), 2) for p in model.parameters())
    packed = dense
    for item in plan:
        for stack in item["stacks"]:
            p = item["module"]._parameters[stack]
            rows = p.shape[2] if item["transposed"] else p.shape[1]
            packed += p.numel() + 4 * p.shape[0] * rows - p.numel() * max(p.element_size(), 2)
    return dense, packed


def _fp8_rows_stay_packed(plan, model, device_map) -> bool:
    if (
        not torch.cuda.is_available()
        or not packed_experts_enabled()
        or not _runs_row_scaled_fp8()
        or not all(item["runs_packed"] for item in plan)
    ):
        return False
    places = {str(v) for v in device_map.values()} if isinstance(device_map, dict) else set()
    if os.environ.get(PACKED_EXPERTS_ENV, "").strip():
        return not places & {"cpu", "disk", "meta"}
    from ._utils import usable_cuda_bytes

    cards = _target_cards(device_map)
    if not cards or not all(_runs_fused_fp8(card) for card in cards):
        return False
    reasons = {
        _fp8_experts_keep_16bit_reason(_zoo(), model, torch.device("cuda", c)) for c in cards
    }
    many = all(
        len({idx for idx, _, _ in item["entries"]}) >= _FP8_ROWS_MIN_EXPERTS
        and item["module"]._parameters[item["stacks"][0]].dtype
        == torch.bfloat16  # the fused kernel's
        for item in plan
    )
    free = sum(usable_cuda_bytes(card) for card in cards)
    dense, packed = _sizes_in_16bit_and_packed(plan, model)
    room = free * (1 - _FREE_AFTER_LOADING)
    sizes = f"{packed / 2**30:.1f} GiB instead of {dense / 2**30:.1f}, {free / 2**30:.1f} free"
    # An unmade device map may move packed experts off the card: leave them to transformers.
    if isinstance(device_map, str) and packed > room:
        return False
    if (many and reasons == {None}) or dense > room:
        plan[0]["why"] = f"the model needs {sizes}"
        return True
    print(
        "Unsloth: loading the FP8 routed experts in 16 bit, which fits and is the faster choice here. "
        f"{PACKED_EXPERTS_ENV}=1 keeps them packed (the model needs {sizes})."
    )
    return False


def _runs_fused_fp8(card) -> bool:
    try:
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import fp8_fused_enabled
    except ImportError:
        return False
    return torch.version.hip is None and bool(fp8_fused_enabled(torch.device("cuda", card)))


def _before_loading(
    quantizer,
    model,
    checkpoint_files,
    device_map = None,
):
    # dequantize=True asks transformers for 16-bit experts; its own (lossy) path is left as it is.
    if getattr(getattr(quantizer, "quantization_config", None), "dequantize", False):
        return
    # transformers' own tensor / expert parallel load shards the stacks per rank; the placeholders are whole stacks.
    if (
        getattr(getattr(model, "config", None), "distributed_config", None) is not None
        or getattr(model, "_device_mesh", None) is not None
        or (getattr(model, "tp_size", None) or 1) > 1
    ):
        plan = None
    else:
        plan = _plan(model, checkpoint_files)
    if not plan:
        if _fused_experts(model):
            _refuse_random_experts(_checkpoint_formats(checkpoint_files))
            _refuse_unscaled_layers(model, checkpoint_files)
        return
    stack = plan[0]["stacks"][0]
    joins = _transformers_joins_experts(model, stack)
    formats = {item["fmt"] for item in plan}
    if joins and formats == {"fp8_row"}:
        if not _fp8_rows_stay_packed(plan, model, device_map):
            return
        plan[0]["transformers_can"] = True
    # Mixtral's NVFP4 experts load right in 16-bit there, and train 16% faster than packed (RTX 3060).
    if formats == {"nvfp4"} and _renamed(plan[0]):
        if _transformers_joins_experts(model, stack, since = (5, 13)):
            return
    # Accelerate dispatches an offloaded experts module before the fill can read its shards: leave it to transformers.
    if _offloads(device_map, [item["name"] for item in plan]):
        _refuse_random_experts({item["fmt"] for item in plan})
        if not joins:
            raise _ExpertsWouldBeRandom(
                "Unsloth: the device_map offloads routed experts, and transformers cannot load this model's experts "
                "from this checkpoint: they would be random, or wrong before transformers 5.15. Use a device_map that "
                "keeps the experts on the GPU, or load the whole model on the CPU."
            )
        print(
            "Unsloth: the device_map offloads routed experts, so transformers loads them its own way instead of "
            "keeping them packed."
        )
        return
    _swap_in_placeholders(plan, model)
    _ignore_keys(model)
    model.__dict__[_PLAN_ATTR] = plan
    quantizer._unsloth_packed_expert_model = model


_DEFAULT_ORDER = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "up_proj": ("up_proj",),
    "down_proj": ("down_proj",),
}


def _cast_to_the_stack():
    """transformers decodes packed experts into the dtype of the file's scales; the stack wants its own."""
    from transformers.core_model_loading import ConversionOps, _IdentityOp

    class CastToTheStack(ConversionOps):
        def convert(
            self,
            input_dict,
            full_layer_name = None,
            model = None,
            **kwargs,
        ):
            try:
                dtype = model.get_parameter(full_layer_name).dtype
            except Exception:
                return input_dict
            if not dtype.is_floating_point or dtype == getattr(torch, "float8_e4m3fn", None):
                return input_dict
            return {
                key: value.to(dtype) if isinstance(value, torch.Tensor) else value
                for key, value in input_dict.items()
            }

        @property
        def reverse_op(self):
            return _IdentityOp()

    return CastToTheStack()


def expert_join_rules(model, conversions, keys) -> list:
    if not any(_EXPERT_KEY.match(key) for key in keys):
        return []
    experts = _fused_experts(model)
    # transformers joins into F.linear stacks, one expert after another; unsloth_zoo keeps those of Qwen3-VL-MoE turned.
    turned = {_orientation(module) for _, module in experts}
    if turned not in ({False}, {True}):
        return []
    from transformers.core_model_loading import (
        Concatenate,
        MergeModulelist,
        Transpose,
        WeightConverter,
    )

    rules = []
    for stack, projs in _DEFAULT_ORDER.items():
        if any(stack not in module._parameters for _, module in experts):
            continue
        found = _converter_order(conversions, stack)
        if found is None or found[1] is not None:
            continue
        operations = [MergeModulelist(dim = 0)]
        if len(projs) > 1:
            operations.append(Concatenate(dim = 1))
        if True in turned:
            operations.append(Transpose(1, 2))
        operations.append(_cast_to_the_stack())
        rules.append(
            WeightConverter(
                source_patterns = [f"experts.*.{proj}.weight" for proj in projs],
                target_patterns = f"experts.{stack}",
                operations = operations,
            )
        )
    return rules


def drop_expert_join_rules(model, rules) -> None:
    """The rules only load: reversed by save_pretrained they would write per-expert names that no loader joins."""
    conversions = getattr(model, "_weight_conversions", None)
    if not rules or not conversions:
        return
    targets = {rule._original_target_patterns[0] for rule in rules}
    model._weight_conversions = [
        conv
        for conv in conversions
        if not targets.intersection(getattr(conv, "_original_target_patterns", None) or ())
    ]


def _filter_conversions(quantizer, conversions):
    model = getattr(quantizer, "_unsloth_packed_expert_model", None)
    plan = model.__dict__.get(_PLAN_ATTR) if model is not None else None
    if not plan:
        return conversions
    kept = list(conversions)
    order = {}
    entries = plan[0]["entries"]
    known = {proj for _, proj, _ in entries}
    for stack in plan[0]["stacks"]:
        result = _converter_order(kept, stack)
        if result is not None and result[1] is None:
            # No per-expert merge for this model: default to gate / up / down order if the checkpoint holds it.
            default = _DEFAULT_ORDER[stack]
            plain = all(item.get("plain") for item in plan) and set(default) <= known
            result = (result[0], list(default) if plain else None)
        if result is None or result[1] is None:
            break
        kept, order[stack] = result
    if len(order) < 2 or not {proj for projs in order.values() for proj in projs} <= known:
        _restore(plan, model)
        model.__dict__.pop(_PLAN_ATTR, None)
        _refuse_random_experts({item["fmt"] for item in plan})
        for item in plan:
            _refuse_unscaled_experts(item["entries"])
        return conversions
    for item in plan:
        item["order"] = order
    return kept


_INSTALLED = False


def _ask_quantizer_for_conversions():
    from transformers import modeling_utils

    mapping = modeling_utils.get_model_conversion_mapping

    @functools.wraps(mapping)
    def get_model_conversion_mapping(
        model,
        key_mapping = None,
        hf_quantizer = None,
        *args,
        **kwargs,
    ):
        conversions = mapping(model, key_mapping, hf_quantizer, *args, **kwargs)
        ask = getattr(hf_quantizer, "update_weight_conversions", None)
        return conversions if ask is None else ask(conversions)

    modeling_utils.get_model_conversion_mapping = get_model_conversion_mapping


def _unpack_experts_an_automatic_map_offloads():
    """max_memory or uneven cards: transformers makes the map after the choice, and can put layers on the CPU or disk."""
    from transformers import modeling_utils

    mapping = modeling_utils.get_model_conversion_mapping
    placing = getattr(modeling_utils, "_get_device_map", None)
    if placing is None:
        return

    def choice(model):
        plan = model.__dict__.get(_PLAN_ATTR)
        return plan[0] if plan and plan[0].get("transformers_can") else None

    @functools.wraps(mapping)
    def get_model_conversion_mapping(model, *args, **kwargs):
        conversions = mapping(model, *args, **kwargs)
        chosen = choice(model)
        if chosen is not None:
            again = lambda: modeling_utils.get_model_conversion_mapping(model, *args, **kwargs)
            chosen["conversions"] = conversions, again
        return conversions

    @functools.wraps(placing)
    def _get_device_map(model, device_map, max_memory, *args, **kwargs):
        chosen = choice(model) if isinstance(device_map, str) else None
        if chosen is None or "conversions" not in chosen:
            return placing(model, device_map, max_memory, *args, **kwargs)
        # transformers changes max_memory in place
        budget = dict(max_memory) if isinstance(max_memory, dict) else max_memory
        made = placing(model, device_map, budget, *args, **kwargs)
        if _target_cards(made):
            return made
        conversions, again = chosen["conversions"]
        _restore(model.__dict__.pop(_PLAN_ATTR), model)
        conversions[:] = again()
        print(
            "Unsloth: the device_map offloads a part of the model, so transformers loads the routed experts in 16 bit."
        )
        return placing(model, device_map, max_memory, *args, **kwargs)

    modeling_utils.get_model_conversion_mapping = get_model_conversion_mapping
    modeling_utils._get_device_map = _get_device_map


def _refuse_per_expert_files_on_transformers_4():
    """transformers 4 has fused experts for Qwen3-VL-MoE and joins no per-expert file: they stay random."""
    try:
        from transformers.quantizers.quantizer_compressed_tensors import (
            CompressedTensorsHfQuantizer,
        )
    except Exception:
        return
    update = CompressedTensorsHfQuantizer.update_missing_keys
    if getattr(update, "_unsloth_packed_experts", False):
        return

    @functools.wraps(update)
    def update_missing_keys(self, model, missing_keys, *args, **kwargs):
        missing_keys = update(self, model, missing_keys, *args, **kwargs)
        if any(re.search(r"\.experts\.(gate_up|down)_proj$", key) for key in missing_keys):
            raise _ExpertsWouldBeRandom(
                "Unsloth: this checkpoint has one tensor per expert, and transformers 4 cannot load them into this "
                "model: its experts would be random. Update transformers to version 5, or load a 16-bit version of "
                "this model."
            )
        return missing_keys

    update_missing_keys._unsloth_packed_experts = True
    CompressedTensorsHfQuantizer.update_missing_keys = update_missing_keys


def install_packed_expert_loading() -> bool:
    """Patch the compressed-tensors quantizer (transformers 5 weight converters only); idempotent."""
    global _INSTALLED
    if _INSTALLED:
        return True
    # On 4.x core_model_loading may be the stub import_fixes gives PEFT.
    if _transformers_release() < (5,):
        _refuse_per_expert_files_on_transformers_4()
        return False
    try:
        from transformers.quantizers.quantizer_compressed_tensors import (
            CompressedTensorsHfQuantizer,
        )
        import transformers.core_model_loading  # noqa: F401  (5.x only)
    except Exception:
        return False
    if _zoo() is None or not hasattr(_zoo(), "Nvfp4ExpertParam"):
        return False
    before = CompressedTensorsHfQuantizer._process_model_before_weight_loading
    after = CompressedTensorsHfQuantizer._process_model_after_weight_loading
    update = getattr(CompressedTensorsHfQuantizer, "update_weight_conversions", None)
    if update is None:
        # transformers before 5.8 never asks the quantizer.
        update = lambda self, conversions, *args, **kwargs: conversions
        _ask_quantizer_for_conversions()

    if _transformers_scales_experts():
        _unpack_experts_an_automatic_map_offloads()

    def _process_model_before_weight_loading(self, model, **kwargs):
        result = before(self, model, **kwargs)
        self._unsloth_expert_keys = _expert_keys(kwargs.get("checkpoint_files"))
        self._unsloth_loading_model = model
        try:
            _before_loading(self, model, kwargs.get("checkpoint_files"), kwargs.get("device_map"))
        except _ExpertsWouldBeRandom:
            raise
        except Exception as exc:
            plan = model.__dict__.pop(_PLAN_ATTR, None)
            if plan:
                _restore(plan, model)
            print(
                f"Unsloth: could not plan packed expert stacks ({exc}); loading them as transformers does."
            )
        return result

    def update_weight_conversions(self, weight_conversions, *args, **kwargs):
        planned = getattr(self, "_unsloth_packed_expert_model", None)
        # transformers before 5.21 does not pass the model.
        model = getattr(self, "_unsloth_loading_model", None)
        rules = []
        if model is not None and not (planned is not None and planned.__dict__.get(_PLAN_ATTR)):
            rules = expert_join_rules(
                model, weight_conversions, getattr(self, "_unsloth_expert_keys", ())
            )
        self._unsloth_expert_rules = rules
        out = update(self, list(weight_conversions) + rules, *args, **kwargs)
        return _filter_conversions(self, out)

    def _process_model_after_weight_loading(self, model, **kwargs):
        finalize_packed_experts(model)
        drop_expert_join_rules(model, getattr(self, "_unsloth_expert_rules", None))
        self._unsloth_loading_model = None
        result = after(self, model, **kwargs)
        _drop_idle_decompress_hook(model)
        return result

    _process_model_before_weight_loading._unsloth_packed_experts = True
    CompressedTensorsHfQuantizer._process_model_before_weight_loading = (
        _process_model_before_weight_loading
    )
    CompressedTensorsHfQuantizer._process_model_after_weight_loading = (
        _process_model_after_weight_loading
    )
    CompressedTensorsHfQuantizer.update_weight_conversions = update_weight_conversions
    from .quantized_base_export import patch_packed_experts_save

    patch_packed_experts_save()
    _INSTALLED = True
    return True


_EXPERT_PRELOAD = (
    "_unsloth_tp_expert_preload"  # tp_native: a stack expert parallel loading cut to this rank
)


def _expert_preloads(model):
    """Every stack expert parallel loading already cut to this rank's experts: (module, name, stack, mark)."""
    out = []
    for module in model.modules():
        for name, param in module._parameters.items():
            mark = getattr(param, _EXPERT_PRELOAD, None) if param is not None else None
            if mark is not None:
                out.append((module, name, param, mark))
    return out


def _restore_expert_preloads(preloaded):
    """Without the mark, expert parallel cannot shard the block; PEFT sizes LoRA from the full logical shape."""
    for module, name, old, mark in preloaded:
        new = module._parameters.get(name)
        if new is None or new is old:
            continue
        setattr(new, _EXPERT_PRELOAD, mark)
        shape = getattr(new, "_original_shape", None)
        if shape is not None:
            new._original_shape = torch.Size((mark[0],) + tuple(shape)[1:])
        if hasattr(old, "_is_hf_initialized"):
            new._is_hf_initialized = old._is_hf_initialized


_ONE_EXPERT_NF4_REASON = (
    "one expert per rank under expert parallel (a 4-bit expert shard keeps 2 per rank)"
)


def _keep_one_expert_preloads_dense(one_expert, had_quant_state, summary):
    reverted, nbytes, modules = 0, 0, {}
    for module, name, old, _ in one_expert:
        if module._parameters.get(name) is old:
            continue
        module._parameters[name] = old
        modules[id(module)] = module
        reverted += 1
        nbytes += old.numel() * old.element_size()
    for key, module in modules.items():
        if not had_quant_state.get(key, False):
            module.__dict__.pop("quant_state", None)
    if not reverted:
        return 0
    if summary is None:
        print(
            f"Unsloth: UNSLOTH_MOE_EXPERTS_QUANTIZE=nf4 left {reverted} routed-expert stacks in 16 bit: "
            f"{_ONE_EXPERT_NF4_REASON}."
        )
        return reverted
    summary["converted"] = summary.get("converted", reverted) - reverted
    entry = summary.setdefault("dense", {}).setdefault(_ONE_EXPERT_NF4_REASON, [0, 0])
    entry[0] += reverted
    entry[1] += nbytes
    return reverted


def _has_fp8_linears(model) -> bool:
    from .loader_utils import _is_fp8_weight_quant_config

    config = getattr(model, "config", None)
    quant = getattr(config, "quantization_config", None) or getattr(
        getattr(config, "text_config", None), "quantization_config", None
    )
    if not quant:
        return False
    try:
        return _is_fp8_weight_quant_config(quant)
    except Exception:
        return False


# RTX 40 and RTX 50 (sm89, sm120): FP8 experts measured no slower than 16 bit.
_FP8_EXPERTS_MEASURED = ((8, 9), (12, 0))


def _expert_stack_modules(model):
    for module in model.modules():
        stacks = [module._parameters.get(name) for name in ("gate_up_proj", "down_proj")]
        if all(
            type(p) is torch.nn.Parameter and p.dim() == 3 and p.is_floating_point() for p in stacks
        ):
            yield module


def experts_format_while_loading(
    model,
    load_in_fp8 = False,
    full_finetuning = False,
):
    """NF4 waits for the load's end: bitsandbytes needs its forward routed first."""
    pe = _zoo()
    if pe is None or not hasattr(pe, "experts_quantize_format"):
        return None
    if full_finetuning or os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1":
        return None
    if _expert_preloads(model) or next(_expert_stack_modules(model), None) is None:
        return None
    if os.environ.get("UNSLOTH_MOE_EXPERTS_QUANTIZE", "").strip():
        fmt = pe.experts_quantize_format()
    elif load_in_fp8 not in (False, None) and _has_fp8_linears(model):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fmt = None if _fp8_experts_keep_16bit_reason(pe, model, device) else "fp8_block"
    else:
        fmt = None
    if fmt == "nf4" or fmt not in getattr(pe, "EXPERTS_QUANTIZE_FORMATS", ()):
        return None
    return fmt


def _fp8_experts_keep_16bit_reason(
    pe,
    model,
    device = None,
):
    """None when the block-FP8 experts run the fused kernel at no step-time cost here, else why they stay 16 bit."""
    if device is None:
        try:
            stack = next(iter(pe.iter_dense_expert_stacks(model)), None)
        except Exception:
            stack = None
        if stack is None:
            return None
        device = stack[1].gate_up_proj.device
    import torch

    if device.type != "cuda" or torch.version.hip is not None:
        return "the fused FP8 expert GEMM is CUDA only"
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability not in _FP8_EXPERTS_MEASURED:
        return f"FP8 experts are not measured on sm{capability[0]}{capability[1]}"
    try:
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import fp8_fused_enabled
        if not fp8_fused_enabled(device):
            return "the fused FP8 expert GEMM is unavailable here"
    except Exception as exc:
        return f"the fused FP8 expert GEMM is unavailable here ({type(exc).__name__})"
    return None


def _packed_by_4bit(module):
    """Whether load_in_4bit packs these fused experts: unsloth_zoo's own test, without its class patching."""
    cls = type(module)
    if cls.__name__ in ("GptOssExperts", "Llama4TextExperts"):
        return True  # loaded as one Linear4bit per expert
    try:
        from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as bnb4
        from unsloth_zoo.temporary_patches.common import (
            is_transformers_v5_moe_quantization_available,
        )
        from unsloth_zoo.temporary_patches.moe_experts_interface import expert_forward_is_handled

        if not (is_transformers_v5_moe_quantization_available() and bnb4._is_expert_module(module)):
            return False
        return (
            getattr(cls, "_unsloth_bnb4bit_routed", False)
            or expert_forward_is_handled(module)
            or (
                bnb4._is_generic_transformers_experts_forward(cls.__dict__.get("forward"))
                and bnb4._experts_layout_is_standard(module)
            )
        )
    except (ImportError, AttributeError):
        return False


def experts_in_16bit_note(
    model,
    flag,
    reason = "",
    setting = "",
):
    """The line to print when `flag` left fused MoE expert stacks in 16 bit, else None."""
    import torch

    size, seen, packs = 0, set(), False
    for name, module in model.named_modules():
        if "expert" not in name.lower() and "expert" not in type(module).__name__.lower():
            continue
        for p in module._parameters.values():
            # Packed stacks are subclasses of Parameter.
            if type(p) is torch.nn.Parameter and p.dim() == 3 and p.is_floating_point():
                if p.element_size() >= 2 and id(p) not in seen:
                    seen.add(id(p))
                    size += p.numel() * p.element_size()
                    packs = packs or _packed_by_4bit(module)
    if not size:
        return None
    note = f"Unsloth: {flag} keeps the routed experts in 16 bit ({size / 2**30:.1f} GiB{reason})."
    if packs:
        note += " load_in_4bit = True packs them too and needs the least memory."
    if setting:
        note += f" {'Or set' if packs else 'Set'} {setting}"
    return note


def quantize_moe_experts_if_requested(
    model,
    full_finetuning = False,
    load_in_fp8 = False,
) -> int:
    from .onthefly_quant import packed_experts_of_this_load

    env = os.environ.get("UNSLOTH_MOE_EXPERTS_QUANTIZE", "").strip()
    fp8_default = load_in_fp8 not in (False, None) and env == "" and _has_fp8_linears(model)
    back = " UNSLOTH_MOE_EXPERTS_QUANTIZE=0 keeps them in 16 bit." if fp8_default else ""
    while_loading, loaded_as = packed_experts_of_this_load()
    if while_loading:
        print(_quantize_summary_lines(loaded_as, while_loading, None)[0] + back)
        if next(_expert_stack_modules(model), None) is None:
            return while_loading
    pe = _zoo()
    if pe is None or not hasattr(pe, "experts_quantize_format"):
        if env not in ("", "0"):
            print(
                "Unsloth: UNSLOTH_MOE_EXPERTS_QUANTIZE needs a newer unsloth_zoo; experts stay 16 bit."
            )
        return 0
    if fp8_default:
        fmt = "fp8_block" if "fp8_block" in getattr(pe, "EXPERTS_QUANTIZE_FORMATS", ()) else None
        if fmt is not None and not (
            full_finetuning or os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1"
        ):
            reason = _fp8_experts_keep_16bit_reason(pe, model)
            if reason is not None:
                note = experts_in_16bit_note(
                    model,
                    "load_in_fp8",
                    f"; {reason}",
                    "UNSLOTH_MOE_EXPERTS_QUANTIZE=fp8_block to store them in block FP8: about half their "
                    "memory. Larger MoE steps measured faster, small ones slower.",
                )
                if note is not None:
                    print(note)
                return 0
    else:
        fmt = pe.experts_quantize_format()
    if fmt is None:
        return while_loading
    if full_finetuning or os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1":
        if fp8_default:
            return 0  # the experts train: they stay 16 bit, as before
        print(
            "Unsloth: UNSLOTH_MOE_EXPERTS_QUANTIZE is ignored for full finetuning (the experts train)."
        )
        return 0
    preloaded = _expert_preloads(model)
    one_expert = (
        [entry for entry in preloaded if entry[3][0] // entry[3][1] < 2] if fmt == "nf4" else []
    )
    had_quant_state = {id(entry[0]): "quant_state" in entry[0].__dict__ for entry in one_expert}
    summary = (
        {} if "summary" in inspect.signature(pe.quantize_moe_expert_stacks).parameters else None
    )
    if summary is None:
        count = pe.quantize_moe_expert_stacks(model, fmt)
    else:
        count = pe.quantize_moe_expert_stacks(model, fmt, summary = summary)
    count -= _keep_one_expert_preloads_dense(one_expert, had_quant_state, summary)
    _restore_expert_preloads(preloaded)
    if fp8_default and not count:
        note = experts_in_16bit_note(model, "load_in_fp8")
        if note is not None:
            print(note)
        return count
    for line in _quantize_summary_lines(fmt, count, summary):
        print(line + (back if " stacks to " in line else ""))
    return count


def _quantize_summary_lines(fmt, count, summary):
    lines = []
    if count:
        lines.append(
            f"Unsloth: quantized {count} 16-bit routed-expert stacks to {fmt.upper()} (round to nearest)."
        )
    dense = (summary or {}).get("dense") or {}
    for reason, (stacks, nbytes) in sorted(dense.items()):
        lines.append(
            f"Unsloth: UNSLOTH_MOE_EXPERTS_QUANTIZE={fmt} left {stacks} routed-expert stacks "
            f"({nbytes / 2**30:.2f} GiB) in 16 bit: {reason}."
        )
    for entry in (summary or {}).get("unrouted") or []:
        lines.append(
            f"Unsloth: NF4 experts kept in 16 bit, the 4-bit forward could not be routed ({entry})."
        )
    if not lines and summary is not None:
        lines.append(
            f"Unsloth: UNSLOTH_MOE_EXPERTS_QUANTIZE={fmt} found no frozen 16-bit routed-expert stacks to quantize."
        )
    return lines
