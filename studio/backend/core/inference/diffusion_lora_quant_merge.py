# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Merges LoRA/LoKR into ComfyUI-quantized weights; restores originals in place, so compiled graphs stay valid."""

from __future__ import annotations

import itertools
import os
import traceback
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

from .diffusion_load_stop import raise_if_load_stopped

MERGE_ENV = "UNSLOTH_DIFFUSION_LORA_QUANT_MERGE"
_MERGED_ATTR = "_unsloth_lora_quant_merged"
_HOST_RESERVE = 8 << 30
_FP8_MAX = 448.0
_INT8_MAX = 127.0


# "0": a weight change re-merges every merged layer, not only those of the changed adapters.
INCREMENTAL_ENV = "UNSLOTH_DIFFUSION_LORA_INCREMENTAL_REMERGE"


class LoraMergeError(ValueError):
    """The LoRA does not fit the quantized model it is merged into."""


def enabled() -> bool:
    return (os.environ.get(MERGE_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def _incremental() -> bool:
    return (os.environ.get(INCREMENTAL_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def merged(pipe: Any) -> bool:
    return getattr(pipe, _MERGED_ATTR, None) is not None


@dataclass
class _Term:
    """``scale * weight * delta`` on one layer, delta = ``B @ A`` or ``kron(w1, w2)``."""

    adapter: str
    kind: str
    a: Any  # A (r, in) or w1
    b: Any  # B (out, r) or w2
    scale: float
    rows: Optional[tuple[int, int]] = None
    order: int = 0  # place in the walk that found it


@dataclass
class _Layer:
    module: Any
    group: int  # ConvRot group, 0 for none
    name: str
    backup: dict = field(default_factory = dict)
    terms: list = field(default_factory = list)


def _weight_kind(weight: Any) -> Optional[str]:
    import torch

    name = type(weight).__name__
    if name in ("Float8Tensor", "Int8Tensor", "HostedInt8Parts"):
        qdata, scale = getattr(weight, "qdata", None), getattr(weight, "scale", None)
        # Per-row symmetric (ComfyUI fp8 / int8 layout); anything else keeps its adapters.
        if (
            qdata is None
            or scale is None
            or qdata.dim() != 2
            or tuple(scale.shape) != (qdata.shape[0], 1)
        ):
            return None
        zero = getattr(weight, "zero_point", None)
        if zero is not None and bool(torch.count_nonzero(zero)):
            return None
        return "fp8" if name == "Float8Tensor" else "int8"
    if type(weight) is torch.Tensor or (
        isinstance(weight, torch.nn.Parameter) and type(weight.data) is torch.Tensor
    ):
        return "dense" if weight.is_floating_point() else None
    return None


def _write(tensor: Any, value: Any) -> None:
    """A RAM copy made during a render is an inference tensor, read-only outside inference mode."""
    import torch
    with torch.inference_mode():
        tensor.copy_(value)


def _tensors(weight: Any, kind: str) -> dict:
    if kind == "dense":
        return {"data": weight.data}
    return {"qdata": weight.qdata, "scale": weight.scale}


def _group(module: Any) -> int:
    from .diffusion_convrot import is_rotated_linear
    return int(module.convrot_groupsize) if is_rotated_linear(module) else 0


def _mergeable_module(module: Any) -> bool:
    """Plain or ConvRot Linear with a registered Parameter weight; computed views drop writes."""
    import torch

    from .diffusion_convrot import is_rotated_linear

    return (
        isinstance(module, torch.nn.Linear)
        and (type(module) is torch.nn.Linear or is_rotated_linear(module))
        and isinstance(module._parameters.get("weight"), torch.nn.Parameter)
    )


def _dequant(module: Any, kind: str, group: int, device: Any) -> Any:
    import torch

    weight = module.weight
    if kind == "dense":
        return weight.data.to(device = device, dtype = torch.float32)
    w = weight.qdata.to(device = device, dtype = torch.float32) * weight.scale.to(
        device = device, dtype = torch.float32
    )
    if group:
        from .diffusion_convrot import build_convrot_hadamard

        # Stored as W @ blockdiag(H).T; H is symmetric and orthogonal, so W = that @ H.
        h = build_convrot_hadamard(group, device = device, dtype = torch.float32)
        rows, cols = w.shape
        w = (w.reshape(rows, cols // group, group) @ h).reshape(rows, cols)
    return w


def _stochastic_fp8(x: Any, dtype: Any, generator: Any) -> Any:
    """Stochastic e4m3 rounding, as ComfyUI does; nearest drops deltas under half a step."""
    import torch

    mag = x.abs()
    # e4m3: 3 mantissa bits, smallest normal exponent -6 (the subnormal step below it is 2^-9).
    exponent = torch.floor(torch.log2(mag.clamp(min = 2.0**-6))).clamp(max = 8)
    step = torch.exp2(exponent - 3)
    noise = torch.rand(x.shape, device = x.device, generator = generator)
    rounded = torch.floor(x / step + noise) * step
    return rounded.clamp(-_FP8_MAX, _FP8_MAX).to(dtype)


def _requant_(
    module: Any,
    kind: str,
    group: int,
    w: Any,
    seed: int,
    name: str = "",
) -> None:
    import torch

    weight = module.weight
    if kind == "dense":
        from .lora_rounding import round_merged
        _write(weight.data, round_merged(w, weight.data, weight.dtype, name))
        return
    if group:
        from .diffusion_convrot import build_convrot_hadamard

        h = build_convrot_hadamard(group, device = w.device, dtype = torch.float32)
        rows, cols = w.shape
        w = (w.reshape(rows, cols // group, group) @ h.T).reshape(rows, cols)
    amax = w.abs().amax(dim = -1, keepdim = True)
    top = _FP8_MAX if kind == "fp8" else _INT8_MAX
    scale = (amax / top).clamp(min = 1e-12)
    generator = torch.Generator(device = w.device)
    generator.manual_seed(seed)
    q = w / scale
    if kind == "fp8":
        codes = _stochastic_fp8(q, weight.qdata.dtype, generator)
    else:
        noise = torch.rand(q.shape, device = q.device, generator = generator)
        codes = torch.floor(q + noise).clamp(-128.0, 127.0).to(torch.int8)
    _write(weight.qdata, codes.to(weight.qdata.device))
    _write(weight.scale, scale.to(weight.scale))
    if kind == "fp8":
        from .diffusion_fp8_triton_gemm import weight_written
        weight_written(weight)


def _delta(term: _Term, device: Any) -> Any:
    import torch

    a = term.a.to(device = device, dtype = torch.float32)
    b = term.b.to(device = device, dtype = torch.float32)
    if term.kind == "lora":
        out = b @ a
    else:
        out = torch.kron(a, b)
        if term.rows is not None:
            out = out[term.rows[0] : term.rows[1]]
    return out


def _peft_terms(layer: Any) -> Optional[list]:
    import torch

    base = layer.get_base_layer()
    if not isinstance(base, torch.nn.Linear) or getattr(layer, "fan_in_fan_out", False):
        return None
    out = []
    for adapter in getattr(layer, "active_adapters", None) or ():
        if adapter not in getattr(layer, "lora_A", {}):
            continue
        if (getattr(layer, "use_dora", {}) or {}).get(adapter) or (
            getattr(layer, "lora_bias", {}) or {}
        ).get(adapter):
            return None
        a = layer.lora_A[adapter].weight.detach()
        b = layer.lora_B[adapter].weight.detach()
        # set_adapter_weights ran at weight 1 before this read: scaling is the adapter's own alpha / r.
        out.append(_Term(adapter, "lora", a.cpu(), b.cpu(), float(layer.scaling[adapter])))
    return out


def plan(pipe: Any, denoisers: list) -> Optional[list]:
    from . import diffusion_lora_files as lora_files

    ids = {
        id(m): n.replace("_orig_mod.", "").replace(".base_layer", "")
        for d in denoisers
        for n, m in d.named_modules()
    }
    layers: dict[int, _Layer] = {}
    order = itertools.count()
    for component in (getattr(pipe, "components", None) or {}).values():
        modules = getattr(component, "modules", None)
        if not callable(modules):
            continue
        for m in modules():
            if hasattr(m, "lora_A") and callable(getattr(m, "get_base_layer", None)):
                if id(m) not in ids:
                    return None  # a text encoder carries the adapter too
                terms = _peft_terms(m)
                if terms is None:
                    return None
                if not terms:
                    continue
                base = m.get_base_layer()
                entry = layers.setdefault(id(base), _Layer(base, _group(base), ids[id(base)]))
                place = next(order)
                for term in terms:
                    term.order = place
                entry.terms.extend(terms)
    for adapter_name, adapters in pipe.__dict__.get(lora_files.KRON_ATTR, {}).items():
        for adapter in adapters:
            base = adapter.wrapper.get_base_layer()
            if id(base) not in ids:
                return None
            w1 = getattr(adapter.wrapper, adapter.prefix + "_w1").detach()
            w2 = getattr(adapter.wrapper, adapter.prefix + "_w2").detach()
            rows = next((r for p, r in adapter.wrapper.slots if p == adapter.prefix), None)
            entry = layers.setdefault(id(base), _Layer(base, _group(base), ids[id(base)]))
            entry.terms.append(
                _Term(
                    adapter_name,
                    "lokr",
                    w1.cpu(),
                    w2.cpu(),
                    float(adapter.alpha_scale),
                    rows,
                    next(order),
                )
            )
    if not layers:
        return None
    for entry in layers.values():
        if not _mergeable_module(entry.module) or _weight_kind(entry.module.weight) is None:
            return None
    return list(layers.values())


def _host_room(layers: list, share: int = 1) -> bool:
    """Room for 1 / ``share`` of the layers' bytes."""
    nbytes = sum(
        t.numel() * t.element_size() // share
        for e in layers
        for t in _tensors(e.module.weight, _weight_kind(e.module.weight)).values()
    )
    from .diffusion_memory import _host_memory_after_writing_mib
    from .video_load_host_ram import mapped_host_mib

    available = _host_memory_after_writing_mib(mapped_host_mib([e.module for e in layers]))
    if available is None:
        return False
    return (int(available) << 20) - nbytes >= _HOST_RESERVE


def _live(layers: list, weights: dict) -> dict:
    """``{layer index: (seed, terms)}`` as a load of just the non-zero adapters, in the order of ``weights``, merges
    them: the seed is the layer's place among the adapted ones, so the codes match that load's bit for bit."""
    rank = {n: i for i, (n, w) in enumerate((n, w) for n, w in weights.items() if w)}
    found = []
    for index, entry in enumerate(layers):
        terms = [t for t in entry.terms if t.adapter in rank]
        if terms:
            terms.sort(key = lambda t: (t.kind != "lora", rank[t.adapter]))
            place = min(
                (t.kind != "lora", t.kind != "lora" and rank[t.adapter], t.order) for t in terms
            )
            found.append((place, index, terms))
    found.sort(key = lambda f: f[:2])
    return {index: (seed, terms) for seed, (_place, index, terms) in enumerate(found)}


def _apply(layers: list, weights: dict, device: Any, live: dict) -> None:
    """Merges the layers ``live`` names (``_live``, or a part of it)."""
    import torch

    # No TF32: merges must match before and after a speed profile.
    matmul = torch.backends.cuda.matmul
    # torch >= 2.9: allow_tf32 raises once fp32_precision was set.
    if hasattr(matmul, "fp32_precision"):
        name, off = "fp32_precision", "ieee"
    else:
        name, off = "allow_tf32", False
    tf32 = getattr(matmul, name)
    setattr(matmul, name, off)
    try:
        with torch.no_grad():
            for index, (seed, terms) in live.items():
                entry = layers[index]
                raise_if_load_stopped()
                module = entry.module
                kind = _weight_kind(module.weight)
                w = _dequant(module, kind, entry.group, device)
                for term in terms:
                    w.add_(_delta(term, device), alpha = term.scale * float(weights[term.adapter]))
                # the layer's name inside its adapter wrappers seeds a dense layer's rounding
                wrapped = entry.name + ".base_layer" * len({t.kind for t in terms})
                _requant_(module, kind, entry.group, w, seed = seed, name = wrapped)
                del w
    finally:
        setattr(matmul, name, tf32)


def _restore(
    layers: list,
    only: Optional[set] = None,
    merging: Any = (),
) -> None:
    """``merging``: layer indices merged next, which start from the file's exact codes (a shift drops low bits)."""
    import torch
    with torch.no_grad():
        for index, entry in enumerate(layers):
            if only is not None and index not in only:
                continue
            kind = _weight_kind(entry.module.weight)
            for key, live in _tensors(entry.module.weight, kind).items():
                _write(live, entry.backup[key])
            if kind == "fp8" and index not in merging:
                from .diffusion_fp8_triton_gemm import weight_written
                weight_written(entry.module.weight)


def _back_up(entry: _Layer) -> None:
    entry.backup = {
        k: t.detach().to("cpu", copy = True)
        for k, t in _tensors(entry.module.weight, _weight_kind(entry.module.weight)).items()
    }


def _linears(denoisers: list) -> dict:
    """``{(denoiser, name): layer}``: what an adapter file's keys are matched against."""
    import torch
    return {
        (i, n): m
        for i, d in enumerate(denoisers)
        for n, m in d.named_modules()
        if isinstance(m, torch.nn.Linear)
    }


def merge(
    pipe: Any,
    denoisers: list,
    weights: dict,
    device: Any,
    logger: Any = None,
) -> bool:
    if not enabled() or merged(pipe):
        return False
    from . import diffusion_lora_files as lora_files

    names = list(weights)
    try:
        lora_files.set_adapter_weights(pipe, names, [1.0] * len(names))
        layers = plan(pipe, denoisers)
    finally:
        lora_files.set_adapter_weights(pipe, names, [weights[n] for n in names])
    if layers is None or not _host_room(layers):
        return False
    try:
        for entry in layers:
            _back_up(entry)
        _apply(layers, weights, device, _live(layers, weights))
    except Exception as exc:  # noqa: BLE001 - put the weights back, keep the adapters
        # A failed backup allocation leaves later layers without one, and their weights untouched.
        _restore([e for e in layers if e.backup])
        for entry in layers:
            entry.backup = {}
        if logger is not None:
            logger.warning(
                "diffusion.lora_merge: merge failed, keeping the adapter layers: %s", exc
            )
        return False
    lora_files.unload_adapters(pipe, keep_changes = True)
    setattr(
        pipe,
        _MERGED_ATTR,
        {
            "layers": layers,
            "weights": dict(weights),
            "device": device,
            "denoisers": denoisers,
            "linears": _linears(denoisers),
        },
    )
    if logger is not None:
        logger.info(
            "diffusion.lora_merge: %d adapter(s) merged into %d quantized layer(s); the adapter layers are removed",
            len(names),
            len(layers),
        )
    return True


def _check_terms(name: str, terms: list, shape: tuple) -> None:
    for a, b, _scale in terms:
        if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[1]:
            raise LoraMergeError(
                f"LoRA for {name} has factors {tuple(a.shape)} and {tuple(b.shape)} that do not multiply"
            )
        if (b.shape[0], a.shape[1]) != tuple(shape):
            raise LoraMergeError(
                f"LoRA for {name} is {(b.shape[0], a.shape[1])}, the layer is {tuple(shape)}"
            )


def merge_parts_(parts: dict, deltas: dict, groups: dict, device: Any, home: Any) -> int:
    """A merged layer gets its own memory on ``home``, the others stay views of the file."""
    import torch

    layers = []
    for name, terms in deltas.items():
        part = parts.get(name + ".weight")
        if part is None:
            raise LoraMergeError(f"LoRA layer {name} names no quantized Linear of this model")
        _check_terms(name, terms, part.qdata.shape)
        layers.append(
            _Layer(
                SimpleNamespace(weight = part),
                groups.get(name, 0),
                name,
                terms = [_Term("", "lora", a, b, s) for a, b, s in terms],
            )
        )
    for index, entry in enumerate(layers):
        part = entry.module.weight
        # clone first: a card copy from the file mapping turns its pages into process memory
        part.qdata = part.qdata.clone().to(device)
        part.scale = part.scale.clone().to(device, torch.float32).reshape(-1, 1)
        _apply(layers, {"": 1.0}, device, {index: (index, entry.terms)})
        part.qdata, part.scale = part.qdata.to(home), part.scale.to(home)
    return len(layers)


def merge_deltas_(root: Any, deltas: dict, device: Any) -> int:
    """Call before placement; nothing is backed up."""
    layers = []
    for name, terms in deltas.items():
        try:
            module = root.get_submodule(name)
        except AttributeError:
            module = None
        if (
            module is None
            or not _mergeable_module(module)
            or _weight_kind(module.weight) in (None, "dense")
        ):
            raise LoraMergeError(f"LoRA layer {name} names no quantized Linear of this model")
        _check_terms(name, terms, (module.out_features, module.in_features))
        layers.append(
            _Layer(
                module,
                _group(module),
                name,
                terms = [_Term("", "lora", a, b, s) for a, b, s in terms],
            )
        )
    for entry in layers:
        weight = entry.module.weight
        if weight.device.type == "cpu":  # may be a read-only mapping of the file
            weight.qdata, weight.scale = weight.qdata.clone(), weight.scale.clone()
    _apply(layers, {"": 1.0}, device, {i: (i, e.terms) for i, e in enumerate(layers)})
    return len(layers)


def _live_device(state: dict) -> Any:
    for entry in state["layers"]:
        live = next(iter(_tensors(entry.module.weight, _weight_kind(entry.module.weight)).values()))
        if live.device.type not in ("meta", "cpu"):  # a streamed layer lies in RAM
            return live.device
    return state["device"]


def set_weights(pipe: Any, weights: dict) -> bool:
    state = getattr(pipe, _MERGED_ATTR, None)
    if state is None:
        return False
    from . import diffusion_lora_changes as lora_changes
    from .video_lora_diffs import ram_copies

    layers = state["layers"]
    device = _live_device(state)
    live = _live(layers, weights)
    only = None
    if _incremental():
        # a layer's codes depend only on its seed and on its own adapters' weights, in their order
        old = state["weights"]

        def codes(found: dict, at: dict) -> dict:
            return {
                i: (s, [(id(t), at[t.adapter]) for t in terms]) for i, (s, terms) in found.items()
            }

        before, after = codes(_live(layers, old), old), codes(live, weights)
        only = {i for i in {*before, *after} if before.get(i) != after.get(i)}
        live = {i: v for i, v in live.items() if i in only}
    copies = [ram_copies(d) for d in state["denoisers"]]
    _restore(layers, only, live)
    try:
        _apply(layers, weights, device, live)
        lora_changes.set_weights(pipe, weights)
    except Exception:
        _restore(layers)
        _copy_to_ram(layers, copies)
        state["weights"] = {}
        lora_changes.set_weights(pipe, {})
        raise
    _copy_to_ram(layers, copies, only)
    state["weights"] = dict(weights)
    return True


def _copy_to_ram(
    layers: list,
    copies: list,
    only: Optional[set] = None,
) -> None:
    """A large request hooks a resident denoiser to stream it: the next one reads these RAM copies, not the card."""
    for index, entry in enumerate(layers):
        if only is not None and index not in only:
            continue
        weight = entry.module.weight
        kind = _weight_kind(weight)
        for copy in (c for of in copies for c in of(weight) if c is not None):
            held = _tensors(copy, kind)
            for key, live in _tensors(weight, kind).items():
                if held[key].data_ptr() != live.data_ptr():
                    _write(held[key], live)


def _original(entry: _Layer, device: Any) -> bool:
    """Whether a layer no adapter was merged into still holds the file's codes, in memory a merge can write."""
    kind = _weight_kind(entry.module.weight)
    live = next(iter(_tensors(entry.module.weight, kind).values()))
    if live.device.type != str(device).split(":", 1)[0]:
        return False
    if kind != "fp8":
        return True
    # a row shifted for short sums can have lost its lowest bits
    from .diffusion_fp8_triton_gemm import _ACC16_K, _known
    from .diffusion_fp8_unit_scale import _STATE as unit_scale

    known = _known(live)
    if known is None and live.device.index in (unit_scale.get("triton_acc16") or ()):
        # placement shifted it here; since then it was moved, or a shift of it failed
        return bool(live.shape[1] % _ACC16_K)
    return not known


def unmerged_weights(pipe: Any) -> set:
    """ids of the fp8 weights that the next adapters may need as the file has them, and of which no original is kept.
    Empty when RAM is short: what a shift loses took 5 to 6% of the size of FLUX and Qwen-Image files."""
    state = getattr(pipe, _MERGED_ATTR, None)
    if state is None:
        return set()
    merged_now = {id(e.module) for e in state["layers"]}
    free = [
        _Layer(m, 0, "")
        for m in state["linears"].values()
        if id(m) not in merged_now and _weight_kind(m.weight) == "fp8"
    ]
    return {id(e.module.weight) for e in free} if free and _host_room(free, 8) else set()


def replace(pipe: Any, denoisers: list, weights: dict, attach: Any) -> bool:
    """Trades the merged adapters for the ones ``attach()`` loads onto ``pipe`` (``weights``: name -> weight), written
    into the same tensors, bit-equal to a load with that set. False, with nothing touched, when the model is no longer
    built as at its load; an error leaves the old adapters merged (or, when that fails too, none: ``merged_weights``)."""
    state = getattr(pipe, _MERGED_ATTR, None)
    if state is None or _linears(denoisers) != state["linears"]:
        return False
    from . import diffusion_lora_changes as lora_changes
    from . import diffusion_lora_files as lora_files
    from .diffusion_fp8_triton_gemm import can_unshift, forget_lost, shift_back_, unshift_
    from .diffusion_memory import _offload_groups

    # a large request gave them hooks, which a new adapter would take off and put back
    if any(map(_offload_groups, denoisers)):
        return False
    old, device, layers, back = state["layers"], _live_device(state), [], []
    # the old set's norm and bias changes leave with it, and come back when the new set fails
    lora_changes.set_weights(pipe, {})
    changes = pipe.__dict__.pop(lora_changes._STATE_ATTR, None)
    try:
        # first: a loader may compare the file with the base weights
        _restore(old, merging = range(len(old)))
        attach()
        lora_files.set_adapter_weights(pipe, list(weights), [1.0] * len(weights))
        layers = plan(pipe, denoisers) or []
        backups = {id(e.module): e.backup for e in old}
        added = [e for e in layers if id(e.module) not in backups]
        if not layers or not all(
            can_unshift(e.module.weight) or _original(e, device) for e in added
        ):
            raise LoraMergeError(
                "these adapters need layers whose original weights are not at hand"
            )
        if added and not _host_room(added):
            raise LoraMergeError("no RAM for the original weights of the layers these adapters add")
        # before the merge: their card memory is free again
        lora_files.unload_adapters(pipe, keep_changes = True)
        for entry in layers:
            entry.backup = backups.get(id(entry.module)) or {}
            if not entry.backup:
                if can_unshift(entry.module.weight):
                    back.append(entry)
                    unshift_(entry.module.weight)
                _back_up(entry)
        _apply(layers, weights, device, _live(layers, weights))
        lora_changes.set_weights(pipe, weights)
        merged_now = {id(e.module) for e in layers}
        left = [e for e in old if id(e.module) not in merged_now]
        _restore(left)
        # shifted again by that write: only the kept original can take the next adapters
        layers += [
            _Layer(e.module, e.group, e.name, e.backup) for e in left if not _original(e, device)
        ]
    except BaseException as exc:
        # its frames hold the failed layer's tensors, which a full card needs for the old set
        traceback.clear_frames(exc.__traceback__)
        try:
            lora_files.unload_adapters(pipe)
        finally:
            for (i, name), module in state["linears"].items():
                parent, _, leaf = name.rpartition(".")
                parent = denoisers[i].get_submodule(parent)
                if getattr(parent, leaf) is not module:
                    setattr(parent, leaf, module)
            for entry in back:
                if not entry.backup:
                    shift_back_(entry.module.weight)
            _restore([e for e in layers if e.backup])
            if changes:
                pipe.__dict__[lora_changes._STATE_ATTR] = changes
            live = _live(old, state["weights"])
            _restore(old, merging = live)
            try:
                _apply(old, state["weights"], device, live)
                lora_changes.set_weights(pipe, state["weights"])
            except Exception:  # noqa: BLE001 - the base weights then, never half the layers
                _restore(old)
                state["weights"] = {}
                lora_changes.set_weights(pipe, {})
        raise
    for entry in back:
        forget_lost(entry.module.weight)
    state.update(layers = layers, weights = dict(weights), device = device)
    return True


def merged_weights(pipe: Any) -> dict:
    """name -> weight of what is merged now."""
    return dict((getattr(pipe, _MERGED_ATTR, None) or {}).get("weights") or {})
