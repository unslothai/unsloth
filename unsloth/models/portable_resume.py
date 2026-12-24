# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Layout-portable Trainer checkpoints for tensor / pipeline / expert parallel runs.

A tensor, pipeline or expert parallel checkpoint holds each rank's own shards (unsloth_tp/ or unsloth_ep/) and the
1-GPU adapter. Next to them rank 0 also writes optimizer.pt in the 1-GPU form native FSDP2 writes: every state
tensor whole, keyed by parameter name, param_groups listing names in 1-GPU order, Adam moments as float32 exp_avg /
exp_avg_sq (bitsandbytes 8-bit state dequantized). The trainable state is small (LoRA), so this costs one gather.

Resume on the saved layout reads the per-rank files as before (bitwise). Resume on another layout (another world
size, tp / pp / ep size, or one GPU) reads the adapter and optimizer.pt instead and each rank keeps its slice; a
bitsandbytes 8-bit optimizer requantizes the float32 moments into its own blocks (within 8-bit rounding of an
uninterrupted run, not bitwise). One GPU (or DDP) needs no layout code: Trainer.__init__ makes the optimizer load
name-aware (install_portable_resume). A 1-GPU checkpoint (int-keyed optimizer.pt) also resumes under tp / pp / ep."""

from __future__ import annotations

import functools
import os

import torch

__all__ = [
    "PORTABLE_OPTIMIZER",
    "portable_optimizer_state",
    "write_portable_optimizer",
    "portable_available",
    "portable_load_weights",
    "portable_load_optimizer",
    "install_portable_resume",
]

PORTABLE_OPTIMIZER = "optimizer.pt"  # transformers' OPTIMIZER_NAME
_TORCH_ADAM_KEYS = {"state1": "exp_avg", "state2": "exp_avg_sq"}
# bitsandbytes per-parameter keys rebuilt by the target optimizer (quantization maps / scales, clipping history).
_BNB_AUX = (
    "qmap1",
    "qmap2",
    "absmax1",
    "absmax2",
    "max1",
    "max2",
    "new_max1",
    "new_max2",
    "gnorm_vec",
    "unorm_vec",
    "_unsloth_gnorm_vec_unseeded",  # fsdp2_bnb_optim._GNORM_UNSEEDED
)
_BNB_WRAPPED = "__bnb_optimizer_quant_state__"  # Optimizer8bit._FSDP_WRAPPED_QUANT_STATE_KEY
_ID_BASE = 2**32


def _dist():
    import torch.distributed as dist
    return dist if dist.is_available() and dist.is_initialized() else None


def _rank():
    dist = _dist()
    return dist.get_rank() if dist is not None else 0


def _is_dtensor(t):
    from .tp_native import _is_dtensor as is_dtensor
    return is_dtensor(t)


def _inner(optimizer):
    from .fsdp2_native import _inner_optimizer
    return _inner_optimizer(optimizer)


def _local(p):
    return p._local_tensor if _is_dtensor(p) else p


def _ep_layout(p):
    from .ep_native import _EP
    layout = getattr(p, _EP, None)
    # A per-expert module (ep_expert_lists) is whole on the rank holding it, like a pipeline stage's layer.
    return None if layout is None or layout[0] in ("4bit", "list") else layout


def _all_gather_object(obj):
    dist = _dist()
    if dist is None:
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def _agree(flag):
    """Collective: True only when `flag` holds on every rank."""
    if _dist() is None:
        return bool(flag)
    from .fsdp2_native import _all_ranks_agree

    return _all_ranks_agree(bool(flag), None)


def _clean_name(name):
    """`name` without torch.compile's `_orig_mod.` segments, so names match with or without compile."""
    if "_orig_mod" not in name:
        return name
    return ".".join(part for part in name.split(".") if part != "_orig_mod")


def _named_parameters(model):
    return [(_clean_name(n), p) for n, p in model.named_parameters()]


def _trainables(model):
    return [(n, p) for n, p in _named_parameters(model) if p.requires_grad]


def _tree_keys(model):
    """{parameter name: sort key} reproducing one GPU's named_parameters order from any rank: the position of every
    module along the path in its parent, then the parameter's own position (a module's parameters before its
    children). A pipeline stage keeps the other stages' layers as stand-ins at the same list positions, so keys of
    names held on different ranks compare as on one GPU."""
    keys = {}

    def walk(module, prefix, path, seen):
        if id(module) in seen:
            return
        seen.add(id(module))
        for j, (name, p) in enumerate(module._parameters.items()):
            if p is not None:
                keys.setdefault(_clean_name(prefix + name), path + ((0, j),))
        # Per-expert containers (ep_expert_lists) hold only this rank's experts: order them by global index.
        experts = getattr(module, "_unsloth_global_expert_keys", False)
        for c, (name, child) in enumerate(module._modules.items()):
            if child is not None:
                walk(child, f"{prefix}{name}.", path + ((1, int(name) if experts else c),), seen)

    walk(model, "", (), set())
    return keys


def _layouts_of(model):
    """Caches tp_native._param_layouts(model) for one save / load; layouts change only in apply_tensor_parallel."""
    cache = []

    def get():
        if not cache:
            from .tp_native import _param_layouts
            cache.append(_param_layouts(model))
        return cache[0]

    return get


def _full_value(
    model,
    p,
    value,
    layouts = None,
    dst = None,
):
    """Collective over `p`'s group: `value` as a 1-GPU tensor laid out as `p`; for EP `p`, only `dst` receives it."""
    if _is_dtensor(p):
        from .tp_native import _dtensor_api, _full

        device = _local(p).device
        if _is_dtensor(value) and _local(value).device != device:
            # A host-backed shard (UNSLOTH_OFFLOAD_OPTIMIZER_STATE keeps the state's local tensor in CPU memory):
            # NCCL gathers device tensors only, so this one tensor goes back to the parameter's device for it.
            value = _local(value)
        if not _is_dtensor(value):
            value = _dtensor_api()[0].from_local(
                value.to(device),
                p.device_mesh,
                p.placements,
                run_check = False,
                shape = p.shape,
                stride = p.stride(),
            )
        layouts = _layouts_of(model) if layouts is None else layouts
        return _full(value, p, layouts().get(id(p))).detach()
    if _ep_layout(p) is not None:
        from .ep_native import _gather_expert, _mesh

        group = _mesh(model).get_group()
        if dst is not None and dst not in _dist().get_process_group_ranks(group):
            return None
        return _gather_expert(p, group, value = value.to(p.device), dst = dst)
    return value.detach()


def _slice_map(
    model,
    p,
    layouts = None,
):
    """Collective: (full shape, src, dst, local shape); None if whole. Contiguous shards: src = (3, runs), dst None."""
    if not _is_dtensor(p) and _ep_layout(p) is None:
        return None
    direct = _shard_runs(p, layouts)
    if direct is not None:
        return direct
    local = _local(p)
    rank = _rank()
    # int64, not float64: Intel Arc XPUs have no fp64.
    ids = torch.arange(local.numel(), dtype = torch.int64, device = local.device) + rank * _ID_BASE
    full = _full_value(model, p, ids.reshape(local.shape), layouts).cpu()
    del ids
    shape = tuple(full.shape)
    flat = full.reshape(-1)
    del full
    low = rank * _ID_BASE
    mine = (flat >= low) & (flat < low + _ID_BASE)
    src = mine.nonzero().squeeze(1)
    dst = (flat[mine] - low).long()
    del flat, mine
    return (shape, *_as_runs(src, dst), tuple(local.shape))


def _shard_runs(p, layouts = None):
    """Eligibility is rank-shared: all ranks gather or none."""
    if not _is_dtensor(p) or p.device_mesh.ndim != 1 or len(p.placements) != 1:
        return None
    placement = p.placements[0]
    shape = tuple(p.shape)
    if type(placement).__name__ != "Shard" or not shape:  # not _StridedShard
        return None
    dim = placement.dim % len(shape)
    tp = p.device_mesh.size()
    layout = None if layouts is None else layouts().get(id(p))
    if layout is None:
        tag = getattr(p, "_unsloth_tp_parts", None)
        layout = None if tag is None else (*tag[:2], tp, *tag[2:])
    if layout is None:
        parts = (shape[dim],)
    elif len(layout) == 3 and layout[0] % len(shape) == dim and layout[2] == tp:
        parts = tuple(int(n) for n in layout[1])
    else:
        return None
    if sum(parts) != shape[dim] or any(n <= 0 or n % tp for n in parts):
        return None
    local_shape = (*shape[:dim], shape[dim] // tp, *shape[dim + 1 :])
    if tuple(_local(p).shape) != local_shape:
        return None
    rank = p.device_mesh.get_local_rank()
    outer = int(torch.Size(shape[:dim]).numel())
    inner = int(torch.Size(shape[dim + 1 :]).numel())
    sizes = torch.tensor(parts, dtype = torch.long)
    steps = sizes // tp
    o = torch.arange(outer, dtype = torch.long).unsqueeze(1)
    src = (
        o * (shape[dim] * inner) + (torch.cumsum(sizes, 0) - sizes + rank * steps) * inner
    ).reshape(-1)
    dst = (o * (local_shape[dim] * inner) + (torch.cumsum(steps, 0) - steps) * inner).reshape(-1)
    lengths = (steps * inner).repeat(outer)
    if src.numel() > 1:  # same merge as _as_runs so direct and id-gather maps are identical
        joined = (src[1:] == src[:-1] + lengths[:-1]) & (dst[1:] == dst[:-1] + lengths[:-1])
        if bool(joined.any()):
            starts = torch.cat(
                (torch.zeros(1, dtype = torch.long), (~joined).nonzero().squeeze(1) + 1)
            )
            ends = torch.cat((starts[1:], torch.tensor([src.numel()])))
            total = torch.cat((torch.zeros(1, dtype = torch.long), torch.cumsum(lengths, 0)))
            src, dst, lengths = src[starts], dst[starts], total[ends] - total[starts]
    runs = torch.stack((src, dst, lengths))
    n = int(lengths.sum())
    if n < 2 or 3 * runs.shape[1] >= 2 * n:
        return (shape, *_from_runs(runs), local_shape)
    return (shape, runs, None, local_shape)


def _as_runs(src, dst):
    """(runs, None) if 24-byte runs beat 16-byte-per-element index vectors, else (src, dst)."""
    n = src.numel()
    if n < 2:
        return src, dst
    breaks = ((src[1:] - src[:-1]) != 1) | ((dst[1:] - dst[:-1]) != 1)
    starts = torch.cat((torch.zeros(1, dtype = torch.long), breaks.nonzero().squeeze(1) + 1))
    del breaks
    if 3 * starts.numel() >= 2 * n:
        return src, dst
    lengths = torch.diff(starts, append = torch.tensor([n], dtype = torch.long))
    return torch.stack((src[starts], dst[starts], lengths)), None


_LOOP_RUNS = 256


def _from_runs(runs):
    start, at, lengths = runs
    which = torch.repeat_interleave(torch.arange(lengths.numel()), lengths)
    offset = torch.arange(which.numel()) - (torch.cumsum(lengths, 0) - lengths)[which]
    return start[which] + offset, at[which] + offset


def _slice_maps(model):
    layouts = _layouts_of(model)
    return {n: _slice_map(model, p, layouts) for n, p in _trainables(model)}


def _to_local(name, full, smap, like):
    """This rank's part of the 1-GPU tensor `full` (as dtype / device of `like`, the local parameter)."""
    want = tuple(like.shape) if smap is None else smap[0]
    if tuple(full.shape) != want:
        raise RuntimeError(
            f"Unsloth: checkpoint tensor {name} has shape {tuple(full.shape)}, but this model's 1-GPU parameter "
            f"has {want}: the checkpoint was not written from this model."
        )
    if smap is None:
        return full
    _, src, dst, shape = smap
    out = torch.zeros(int(torch.Size(shape).numel()), dtype = full.dtype)  # padded experts stay 0
    flat = full.reshape(-1)
    if dst is None and src.shape[1] <= _LOOP_RUNS:
        for start, at, length in src.t().tolist():
            out[at : at + length] = flat[start : start + length]
        return out.reshape(shape)
    if dst is None:
        src, dst = _from_runs(src)
    out[dst] = flat[src]
    return out.reshape(shape)


# --------------------------------------------------------------------------------------------------------------
# Optimizer state: normalised to torch Adam naming, float32 moments
# --------------------------------------------------------------------------------------------------------------


def _is_bnb(optimizer):
    module = type(optimizer).__module__ or ""
    if module.startswith("bitsandbytes"):
        return True
    try:
        from bitsandbytes.optim.optimizer import Optimizer8bit
    except Exception:
        return False
    return isinstance(optimizer, Optimizer8bit)


def _is_bnb_adam(optimizer):
    """bitsandbytes Adam / AdamW (8-bit blockwise or 32-bit, paged or not, Unsloth's fused 8-bit AdamW)."""
    try:
        from bitsandbytes.optim.optimizer import Optimizer2State
    except Exception:
        return False
    if (
        not isinstance(optimizer, Optimizer2State)
        or getattr(optimizer, "optimizer_name", None) != "adam"
    ):
        return False
    if "ademamix" in type(optimizer).__name__.lower():
        return False
    args = getattr(optimizer, "args", None)
    return not (
        args is not None
        and int(getattr(args, "optim_bits", 32)) == 8
        and not getattr(args, "block_wise", True)
    )


def _dense(value):
    """A torchao packed moment (or a DTensor of one) as plain float32: .float() keeps the subclass."""
    local = value.to_local() if _is_dtensor(value) else value
    dequantize = getattr(local, "dequantize", None)
    if not torch.is_tensor(local) or type(local) is torch.Tensor or not callable(dequantize):
        return value
    dense = dequantize().float()
    if not _is_dtensor(value):
        return dense
    from .tp_native import _dtensor_api

    return _dtensor_api()[0].from_local(
        dense,
        value.device_mesh,
        value.placements,
        run_check = False,
        shape = value.shape,
        stride = value.stride(),
    )


# key -> signed, as torchao's _new_buffer allocates them.
_TORCHAO_MOMENTS = {"exp_avg": True, "exp_avg_sq": False, "max_exp_avg_sq": False}


def _torchao_low_bit(optimizer):
    module = type(optimizer).__module__ or ""
    return module.startswith("torchao.optim") and callable(getattr(optimizer, "_new_buffer", None))


def _requantize(inner, key, value, local):
    """A float32 moment repacked as torchao allocates it; ones torchao keeps dense stay as they are."""
    signed = _TORCHAO_MOMENTS.get(key)
    if signed is None or not torch.is_tensor(value):
        return value
    like = torch.empty(value.shape, dtype = local.dtype, device = value.device)
    buffer = inner._new_buffer(like, signed)
    if type(buffer) is type(value) and getattr(buffer, "block_size", None) == getattr(
        value, "block_size", None
    ):
        return value
    if type(buffer) is torch.Tensor:
        return _dense(value)
    # torchao packs float32 moments: a bf16 / fp16 one would scale (and underflow) in its own dtype.
    buffer.copy_(_dense(value).float().contiguous())
    return buffer


_ADAMW_4BIT = []


def _adamw_4bit():
    """unsloth/optimizers/adamw_4bit.py (only math / os / torch at import), by path if the package is not loaded."""
    if not _ADAMW_4BIT:
        try:
            from ..optimizers import adamw_4bit as module
        except Exception:
            import importlib.util

            path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "optimizers",
                "adamw_4bit.py",
            )
            spec = importlib.util.spec_from_file_location("_unsloth_adamw_4bit_for_resume", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        _ADAMW_4BIT.append(module)
    return _ADAMW_4BIT[0]


def _dense_4bit(entry, eps):
    """Unsloth AdamW4bit's 4-bit m / v codes as float32 exp_avg / exp_avg_sq (flat: the codes do not keep the
    shape; callers reshape them like the parameter)."""
    A = _adamw_4bit()
    raw = {k: (v.to_local() if _is_dtensor(v) else v) for k, v in entry.items()}
    m, v = A._dequantize_4bit(raw, raw["m_codes"].numel() * 2, A._table(), eps)
    out = {k: v_ for k, v_ in entry.items() if k not in _ADAMW_4BIT_KEYS}
    out["exp_avg"], out["exp_avg_sq"] = m, v
    return out


_ADAMW_4BIT_KEYS = ("m_codes", "m_scale", "v_codes", "v_scale", "v_col")

# The 8-bit index is the parameter's position in the saving optimizer: the receiver assigns its own.
_MUON_8BIT_KEYS = ("momentum_q", "momentum_absmax", "momentum_8bit_index")


def _dense_muon_8bit(entry):
    """Unsloth Muon's 8-bit momentum (momentum_q codes, momentum_absmax block scales) of a whole or pipeline /
    expert parallel local parameter as its float32 momentum_buffer: a float momentum receiver steps it as is, an
    8-bit one repacks it, except eligible whole parameters keep their codes. Sharded (DTensor) codes are left to native
    FSDP2's own loader; tensor parallel refuses Muon."""
    from ..optimizers.muon_8bit import q8_dequantize, q8_row_absmax

    codes, absmax = entry["momentum_q"], entry["momentum_absmax"]
    if _is_dtensor(codes) or _is_dtensor(absmax):
        return entry
    if codes.numel():
        # Saved before row-blocked absmax: q8_row_absmax lays the same blocks out one row per weight row.
        value = q8_dequantize(codes, q8_row_absmax(codes, absmax).to(codes.device), torch.float32)
    else:
        value = torch.zeros(codes.shape, dtype = torch.float32, device = codes.device)
    out = {k: v for k, v in entry.items() if k not in _MUON_8BIT_KEYS}
    out["momentum_buffer"] = value
    return out


def _keeps_muon_codes(inner, group, p, entry):
    """Whether to keep the codes: a decode and repack moves a block scale by an ulp, which drifts later steps."""
    if not inner.__dict__.get("momentum_8bit", False) or not group.get("use_muon", False):
        return False
    codes, absmax = entry.get("momentum_q"), entry.get("momentum_absmax")
    if not (torch.is_tensor(codes) and torch.is_tensor(absmax)) or _is_dtensor(p):
        return False
    if _is_dtensor(codes) or _is_dtensor(absmax) or tuple(codes.shape) != tuple(p.shape):
        return False
    from ..optimizers import muon as _muon

    sr = inner.__dict__.get("_unsloth_sr_muon")
    return _muon._q8_eligible(p, _muon._muon_8bit_min_numel(), sr)


def _like(value, shape):
    """A flat dense moment (from 4-bit codes) in the parameter's shape; anything else as is."""
    if (
        torch.is_tensor(value)
        and not _is_dtensor(value)
        and value.ndim == 1
        and tuple(value.shape) != tuple(shape)
    ):
        n = 1
        for d in shape:
            n *= d
        if value.numel() == n:
            return value.reshape(shape)
    return value


def _recorded_ademamix_layout(state_dict):
    from .fsdp2_bnb_optim import ADEMAMIX_FLAT_KEY
    flat = state_dict.get(ADEMAMIX_FLAT_KEY) if isinstance(state_dict, dict) else None
    return None if flat is None else ("flat" if flat else "row")


def _normalize_entry(
    entry,
    eps = 1e-8,
    adam = True,
    stepped_on = None,
    muon_8bit = True,
):
    """A parameter's optimizer state with bitsandbytes Adam keys / 8-bit codes turned into torch Adam's float32
    exp_avg / exp_avg_sq and a float step; None if it holds state this cannot map (a 1-moment bnb state).
    adam = False (bitsandbytes Lion / AdEMAMix resumed as such): float32 state1 / state2 under their own keys.
    stepped_on: the device the 8-bit codes were stepped on (AdEMAMix's absmax1 layout), default their own.
    muon_8bit: Unsloth Muon's 8-bit momentum as a float32 momentum_buffer (False keeps the codes)."""
    from .fsdp2_bnb_optim import _dequantize

    wrapped = entry.get(_BNB_WRAPPED)
    if isinstance(
        wrapped, dict
    ):  # bitsandbytes >= 0.48 nests the quantized state (FSDP compatibility)
        entry = {**{k: v for k, v in entry.items() if k != _BNB_WRAPPED}, **wrapped}
    if adam and ("state1" in entry) != ("state2" in entry):
        return None
    if any(k + "_absmax" in entry for k in _TORCH_ADAM_KEYS.values()):
        from ..optimizers.cpu_offload_step import float_moments
        entry = float_moments(entry)
    if "m_codes" in entry and "v_codes" in entry:
        entry = _dense_4bit(entry, eps)
    if muon_8bit and "momentum_q" in entry and "momentum_absmax" in entry:
        entry = _dense_muon_8bit(entry)
    out = {}
    for key, value in entry.items():
        if key in _BNB_AUX:
            continue
        if isinstance(value, dict):
            return None  # a nested state this does not know
        if torch.is_tensor(value):
            value = _dense(value)
        if key in _TORCH_ADAM_KEYS:
            if _is_dtensor(value):
                value = value.float()
            elif torch.is_tensor(value) and value.dtype == torch.uint8:
                if f"qmap{key[-1]}" not in entry or f"absmax{key[-1]}" not in entry:
                    return None
                value = _dequantize(entry, key, value.device, stepped_on = stepped_on)
            else:
                value = value.float()
            if adam:
                key = _TORCH_ADAM_KEYS[key]
        elif key == "step":
            if _is_dtensor(value):
                value = value.to_local()
            value = torch.tensor(
                float(value.item() if torch.is_tensor(value) else value), dtype = torch.float32
            )
        elif torch.is_tensor(value) and value.is_floating_point() and value.ndim > 0:
            # torch Adam keeps bf16 / fp16 moments; a peer that never stepped fills float32 zeros for the gather
            value = value.float()
        out[key] = value
    return out


def _local_state(optimizer, raw = None):
    inner = _inner(optimizer)
    if _is_bnb(inner) and not _is_bnb_adam(inner):
        return None, f"{type(inner).__name__} (only bitsandbytes Adam / AdamW state is converted)"
    if raw is None:
        raw = inner.state_dict()
    flat = [p for group in inner.param_groups for p in group["params"]]
    eps_of = [group.get("eps", 1e-8) for group in inner.param_groups for _ in group["params"]]
    out = {}
    for index, entry in raw["state"].items():
        p = flat[index]
        entry = _normalize_entry(entry, eps_of[index])
        if entry is None:
            return None, f"{type(inner).__name__} keeps state that is not two Adam moments"
        local = _local(p)
        entry = {k: _like(v, tuple(local.shape)) for k, v in entry.items()}
        for key, value in entry.items():
            if torch.is_tensor(value) and value.ndim > 0:
                shape = tuple(_local(value).shape) if _is_dtensor(value) else tuple(value.shape)
                if shape != tuple(local.shape):
                    return (
                        None,
                        f"{type(inner).__name__} state '{key}' is not shaped like its parameter",
                    )
        out[p] = entry
    return out, None


def _adapter_suffix(name):
    """`lora_A.default.weight` of a LoRA parameter's name, else None."""
    parts = name.split(".")
    at = next((i for i, part in enumerate(parts) if part.startswith("lora_")), None)
    return None if at is None else ".".join(parts[at:])


def _add_left_out(model, groups):
    """Text-only pipeline stages drop the vision / audio towers, whose LoRA one process keeps in its optimizer:
    list each in the group of the decoder's LoRA of the same kind (same decay and learning rate). A kind no group
    or several groups hold is left out, and the load refuses by name or group size as before."""
    from .pp_native import pipeline_stage_of

    left_out = getattr(pipeline_stage_of(model), "_tower_trainables", None)
    if not left_out:
        return
    in_order = [g[1] == sorted(g[1], key = g[2].__getitem__) for g in groups]
    for name, key in left_out:
        suffix = _adapter_suffix(name)
        homes = [g for g in groups if suffix and any(_adapter_suffix(n) == suffix for n in g[1])]
        if len(homes) == 1:
            homes[0][1].append(name)
            homes[0][2][name] = key
    for group, ordered in zip(groups, in_order):
        if ordered:
            group[1].sort(key = group[2].__getitem__)


def _group_layout(
    model,
    inner,
    names,
    with_keys = False,
    conflicts = None,
):
    """Collective: [(hyperparameters, [names in 1-GPU order], exact)] per optimizer group, over every rank (a
    pipeline stage holds only its own parameters); None if the ranks' optimizers have different group counts.
    Ranks holding the same names (tensor / expert / data parallel) keep their optimizer's own order; stages are
    merged in one GPU's module order. `exact`: that order is the optimizer's own (every rank holds the same list,
    or every rank's list already follows module order), so a positional 1-GPU state maps onto it."""
    keys = _tree_keys(model)
    mine = []
    for group in inner.param_groups:
        group_names = [names[id(p)] for p in group["params"] if id(p) in names]
        hyper = {k: v for k, v in group.items() if k != "params"}
        mine.append((hyper, group_names, {n: keys.get(n, ((2, 0),)) for n in group_names}))
    _add_left_out(model, mine)
    every = _all_gather_object(mine)
    if len({len(x) for x in every}) != 1:
        return (None, {}) if with_keys else None
    every_key = {}
    for x in every:
        for group in x:
            for n, key in group[2].items():
                every_key.setdefault(n, key)
    out = []
    for gi in range(len(every[0])):
        hyper = next((x[gi][0] for x in every if x[gi][1]), every[0][gi][0])
        if conflicts is not None:
            # A merged 1-GPU group keeps one hyperparameter set, so stages with other values cannot join it.
            for x in every:
                if not x[gi][1]:
                    continue
                other = x[gi][0]
                for k in sorted((set(hyper) | set(other)) - {"param_names"}):
                    if k not in hyper or k not in other or not _same_value(hyper[k], other[k]):
                        conflicts.append((gi, k, hyper.get(k), other.get(k), x[gi][1][0]))
                        break
        lists = [x[gi][1] for x in every]
        if all(names_ == lists[0] for names_ in lists):
            out.append((hyper, list(lists[0]), True))
            continue
        order = {}
        for x in every:
            for n in x[gi][1]:
                order.setdefault(n, x[gi][2][n])
        exact = all(names_ == sorted(names_, key = order.__getitem__) for names_ in lists)
        out.append((hyper, sorted(order, key = order.__getitem__), exact))
    return (out, every_key) if with_keys else out


_PORTABLE_ENV = "UNSLOTH_PORTABLE_RESUME"  # 1: always write the 1-GPU optimizer.pt, 0: never
_PORTABLE_MAX_GB_ENV = "UNSLOTH_PORTABLE_RESUME_MAX_GB"
_PORTABLE_MAX_FRACTION = (
    0.05  # trainable share of the model below which the 1-GPU form is always written
)
_PORTABLE_MAX_GB = 2.0  # else: written while its float32 Adam moments stay under this


def _logical_numel(p):
    """Elements of this rank's part of `p`; a bitsandbytes 4-bit weight counts its unpacked elements."""
    shape = getattr(getattr(p, "quant_state", None), "shape", None)
    if shape is not None:
        return int(torch.Size(shape).numel())
    return int(_local(p).numel())


def portable_size_decision(model):
    """Collective (one all-reduce, before any gather): (write, why). The 1-GPU optimizer state is gathered onto
    rank 0's host memory, cheap for LoRA but the whole model's float32 Adam moments for full finetuning (64 GiB
    at 8B), so it is written only when the trainable parameters are at most 5% of the model or their moments fit
    UNSLOTH_PORTABLE_RESUME_MAX_GB (2). UNSLOTH_PORTABLE_RESUME=1 / 0 forces it on / off. Sums over ranks count
    replicated parameters once per rank, which only errs towards skipping."""
    value = os.environ.get(_PORTABLE_ENV, "").strip().lower()
    force_on, force_off = value in ("1", "true", "yes", "on"), value in ("0", "false", "no", "off")
    trainable = total = 0
    for p in model.parameters():
        n = _logical_numel(p)
        total += n
        if p.requires_grad:
            trainable += n
    try:
        budget = float(os.environ.get(_PORTABLE_MAX_GB_ENV, _PORTABLE_MAX_GB)) * 2**30
    except ValueError:
        budget = _PORTABLE_MAX_GB * 2**30
    counts = [int(trainable), int(total), int(force_on), int(force_off)]
    dist = _dist()
    if dist is not None:
        from .tp_native import _flag_device

        t = torch.tensor(counts, dtype = torch.int64, device = _flag_device())
        dist.all_reduce(t)
        counts = t.tolist()
    trainable, total, force_on, force_off = counts
    if force_off:
        return False, f"this run ({_PORTABLE_ENV}=0)"
    if force_on:
        return True, None
    moments = 8.0 * trainable  # float32 exp_avg + exp_avg_sq
    if trainable <= _PORTABLE_MAX_FRACTION * total or moments <= budget:
        return True, None
    return False, (
        f"{trainable / 1e6:,.0f}M trainable parameters ({100 * trainable / max(total, 1):.0f}% of the model, about "
        f"{moments / 2**30:,.1f} GiB of float32 Adam moments on rank 0; {_PORTABLE_ENV}=1 writes it anyway)"
    )


def portable_optimizer_state(
    model,
    optimizer,
    state_dict = None,
):
    """Collective (every rank): the 1-GPU optimizer state keyed by parameter name on global rank 0 (None on the
    others), or (None, why) on every rank when it is not written (too large, or not convertible)."""
    write, why = portable_size_decision(model)
    if not write:
        return None, why
    dist = _dist()
    inner = _inner(optimizer)
    names = {id(p): n for n, p in _named_parameters(model)}
    state, why = _local_state(optimizer, state_dict)
    why = (
        None
        if _agree(why is None)
        else (why or "another rank's optimizer state cannot be converted")
    )
    if why is not None:
        return None, why
    conflicts = []
    groups = _group_layout(model, inner, names, conflicts = conflicts)
    if not _agree(groups is not None):
        return None, "the ranks' optimizers have different parameter group counts"
    if conflicts:  # the same on every rank (all-gathered)
        gi, key, first, other, name = conflicts[0]
        return None, (
            f"parameter group {gi}, which holds parameters with different hyperparameters on different ranks "
            f"({key} = {first!r} vs {other!r} for {name})"
        )
    # Every rank: which keys each name has, so peers missing a state still enter the gather, and each expert
    # shard's step (a rank steps its experts only when they get a gradient; one that never stepped is at 0).
    schema, clocks = {}, {}
    for n, p in _trainables(model):
        entry = state.get(p)
        if entry is not None:
            schema[n] = {k: torch.is_tensor(v) and v.ndim > 0 for k, v in entry.items()}
            if _ep_layout(p) is not None and "step" in entry:
                clocks[n] = float(entry["step"])
        elif _ep_layout(p) is not None:
            clocks[n] = 0.0
    every = _all_gather_object((schema, clocks))
    union, owner, steps_of = {}, {}, {}
    for rank, (part, steps) in enumerate(every):
        for n, keys in part.items():
            union.setdefault(n, {}).update(keys)
            owner.setdefault(n, rank)
        for n, step in steps.items():
            steps_of.setdefault(n, set()).add(step)
    # One 1-GPU step cannot carry shards that stepped apart (including 0 vs K: zero moments at step K misscale the
    # first update): no rescaling of the moments keeps the next updates.
    apart = sorted(n for n, seen in steps_of.items() if len(seen) > 1)
    if apart:
        return None, (
            f"the expert parallel shards of {apart[0]} (Adam steps {sorted(steps_of[apart[0]])}), which stepped "
            "apart"
        )
    rank = _rank()
    # Rank 0 keeps the names it owns (every name under tensor / expert parallel); another owner (a pipeline stage)
    # keeps only its own, then sends them one parameter at a time.
    # An expert parallel tensor gathers onto its owner only (same owner on every rank).
    merged, held = {}, {}
    layouts = _layouts_of(model)
    for n, p in _trainables(model):
        keys = union.get(n)
        if keys is None:
            continue
        entry = state.get(p) or {}
        full = {}
        for key in sorted(keys):
            if keys[key]:
                value = entry.get(key)
                if value is None:  # a peer has this state, this rank never stepped its shard
                    value = torch.zeros(
                        _local(p).shape, dtype = torch.float32, device = _local(p).device
                    )
                value = _full_value(
                    model,
                    p,
                    value,
                    layouts,
                    dst = owner[n] if dist is not None and _ep_layout(p) is not None else None,
                )
            else:
                value = entry.get(key)
                if value is None:
                    continue
            if owner[n] == rank:
                full[key] = value.cpu() if torch.is_tensor(value) else value
        if owner[n] == rank:
            (merged if rank == 0 else held)[n] = full
    if dist is not None:
        for n in sorted(n for n, r in owner.items() if r != 0):
            if rank == owner[n]:
                dist.send_object_list([held.pop(n)], dst = 0)
            elif rank == 0:
                box = [None]
                dist.recv_object_list(box, src = owner[n])
                merged[n] = box[0]
    if rank != 0:
        return None, None
    param_groups = [{**hyper, "params": group_names} for hyper, group_names, _ in groups]
    return {"state": merged, "param_groups": param_groups}, None


def write_portable_optimizer(
    output_dir,
    portable,
    why = None,
):
    """Global rank 0: write optimizer.pt, or remove a stale one when the state could not be converted."""
    if _rank() != 0:
        return
    from .tp_native import _atomic_torch_save

    path = os.path.join(output_dir, PORTABLE_OPTIMIZER)
    if portable is not None:
        os.makedirs(output_dir, exist_ok = True)
        _atomic_torch_save(portable, path)
        return
    if os.path.lexists(path):
        os.remove(path)
    if why:
        from .tp_native import _print_rank0
        _print_rank0(
            f"Unsloth: {output_dir} resumes only on the layout it was saved on: the optimizer state of {why} "
            "is not written in the 1-GPU form."
        )


def _is_named(state_dict):
    groups = state_dict.get("param_groups") if isinstance(state_dict, dict) else None
    if not isinstance(groups, list) or not groups:
        return False
    ids = [i for g in groups if isinstance(g, dict) for i in (g.get("params") or [])]
    return bool(ids) and all(isinstance(i, str) for i in ids)


def portable_available(checkpoint, model = None):
    """Collective: every rank sees optimizer.pt and saved weights in `checkpoint` (at its root, or under an
    adapter's own directory: PEFT saves an adapter not named "default" in <checkpoint>/<name>)."""
    from .fsdp2_native import _has_checkpoint_weights

    directories = [checkpoint]
    peft_config = getattr(model, "peft_config", None)
    if isinstance(peft_config, dict):
        directories += [os.path.join(checkpoint, name) for name in peft_config if name != "default"]
    ok = os.path.isfile(os.path.join(checkpoint, PORTABLE_OPTIMIZER)) and any(
        _has_checkpoint_weights(d) for d in directories
    )
    return _agree(ok)


# --------------------------------------------------------------------------------------------------------------
# Load on another layout
# --------------------------------------------------------------------------------------------------------------


def _grouped_lora_b(configs):
    """Whether an adapter config records fused expert lora_B saved grouped_by_expert (Zoo repacks those in place
    on the whole tensor after a load, which a rank's slice cannot do)."""
    if not configs:
        return False
    try:
        from unsloth_zoo.temporary_patches.moe_utils import (
            LORA_B_LAYOUT_GROUPED_BY_EXPERT,
            saved_lora_b_layouts,
        )
    except Exception:
        return False
    return any(
        LORA_B_LAYOUT_GROUPED_BY_EXPERT in (saved_lora_b_layouts(config) or {}).values()
        for config in configs.values()
    )


def _restorable(p):
    """A parameter a checkpoint's saved tensor is copied into: trainable, or a frozen float tensor PEFT saved
    (resized embeddings, an inactive adapter); never a quantized base weight."""
    if p.requires_grad:
        return True
    from .ep_native import _EP

    layout = getattr(p, _EP, None)
    if layout is not None and layout[0] == "4bit":
        return False
    return type(p).__name__ != "Params4bit" and _local(p).is_floating_point()


def portable_load_weights(
    model,
    checkpoint,
    before_copy = None,
):
    """Collective: every parameter the checkpoint's 1-GPU adapter holds (the trainable ones, and frozen ones PEFT
    saved such as resized embeddings or an inactive adapter), each rank keeping its slice. `before_copy(mapped)`:
    called with the saved tensors keyed by parameter name before any copy."""
    from .fsdp2_native import checkpoint_state_by_name

    mapped, legacy, _ = checkpoint_state_by_name(model, checkpoint)
    if not _agree(not _grouped_lora_b(legacy)):
        raise RuntimeError(
            f"Unsloth: {checkpoint} holds fused MoE expert lora_B saved grouped_by_expert (an older layout); "
            "resume it on the layout it was saved on, or set UNSLOTH_MOE_LORA_B_LAYOUT to that layout."
        )
    if before_copy is not None:
        before_copy(mapped)
    # The same names in the same order on every rank of a shard group (one file, one model): slice maps
    # are collectives over that group.
    targets = [(n, p) for n, p in model.named_parameters() if n in mapped and _restorable(p)]
    from .fsdp2_native import _persistent_buffers

    buffers = [(n, b) for n, b in _persistent_buffers(model) if n in mapped]
    layouts = _layouts_of(model)
    with torch.no_grad():
        for n, p in targets:
            local = _local(p)
            smap = _slice_map(model, p, layouts)
            local.copy_(
                _to_local(n, mapped[n], smap, local).to(device = local.device, dtype = local.dtype)
            )
        # Persistent buffers (a routing correction bias) are whole on every rank; a sharded one is refused.
        for n, b in buffers:
            local = _local(b)
            b_full = mapped[n]
            if tuple(b_full.shape) != tuple(local.shape):
                raise RuntimeError(
                    f"Unsloth: the checkpoint buffer {n} has shape {tuple(b_full.shape)}, this rank holds "
                    f"{tuple(local.shape)} of it; resume this checkpoint on the layout it was saved on."
                )
            local.copy_(b_full.to(device = local.device, dtype = local.dtype))
    return len(targets) + len(buffers)


def _regroup(groups, sizes, keys):
    """The target's groups merged back into the 1-GPU checkpoint's: tensor parallel / native FSDP2 split each
    mixed DTensor / plain group into adjacent groups with the same hyperparameters (split_param_groups), so
    consecutive equal groups are merged until each saved group's size is met, names in module order (one GPU's
    create_optimizer order). None if they cannot be matched."""

    def same(a, b):
        # lr follows the scheduler; param_names (torch >= 2.6 named groups) lists each part's own names.
        skip = ("lr", "initial_lr", "param_names")
        return {k: v for k, v in a.items() if k not in skip} == {
            k: v for k, v in b.items() if k not in skip
        }

    def key(n):
        return keys.get(n, ((2, 0),))

    out, i = [], 0
    for size in sizes:
        start = i
        if size == 0 and (i >= len(groups) or groups[i][1]):
            out.append(({}, [], True))  # an empty saved group this optimizer does not keep
            continue
        if i >= len(groups):
            return None
        hyper, merged = groups[i][0], list(groups[i][1])
        i += 1
        while len(merged) < size and i < len(groups) and same(groups[i][0], hyper):
            merged += groups[i][1]
            i += 1
        if len(merged) != size:
            return None
        parts = groups[start:i]
        if len(parts) == 1:
            out.append(parts[0])
            continue
        # Each part keeps the original group's relative order; merged back in module order, which is exact when
        # every part already follows it.
        exact = all(g[2] and g[1] == sorted(g[1], key = key) for g in parts)
        out.append((hyper, sorted(merged, key = key), exact))
    return out if i == len(groups) else None


def _saved_names(model, saved):
    """Collective: the saved groups' param_names (torch named parameter groups) when every rank finds its
    trainable parameters among them, each name once; else None."""
    lists = [g.get("param_names") for g in saved]
    lists = [[_clean_name(n) for n in x] if isinstance(x, list) else x for x in lists]
    ok = bool(saved) and all(
        isinstance(names_, list) and len(names_) == len(g.get("params") or [])
        for names_, g in zip(lists, saved)
    )
    if ok:
        flat = [n for names_ in lists for n in names_]
        ok = len(set(flat)) == len(flat) and {n for n, _ in _trainables(model)} <= set(flat)
    return lists if _agree(ok) else None


def _named_from_positional(model, inner, state_dict):
    """Collective: a 1-GPU (int-keyed) optimizer state keyed by name, through the 1-GPU parameter order."""
    saved = state_dict.get("param_groups") or []
    by_name = _saved_names(model, saved)
    if by_name is not None:
        # Exact in any parameter order; a split group's one-parameter parts pass the module-order check below.
        name_of = {i: n for g, names_ in zip(saved, by_name) for i, n in zip(g["params"], names_)}
        param_groups = [
            {**{k: v for k, v in g.items() if k != "params"}, "params": list(names_)}
            for g, names_ in zip(saved, by_name)
        ]
        state = {name_of[i]: e for i, e in (state_dict.get("state") or {}).items() if i in name_of}
        return {"state": state, "param_groups": param_groups}
    names = {id(p): n for n, p in _named_parameters(model)}
    groups, keys = _group_layout(model, inner, names, with_keys = True)
    sizes = [len(g.get("params") or []) for g in saved]
    if groups is not None and [len(g[1]) for g in groups] != sizes:
        groups = _regroup(groups, sizes, keys)
    if groups is None:
        raise RuntimeError(
            "Unsloth: this checkpoint's optimizer.pt was written by one GPU with parameter groups of sizes "
            f"{sizes}, which this run's optimizer groups {[len(g['params']) for g in inner.param_groups]} do "
            "not match; resume with the same trainable parameters and optimizer settings."
        )
    if not all(exact for _, _, exact in groups):
        raise RuntimeError(
            "Unsloth: this checkpoint's optimizer.pt was written by one GPU (keyed by position), and this run's "
            "optimizer orders its parameters other than module order, so the positions cannot be matched to "
            "parameters; resume it on one GPU, or with an optimizer built over model.named_parameters()."
        )
    name_of = {}
    param_groups = []
    for (_, group_names, _), group in zip(groups, saved):
        name_of.update(zip(group["params"], group_names))
        param_groups.append(
            {**{k: v for k, v in group.items() if k != "params"}, "params": group_names}
        )
    state = {
        name_of[i]: entry for i, entry in (state_dict.get("state") or {}).items() if i in name_of
    }
    return {"state": state, "param_groups": param_groups}


def as_named_state(
    model,
    inner,
    state_dict,
    *,
    packed_out = None,
):
    """Collective: `state_dict` keyed by parameter name. A name-keyed one is returned as is; one GPU's int-keyed
    one is mapped through the 1-GPU parameter order into torch Adam form (float32 moments)."""
    if _is_named(state_dict) or not (state_dict.get("state") or state_dict.get("param_groups")):
        return state_dict
    named = _named_from_positional(model, inner, state_dict)
    shapes = {n: tuple(p.shape) for n, p in _named_parameters(model)}
    eps = {n: g.get("eps", 1e-8) for g in named["param_groups"] for n in g["params"]}
    from .fsdp2_bnb_optim import is_local_shard_bnb_optimizer

    # bitsandbytes Lion (state1 only) and AdEMAMix (state1 holds both EMAs) keep their own keys, not Adam's.
    adam = not (
        is_local_shard_bnb_optimizer(inner)
        and getattr(inner, "optimizer_name", None) in ("lion", "ademamix")
    )
    stepped_on = _recorded_ademamix_layout(state_dict) or next(
        (getattr(p, "_local_tensor", p).device for g in inner.param_groups for p in g["params"]),
        None,
    )
    keep_packed = packed_out is not None and _torchao_low_bit(inner)
    state = {}
    for name, entry in named["state"].items():
        if keep_packed and isinstance(entry, dict):
            # Keep the packed moments before _normalize_entry makes them float32: requantizing moves the block scales.
            whole = {
                k: v
                for k, v in entry.items()
                if k in _TORCHAO_MOMENTS
                and type(v) is not torch.Tensor
                and type(v).__module__.startswith("torchao.optim.")
                and hasattr(v, "__tensor_flatten__")
                and tuple(v.shape) == shapes.get(name)
            }
            if whole:
                packed_out[name] = whole
        # Muon 8-bit codes stay: native FSDP2 lays them out per shard itself (_q8_full_momentum_for_targets).
        entry = _normalize_entry(
            entry, eps.get(name, 1e-8), adam = adam, stepped_on = stepped_on, muon_8bit = False
        )
        if entry is None:
            raise RuntimeError(f"Unsloth: the optimizer state of {name} is not two Adam moments.")
        if name in shapes:
            entry = {k: _like(v, shapes[name]) for k, v in entry.items()}
        state[name] = entry
    named["state"] = state
    return named


def _bnb_import(
    inner,
    state_dict,
    move_to_device = True,
):
    """torch Adam state (float32 moments, whole or this rank's slices) into a bitsandbytes Adam: each moment is
    quantized into the 8-bit blocks (or copied into the 32-bit state) the optimizer allocates itself."""
    from .fsdp2_bnb_optim import _LocalShardMixin, is_local_shard_bnb_optimizer

    if is_local_shard_bnb_optimizer(inner):
        return type(inner).load_state_dict(inner, state_dict, move_to_device = move_to_device)
    vars(inner).pop(
        "_unsloth_flat_plans", None
    )  # Unsloth's fused 8-bit AdamW repacks from the new state
    saved_groups = state_dict["param_groups"]
    torch.optim.Optimizer.load_state_dict(inner, {"state": {}, "param_groups": saved_groups})
    # As in _LocalShardMixin.load_state_dict: resolve per-module overrides (FP32 embeddings) before init_state.
    if not getattr(inner, "initialized", True) and callable(
        getattr(inner, "check_overrides", None)
    ):
        inner.check_overrides()
    slots = [
        (group, p, gindex, pindex)
        for gindex, group in enumerate(inner.param_groups)
        for pindex, p in enumerate(group["params"])
    ]
    with torch.no_grad():
        for index, saved in state_dict["state"].items():
            _LocalShardMixin._import_state(
                inner, *slots[index], saved, move_to_device = move_to_device
            )
    return None


def _host_dtensor(value, p, local):
    """Wrap host `value` as `p`-shaped DTensor without copying it to the device (from_local would).
    Cast here: a cast in the optimizer load would rewrap it on the host device."""
    from .tp_native import _dtensor_api

    if local.is_floating_point() and type(value) is torch.Tensor and value.is_floating_point():
        value = value.to(dtype = local.dtype)
    stub = torch.empty((), dtype = value.dtype, device = local.device).expand(value.shape)
    out = _dtensor_api()[0].from_local(
        stub,
        p.device_mesh,
        p.placements,
        run_check = False,
        shape = p.shape,
        stride = p.stride(),
    )
    out._local_tensor = value.contiguous()
    return out


_GROUP_BOOKKEEPING = frozenset(("params", "param_names", "initial_lr"))


def _same_value(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        try:
            return torch.equal(torch.as_tensor(a).cpu(), torch.as_tensor(b).cpu())
        except Exception:
            return False
    try:
        return bool(a == b)
    except Exception:
        return a is b


def _saved_hyper(live, saved):
    """A saved scalar hyperparameter in the live group's type: torchao refuses a step once its tensor lr is a float."""
    if isinstance(live, torch.Tensor) and live.numel() == 1:
        if isinstance(saved, (int, float)) or (
            isinstance(saved, torch.Tensor) and saved.numel() == 1
        ):
            return live.detach().clone().fill_(float(saved))
        return saved
    if isinstance(live, float) and isinstance(saved, torch.Tensor) and saved.numel() == 1:
        return float(saved)
    return saved


def _is_adamw_bf16(inner):
    return type(inner).__name__ == "AdamWBF16"


def _keep_adafactor_precision(inner, state_dict):
    """transformers' Adafactor keeps float32 row / column means for bf16 weights too, and torch's load casts every
    state tensor to the dtype of its weight: put the saved values back, or the resumed run drifts."""
    from transformers.optimization import Adafactor

    if not isinstance(inner, Adafactor):
        return
    params = [p for g in inner.param_groups for p in g["params"]]
    keys = [i for g in state_dict["param_groups"] for i in g["params"]]
    for p, key in zip(params, keys):
        live = inner.state.get(p) or {}
        for name, value in (state_dict["state"].get(key) or {}).items():
            now = live.get(name)
            if type(value) is type(now) is torch.Tensor and value.dtype != now.dtype:
                live[name] = value.detach().to(now.device, copy = True)


def _adapt_torchao_adam(inner, saved):
    quantized = _torchao_low_bit(inner)
    state = saved.get("state", {})
    groups = saved.get("param_groups", [])
    if not quantized and not (
        (
            isinstance(inner, (torch.optim.Adam, torch.optim.AdamW))
            or _is_adamw_bf16(inner)
            or isinstance(inner, _adamw_4bit().AdamW4bit)
            or _is_bnb_adam(inner)
        )
        and (
            any(
                isinstance(entry, dict)
                and type(entry.get("exp_avg")).__module__.startswith("torchao.optim.")
                for entry in state.values()
            )
            or any(
                isinstance(live.get("lr"), float) and torch.is_tensor(group.get("lr"))
                for live, group in zip(inner.param_groups, groups)
            )
        )
    ):
        return saved
    if len(groups) != len(inner.param_groups):
        return saved
    state = dict(state)
    groups = [dict(group) for group in groups]
    from .fsdp2_bnb_optim import _align_param_group_keys

    _align_param_group_keys(inner, {"param_groups": groups})
    for live, group in zip(inner.param_groups, groups):
        for key in ("lr", "initial_lr"):
            if key in live and key in group:
                group[key] = _saved_hyper(live[key], group[key])
        for p, index in zip(live["params"], group["params"]):
            entry = state.get(index)
            if quantized and entry and ("state1" in entry or _BNB_WRAPPED in entry):
                # bitsandbytes Adam (wrapped blockwise codes, dense TP shards) or AdamW4bit's 8-bit
                # embedding state: torchao reads only exp_avg / exp_avg_sq, decode them first.
                entry = _normalize_entry(entry)
                if entry is None or any(
                    key not in entry or entry[key].shape != _local(p).shape
                    for key in ("exp_avg", "exp_avg_sq")
                ):
                    raise RuntimeError(
                        "Unsloth: the checkpoint's optimizer state has no two Adam moments of this "
                        "parameter's shape for torchao's low-bit AdamW."
                    )
            if not entry or "exp_avg" not in entry:
                continue
            entry = state[index] = dict(entry)
            for key in _TORCHAO_MOMENTS:
                if key not in entry:
                    continue
                value = entry[key]
                if quantized:
                    entry[key] = _requantize(inner, key, value, _local(p))
                else:
                    entry[key] = _dense(value)
    if quantized and saved.get("dtensor"):
        # TP wraps by (slot, key) after this conversion.
        dtensor = [(i, _TORCH_ADAM_KEYS.get(k, k)) for i, k in saved["dtensor"]]
        saved = dict(saved, dtensor = dtensor)
    return dict(saved, state = state, param_groups = groups)


def _check_merged_groups(
    group_names,
    group_of,
    first,
    merge_fp32_embeddings = False,
):
    if first is None:
        return
    for n in group_names:
        other = group_of.get(n)
        if other is None or other is first:
            continue
        keys = (set(first) | set(other)) - _GROUP_BOOKKEEPING
        if merge_fp32_embeddings:
            # Equal decayed lrs can hide different base lrs; the origin's scheduler entry serves the whole group.
            keys |= {"initial_lr"} & (set(first) | set(other))
        for key in keys:
            if key in first and key in other and _same_value(first[key], other[key]):
                continue
            if (
                merge_fp32_embeddings
                and key == "optim_bits"
                and {first.get(key), other.get(key)} == {None, 32}
                and _same_value(first.get("initial_lr"), other.get("initial_lr"))
            ):
                # AdamW4bit (embedding_bits = 32) split embeddings off an equal group: keep the receiver's precision.
                continue
            raise RuntimeError(
                f"Unsloth: one optimizer parameter group of this run holds parameters the checkpoint saved in "
                f"groups with different hyperparameters ({key} = {first.get(key, '<unset>')!r} for "
                f"{first['params'][0] if first['params'] else '?'} vs {other.get(key, '<unset>')!r} for {n}). "
                "Build the optimizer with the same parameter groups as the run that saved it."
            )


_MOMENT_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")


def _trained_layout_moments(
    model,
    named,
    maps = None,
):
    """Expert LoRA moments in the other factor orientation, permuted like the weights (Adam's state is elementwise)."""
    params = dict(_named_parameters(model))

    def full_shape(n):
        smap = None if maps is None else maps.get(n)
        return tuple(_local(params[n]).shape) if smap is None else tuple(smap[0])

    by_adapter = {}
    for n, entry in named["state"].items():
        if ".lora_A." not in n or n not in params or not isinstance(entry, dict):
            continue
        value = entry.get("exp_avg")
        if torch.is_tensor(value) and value.ndim == 2 and tuple(value.shape) != full_shape(n):
            by_adapter.setdefault(n.split(".lora_A.", 1)[1].split(".", 1)[0], []).append(n)
    if not by_adapter:
        return named
    try:
        from unsloth_zoo.temporary_patches.moe_lora_factor_swap import _from_vanilla
    except Exception:  # noqa: BLE001 - Zoo before 2026.11.1 saves no swapped factors
        return named
    from .ep_native import _whole_expert_counts

    state = dict(named["state"])
    for adapter, names_a in by_adapter.items():
        pairs = [(a, a.replace(".lora_A.", ".lora_B.", 1)) for a in names_a]
        pairs = [(a, b) for a, b in pairs if isinstance(state.get(b), dict)]
        for key in _MOMENT_KEYS:
            moments = {
                n: state[n][key]
                for pair in pairs
                for n in pair
                if torch.is_tensor(state[n].get(key)) and state[n][key].ndim == 2
            }
            if not moments:
                continue
            with _whole_expert_counts(model):
                try:
                    moved = _from_vanilla(model, moments, adapter)
                except Exception:  # noqa: BLE001 - conversion failed: the moments stay as saved
                    continue
                moved = _swap_left_pairs(model, moments, moved, pairs, full_shape)
            for n, value in moved.items():
                if value is not moments[n] and tuple(value.shape) == full_shape(n):
                    state[n] = {**state[n], key: value}
    return {**named, "state": state}


def _swap_left_pairs(model, moments, moved, pairs, full_shape):
    """Swap back the expert LoRA factor moments _from_vanilla left as saved (the swap is self-inverse)."""
    left = [
        (a, b)
        for a, b in pairs
        if a in moments
        and b in moments
        and moved.get(a) is moments[a]
        and tuple(moments[a].shape) != full_shape(a)
    ]
    if not left:
        return moved
    try:
        from unsloth_zoo.temporary_patches.moe_lora_factor_swap import (
            _expert_wrappers,
            swap_expert_lora_factors,
        )
    except Exception:  # noqa: BLE001
        return moved
    experts = {_clean_name(k): v for k, v in _expert_wrappers(model).items()}
    moved = dict(moved)
    for a, b in left:
        num_experts = experts.get(_clean_name(a.split(".lora_A.", 1)[0]))
        if not num_experts:
            continue
        try:
            new_a, new_b = swap_expert_lora_factors(moments[a], moments[b], num_experts)
        except Exception:  # noqa: BLE001
            continue
        if tuple(new_a.shape) == full_shape(a) and tuple(new_b.shape) == full_shape(b):
            moved[a], moved[b] = new_a, new_b
    return moved


def _load_named(
    model,
    inner,
    named,
    maps = None,
):
    """Load a name-keyed, normalised optimizer state into `inner` (whole parameters, or this rank's slices)."""
    from .tp_native import _dtensor_api

    names = {id(p): n for n, p in _named_parameters(model)}
    # A checkpoint written under torch.compile by an older Unsloth names parameters with `_orig_mod.`.
    named = {
        "state": {_clean_name(n): e for n, e in named["state"].items()},
        "param_groups": [
            {**g, "params": [_clean_name(n) for n in g["params"]]} for g in named["param_groups"]
        ],
    }
    named = _trained_layout_moments(model, named, maps)
    group_of = {n: g for g in named["param_groups"] for n in g["params"]}
    merge_fp32 = type(inner) in (torch.optim.Adam, torch.optim.AdamW) or isinstance(
        inner, _adamw_4bit().AdamW4bitFromTrainer
    )
    bnb = _is_bnb(inner)
    if bnb and not _is_bnb_adam(inner):
        raise RuntimeError(
            f"Unsloth: resuming a checkpoint written on another layout needs a torch optimizer or a bitsandbytes "
            f"Adam / AdamW (its state is two Adam moments); this run uses {type(inner).__name__}."
        )
    unknown = [
        names.get(id(p), "?")
        for g in inner.param_groups
        for p in g["params"]
        if p.requires_grad and names.get(id(p)) not in group_of
    ]
    if unknown:
        raise RuntimeError(
            f"Unsloth: this checkpoint's optimizer has no entry for {unknown[0]} ({len(unknown)} parameters), so "
            "it was not saved from this model's optimizer."
        )
    # UNSLOTH_OFFLOAD_OPTIMIZER_STATE: loaded as its own load_state_dict override loads (optimizers/state_offload.py).
    on_host = getattr(getattr(inner, "_unsloth_state_offloader", None), "load_on_host", None)
    if not callable(on_host):
        # CPU weights' moments go into the CPU step's pinned host slots (optimizers/cpu_offload_step.py).
        on_host = getattr(inner.__dict__.get("_unsloth_cpu_optimizer_step"), "load_on_host", None)
    # Each moment stays on the host until loaded: a bitsandbytes import quantizes it onto the device chunk by
    # chunk, and an offloaded optimizer keeps it on the host. Moving every moment first would hold all of them
    # (8 bytes per parameter) on the device at once.
    host = bnb or callable(on_host)
    # Else torchao low-bit Adam silently steps float32 moments.
    quantized = _torchao_low_bit(inner)
    state, groups, index = {}, [], 0
    saved_index = {id(g): i for i, g in enumerate(named["param_groups"])}
    empty = [i for i, g in enumerate(named["param_groups"]) if not g["params"]]
    origin = []  # the saved group each live group takes its hyperparameters (and scheduler entries) from
    for group in inner.param_groups:
        group_names = [names.get(id(p)) for p in group["params"]]
        saved = next((group_of[n] for n in group_names if n in group_of), None)
        _check_merged_groups(group_names, group_of, saved, merge_fp32_embeddings = merge_fp32)
        if saved is None and not group_names and empty:
            saved = named["param_groups"][empty.pop(0)]
        origin.append(
            saved_index[id(saved)] if saved is not None else (origin[-1] if origin else 0)
        )
        hyper = {
            k: (_saved_hyper(v, saved[k]) if saved is not None and k in saved else v)
            for k, v in group.items()
            if k != "params"
        }
        ids = []
        for p, n in zip(group["params"], group_names):
            entry = named["state"].get(n)
            if entry is not None:
                keep_q8 = (
                    not host
                    and (maps is None or maps.get(n) is None)
                    and _keeps_muon_codes(inner, group, p, entry)
                )
                entry = _normalize_entry(
                    entry, (saved or {}).get("eps", 1e-8), muon_8bit = not keep_q8
                )
                if keep_q8 and entry is not None:
                    entry.pop("momentum_8bit_index", None)
                if entry is None:
                    raise RuntimeError(
                        f"Unsloth: the optimizer state of {n} is not two Adam moments."
                    )
                if not _is_adamw_bf16(inner):
                    entry.pop("sr_seed", None)
                local = _local(p)
                smap = None if maps is None else maps.get(n)
                full_shape = tuple(local.shape) if smap is None else tuple(smap[0])
                entry = {k: _like(v, full_shape) for k, v in entry.items()}
                out = {}
                for key, value in entry.items():
                    if keep_q8 and key in ("momentum_q", "momentum_absmax"):
                        # Whole parameter, not sliced; the block scales have their own shape.
                        value = value.to(local.device)
                    elif torch.is_tensor(value) and value.ndim > 0:
                        value = _to_local(f"{n} ({key})", value, smap, local)
                        if quantized:
                            value = _requantize(inner, key, value, local)
                        wrap = _is_dtensor(p) and not bnb
                        if wrap and host:
                            value = _host_dtensor(value, p, local)
                        elif not host:
                            value = value.to(local.device)
                        if wrap and not host:
                            value = _dtensor_api()[0].from_local(
                                value,
                                p.device_mesh,
                                p.placements,
                                run_check = False,
                                shape = p.shape,
                                stride = p.stride(),
                            )
                    out[key] = value
                if (
                    merge_fp32
                    and group.get("amsgrad")
                    and "exp_avg_sq" in out
                    and "max_exp_avg_sq" not in out
                ):
                    # An amsgrad receiver skips its state init for a non-empty entry: seed the running max.
                    out["max_exp_avg_sq"] = out["exp_avg_sq"].clone()
                state[index] = out
            ids.append(index)
            index += 1
        groups.append({**hyper, "params": ids})
    loaded = {"state": state, "param_groups": groups}
    # A scheduler saved over the checkpoint's groups is read through the same map (remap_scheduler_state).
    inner.__dict__["_unsloth_portable_groups"] = (origin, len(named["param_groups"]))
    if bnb:
        load = functools.partial(_bnb_import, inner)
    else:
        # The class method: a Trainer load in progress may have routed the instance's load_state_dict here.
        load = functools.partial(type(inner).load_state_dict, inner)
    if callable(on_host):
        # That skips the instance override UNSLOTH_OFFLOAD_OPTIMIZER_STATE installs: load as it does, keeping the
        # state on the host and offloading it after (the bitsandbytes import too), instead of holding all of it
        # on the device until the first step.
        return on_host(load, loaded)
    return load(loaded)


def remap_scheduler_state(optimizer, state):
    """An LR scheduler state saved over the checkpoint's optimizer groups, re-indexed to this optimizer's groups
    after a portable load (a group split in two by tensor parallel / native FSDP2 takes its origin's entries)."""
    inner = _inner(optimizer) if optimizer is not None else None
    if not isinstance(state, dict):
        return state
    mapping = getattr(inner, "__dict__", {}).get("_unsloth_portable_groups")
    if mapping is not None and mapping[0] != list(range(mapping[1])):
        state = _remap_scheduler(state, *mapping)
    return _scheduler_lr_types(inner, state)


_SCHEDULER_LR_KEYS = ("base_lrs", "_last_lr", "min_lrs", "max_lrs")


def _scheduler_lr_types(inner, state):
    groups = getattr(inner, "param_groups", None) or []
    out = None
    for key in _SCHEDULER_LR_KEYS:
        values = state.get(key)
        if not isinstance(values, list) or len(values) != len(groups):
            continue
        fixed = [
            float(v)
            if isinstance(g.get("lr"), float) and torch.is_tensor(v) and v.numel() == 1
            else v
            for g, v in zip(groups, values)
        ]
        if any(a is not b for a, b in zip(fixed, values)):
            out = dict(state) if out is None else out
            out[key] = fixed
    return state if out is None else out


# Allowlist, not list length: SequentialLR's `_milestones` can match the group count by chance.
_PER_GROUP_SCHEDULER_KEYS = frozenset(
    ("base_lrs", "_last_lr", "lr_lambdas", "min_lrs", "max_lrs", "base_momentums", "max_momentums")
)


def _remap_scheduler(state, origin, saved):
    out = {}
    for k, v in state.items():
        if k in _PER_GROUP_SCHEDULER_KEYS and isinstance(v, list) and len(v) == saved:
            v = [v[i] for i in origin]
        elif k == "_schedulers" and isinstance(v, list):
            v = [_remap_scheduler(c, origin, saved) if isinstance(c, dict) else c for c in v]
        out[k] = v
    return out


def portable_load_optimizer(model, optimizer, state_dict):
    """Collective: a 1-GPU optimizer state (name-keyed from a parallel checkpoint, or one GPU's int-keyed one)
    into this rank's optimizer, each rank keeping its slices."""
    inner = _inner(optimizer)
    if not _is_named(state_dict):
        state_dict = _named_from_positional(model, inner, state_dict)
    return _load_named(model, inner, state_dict, _slice_maps(model))


class _swap_load_state_dict:
    """Route `optimizer.load_state_dict` (the inner torch optimizer's) through `fn` for one Trainer load."""

    def __init__(self, optimizer, fn):
        self.inner, self.fn = _inner(optimizer), fn

    def __enter__(self):
        self.prior = self.inner.__dict__.get("load_state_dict")
        self.inner.load_state_dict = self.fn
        return self

    def __exit__(self, *exc):
        if self.prior is None:
            self.inner.__dict__.pop("load_state_dict", None)
        else:
            self.inner.load_state_dict = self.prior
        return False


# --------------------------------------------------------------------------------------------------------------
# One GPU / DDP: the Trainer's own load, made name-aware
# --------------------------------------------------------------------------------------------------------------


def _sharded_trainer(trainer):
    if (
        bool(trainer.__dict__.get("_unsloth_tensor_parallel"))
        or bool(getattr(trainer, "is_deepspeed_enabled", False))
        or bool(getattr(trainer, "is_fsdp_enabled", False))
    ):
        return True
    model = getattr(trainer, "model", None)
    if model is None or not isinstance(model, torch.nn.Module):
        return True
    import sys

    # A module that was never imported sharded nothing (and one GPU need not import it).
    for module, check in (
        ("ep_native", "is_expert_parallel"),
        ("tp_native", "is_tensor_parallel"),
        ("pp_native", "is_pipeline_parallel"),
        ("fsdp2_native", "is_native_fsdp2"),
    ):
        loaded = sys.modules.get(f"{__package__}.{module}")
        if loaded is not None and getattr(loaded, check)(model):
            return True
    return False


def _remap_embedding_bits(
    trainer,
    inner,
    state_dict,
    split_groups = None,
    numels = None,
    portable = False,
):
    if numels is None:
        numels = inner._embedding_numels
    saved = state_dict.get("param_groups", [])
    inner.__dict__.pop("_unsloth_portable_groups", None)

    def signature(groups):
        return [(len(g["params"]), g.get("optim_bits") == 32) for g in groups]

    if not numels or signature(saved) == signature(inner.param_groups):
        return state_dict
    # LoRA+ also groups the tables separately at the base LR. A saved optim_bits=32 would override 4/8 bits.
    if (
        not portable
        and getattr(inner, "embedding_bits", None) in (4, 8)
        and any(
            getattr(getattr(trainer, "args", None), key, None) is not None
            for key in ("embedding_learning_rate", "loraplus_lr_ratio")
        )
        and any(g.get("optim_bits") == 32 for g in saved)
        and signature(saved)
        == [
            (len(g["params"]), bool(g["params"]) and all(p.numel() in numels for p in g["params"]))
            for g in inner.param_groups
        ]
    ):
        groups = [
            {k: v for k, v in g.items() if k != "optim_bits"} if g.get("optim_bits") == 32 else g
            for g in saved
        ]
        return dict(state_dict, param_groups = groups)
    groups = (*saved, *inner.param_groups)
    if any("param_names" in g for g in groups):
        return state_dict
    if any("unsloth_embedding_split" in g for g in groups):
        from .._optimizer_groups import _TOKEN_ROWS_SPLIT, _trainable_token_row_ids

        if (
            portable
            or split_groups is not None
            or not saved
            or abs(len(saved) - len(inner.param_groups)) != 1
            or any(g.get("unsloth_embedding_split") != _TOKEN_ROWS_SPLIT for g in groups)
        ):
            return state_dict
        start = min(len(saved), len(inner.param_groups)) - 1
        ids = {id(p) for g in inner.param_groups[start:] for p in g["params"]}
        rows = _trainable_token_row_ids(trainer.model)
        tables = {
            id(p) for p in trainer.model.parameters() if p.requires_grad and p.numel() in numels
        }
        if not rows or not tables or ids != rows | tables:
            return state_dict
        plain = [g["params"] for g in inner.param_groups[:start]]
        plain.append([p for p in trainer.model.parameters() if id(p) in ids])
    else:
        decay = set(trainer.get_decay_parameter_names(trainer.model))
        plain = [[], []]
        for name, p in trainer.model.named_parameters():
            if p.requires_grad:
                plain[int(name not in decay)].append(p)
    if split_groups is not None:
        # Newer Trainer splits by mesh in first-seen order before AdamW4bit moves embeddings; older ones leave it to TP.
        import transformers.trainer as trainer_module
        mixed = getattr(trainer_module, "has_mixed_dtensor", None)
        if mixed is not None and mixed(p for group in plain for p in group):
            meshes = []
            for group in plain:
                by_mesh = {}
                for p in group:
                    by_mesh.setdefault(getattr(p, "device_mesh", None), []).append(p)
                meshes.extend(by_mesh.values())
            plain = meshes
    parts = []
    for emb in (False, True):
        for group in plain:
            part = [p for p in group if (p.numel() in numels) == emb]
            if part:
                parts.append((part, emb))
    plain = [(g, False) for g in plain]
    if portable:
        # A positional one-process save entering TP: name its slots in Trainer order (FP32
        # embeddings trailing or not); the named loader maps shards, group options, scheduler.
        split = any(g.get("optim_bits") == 32 for g in saved)
        if split == (inner.embedding_bits == 32):
            return state_dict
        layout = parts if split else plain
        if [(len(ps), emb) for ps, emb in layout] != signature(saved):
            return state_dict
        names = {id(p): n for n, p in trainer.model.named_parameters()}
        groups = [
            dict(g, param_names = [names[id(p)] for p in ps]) for g, (ps, _) in zip(saved, layout)
        ]
        return dict(state_dict, param_groups = groups)
    if split_groups is not None:

        def split(layout):
            return [
                (group["params"], emb)
                for ps, emb in layout
                for group in split_groups([{"params": ps}])
            ]

        plain, parts = split(plain), split(parts)
    before, after = (
        (plain, parts) if getattr(inner, "embedding_bits", None) == 32 else (parts, plain)
    )
    for layout, groups in ((before, saved), (after, inner.param_groups)):
        if [(len(ps), emb) for ps, emb in layout] != signature(groups):
            return state_dict
    if any(
        p is not q for (ps, _), g in zip(after, inner.param_groups) for p, q in zip(ps, g["params"])
    ):
        return state_dict
    slots = {
        id(p): (i, k)
        for i, ((ps, _), g) in enumerate(zip(before, saved))
        for p, k in zip(ps, g["params"])
    }
    if split_groups is not None:
        sharded = {i for i, key in state_dict["dtensor"]}
        for ps, _ in before:
            for p in ps:
                i = slots[id(p)][1]
                if i in state_dict["state"] and (i in sharded) != hasattr(p, "_local_tensor"):
                    raise RuntimeError(
                        "Unsloth: TP optimizer shard order differs from the checkpoint."
                    )
    source = [{k: v for k, v in g.items() if k != "optim_bits"} for g in saved]
    for live in inner.param_groups:
        # A decayed lr can match while base rates differ (a separate embedding_learning_rate): not mergeable.
        if len({repr(source[slots[id(p)][0]].get("initial_lr")) for p in live["params"]}) > 1:
            return state_dict
    groups, origin = [], []
    for live in inner.param_groups:
        ids = [id(p) for p in live["params"]]
        index = slots[ids[0]][0] if ids else 0
        _check_merged_groups(ids, {p: source[slots[p][0]] for p in ids}, source[index])
        group = dict(source[index], params = [slots[p][1] for p in ids])
        if not ids:
            group["weight_decay"] = live["weight_decay"]
        groups.append(group)
        origin.append(index)
    inner._unsloth_portable_groups = (origin, len(saved))
    return dict(state_dict, param_groups = groups)


def _written_by_adamw_4bit(saved):
    # Any one signal marks AdamW4bit, even with no packed slot (small or unstepped weights stay dense).
    # Inline, not via unsloth.optimizers: importing it probes the device, which a plain resume must not do.
    entries = [
        dict(v, **v[_BNB_WRAPPED]) if isinstance(v.get(_BNB_WRAPPED), dict) else v
        for v in (saved.get("state") or {}).values()
        if isinstance(v, dict) and v
    ]
    if any("m_codes" in v and "v_codes" in v for v in entries):
        return True
    codes = [torch.is_tensor(v.get("state1")) and v["state1"].dtype == torch.uint8 for v in entries]
    if any(torch.is_tensor(v.get("state1")) and not c for v, c in zip(entries, codes)):
        return False
    if any(codes) and any("exp_avg" in v for v in entries):
        return True
    bits = [g.get("optim_bits") == 32 for g in saved.get("param_groups") or []]
    return any(bits) and not all(bits)


def _adapt_bnb_moment_precision(inner, saved):
    # Stock bnb slots only. A single accumulator, two Adam moments, and AdEMAMix's
    # two stacked EMAs plus variance each have a different checkpoint layout.
    package, _, module = (type(inner).__module__ or "").rpartition(".")
    if package != "bitsandbytes.optim":
        return saved
    one_state = module in ("lion", "rmsprop", "adagrad", "sgd", "lars")
    stacked = module == "ademamix"
    if module in ("adam", "adamw"):
        if not _is_bnb_adam(inner):
            return saved
    elif not (one_state or stacked or module == "lamb") or not hasattr(inner, "optimizer_name"):
        return saved
    groups = saved.get("param_groups") or []
    if saved.get("dtensor") or len(groups) != len(inner.param_groups):
        return saved
    state = saved.get("state") or {}
    if not any(
        isinstance(v, dict) and ("state1" in v or _BNB_WRAPPED in v) for v in state.values()
    ):
        return saved
    if any(
        len(g.get("betas") or ()) != (3 if stacked else 2)
        or len(g["params"]) != len(live["params"])
        for g, live in zip(groups, inner.param_groups)
    ):
        return saved
    from .fsdp2_bnb_optim import (
        _BLOCKSIZE,
        _dequantize,
        _quantize_into,
        _state_lead,
        _v_floor_module,
        is_local_shard_bnb_optimizer,
        relayout_ademamix_state1,
    )

    if is_local_shard_bnb_optimizer(inner) or not getattr(inner.args, "block_wise", True):
        return saved  # local shards import dense moments themselves; non-blockwise has no absmax

    # bnb only inits empty slots and updates by the restored dtype, so convert to this run's precision.
    if not inner.initialized:
        inner.check_overrides()
    maps = (("1", "dynamic"),) if one_state else (("1", "dynamic"), ("2", "udynamic"))
    state = dict(state)
    changed = False
    for gi, (group, live) in enumerate(zip(groups, inner.param_groups)):
        for pi, (index, p) in enumerate(zip(group["params"], live["params"])):
            entry = state.get(index)
            if not isinstance(entry, dict) or not entry:
                continue
            raw = entry.get(_BNB_WRAPPED, entry)
            if not isinstance(raw, dict) or (one_state and "state2" in raw):
                continue
            if not all(
                torch.is_tensor(raw.get("state" + i))
                and raw["state" + i].shape == _state_lead(inner, "state" + i) + p.shape
                for i, _ in maps
            ):
                continue
            cfg = inner.get_config(gi, pi, live)
            want8 = cfg["optim_bits"] == 8 and p.numel() >= cfg["min_8bit_size"]
            if want8 and stacked and raw["state1"].dtype == torch.uint8:
                relaid = relayout_ademamix_state1(raw, p.device, _recorded_ademamix_layout(saved))
                if relaid is not None:
                    state[index] = (
                        {**entry, _BNB_WRAPPED: relaid} if _BNB_WRAPPED in entry else relaid
                    )
                    changed = True
                continue
            if want8 == (raw["state1"].dtype == torch.uint8):
                continue
            if not want8 and not all("qmap" + i in raw and "absmax" + i in raw for i, _ in maps):
                continue  # legacy non-blockwise format
            out = dict(raw)
            for i, name in maps:
                key, qmap, scale = "state" + i, "qmap" + i, "absmax" + i
                value = raw[key]
                if want8:
                    if name not in inner.name2qmap:
                        inner.fill_qmap()
                    out[qmap] = inner.name2qmap[name].to(value.device)
                    out[key] = torch.empty(value.shape, dtype = torch.uint8, device = value.device)
                    blocks = (p.numel() + _BLOCKSIZE - 1) // _BLOCKSIZE
                    shape = _state_lead(inner, key) + (blocks,)
                    out[scale] = torch.empty(shape, dtype = torch.float32, device = value.device)
                    # Floor v as the 8-bit embedding kernel does, or a rare row's m / eps moves it on the next step.
                    floor = i == "2" and _v_floor_module(p) is not None
                    _quantize_into(
                        value, out[qmap], out[key], out[scale], device = p.device, v_floor = floor
                    )
                else:
                    layout = _recorded_ademamix_layout(saved) or p.device
                    out[key] = _dequantize(raw, key, value.device, stepped_on = layout)
                    del out[qmap], out[scale]
            state[index] = {**entry, _BNB_WRAPPED: out} if _BNB_WRAPPED in entry else out
            changed = True
    return dict(saved, state = state) if changed else saved


def _prepare_packed_adam(trainer, inner, saved):
    torch_adam = type(inner) in (torch.optim.Adam, torch.optim.AdamW)
    bf16_adam = _is_adamw_bf16(inner)
    # TP rank files: torch Adam decodes AdamW4bit codes per shard in _load_optimizer_local_state;
    # bitsandbytes / torchao would load the replicated embedding / lm_head codes as moments.
    if torch_adam and saved.get("dtensor"):
        return saved
    if not _written_by_adamw_4bit(saved):
        # With frozen tables, embedding_bits=32 still drops Trainer's empty no-decay
        # group. Small adapters can leave only dense moments and no optim_bits marker.
        groups = saved.get("param_groups") or []
        if not (
            trainer is not None
            and not saved.get("dtensor")
            and len(groups) == 1
            and len(inner.param_groups) == 2
            and not inner.param_groups[1]["params"]
            and set(groups[0]) == {"params", "lr", "initial_lr", "betas", "eps", "weight_decay"}
            and len(groups[0]["params"]) == len(inner.param_groups[0]["params"])
            and groups[0]["params"]
            and (torch_adam or _is_bnb_adam(inner))
        ):
            return _adapt_bnb_moment_precision(inner, saved)
        for key, p in zip(groups[0]["params"], inner.param_groups[0]["params"]):
            entry = saved["state"].get(key)
            if not (
                isinstance(entry, dict)
                and set(entry) == {"step", "exp_avg", "exp_avg_sq"}
                and all(
                    torch.is_tensor(entry[k])
                    and entry[k].dtype == torch.float32
                    and entry[k].shape == p.shape
                    for k in ("exp_avg", "exp_avg_sq")
                )
            ):
                return _adapt_bnb_moment_precision(inner, saved)
    if not (torch_adam or bf16_adam or _is_bnb_adam(inner) or _torchao_low_bit(inner)):
        return saved
    # Source moved FP32 embeddings to trailing groups (dropping empties): restore Trainer order
    # first. TP rank files were regrouped by mesh already (_tp_load_optimizer_and_scheduler).
    if trainer is not None and not saved.get("dtensor"):
        saved = _remap_embedding_bits(
            trainer, inner, saved, numels = _adamw_4bit().embedding_numels(trainer.model)
        )
    from ..optimizers.cpu_offload_step import float_moments_of

    state = float_moments_of(inner, saved, dense_8bit = True)
    if not torch_adam:
        return dict(saved, state = state)
    from .fsdp2_bnb_optim import _align_param_group_keys

    # torch load overwrites live groups: keep this run's amsgrad / fused / foreach.
    groups = [dict(g) for g in saved["param_groups"]]
    _align_param_group_keys(inner, {"param_groups": groups})
    if len(groups) == len(inner.param_groups):
        for group, live in zip(groups, inner.param_groups):
            for key in ("amsgrad", "fused", "foreach", "maximize", "capturable", "differentiable"):
                if key in live:
                    group[key] = live[key]
    for group in groups:
        if group.get("amsgrad"):
            # A non-empty entry skips torch's amsgrad init: seed max_exp_avg_sq from exp_avg_sq.
            for i in group["params"]:
                entry = state.get(i)
                if isinstance(entry, dict) and "exp_avg_sq" in entry:
                    state[i] = dict(entry)
                    state[i].setdefault("max_exp_avg_sq", entry["exp_avg_sq"].clone())
    return dict(saved, state = state, param_groups = groups)


def _adam_backend_switch(inner, state_dict):
    # Empty entries (an optimizer.state[p] lookup on a parameter that never stepped) carry no backend.
    state = {k: v for k, v in state_dict["state"].items() if not (isinstance(v, dict) and not v)}
    if not state or any(
        len(g.get("betas") or ()) != 2 for g in state_dict.get("param_groups") or []
    ):
        return False
    if _is_bnb(inner):
        return _is_bnb_adam(inner) and all(
            isinstance(v, dict) and v.keys() - {"sr_seed"} == {"step", "exp_avg", "exp_avg_sq"}
            for v in state.values()
        )
    return (
        (type(inner) in (torch.optim.Adam, torch.optim.AdamW) or _is_adamw_bf16(inner))
        and not any(g.get("amsgrad") for g in inner.param_groups)
        and all(
            isinstance(v, dict)
            and {"state1", "state2"}
            <= (v.get(_BNB_WRAPPED) if isinstance(v.get(_BNB_WRAPPED), dict) else v).keys()
            for v in state.values()
        )
    )


def _resume_full_dcp(trainer, inner, directory):
    """Read a trusted native FSDP2 Adam checkpoint into whole parameters."""
    from .fsdp2_native import _SCHEDULER_NAME, _dcp_dir_gaps, _resume_torch_load

    # Never switch a weights-only Trainer load here just because a directory exists.
    if os.environ.get("UNSLOTH_FSDP2_DCP_TO_FULL") != "1":
        raise RuntimeError(
            f"Unsloth: {directory} is a sharded FSDP2 optimizer. Resume under native FSDP2, "
            "or, for a trusted Adam checkpoint only, set UNSLOTH_FSDP2_DCP_TO_FULL=1. "
            "This unpickles DCP data and needs RAM for the full optimizer on each process."
        )
    if type(inner) not in (torch.optim.Adam, torch.optim.AdamW):
        raise RuntimeError("Unsloth: DCP to full resume requires torch Adam or AdamW.")
    scheduler = os.path.join(os.path.dirname(directory), _SCHEDULER_NAME)
    if trainer.lr_scheduler is None or not os.path.isfile(scheduler):
        raise RuntimeError(f"Unsloth: DCP to full resume needs a scheduler and {scheduler}.")
    gaps = _dcp_dir_gaps(directory)
    if gaps:
        raise RuntimeError(f"Unsloth: incomplete optimizer checkpoint {directory}: {gaps[0]}")
    # In-memory core of dcp_to_torch_save: no second full file, no collectives (DDP ranks need all moments).
    try:
        from torch.distributed.checkpoint import FileSystemReader
        from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
        from torch.distributed.checkpoint.state_dict_loader import _load_state_dict
    except ImportError as exc:
        raise RuntimeError(
            "Unsloth: this torch lacks the full DCP reader. Resume under native FSDP2."
        ) from exc
    saved = {}
    with torch.device("cpu"):
        _load_state_dict(
            saved,
            storage_reader = FileSystemReader(directory),
            planner = _EmptyStateDictLoadPlanner(),
            no_dist = True,
        )
    # Packed states need layout-specific decoding; their codes are not moments.
    required = {"step", "exp_avg", "exp_avg_sq"}
    allowed = required | {"max_exp_avg_sq"}
    dense = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if (
        not _is_named(saved)
        or not saved.get("state")
        or any(
            not isinstance(entry, dict)
            or not required <= entry.keys() <= allowed
            or any(
                not torch.is_tensor(v) or v.dtype not in dense
                for k, v in entry.items()
                if k != "step"
            )
            for entry in saved["state"].values()
        )
    ):
        raise RuntimeError(
            "Unsloth: DCP to full resume needs named, dense Adam moments. Resume under native FSDP2."
        )
    state = _resume_torch_load(scheduler, map_location = "cpu")
    _load_named(trainer.model, inner, saved)
    trainer.lr_scheduler.load_state_dict(remap_scheduler_state(trainer.optimizer, state))


def install_portable_resume(trainer):
    """After Trainer.__init__ (models/_utils.py), for a model this process holds whole (one GPU, DDP): a
    name-keyed optimizer.pt (a tensor / pipeline / expert parallel or native FSDP2 checkpoint) is loaded by
    parameter name, torch Adam or bitsandbytes Adam alike; a parallel checkpoint without it is refused."""
    if _sharded_trainer(trainer) or trainer.__dict__.get("_unsloth_portable_resume"):
        return False
    prior = trainer.__dict__.get("_load_optimizer_and_scheduler")

    def original(*args, **kwargs):
        # Resolved per call: native FSDP2 patches the class when it shards, after Trainer.__init__.
        fn = prior or type(trainer)._load_optimizer_and_scheduler.__get__(trainer)
        return fn(*args, **kwargs)

    def _load_optimizer_and_scheduler(checkpoint, *args, **kwargs):
        if (
            checkpoint is None
            or getattr(trainer, "optimizer", None) is None
            or _sharded_trainer(trainer)
        ):
            return original(checkpoint, *args, **kwargs)
        has_opt = os.path.isfile(os.path.join(checkpoint, PORTABLE_OPTIMIZER))
        tp_dir = os.path.isdir(os.path.join(checkpoint, "unsloth_tp"))
        ep_dir = os.path.isdir(os.path.join(checkpoint, "unsloth_ep"))
        if (tp_dir or ep_dir) and not has_opt:
            raise RuntimeError(
                f"Unsloth: {checkpoint} was written under tensor / pipeline / expert parallel without the 1-GPU "
                f"{PORTABLE_OPTIMIZER} (an older Unsloth, or an optimizer whose state cannot be converted), so its "
                "optimizer state only resumes on the layout it was saved on."
            )
        inner = _inner(trainer.optimizer)
        if not has_opt:
            from .fsdp2_native import _OPTIMIZER_DCP_DIR, _resolve_dcp_dir

            directory = os.path.join(checkpoint, _OPTIMIZER_DCP_DIR)
            # As native FSDP2: a save stopped mid-swap leaves only a complete sibling copy.
            resolved = _resolve_dcp_dir(directory)
            if resolved is not None or os.path.lexists(directory):
                return _resume_full_dcp(trainer, inner, resolved or directory)
        own = inner.__dict__.get("load_state_dict")

        def load(state_dict, *a, **k):
            if _is_named(state_dict):
                names = {n for n, _ in _named_parameters(trainer.model)}
                saved = {_clean_name(n) for g in state_dict["param_groups"] for n in g["params"]}
                if names & saved:
                    return _load_named(trainer.model, inner, state_dict)
            elif ep_dir:
                raise RuntimeError(
                    f"Unsloth: {checkpoint}'s {PORTABLE_OPTIMIZER} holds expert parallel rank 0's experts only "
                    "(written by an older Unsloth); its optimizer state only resumes on the layout it was saved on."
                )
            from ..optimizers.adamw_4bit import AdamW4bit, AdamW4bitFromTrainer

            if isinstance(inner, AdamW4bitFromTrainer):
                state_dict = _remap_embedding_bits(trainer, inner, state_dict)
            step = inner.__dict__.get("_unsloth_cpu_optimizer_step")
            if getattr(step, "engine", None) is None and isinstance(state_dict.get("state"), dict):
                prepared = _prepare_packed_adam(trainer, inner, state_dict)
                remap = (
                    inner.__dict__.get("_unsloth_portable_groups")
                    if prepared is not state_dict
                    else None
                )
                state_dict = prepared
                if _adam_backend_switch(inner, state_dict):
                    migrate = inner.__dict__.get("_unsloth_migrate_legacy_state")
                    if migrate is not None:
                        state_dict = migrate(state_dict)
                    state_dict = dict(
                        state_dict,
                        state = {k: v for k, v in state_dict["state"].items() if v},
                    )
                    result = _load_named(
                        trainer.model,
                        inner,
                        _named_from_positional(trainer.model, inner, state_dict),
                    )
                    if remap is not None:
                        # The named load saw regrouped state; the scheduler did not.
                        inner._unsloth_portable_groups = remap
                    return result
                from ..optimizers.cpu_offload_step import float_moments_of

                state = float_moments_of(
                    inner,
                    state_dict,
                    keep_4bit = isinstance(inner, AdamW4bit),
                    dense_8bit = not isinstance(inner, AdamW4bit) and not _is_bnb(inner),
                )
                state_dict = dict(state_dict, state = state)
                state_dict = _adapt_torchao_adam(inner, state_dict)
            result = (own or type(inner).load_state_dict.__get__(inner))(state_dict, *a, **k)
            _keep_adafactor_precision(inner, state_dict)
            return result

        scheduler = getattr(trainer, "lr_scheduler", None)
        scheduler_load = (
            scheduler.__dict__.get("load_state_dict") if scheduler is not None else None
        )

        def load_scheduler(state, *a, **k):
            state = remap_scheduler_state(trainer.optimizer, state)
            return (scheduler_load or type(scheduler).load_state_dict.__get__(scheduler))(
                state, *a, **k
            )

        if scheduler is not None:
            scheduler.load_state_dict = load_scheduler
        try:
            with _swap_load_state_dict(trainer.optimizer, load):
                return original(checkpoint, *args, **kwargs)
        finally:
            if scheduler is not None:
                if scheduler_load is None:
                    scheduler.__dict__.pop("load_state_dict", None)
                else:
                    scheduler.load_state_dict = scheduler_load

    prior_save = trainer.__dict__.get("_save_optimizer_and_scheduler")

    def _save_optimizer_and_scheduler(*args, **kwargs):
        save = prior_save or type(trainer)._save_optimizer_and_scheduler.__get__(trainer)
        inner = (
            _inner(trainer.optimizer) if getattr(trainer, "optimizer", None) is not None else None
        )
        register = getattr(inner, "register_state_dict_post_hook", None)
        if getattr(inner, "optimizer_name", None) != "ademamix" or register is None:
            return save(*args, **kwargs)
        from .fsdp2_bnb_optim import ademamix_layout_hook

        handle = register(ademamix_layout_hook)
        try:
            return save(*args, **kwargs)
        finally:
            handle.remove()

    trainer.__dict__["_load_optimizer_and_scheduler"] = _load_optimizer_and_scheduler
    if callable(getattr(type(trainer), "_save_optimizer_and_scheduler", None)):
        trainer.__dict__["_save_optimizer_and_scheduler"] = _save_optimizer_and_scheduler
        if prior_save is None:
            # Only adds the layout record: the async checkpoint writer still treats this trainer as unsharded.
            trainer.__dict__["_unsloth_layout_save"] = _save_optimizer_and_scheduler
    trainer.__dict__["_unsloth_portable_resume"] = True
    return True
