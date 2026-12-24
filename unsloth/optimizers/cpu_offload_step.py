# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP=1: AdamW of the large bfloat16 CUDA weights runs on the CPU during backward.

Weights of at least 4096 elements keep a pinned bfloat16 master and float32 moments on the host. Each gradient is stepped there
(zoo's stochastically rounded AdamW) once final, then the weight is copied back. Final gradients reach the host through
one pinned ring shared by every weight (UNSLOTH_CPU_OPTIMIZER_STEP_GRAD_RING=0: a pinned buffer per weight instead). Noise hashes (seed, step, weight
index, chunk), so a resumed run draws the same noise. Clipping: the global-norm estimate of optimizers/auto_fit.py.

Gradient accumulation (gradient_accumulation_steps > 1): every micro-batch's gradient of an owned weight is copied to
the host as soon as it is accumulated and added into a pinned accumulator (bfloat16, the rounding of standard GPU
accumulation; float32 on request), and the GPU gradient is freed. The last micro-batch steps from the accumulator, so the GPU never holds the
owned weights' gradients. It is engaged by UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD=1, or (unset) by the auto-fit
planner when keeping the gradients on the GPU until the last micro-batch is predicted not to fit; =0 never.

Moments (UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS): float32 when they fit in RAM, else 8-bit blockwise. 4bit falls back to
8-bit for weights whose size is not a whole number of its 128-element blocks."""

import collections
import math
import os
import queue
import re
import threading
import time
import types
import weakref

import torch

__all__ = [
    "cpu_optimizer_step_enabled",
    "ga_offload_mode",
    "ga_offload_enabled",
    "ga_accumulator_dtype",
    "cpu_step_threads",
    "cpu_step_fraction",
    "CpuStepEngine",
    "CpuStepHandle",
    "CpuOptimizerStep",
    "install_cpu_optimizer_step",
]

_ENV = "UNSLOTH_CPU_OPTIMIZER_STEP"
_ON = ("1", "true", "yes", "on")
_OFF = ("0", "false", "no", "off")
MIN_NUMEL = 4096
_MOMENTS = ("exp_avg", "exp_avg_sq")
_MARK = "_unsloth_updates_in_backward"
_DEFER = object()  # accumulated, stepped at optimizer.step() with the exact norm


def cpu_optimizer_step_enabled():
    return os.environ.get(_ENV, "0").strip().lower() in _ON


_GA_FLAG = "_unsloth_cpu_step_ga_offload"  # set on the trainer by the auto-fit planner


def ga_offload_mode():
    """UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD: 'on' (1), 'off' (0), or 'auto' (unset): offload only when the auto-fit
    planner predicts that keeping the micro-batch gradients on the GPU would not fit. Offloading frees the owned
    weights' gradients on the GPU but adds a host copy and add per micro-batch (slower where host memory is slow)."""
    value = os.environ.get(_ENV + "_GA_OFFLOAD", "").strip().lower()
    if value in _ON:
        return "on"
    if value in _OFF:
        return "off"
    return "auto"


def ga_offload_enabled(trainer = None):
    """Whether gradient accumulation copies each micro-batch's gradients to the host for this trainer."""
    mode = ga_offload_mode()
    if mode != "auto":
        return mode == "on"
    return bool(trainer is not None and getattr(trainer, "__dict__", {}).get(_GA_FLAG, False))


def _host_available():
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
        return int(host_memory_bytes()[1])
    except Exception:
        pass
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def ga_accumulator_dtype(numel = 0):
    """The host accumulator: bfloat16 (the rounding of standard accumulation on the GPU, bitwise in the same order),
    or float32 with UNSLOTH_CPU_OPTIMIZER_STEP_GA_DTYPE=float32 (rounded once, at the step; 4 more bytes of host RAM
    per weight and a slower add), unless float32 accumulators for numel elements would not leave 4 GiB of RAM."""
    value = os.environ.get(_ENV + "_GA_DTYPE", "").strip().lower()
    if value not in ("fp32", "float32"):
        return torch.bfloat16
    available = _host_available()
    if available is None:
        return torch.float32
    return torch.float32 if numel * 4 + (4 << 30) <= available else torch.bfloat16


def grad_ring_enabled():
    return os.environ.get(_ENV + "_GRAD_RING", "1").strip().lower() not in _OFF


def _ring_numel(
    sizes,
    stage_numel = None,
    at_most_total = False,
    sliced = False,
):
    """An eighth of the owned elements (at most 256M), at least two of the largest weight; _GA_STAGE_MB overrides.
    at_most_total: one region per weight is all a step uses (one or two owned weights would otherwise pin more).
    sliced: a bfloat16 accumulator streams a larger gradient through the ring in pieces, so a size asked for is kept
    as is instead of growing to the largest weight."""
    sizes = [int(n) for n in sizes] or [MIN_NUMEL]
    if stage_numel is None:
        stage_numel = _stage_numel()
    elif sliced:
        sliced = (
            False  # only the _GA_STAGE_MB budget is a cap; a caller's own size keeps the old floor
        )
    if stage_numel is None:
        stage_numel = max(2 * max(sizes), min(sum(sizes) // 8, 256 << 20))
        if at_most_total:
            stage_numel = min(stage_numel, sum(sizes))
    elif sliced:
        return max(1, int(stage_numel))
    return max(int(stage_numel), max(sizes))


def _stage_numel():
    value = os.environ.get(_ENV + "_GA_STAGE_MB", "").strip()
    if value.isascii() and value.isdigit() and int(value) > 0:
        return int(value) << 19  # bfloat16 elements
    return None


def _master_mode():
    value = os.environ.get(_ENV + "_MASTER", "").strip().lower()
    return "bf16_sr" if value in ("", "bf16_sr", "sr") else None


def _zoo_sr():
    try:
        from unsloth_zoo.cpu import stochastic_rounding as sr
    except Exception:
        return None
    if not all(
        hasattr(sr, name) for name in ("_step_bf16_weight", "_CHUNK", "_period", "_slice_size")
    ):
        return None
    return sr


Q8 = torch.uint8
Q4 = "4bit"
_Q4_KEYS = ("m_codes", "m_scale", "v_codes", "v_scale", "v_col")


def _moment_dtype(sr, numel = 0):
    """float32 moments if zoo's step takes them and RAM allows (12 bytes per element), else 8-bit blockwise.
    bf16 and 4-bit are opt-in: round-to-nearest bf16 moments freeze at beta2 = 0.999; 4-bit can damp like a smaller lr."""
    asked = os.environ.get(_ENV + "_MOMENTS", "").strip().lower()
    if asked in ("bfloat16", "bf16"):
        return torch.bfloat16
    if asked in ("4bit", "int4", "q4", "nf4"):
        return Q4
    if asked in ("8bit", "int8", "uint8", "q8"):
        return Q8
    if not getattr(sr, "FLOAT32_MOMENTS", False):
        return Q8
    if asked in ("float32", "fp32"):
        return torch.float32
    available = _host_available() if numel else None
    return torch.float32 if available is None or numel * 12 + (4 << 30) <= available else Q8


def moment_bytes(dtype):
    if dtype == Q4:
        from .adamw_4bit import BLOCK as Q4_BLOCK
        return 1.0 + 8.0 / Q4_BLOCK
    if dtype == Q8:
        from .cpu_adamw_lowmem import BLOCK
        return 2.0 + 8.0 / BLOCK
    return 2.0 * torch.empty((), dtype = dtype).element_size()


class _Q4(dict):
    """Both 4-bit moments of one weight: s.exp_avg and s.exp_avg_sq are this one object."""

    __slots__ = ()


def _q4_fits(shape):
    from .adamw_4bit import BLOCK as Q4_BLOCK
    return math.prod(shape) % Q4_BLOCK == 0


def _q4_columns(shape):
    from .adamw_4bit import BLOCK as Q4_BLOCK
    if os.environ.get("UNSLOTH_ADAMW_4BIT_COLUMNS", "1") == "0":
        return 0
    return shape[-1] if len(shape) >= 2 and shape[-1] % Q4_BLOCK == 0 else 0


def _slot_dtype(shape, dtype):
    return Q8 if dtype == Q4 and not _q4_fits(shape) else dtype


def _new_q4(shape):
    from .adamw_4bit import BLOCK as Q4_BLOCK

    n = math.prod(shape)
    st = _Q4(
        m_codes = _host_state((n // 2,), torch.uint8).fill_(0x77),  # NF4 code 7 is 0
        m_scale = _host_zeros((n // Q4_BLOCK,), torch.float32),
        v_codes = _host_zeros((n // 2,), torch.uint8),
        v_scale = _host_zeros((n // Q4_BLOCK,), torch.float32),
    )
    columns = _q4_columns(shape)
    if columns:
        st["v_col"] = _host_zeros((columns,), torch.float32)
    return st


def _new_moments(shape, dtype):
    dtype = _slot_dtype(shape, dtype)
    if dtype == Q4:
        st = _new_q4(shape)
        return st, st
    return _new_moment(shape, dtype), _new_moment(shape, dtype)


def _new_moment(shape, dtype):
    if dtype == Q8:
        from .cpu_adamw_lowmem import BLOCK
        numel = math.prod(shape)
        return (
            _host_zeros((numel,), torch.uint8),
            _host_zeros((-(-numel // BLOCK),), torch.float32),
        )
    return _host_zeros(shape, dtype)


def _moment_dtype_of(moment):
    if isinstance(moment, _Q4):
        return Q4
    return Q8 if isinstance(moment, tuple) else moment.dtype


def _moment_tensors(moment):
    if isinstance(moment, _Q4):
        return tuple(moment.values())
    return moment if isinstance(moment, tuple) else (moment,)


def _zero_moment(moment):
    for t in _moment_tensors(moment):
        t.zero_()
    if isinstance(moment, _Q4):
        moment["m_codes"].fill_(0x77)


def _q4_dense(entry, numel, eps):
    """Flat float32 moments of 4-bit codes: m is coded relative to sqrt(v) + eps, so eps must be the optimizer's."""
    from .adamw_4bit import _dequantize_4bit, _table

    raw = {
        k: entry[k].detach().to("cpu").reshape(-1)
        for k in _Q4_KEYS
        if torch.is_tensor(entry.get(k))
    }
    raw["m_codes"], raw["v_codes"] = (_q8_codes(raw[k]) for k in ("m_codes", "v_codes"))
    for k in ("m_scale", "v_scale", "v_col"):
        if k in raw:
            raw[k] = raw[k].float()
    return _dequantize_4bit(raw, numel, _table(), eps)


def _is_q4_entry(entry):
    return (
        isinstance(entry, dict)
        and torch.is_tensor(entry.get("m_codes"))
        and torch.is_tensor(entry.get("v_codes"))
    )


def _q8_absmax(absmax, numel = None):
    """float32 absmax per 256 of a saved 8-bit moment (torch's load may have cast it to the weight dtype)."""
    return absmax.detach().to("cpu").reshape(-1).float()


def _q8_codes(codes):
    codes = codes.detach().to("cpu").reshape(-1)
    return codes.round().to(torch.uint8) if codes.is_floating_point() else codes.to(torch.uint8)


def _q8_values(codes, absmax, signed):
    from .cpu_adamw_lowmem import q8_dequantize
    codes = _q8_codes(codes)
    return q8_dequantize(codes, _q8_absmax(absmax, codes.numel()), signed)


def float_moments(
    entry,
    shape = None,
    eps = 1e-8,
):
    """float32 moments of 8-bit / 4-bit state, for loaders other than the CPU step (torch's load would cast the codes)."""
    if _is_q4_entry(entry):
        n = entry["m_codes"].numel() * 2
        out = {k: v for k, v in entry.items() if k not in _Q4_KEYS}
        m, v = _q4_dense(entry, n, eps)
        if shape is not None and math.prod(shape) == n:
            m, v = m.view(shape), v.view(shape)
        out["exp_avg"], out["exp_avg_sq"] = m, v
        return out
    if not isinstance(entry, dict) or not any(k + "_absmax" in entry for k in _MOMENTS):
        return entry
    out = {k: v for k, v in entry.items() if k not in tuple(m + "_absmax" for m in _MOMENTS)}
    for key in _MOMENTS:
        codes, absmax = entry.get(key), entry.get(key + "_absmax")
        if torch.is_tensor(codes) and torch.is_tensor(absmax):
            out[key] = _q8_values(codes.detach(), absmax.detach(), key == "exp_avg").view(
                codes.shape
            )
    return out


def _adam_eps(group):
    """The eps packed Adam moments were made with. Adafactor's is a pair, and it has no such moments."""
    eps = group.get("eps", 1e-8)
    return 1e-8 if eps is None or isinstance(eps, (tuple, list)) else float(eps)


def _optimizer_eps(optimizer, p):
    return _adam_eps(
        next((g for g in optimizer.param_groups if any(q is p for q in g["params"])), {})
    )


def float_moments_of(
    optimizer,
    state_dict,
    state = None,
    keep_4bit = False,
    dense_8bit = False,
):
    meta = {
        key: (tuple(p.shape), _adam_eps(saved))
        for live, saved in zip(optimizer.param_groups, state_dict.get("param_groups") or [])
        for p, key in zip(live["params"], saved.get("params", []))
    }
    state = state_dict["state"] if state is None else state
    # keep_4bit: AdamW4bit loads its packed codes itself (dense moments would take ~8 bytes per element)
    # dense_8bit: blockwise 8-bit state (AdamW4bit's embeddings) for a torch Adam, which reads exp_avg only
    return {
        i: _q8_blockwise_dense(v, meta.get(i, (None,))[0])
        if dense_8bit and _is_q8_blockwise_entry(v)
        else v
        if keep_4bit and _is_q4_entry(v)
        else float_moments(v, *meta.get(i, (None, 1e-8)))
        for i, v in state.items()
    }


_BNB_WRAPPED = "__bnb_optimizer_quant_state__"  # Optimizer8bit._FSDP_WRAPPED_QUANT_STATE_KEY
_BNB_MOMENTS = {"state1": "exp_avg", "state2": "exp_avg_sq"}


def _from_other_adam(entry):
    if not isinstance(entry, dict):
        return entry
    from ..models.portable_resume import _dense

    if isinstance(entry.get(_BNB_WRAPPED), dict):
        entry = {**{k: v for k, v in entry.items() if k != _BNB_WRAPPED}, **entry[_BNB_WRAPPED]}
    if _BNB_MOMENTS.keys() <= entry.keys() and not _is_q8_blockwise_entry(entry):
        entry = {_BNB_MOMENTS.get(k, k): v for k, v in entry.items()}
    out = {
        k: _dense(v) if k in _MOMENTS and type(v) is not torch.Tensor else v
        for k, v in entry.items()
    }
    if isinstance(out.get("step"), int):  # bitsandbytes; torch's foreach step needs a tensor
        out["step"] = torch.tensor(float(out["step"]), dtype = torch.float32)
    return out


_Q8_BLOCKWISE_KEYS = ("state1", "state2", "absmax1", "absmax2", "qmap1", "qmap2")


def _is_q8_blockwise_entry(entry):
    return (
        isinstance(entry, dict)
        and all(torch.is_tensor(entry.get(k)) for k in _Q8_BLOCKWISE_KEYS)
        and entry["state1"].dtype == torch.uint8
    )


def _q8_blockwise_dense(entry, shape = None):
    from ..models.fsdp2_bnb_optim import _dequantize

    out = {k: v for k, v in entry.items() if k not in _Q8_BLOCKWISE_KEYS}
    for key, name in (("state1", "exp_avg"), ("state2", "exp_avg_sq")):
        value = _dequantize(entry, key, entry[key].device)
        out[name] = (
            value.view(shape) if shape is not None and math.prod(shape) == value.numel() else value
        )
    return out


def _load_q8_blockwise(s, entry, shape):
    from ..models.fsdp2_bnb_optim import _BLOCKSIZE
    from .cpu_adamw_lowmem import _TILE, BLOCK, q8_quantize

    if BLOCK != _BLOCKSIZE or _TILE % BLOCK:
        return False
    n = math.prod(shape)
    blocks = -(-n // BLOCK)
    for i in ("1", "2"):
        codes, absmax = entry["state" + i], entry["absmax" + i]
        if codes.numel() != n or absmax.dim() != 1 or absmax.numel() != blocks:
            return False
    for i, key in (("1", "exp_avg"), ("2", "exp_avg_sq")):
        moment = getattr(s, key)
        codes = entry["state" + i].detach().reshape(-1)
        absmax = entry["absmax" + i].detach().to("cpu", torch.float32).reshape(-1)
        code = entry["qmap" + i].detach().to("cpu", torch.float32)
        flat = None if isinstance(moment, tuple) else moment.view(-1)
        for start in range(0, n, _TILE):
            end = min(n, start + _TILE)
            b0, b1 = start // BLOCK, -(-end // BLOCK)
            scale = absmax[b0:b1].repeat_interleave(BLOCK)[: end - start]
            values = torch.mul(code[codes[start:end].to("cpu").long()], scale)
            if flat is not None:
                flat[start:end].copy_(values)
            else:
                q8_quantize(values, moment[0][start:end], moment[1][b0:b1], key == "exp_avg")
    return True


def _load_moment(moment, key, state, shape):
    from .cpu_adamw_lowmem import q8_dequantize, q8_quantize

    value = state.get(key)
    if not torch.is_tensor(value):
        return
    signed = key == "exp_avg"
    absmax = state.get(key + "_absmax")
    if torch.is_tensor(absmax):
        codes = _q8_codes(value)
        absmax = _q8_absmax(absmax, codes.numel())
        if isinstance(moment, tuple):
            moment[0].copy_(codes)
            moment[1].copy_(absmax)
            return
    value = value.detach().to("cpu").reshape(-1)
    if not isinstance(moment, tuple) and not torch.is_tensor(absmax):
        moment.copy_(value.reshape(shape))
        return
    # Format change in step-sized tiles: whole-weight float32 scratch would defeat the low-RAM fallback.
    from .cpu_adamw_lowmem import _TILE, BLOCK

    flat = None if isinstance(moment, tuple) else moment.view(-1)
    for start in range(0, value.numel(), _TILE):
        end = min(value.numel(), start + _TILE)
        b0, b1 = start // BLOCK, -(-end // BLOCK)
        if flat is not None:
            flat[start:end].copy_(q8_dequantize(codes[start:end], absmax[b0:b1], signed))
        else:
            q8_quantize(value[start:end].float(), moment[0][start:end], moment[1][b0:b1], signed)


class _Q8Ranges:
    """float32 reads of a saved 8-bit moment, decoded per range: the 4-bit encoder never gets a whole float32 moment."""

    __slots__ = ("codes", "absmax", "signed", "device")

    def __init__(self, codes, absmax, signed):
        self.codes, self.absmax = codes.detach().reshape(-1), absmax.detach().reshape(-1)
        self.signed, self.device = signed, torch.device("cpu")

    def numel(self):
        return self.codes.numel()

    def reshape(self, *shape):
        return self

    def detach(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def __getitem__(self, index):
        from .cpu_adamw_lowmem import BLOCK, _map

        start, stop = index.start, index.stop
        first = start // BLOCK  # a column-aligned range can start inside a 256 block
        codes = _q8_codes(self.codes[first * BLOCK : stop])
        absmax = _q8_absmax(self.absmax[first : -(-stop // BLOCK)])
        out = _map(self.signed)[0].index_select(0, codes.int())
        full = out.numel() // BLOCK * BLOCK
        if full:
            out[:full].view(-1, BLOCK).mul_(absmax[: full // BLOCK, None])
        if out.numel() > full:
            out[full:].mul_(absmax[full // BLOCK])
        return out[start - first * BLOCK :]


def _q8_ranges(state, n):
    from .adamw_4bit import _CHUNK_ROWS_ELEMS
    from .cpu_adamw_lowmem import BLOCK

    # One encoder chunk: the dense decode is no larger and decodes v once, not twice.
    if n <= _CHUNK_ROWS_ELEMS:
        return None
    out = []
    for key in _MOMENTS:
        codes, absmax = state.get(key), state.get(key + "_absmax")
        if not (torch.is_tensor(codes) and torch.is_tensor(absmax)):
            return None
        if codes.numel() != n or absmax.numel() != -(-n // BLOCK):
            return None
        out.append(_Q8Ranges(codes, absmax, key == "exp_avg"))
    return out


def _load_q4(st, state, shape, eps):
    n = math.prod(shape)
    if _is_q4_entry(state) and state["m_codes"].numel() * 2 == n:
        same = ("v_col" in st) == torch.is_tensor(state.get("v_col"))
        if same:
            for key, t in st.items():
                value = state[key].detach().to("cpu").reshape(-1)
                t.copy_(_q8_codes(value) if t.dtype == torch.uint8 else value.float())
            return
    if _is_q4_entry(state):
        m, v = _q4_dense(state, n, eps)
    elif (ranges := _q8_ranges(state, n)) is not None:
        m, v = ranges
    else:
        dense = float_moments(state)
        m, v = dense.get("exp_avg"), dense.get("exp_avg_sq")
        if not torch.is_tensor(m) or not torch.is_tensor(v):
            return
    from .adamw_4bit import _quantize_4bit, _table

    # eps 0 would divide 0 by 0 where v is 0 (a weight never stepped), a NaN scale for its whole block
    _quantize_4bit(m.detach().to("cpu"), v.detach().to("cpu"), st, _table(), eps, 0)


def _native():
    try:
        from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available, native_sr_step
    except Exception:
        return None
    return native_sr_step if native_sr_available() else None


class _ZooWeight:
    __slots__ = ("_weight", "grad")

    def __init__(self, weight, grad):
        self._weight, self.grad = weight, grad

    def detach(self):
        return self._weight


class _ZooOptimizer:
    def __init__(self):
        self.state = {}
        self.grad_scale = None


def _thread_override():
    value = os.environ.get(_ENV + "_THREADS", "").strip()
    if not (value.isascii() and value.isdigit()):
        return None
    return int(value) or None


def cpu_step_fraction():
    """Share in (0, 1] of the eligible elements stepped on the CPU; the first weights (last to get gradients) stay on
    the GPU optimizer, shortening a CPU step that trails backward at the cost of their moments in VRAM."""
    value = os.environ.get(_ENV + "_FRACTION", "").strip()
    if not value:
        return 1.0
    try:
        fraction = float(value)
    except ValueError:
        fraction = float("nan")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"Unsloth: {_ENV}_FRACTION must be in (0, 1], not {value!r}.")
    return fraction


def _keep_fraction(owned, fraction):
    if fraction >= 1.0 or not owned:
        return owned
    budget = round((1.0 - fraction) * sum(p.numel() for p, _ in owned))  # 1 - 0.8 is 0.19999...
    kept, used, on_gpu = [], 0, True
    for p, group in owned:
        on_gpu = on_gpu and used + p.numel() <= budget
        if on_gpu:
            used += p.numel()
        else:
            kept.append((p, group))
    return kept


def cpu_step_threads():
    override = _thread_override()
    if override is not None:
        return override
    try:
        logical = len(os.sched_getaffinity(0))
    except Exception:
        logical = os.cpu_count() or 1
    per_core = 1
    try:
        import psutil
        cores, threads = psutil.cpu_count(logical = False), psutil.cpu_count()
        if cores and threads and threads >= cores:
            per_core = max(1, round(threads / cores))
    except Exception:
        pass
    return max(1, logical // per_core - 1)


def _float(x):
    return float(x.item()) if torch.is_tensor(x) else float(x)


def _host_number(x):
    """x as a float when reading it costs no device sync (a number or a 1-element CPU tensor), else None."""
    if torch.is_tensor(x):
        if x.device.type != "cpu" or x.numel() != 1:
            return None
        return float(x.item())
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def adam_kind(optimizer, group):
    """'adamw' (decoupled or no decay), 'adam' (L2 decay), or None for anything else (e.g. a subclass, amsgrad)."""
    if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW):
        return None
    if (
        group.get("amsgrad")
        or group.get("maximize")
        or group.get("differentiable")
        or group.get("capturable")
    ):
        return None
    betas = group.get("betas", (0.9, 0.999))
    try:
        if len(betas) != 2:
            return None
    except TypeError:
        return None
    values = [group.get("lr"), group.get("eps", 1e-8), group.get("weight_decay", 0) or 0, *betas]
    if any(_host_number(v) is None for v in values):
        return None
    decoupled = group.get("decoupled_weight_decay", None)
    if decoupled is None:  # torch < 2.7: the class decides
        decoupled = isinstance(optimizer, torch.optim.AdamW)
    if decoupled or _float(group.get("weight_decay", 0) or 0) == 0:
        return "adamw"
    return "adam"


def hyperparameters(optimizer, group):
    kind = adam_kind(optimizer, group)
    beta1, beta2 = group.get("betas", (0.9, 0.999))
    return dict(
        kind = kind,
        lr = _float(group["lr"]),
        beta1 = _float(beta1),
        beta2 = _float(beta2),
        eps = _float(group.get("eps", 1e-8)),
        weight_decay = _float(group.get("weight_decay", 0) or 0),
    )


_EXACT_PINNED_ASKED = False


def _request_exact_pinned():
    # Torch rounds pinned blocks up to a power of two unless Zoo's exact blocks are on; request before the first pin.
    global _EXACT_PINNED_ASKED
    if _EXACT_PINNED_ASKED:
        return
    _EXACT_PINNED_ASKED = True
    try:
        from unsloth_zoo.gradient_checkpointing import _maybe_enable_exact_pinned
        _maybe_enable_exact_pinned()
    except Exception:
        pass


def _pinned(shape, dtype):
    if (
        torch.cuda.is_available()
    ):  # pinning without a CUDA runtime can crash (macOS), and buys nothing
        _request_exact_pinned()
        try:
            return torch.empty(shape, dtype = dtype, device = "cpu", pin_memory = True)
        except RuntimeError:
            pass
    return torch.empty(shape, dtype = dtype, device = "cpu")


def _pin_state():
    return os.environ.get(_ENV + "_PIN_STATE", "0").strip().lower() in _ON


def _host_state(shape, dtype):
    # Never crosses PCIe; pinning would only lock it and round it up to a power of two in torch's host cache.
    if _pin_state():
        return _pinned(shape, dtype)
    return torch.empty(shape, dtype = dtype, device = "cpu")


def _host_zeros(shape, dtype):
    return _host_state(shape, dtype).zero_()


class _Ring:
    """A pinned bfloat16 arena handed out first in, first out: the micro-batch gradients on their way to the host.
    take() blocks until enough of the oldest regions were given back; a region given back early (an error before its
    job was queued) is reclaimed once every older one is."""

    def __init__(self, numel):
        self.size = max(1, int(numel))
        self.buffer = _pinned((self.size,), torch.bfloat16)
        self.live = collections.deque()
        self.cond = threading.Condition()

    def _place(self, n):
        if not self.live:
            return 0 if n <= self.size else None
        oldest, (newest, length, _) = self.live[0][0], self.live[-1]
        end = newest + length
        if newest >= oldest:  # not wrapped: free after the newest and before the oldest
            if end + n <= self.size:
                return end
            return 0 if n <= oldest else None
        return end if end + n <= oldest else None

    def take(self, n):
        with self.cond:
            if n > self.size:
                while self.live:
                    self.cond.wait()
                self.size = n
                self.buffer = _pinned((n,), torch.bfloat16)
            while (start := self._place(n)) is None:
                self.cond.wait()
            self.live.append([start, n, False])
        return start, self.buffer.narrow(0, start, n)

    def give(self, start):
        with self.cond:
            for region in self.live:
                if region[0] == start and not region[2]:
                    region[2] = True
                    break
            while self.live and self.live[0][2]:
                self.live.popleft()
            self.cond.notify_all()


class _Slot:
    __slots__ = (
        "param",
        "master",
        "grad",
        "acc",
        "acc_n",
        "acc_final",
        "exp_avg",
        "exp_avg_sq",
        "step",
        "coef",
        "h2d_done",
        "busy",
        "index",
        "version",
        "acc_bad",
    )


class CpuStepHandle:
    def __init__(self, engine, slots):
        self.engine, self.slots = engine, slots

    def wait(self):
        self.engine._wait(self.slots)

    def wait_into_gpu(self, stream = None):
        self.wait()
        events = [s.h2d_done for s in self.slots if s.h2d_done is not None]
        if not events:
            return
        stream = stream if stream is not None else torch.cuda.current_stream(self.engine.device)
        for event in events:
            stream.wait_event(event)


class CpuStepEngine:
    """Host-side stochastically rounded AdamW for bfloat16 CUDA weights, with one worker thread.
    step_async() takes final gradients; a weight is not handed in again until its previous step finished."""

    def __init__(
        self,
        device = None,
        threads = None,
        seed = 3407,
    ):
        self._zoo = _zoo_sr()
        if self._zoo is None:
            raise RuntimeError(
                "Unsloth: the CPU optimizer step needs unsloth_zoo's CPU stochastic rounding step."
            )
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        override = int(threads) if threads else _thread_override()
        self.threads = override or cpu_step_threads()
        self._tune = override is None
        self.thread_rates = {}
        self._trials = self._trial_counts() if self._tune else []
        self._trial, self._window, self._seen, self._elements, self._busy = -1, None, 0, 0, 0.0
        self.master_mode = "bf16_sr"
        self.moment_dtype = _moment_dtype(self._zoo)
        self.seed = 3407 if seed is None else int(seed)
        self._zoo_shim = _ZooOptimizer()
        self.sr_native_updates = 0
        self.sr_eager_updates = 0
        self.lowmem_updates = 0
        self.master_resyncs = 0
        self.acc_dtype = None  # set by enable_accumulation()
        self._ring = None
        self._grad_ring = None  # set by enable_grad_ring()
        self.acc_adds = 0
        self.acc_steps = 0
        self.acc_seconds = 0.0
        self.acc_direct = 0  # first micro-batch copied straight into a bfloat16 accumulator
        self.stage_wait_seconds = 0.0  # training thread blocked on a full staging ring
        self.d2h_wait_seconds = 0.0  # worker waiting for a micro-batch copy to land
        self.slots = {}
        self.d2h = torch.cuda.Stream(self.device)
        self.h2d = torch.cuda.Stream(self.device)
        self._queue = queue.Queue()
        self._cond = threading.Condition()
        self._error = None
        self.updates = 0
        self.cpu_seconds = 0.0
        # Weak reference between jobs: an unused engine gets collected, and its finalizer stops the worker.
        self._thread = threading.Thread(
            target = CpuStepEngine._worker,
            args = (weakref.ref(self), self._queue),
            name = "unsloth-cpu-adamw",
            daemon = True,
        )
        self._thread.start()
        self._finalizer = weakref.finalize(self, self._queue.put, None)

    def slot(
        self,
        p,
        state = None,
        eps = 1e-8,
    ):
        s = self.slots.get(id(p))
        if s is not None and s.param() is p:
            return s
        if p.dtype != torch.bfloat16 or not p.is_contiguous():
            raise ValueError(
                f"Unsloth: the CPU optimizer step takes contiguous bfloat16 weights, not {p.dtype}."
            )
        s = _Slot()
        s.param = weakref.ref(p)
        s.master = _pinned(p.shape, p.dtype)
        s.master.copy_(p.detach())
        # Only a bfloat16 accumulator or the no-ring path reads s.grad: pinning one to drop it leaks host cache.
        s.grad = _pinned(p.shape, p.dtype) if self._own_grad_buffer() else None
        s.exp_avg, s.exp_avg_sq = _new_moments(p.shape, self.moment_dtype)
        s.step = torch.zeros((), dtype = torch.float32, device = "cpu")
        s.coef = _pinned((1,), torch.float32)
        s.h2d_done = None
        s.busy = 0
        s.acc, s.acc_n, s.acc_final, s.acc_bad = None, 0, False, False
        if self.acc_dtype is not None:
            self._accumulator(s)
        s.version = p._version
        # zoo's noise key: slots are made in the optimizer's parameter order, so a resume draws alike.
        s.index = len(self.slots)
        if state:
            self.load_state(s, state, eps)
        self.slots[id(p)] = s
        return s

    def _own_grad_buffer(self):
        if self.acc_dtype is not None:
            return self.acc_dtype == torch.bfloat16
        # getattr: engines built without __init__ (tests) have no attribute.
        return getattr(self, "_grad_ring", None) is None

    def _accumulator(self, s):
        if self.acc_dtype == torch.bfloat16:
            if s.grad is None:
                s.grad = _pinned(s.master.shape, s.master.dtype)
            s.acc = s.grad  # the step reads it as is
        else:
            s.acc = _host_state(s.master.shape, torch.float32)
            s.grad = None  # rounded into a staging region for the step instead

    def enable_accumulation(
        self,
        dtype = torch.float32,
        stage_numel = None,
        sizes = None,
    ):
        """Micro-batch gradients go through accumulate_async() into a host accumulator per weight. sizes: element
        counts of slots made later (default: existing slots)."""
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Unsloth: the gradient accumulator is float32 or bfloat16.")
        self._wait()
        self.acc_dtype = dtype
        self._grad_ring = None
        for s in self.slots.values():
            self._accumulator(s)
        if sizes is None:
            sizes = [s.master.numel() for s in self.slots.values()]
        self._ring = _Ring(_ring_numel(sizes, stage_numel, sliced = dtype == torch.bfloat16))

    def enable_grad_ring(
        self,
        stage_numel = None,
        sizes = None,
    ):
        """step_async() stages final gradients in one shared pinned ring instead of a pinned buffer per weight."""
        if self.acc_dtype is not None:
            return
        self._wait()
        if sizes is None:
            sizes = [s.master.numel() for s in self.slots.values()]
        self._grad_ring = _Ring(_ring_numel(sizes, stage_numel, at_most_total = True))
        for s in self.slots.values():
            s.grad = None

    def accumulated(self):
        return [s for s in self.slots.values() if s.acc_n > 0]

    def _fence(self, s):
        """Wait for the previous copy back, which still reads the master."""
        if s.h2d_done is not None:
            s.h2d_done.synchronize()

    def reset_accumulation(self):
        """Drop what was accumulated (an abandoned step)."""
        self._wait()
        for s in self.slots.values():
            s.acc_n, s.acc_final, s.acc_bad = 0, False, False

    def reset_state(self, s):
        self._wait([s])
        _zero_moment(s.exp_avg)
        _zero_moment(s.exp_avg_sq)
        s.step.zero_()

    def load_state(
        self,
        s,
        state,
        eps = 1e-8,
    ):
        self._wait([s])
        # torch's own load_state_dict casts moments to the weight dtype: loading upcasts them to float32 again.
        shape = s.master.shape
        if _moment_dtype_of(s.exp_avg) != _slot_dtype(shape, self.moment_dtype):
            s.exp_avg, s.exp_avg_sq = _new_moments(shape, self.moment_dtype)
        if _is_q8_blockwise_entry(state):
            if not isinstance(s.exp_avg, _Q4) and _load_q8_blockwise(s, state, shape):
                step = state.get("step")
                if step is not None:
                    s.step.fill_(_float(step))
                return
            state = _q8_blockwise_dense(state, shape)
        if isinstance(s.exp_avg, _Q4):
            _load_q4(s.exp_avg, state, shape, eps)
        else:
            if _is_q4_entry(state):
                state = float_moments(state, shape, eps)
            for key in _MOMENTS:
                _load_moment(getattr(s, key), key, state, shape)
        step = state.get("step")
        if step is not None:
            s.step.fill_(_float(step))

    def state_of(self, s):
        """Live moments, like torch's state_dict (no second copy); _STATE_COPY=1 returns copies."""
        copy = os.environ.get(_ENV + "_STATE_COPY", "0").strip().lower() in _ON
        out = {"step": s.step.clone()}
        if isinstance(s.exp_avg, _Q4):
            for key, t in s.exp_avg.items():
                out[key] = t.clone() if copy else t
            return out
        for key in _MOMENTS:
            moment = getattr(s, key)
            if isinstance(moment, tuple):
                codes, absmax = moment
                out[key] = (codes.clone() if copy else codes).view(s.master.shape)
                out[key + "_absmax"] = absmax.clone() if copy else absmax
            else:
                out[key] = moment.clone() if copy else moment
        return out

    def detach_state(self, s, state):
        """Copy moments aliasing s's own (its state_dict loaded back), which reset_state would zero first."""
        own = set()
        for key in _MOMENTS:
            moment = getattr(s, key, None)
            for t in _moment_tensors(moment) if moment is not None else ():
                if torch.is_tensor(t):
                    own.add(t.untyped_storage().data_ptr())
        out = dict(state)
        for key in _MOMENTS + tuple(k + "_absmax" for k in _MOMENTS) + _Q4_KEYS:
            value = out.get(key)
            if torch.is_tensor(value) and value.untyped_storage().data_ptr() in own:
                out[key] = value.clone()
        return out

    def resync_master(self, p):
        s = self.slots.get(id(p))
        if s is not None:
            self._wait([s])
            self._fence(s)
            s.master.copy_(p.detach())
            s.version = p._version

    def step_async(
        self,
        params,
        grads,
        hparams,
        coef = None,
    ):
        params, grads = list(params), list(grads)
        if len(params) != len(grads):
            raise ValueError("Unsloth: step_async needs one gradient per weight.")
        # A weight seen for the first time copies its master here, on the current stream (blocking).
        slots = [self.slot(p) for p in params]
        if any(s.busy for s in slots):
            raise RuntimeError(
                "Unsloth: a weight was handed to the CPU optimizer step twice in one step."
            )
        grads = [g.detach() for g in grads]
        grads = [g if g.dtype == torch.bfloat16 else g.to(torch.bfloat16) for g in grads]
        grads = [g if g.is_contiguous() else g.contiguous() for g in grads]
        if isinstance(hparams, dict):
            hparams = [hparams] * len(slots)
        if getattr(self, "_grad_ring", None) is not None and self.acc_dtype is None:
            return self._step_async_ring(slots, params, grads, list(hparams), coef)
        stale = [(s, p) for s, p in zip(slots, params) if p._version != s.version]
        for s, _ in stale:
            self._fence(s)
        compute = torch.cuda.current_stream(self.device)
        ready = torch.cuda.Event()
        ready.record(compute)
        self.d2h.wait_event(ready)
        with torch.cuda.stream(self.d2h):
            for (
                s,
                p,
            ) in stale:  # written on the GPU since the last copy back (a model checkpoint load)
                s.master.copy_(p.detach(), non_blocking = True)
                p.record_stream(self.d2h)
                s.version = p._version
                self.master_resyncs += 1
            for s, g in zip(slots, grads):
                s.grad.copy_(g, non_blocking = True)
                g.record_stream(self.d2h)
                if coef is not None:
                    s.coef.copy_(coef.detach().reshape(1), non_blocking = True)
        if coef is not None:
            # Dropped by the caller after this call: keep its memory until the copy ran.
            coef.record_stream(self.d2h)
        copied = torch.cuda.Event()
        copied.record(self.d2h)
        with self._cond:
            for s in slots:
                s.busy += 1
        self._queue.put((slots, list(hparams), copied, ready, coef is not None))
        return CpuStepHandle(self, slots)

    def _step_async_ring(self, slots, params, grads, hparams, coef):
        """One job per weight, queued before the next take(), so the worker always frees what take() waits for."""
        ring = self._grad_ring
        compute = torch.cuda.current_stream(self.device)
        ready = torch.cuda.Event()
        ready.record(compute)
        self.d2h.wait_event(ready)
        for s, p, g, hp in zip(slots, params, grads, hparams):
            n = s.master.numel()
            began = time.perf_counter()
            start, region = ring.take(n)
            self.stage_wait_seconds += time.perf_counter() - began
            try:
                staged = region.view(s.master.shape)
                with torch.cuda.stream(self.d2h):
                    self._stale_master(s, p)
                    staged.copy_(g, non_blocking = True)
                    g.record_stream(self.d2h)
                    if coef is not None:
                        s.coef.copy_(coef.detach().reshape(1), non_blocking = True)
                copied = torch.cuda.Event()
                copied.record(self.d2h)
                with self._cond:
                    s.busy += 1
            except BaseException:
                ring.give(start)
                raise
            self._queue.put(([s], [hp], copied, ready, coef is not None, [(staged, start)]))
        if coef is not None:
            coef.record_stream(self.d2h)  # dropped by the caller after this call
        return CpuStepHandle(self, slots)

    def _stale_master(self, s, p):
        """A weight written on the GPU since the last copy back (a model checkpoint load) refreshes its master on d2h."""
        if p._version == s.version:
            return False
        self._fence(s)
        s.master.copy_(p.detach(), non_blocking = True)
        p.record_stream(self.d2h)
        s.version = p._version
        self.master_resyncs += 1
        return True

    def accumulate_async(
        self,
        p,
        grad,
        final = False,
        hparams = None,
        policy = None,
        key = None,
    ):
        """Copy one micro-batch's gradient of p to the host and add it into p's accumulator (in order). final: the
        last micro-batch, after which the worker steps, with the clip coefficient policy(key, squared norm) gives
        (None: unclipped, _DEFER: keep it for step_accumulated_async)."""
        if self._ring is None:
            raise RuntimeError("Unsloth: accumulate_async needs enable_accumulation() first.")
        s = self.slot(p)
        grad = grad.detach()
        grad = grad if grad.dtype == torch.bfloat16 else grad.to(torch.bfloat16)
        grad = grad if grad.is_contiguous() else grad.contiguous()
        n = s.master.numel()
        with self._cond:
            direct = (
                s.acc is s.grad and s.acc_n == 0 and not s.busy
            )  # bfloat16, first micro-batch, slot idle
        if not direct and s.acc is s.grad and n > self._ring.size:
            return self._accumulate_sliced(s, p, grad, final, hparams, policy, key)
        if direct:
            start, staged = None, s.acc
        else:
            began = time.perf_counter()
            start, staged = self._ring.take(n)
            self.stage_wait_seconds += time.perf_counter() - began
        try:
            compute = torch.cuda.current_stream(self.device)
            ready = torch.cuda.Event()
            ready.record(compute)
            self.d2h.wait_event(ready)
            with torch.cuda.stream(self.d2h):
                if final:
                    self._stale_master(s, p)
                staged.view(s.master.shape).copy_(grad, non_blocking = True)
                grad.record_stream(self.d2h)
            copied = torch.cuda.Event()
            copied.record(self.d2h)
            with self._cond:
                s.busy += 1
        except BaseException:
            if start is not None:
                self._ring.give(start)
            raise
        self._queue.put(("acc", s, start, n, bool(final), hparams, policy, key, copied, ready))

    def _accumulate_sliced(self, s, p, grad, final, hparams, policy, key):
        """A bfloat16 accumulator's gradient larger than the staging ring: pieces of half the ring (one copies while the
        worker adds the other), each queued before the next take(); only the last one counts the micro-batch."""
        n = s.master.numel()
        piece = max(1, self._ring.size // 2)
        flat = grad.view(-1)
        queued = False
        compute = torch.cuda.current_stream(self.device)
        ready = torch.cuda.Event()
        ready.record(compute)
        self.d2h.wait_event(ready)
        grad.record_stream(self.d2h)  # kept until every piece was copied
        try:
            for offset in range(0, n, piece):
                length = min(piece, n - offset)
                last = offset + length == n
                began = time.perf_counter()
                start, staged = self._ring.take(length)
                self.stage_wait_seconds += time.perf_counter() - began
                try:
                    with torch.cuda.stream(self.d2h):
                        if final and last:
                            self._stale_master(s, p)
                        staged.copy_(flat.narrow(0, offset, length), non_blocking = True)
                    copied = torch.cuda.Event()
                    copied.record(self.d2h)
                    with self._cond:
                        s.busy += 1
                except BaseException:
                    self._ring.give(start)
                    raise
                queued = True
                item = (
                    start,
                    offset,
                    length,
                    last,
                    bool(final),
                    hparams,
                    policy,
                    key,
                    copied,
                    ready,
                )
                self._queue.put(("acc_part", s) + item)
        except BaseException:
            if queued:  # a micro-batch only partly added: the worker drops the accumulation after those pieces
                with self._cond:
                    s.busy += 1
                self._queue.put(("acc_abort", s))
            raise

    def step_accumulated_async(
        self,
        p,
        hparams,
        coef = None,
    ):
        """Step p from its accumulator (accumulate_async with _DEFER, or micro-batches without a final one)."""
        s = self.slot(p)
        if s.acc_n == 0:
            return False
        start = None
        if s.acc is not s.grad:
            start, _ = self._ring.take(s.master.numel())
        try:
            compute = torch.cuda.current_stream(self.device)
            ready = torch.cuda.Event()
            ready.record(compute)
            self.d2h.wait_event(ready)
            with torch.cuda.stream(self.d2h):
                self._stale_master(s, p)
            copied = torch.cuda.Event()
            copied.record(self.d2h)
            with self._cond:
                s.busy += 1
        except BaseException:
            if start is not None:
                self._ring.give(start)
            raise
        self._queue.put(("acc_step", s, start, hparams, coef, copied, ready))
        return True

    def _process_acc(self, item):
        start = None
        s = item[1]
        try:
            if item[0] == "acc_abort":
                s.acc_n, s.acc_final, s.acc_bad = 0, False, False
                return
            if item[0] == "acc_part":
                _, s, start, offset, length, last, final, hp, policy, key, copied, ready = item
                self._process_part(
                    s, start, offset, length, last, final, hp, policy, key, copied, ready
                )
                return
            if item[0] == "acc":
                _, s, start, n, final, hp, policy, key, copied, ready = item
                began = time.perf_counter()
                copied.synchronize()
                self.d2h_wait_seconds += time.perf_counter() - began
                began = time.perf_counter()
                staged = None
                if start is None:  # copied straight into the accumulator
                    self.acc_direct += 1
                else:
                    staged = self._ring.buffer.narrow(0, start, n).view(s.master.shape)
                    with torch.no_grad():
                        if s.acc_n == 0:
                            s.acc.copy_(staged)
                        else:
                            s.acc.add_(staged)
                s.acc_n += 1
                self.acc_adds += 1
                self.acc_seconds += time.perf_counter() - began
                if not final:
                    return
                s.acc_final = True
                square = float(torch.linalg.vector_norm(s.acc, dtype = torch.float32)) ** 2
                coef = policy(key, square) if policy is not None else None
                if coef is _DEFER:
                    return
                self._step_accumulated(s, staged, hp, coef, ready)
            else:
                _, s, start, hp, coef, copied, ready = item
                copied.synchronize()
                scratch = None
                if start is not None:
                    scratch = self._ring.buffer.narrow(0, start, s.master.numel()).view(
                        s.master.shape
                    )
                self._step_accumulated(s, scratch, hp, coef, ready)
        except BaseException as exc:
            self._error = exc
        finally:
            try:
                if start is not None:
                    self._ring.give(start)
            finally:
                with self._cond:
                    s.busy -= 1
                    self._cond.notify_all()

    def _process_part(self, s, start, offset, length, last, final, hp, policy, key, copied, ready):
        try:
            began = time.perf_counter()
            copied.synchronize()
            self.d2h_wait_seconds += time.perf_counter() - began
            if not s.acc_bad:
                began = time.perf_counter()
                staged = self._ring.buffer.narrow(0, start, length)
                view = s.acc.view(-1).narrow(0, offset, length)
                with torch.no_grad():
                    if s.acc_n == 0:
                        view.copy_(staged)
                    else:
                        view.add_(staged)
                self.acc_seconds += time.perf_counter() - began
        except BaseException:
            s.acc_bad = True
            if last:
                s.acc_n, s.acc_final, s.acc_bad = 0, False, False
            raise
        if not last:
            return
        if s.acc_bad:  # an earlier piece failed: drop the incomplete accumulation
            s.acc_n, s.acc_final, s.acc_bad = 0, False, False
            return
        s.acc_n += 1
        self.acc_adds += 1
        if not final:
            return
        s.acc_final = True
        square = float(torch.linalg.vector_norm(s.acc, dtype = torch.float32)) ** 2
        coef = policy(key, square) if policy is not None else None
        if coef is _DEFER:
            return
        self._step_accumulated(s, None, hp, coef, ready)

    def _step_accumulated(self, s, scratch, hp, coef, ready):
        self._fence(s)
        start = time.perf_counter()
        with torch.no_grad():
            grad = (
                s.acc if s.acc is s.grad else scratch.copy_(s.acc)
            )  # float32: rounded to nearest once
            self._step_grad(s, grad, hp, coef, _native())
        elapsed = time.perf_counter() - start
        self.cpu_seconds += elapsed
        s.acc_n, s.acc_final = 0, False
        self.acc_steps += 1
        self._copy_back([s], ready)
        self._tune_threads([s], elapsed)

    def _copy_back(self, slots, ready):
        self.h2d.wait_event(ready)
        with torch.cuda.device(self.device), torch.cuda.stream(self.h2d), torch.no_grad():
            for s in slots:
                p = s.param()
                if p is not None:
                    p.copy_(s.master, non_blocking = True)
                    s.version = p._version
                done = torch.cuda.Event()
                done.record(self.h2d)
                s.h2d_done = done

    def _trial_counts(self):
        try:
            logical = len(os.sched_getaffinity(0))
        except Exception:
            logical = os.cpu_count() or 1
        return sorted({self.threads, max(1, logical - 1)}, reverse = True)

    @staticmethod
    def _worker(ref, jobs):
        engine = ref()
        if engine is None:
            return
        torch.set_num_threads(engine._trials[0] if engine._trials else engine.threads)
        del engine
        while True:
            item = jobs.get()
            if item is None:
                return
            engine = ref()
            if engine is None:
                return
            try:
                if isinstance(item[0], str):
                    engine._process_acc(item)
                else:
                    engine._process(item)
            finally:
                del engine

    def _process(self, item):
        # Measured on real updates (a microbenchmark raced the training thread; Colab L4 sometimes picked 5 over 11).
        slots, hparams, copied, ready, has_coef = item[:5]
        staged = item[5] if len(item) > 5 else None
        try:
            copied.synchronize()
            start = time.perf_counter()
            native = _native()
            with torch.no_grad():
                for i, (s, hp) in enumerate(zip(slots, hparams)):
                    grad = staged[i][0] if staged is not None else s.grad
                    self._step_one(s, hp, has_coef, native, grad)
            elapsed = time.perf_counter() - start
            self.cpu_seconds += elapsed
            if staged is not None:
                for _, region in staged:
                    self._grad_ring.give(region)
                staged = None
            self._copy_back(slots, ready)
            self._tune_threads(slots, elapsed)
        except BaseException as exc:
            self._error = exc
        finally:
            try:
                if staged is not None:
                    for _, region in staged:
                        self._grad_ring.give(region)
            finally:
                with self._cond:
                    for s in slots:
                        s.busy -= 1
                    self._cond.notify_all()

    def _tune_threads(self, slots, elapsed):
        trials = self._trials
        if not trials:
            return
        self._window = self._window or max(1, len(self.slots))
        self._seen += len(slots)
        if self._trial >= 0:
            self._elements += sum(s.master.numel() for s in slots)
            self._busy += elapsed
        if self._seen < self._window:
            return
        if self._trial >= 0:
            self.thread_rates[trials[self._trial]] = self._elements / max(self._busy, 1e-9) / 1e9
        self._trial, self._seen, self._elements, self._busy = self._trial + 1, 0, 0, 0.0
        if self._trial < len(trials):
            torch.set_num_threads(trials[self._trial])
            return
        best = trials[0]
        for count in trials[1:]:
            if self.thread_rates[count] > self.thread_rates[best] * 1.1:
                best = count
        self.threads = best
        torch.set_num_threads(best)
        self._trials = []

    def _step_one(
        self,
        s,
        hp,
        has_coef,
        native,
        grad = None,
    ):
        self._fence(s)
        grad = s.grad if grad is None else grad
        self._step_grad(s, grad, hp, float(s.coef[0]) if has_coef else None, native)

    def _step_grad(self, s, grad, hp, c, native):
        scale = None
        if c is not None:
            if not c >= 1.0 / torch.finfo(torch.float32).max:
                # 1 / c overflows for a zero coefficient, and the 4-bit step ignores scale: a NaN one (a NaN
                # gradient norm) is applied directly too, as torch's clip_grad_norm_ does.
                grad.mul_(c)
            elif c != 1.0:
                scale = torch.tensor(1.0 / c, dtype = torch.float32, device = "cpu")
        group = dict(
            lr = hp["lr"],
            betas = (hp["beta1"], hp["beta2"]),
            eps = hp["eps"],
            weight_decay = hp["weight_decay"],
            amsgrad = False,
            maximize = False,
        )
        if isinstance(s.exp_avg, _Q4):
            self.q4_updates = getattr(self, "q4_updates", 0) + 1
            self._q4_step(s, grad, hp, c)
            self.updates += 1
            return
        if isinstance(s.exp_avg, tuple) or s.exp_avg.dtype != torch.float32:
            self.lowmem_updates = getattr(self, "lowmem_updates", 0) + 1
        elif native is not None:
            self.sr_native_updates += 1
        else:
            self.sr_eager_updates += 1
        self._sr_step(
            s.master, grad, s.exp_avg, s.exp_avg_sq, s.step, s.index, group, scale, native
        )
        self.updates += 1

    def _q4_step(self, s, grad, hp, c):
        from .adamw_4bit import _native_cpu_step, _step_4bit_torch, _table

        if c is not None and c != 1.0 and c >= 1.0 / torch.finfo(torch.float32).max:
            grad.mul_(c)  # the zero coefficient case was applied by _step_grad already
        table = getattr(self, "_q4_table", None)
        if table is None:
            table = self._q4_table = _table()
        s.step.add_(1)
        t = float(s.step)
        b1, b2, lr = float(hp["beta1"]), float(hp["beta2"]), float(hp["lr"])
        step_size = lr / (1.0 - b1**t)
        inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - b2**t)
        wd_factor = 1.0 - lr * float(hp["weight_decay"])
        seed = ((int(t) * 0x9E3779B1 + self.seed * 0x85EBCA6B) & 0x3FFFFFFF) + 2 * int(s.index)
        g = grad.view(s.master.shape) if grad.is_contiguous() else grad.reshape(s.master.shape)
        st, eps = s.exp_avg, float(hp["eps"])
        if g.dtype == s.master.dtype and _native_cpu_step(
            s.master, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed
        ):
            self.q4_native_updates = getattr(self, "q4_native_updates", 0) + 1
            return
        _step_4bit_torch(
            s.master, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed
        )

    def _sr_step(self, master, grad, exp_avg, exp_avg_sq, step, index, group, scale, native):
        sr = self._zoo
        if isinstance(exp_avg, tuple) or exp_avg.dtype != torch.float32:
            from .cpu_adamw_lowmem import adamw_lowmem_step_

            beta1, beta2 = group["betas"]
            adamw_lowmem_step_(
                master, grad, exp_avg, exp_avg_sq, step, index, float(group["lr"]), float(beta1),
                float(beta2), float(group["eps"]), float(group["weight_decay"]), self.seed, scale,
            )  # fmt: skip
            return
        if native is not None:
            step.add_(1)
            native(
                [master],
                [grad],
                [exp_avg],
                [exp_avg_sq],
                [],
                [step],
                [index],
                group,
                scale,
                self.seed,
                sr._CHUNK,
                sr._period(),
                sr._slice_size(),
            )
            return
        local = _ZooWeight(master, grad)
        shim = self._zoo_shim
        shim.grad_scale = scale
        shim.state = {local: {"step": step, "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq}}
        try:
            sr._step_bf16_weight(shim, local, index, group, self.seed)  # increments the step itself
        finally:
            shim.state = {}

    def _wait(self, slots = None):
        with self._cond:
            while any(s.busy for s in (slots if slots is not None else self.slots.values())):
                self._cond.wait()
        if self._error is not None:
            exc, self._error = self._error, None
            raise exc

    def wait_all(self, stream = None):
        self._wait()
        if stream is not None:
            stream.wait_stream(self.h2d)

    def close(self, timeout = 60):
        self._queue.put(None)
        if self._thread is not threading.current_thread():
            self._thread.join(timeout)
        self.h2d.synchronize()
        self._finalizer.detach()


def _innermost(optimizer):
    while isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        optimizer = optimizer.optimizer
    return optimizer


_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_NOT_DECODER = ("vision", "visual", "audio", "mtp")


def _shared_params(model):
    """Weights that may get several gradients per backward: tied, registered twice, or a loop layer (one per pass)."""
    if model is None:
        return set()
    seen = {}
    for _, p in model.named_parameters(remove_duplicate = False):
        seen[id(p)] = seen.get(id(p), 0) + 1
    shared = {k for k, v in seen.items() if v > 1}
    uses = {}
    modules = {}
    for _, module in model.named_modules(remove_duplicate = False):
        uses[id(module)] = uses.get(id(module), 0) + 1
        modules[id(module)] = module
    for key, count in uses.items():
        if count > 1:
            shared.update(id(p) for p in modules[key].parameters())
    from .auto_fit import _loop_layer_ids

    loops = _loop_layer_ids(model)
    if loops:
        for name, p in model.named_parameters(remove_duplicate = False):
            m = _LAYER_INDEX.search(name)
            if m and int(m.group(1)) in loops and not any(t in name for t in _NOT_DECODER):
                shared.add(id(p))
    return shared


def _select_owned(
    optimizer,
    model = None,
    min_numel = MIN_NUMEL,
):
    shared = _shared_params(model)
    owned = []
    for group in optimizer.param_groups:
        if adam_kind(optimizer, group) != "adamw":
            continue
        for p in group["params"]:
            if (
                p.requires_grad
                and p.device.type == "cuda"
                and p.numel() >= min_numel
                and p.dtype == torch.bfloat16
                and p.is_contiguous()
                and type(p) in (torch.Tensor, torch.nn.Parameter)
                and id(p) not in shared
            ):
                owned.append((p, group))
    return owned


def _norms(grads):
    try:
        return list(torch._foreach_norm(grads, 2, dtype = torch.float32))
    except (TypeError, RuntimeError):
        return [g.float().norm(2) for g in grads]


class CpuOptimizerStep:
    """Moves the AdamW step of the owned weights to the CPU. is_final() says whether this backward's gradients step."""

    def __init__(
        self,
        optimizer,
        max_grad_norm = 0.0,
        is_final = None,
        model = None,
        min_numel = MIN_NUMEL,
        threads = None,
        seed = 3407,
        accumulate = False,
        accumulator_dtype = None,
    ):
        optimizer = _innermost(optimizer)
        self.optimizer = optimizer
        self.max_grad_norm = float(max_grad_norm or 0.0)
        self.is_final = is_final or (lambda: True)
        owned = _keep_fraction(_select_owned(optimizer, model, min_numel), cpu_step_fraction())
        devices = {p.device for p, _ in owned}
        if len(devices) > 1:
            raise ValueError("Unsloth: the CPU optimizer step needs every weight on one GPU.")
        self.owned = {id(p): p for p, _ in owned}
        self._where = None
        self._where_key = None
        self.engine = (
            CpuStepEngine(next(iter(devices)), threads = threads, seed = seed) if owned else None
        )
        if owned:
            numel = sum(p.numel() for p, _ in owned)
            self.engine.moment_dtype = _moment_dtype(self.engine._zoo, numel)
        # Decided before the slots are made, so no slot pins a gradient buffer its mode never reads.
        self.accumulate = bool(accumulate) and self.engine is not None
        sizes = [p.numel() for p, _ in owned]
        if self.accumulate:
            dtype = accumulator_dtype or ga_accumulator_dtype(sum(sizes))
            self.engine.enable_accumulation(dtype, sizes = sizes)
        elif self.engine is not None and grad_ring_enabled():
            self.engine.enable_grad_ring(sizes = sizes)
        for p, _ in owned:
            self.engine.slot(p, optimizer.state.pop(p, None), self._eps(p))
        self._acc_seen = 0.0
        self._acc_prev_seen = 0.0
        self._acc_cur_sq = {}
        self._acc_prev_sq = {}
        self._acc_prev_total = None
        self._acc_live = False
        self._dispatched = set()
        self._flushed = False
        self._seen = None
        self._prev_seen = None
        self._cur_sq = {}
        self._prev_sq = {}
        self._prev_total = None
        self._total = None
        self.hook_steps = 0
        self.late_steps = 0
        self.steps = 0
        self.adopted_states = 0
        self._handles = []
        self._overrides = []
        if self.engine is None:
            return
        ref = weakref.ref(self)

        def hook(p):
            this = ref()
            if this is not None:
                this._ready(p)

        for p, _ in owned:
            self._handles.append(p.register_post_accumulate_grad_hook(hook))
        self._wrap_step()
        self._wrap_state_dict()
        optimizer._unsloth_cpu_optimizer_step = self

    def _override(self, name, function):
        optimizer = self.optimizer
        self._overrides.append((name, optimizer.__dict__.get(name, _MISSING)))
        setattr(optimizer, name, types.MethodType(function, optimizer))

    def _wrap_step(self):
        """Outermost step: hands over the remaining gradients, waits for the copies, then runs the inner step."""
        optimizer = self.optimizer
        original_step = optimizer.step
        original_zero_grad = optimizer.zero_grad
        ref = weakref.ref(self)

        def step(_optimizer, closure = None):
            this = ref()
            if this is None or this.engine is None:
                return original_step() if closure is None else original_step(closure)
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            this._pre_step()
            result = original_step()
            total = this._total
            this._new_step()
            this._total = total  # the norm stays readable (logging) until the next gradients arrive
            return loss if closure is not None else result

        def zero_grad(_optimizer, *args, **kwargs):
            result = original_zero_grad(*args, **kwargs)
            this = ref()
            if this is not None and (this._dispatched or this._acc_live) and not this._flushed:
                if this._acc_live:
                    this.engine.reset_accumulation()
                this._new_step()  # abandoned backward: the next step starts fresh
            return result

        self._override("step", step)
        self._override("zero_grad", zero_grad)

    def _group(self, p):
        """p's live group: trainers may rebuild param_groups after install, and the LR scheduler writes the dicts."""
        groups = self.optimizer.param_groups
        key = (id(groups), tuple(id(g) for g in groups))
        if self._where is None or self._where_key != key:
            self._where = {id(q): g for g in groups for q in g["params"]}
            self._where_key = key
        return self._where[id(p)]

    def _new_step(self):
        self._dispatched = set()
        self._flushed = False
        self._seen = None
        self._prev_seen = None
        self._cur_sq = {}
        self._total = None
        self._acc_seen = 0.0
        self._acc_prev_seen = 0.0
        self._acc_cur_sq = {}
        self._acc_live = False

    def _account(self, grads, keys):
        device = self.engine.device
        squares = [n * n for n in _norms([g.detach() for g in grads])]
        squares = [q if q.device == device else q.to(device) for q in squares]
        total = torch.stack(squares).sum()
        self._seen = total if self._seen is None else self._seen + total
        if self._prev_total is not None:
            prev = torch.stack([self._prev_sq.get(k, q) for k, q in zip(keys, squares)]).sum()
            self._prev_seen = prev if self._prev_seen is None else self._prev_seen + prev
        for k, q in zip(keys, squares):
            self._cur_sq[k] = q

    def _coef(self, total, limit):
        return torch.clamp(limit / (total.float().sqrt() + 1e-6), max = 1.0)

    def _estimate(self):
        seen = self._seen
        if self._prev_total is None or self._prev_seen is None:
            return seen
        ratio = self._prev_total / self._prev_seen.clamp_min(1e-30)
        usable = (self._prev_seen > 0) & torch.isfinite(self._prev_total) & torch.isfinite(ratio)
        return torch.where(usable, torch.maximum(seen, seen * ratio), seen)

    def _adopt(self, p):
        """A state set on an owned weight by another route (stock load, portable resume) moves into its slot."""
        state = self.optimizer.state.get(p)
        if state:
            s = self.engine.slot(p)
            # Load hooks restore 8-bit moments as saved; detach so this state_dict does not alias the slot.
            state = self.engine.detach_state(s, state)
            self.engine.resync_master(p)
            self.engine.reset_state(s)
            self.engine.load_state(s, state, self._eps(p))
            self.optimizer.state.pop(p, None)
            self._prev_total = None
            self._acc_prev_total = None
            self.adopted_states += 1

    def _ready(self, p):
        if self.engine is None or p.grad is None:
            return
        if self.accumulate:
            return self._offload(p, self.is_final())
        if not self.is_final():
            return
        if p.grad.is_sparse:
            raise RuntimeError(
                "Unsloth: the CPU optimizer step (like AdamW) does not support sparse gradients."
            )
        if self._flushed:
            self._new_step()
        self._adopt(p)
        if self.max_grad_norm > 0 and self._prev_total is None:
            return  # first step: wait for the exact norm at optimizer.step()
        if id(p) in self._dispatched:
            raise RuntimeError(
                "Unsloth: UNSLOTH_CPU_OPTIMIZER_STEP stepped a weight that then received a second gradient "
                "in the same step (a weight reused across checkpointed blocks). Set UNSLOTH_CPU_OPTIMIZER_STEP=0."
            )
        grad = p.grad
        self._account([grad], [id(p)])
        coef = self._coef(self._estimate(), self.max_grad_norm) if self.max_grad_norm > 0 else None
        self.engine.step_async([p], [grad], hyperparameters(self.optimizer, self._group(p)), coef)
        self._dispatched.add(id(p))
        self.hook_steps += 1
        p.grad = None

    def _offload(self, p, final):
        """Gradient accumulation: this micro-batch's gradient goes to p's host accumulator; the last one steps."""
        if p.grad.is_sparse:
            raise RuntimeError(
                "Unsloth: the CPU optimizer step (like AdamW) does not support sparse gradients."
            )
        if self._flushed:
            self._new_step()
        if id(p) in self._dispatched:
            raise RuntimeError(
                "Unsloth: UNSLOTH_CPU_OPTIMIZER_STEP stepped a weight that then received a second gradient "
                "in the same step (a weight reused across checkpointed blocks). Set UNSLOTH_CPU_OPTIMIZER_STEP=0."
            )
        if final:
            self._adopt(p)
        hp = hyperparameters(self.optimizer, self._group(p)) if final else None
        self.engine.accumulate_async(
            p, p.grad, final, hp, self._acc_policy if final else None, id(p)
        )
        self._acc_live = True
        if final:
            self._dispatched.add(id(p))
            self.hook_steps += 1
        p.grad = None

    def _acc_policy(self, key, square):
        """Worker thread, last micro-batch of an accumulated weight: its clip coefficient from this step's squares so
        far and the previous step's share (the estimate of the in-backward path), or _DEFER on the first step."""
        self._acc_cur_sq[key] = square
        self._acc_seen += square
        limit = self.max_grad_norm
        if not 0 < limit < math.inf:
            return None
        prev_total = self._acc_prev_total
        if prev_total is None:
            return _DEFER  # first step: the exact norm at optimizer.step()
        self._acc_prev_seen += self._acc_prev_sq.get(key, square)
        seen, estimate = self._acc_seen, self._acc_seen
        if self._acc_prev_seen > 0 and math.isfinite(prev_total):
            ratio = prev_total / max(self._acc_prev_seen, 1e-30)
            if math.isfinite(ratio):
                estimate = max(seen, seen * ratio)
        # min(x, 1.0) keeps a NaN x (a NaN gradient norm), as torch.clamp in _coef; min(1.0, x) would drop it.
        return min(limit / (math.sqrt(estimate) + 1e-6), 1.0)

    def _flush_accumulated(self, limit, clip):
        engine = self.engine
        for p in (
            self.owned.values()
        ):  # gradients that reached no hook (set by hand): the last micro-batch's
            if p.grad is not None:
                if p.grad.is_sparse:
                    raise RuntimeError(
                        "Unsloth: the CPU optimizer step (like AdamW) does not support sparse gradients."
                    )
                if id(p) not in self._dispatched:
                    self._adopt(p)
                    engine.accumulate_async(p, p.grad, True, None, self._acc_defer, id(p))
                    self._acc_live = True
                    self._dispatched.add(id(p))
                    self.late_steps += 1
                p.grad = None
        engine.wait_all()
        pending = []
        for key, p in self.owned.items():
            s = engine.slots.get(key)
            if s is None or s.acc_n == 0:
                continue
            if not s.acc_final:  # accumulated, but no gradient on the last micro-batch
                square = float(torch.linalg.vector_norm(s.acc, dtype = torch.float32)) ** 2
                self._acc_cur_sq[key] = square
                self._acc_seen += square
                if key not in self._dispatched:
                    self._adopt(p)
                    self.late_steps += 1
            pending.append(p)
        small = [
            p
            for g in self.optimizer.param_groups
            for p in g["params"]
            if p.grad is not None and id(p) not in self.owned
        ]
        total = self._acc_seen
        if small:
            total += float(torch.stack([n * n for n in _norms([p.grad for p in small])]).sum())
        # min(x, 1.0) keeps a NaN norm's coefficient, as _acc_policy.
        coef = min(limit / (math.sqrt(total) + 1e-6), 1.0) if clip else None
        for p in pending:
            engine.step_accumulated_async(p, hyperparameters(self.optimizer, self._group(p)), coef)
            self._dispatched.add(id(p))
        if coef is not None and small:
            for g in (p.grad for p in small):
                g.mul_(coef)
        self._acc_prev_sq, self._acc_prev_total = self._acc_cur_sq, total
        self._total = torch.tensor(total, dtype = torch.float32, device = engine.device)
        self._flushed = True
        self.steps += 1
        return self._total.sqrt()

    def _acc_defer(self, key, square):
        self._acc_cur_sq[key] = square
        self._acc_seen += square
        return _DEFER

    def flush(self, max_norm = None):
        """Hands the rest to the CPU, clipped by the exact norm; max_norm = inf measures only and keeps the limit."""
        if self.engine is None:
            return None
        if self._flushed:
            return (
                self._total.sqrt()
                if self._total is not None
                else torch.zeros((), device = self.engine.device)
            )
        limit = self.max_grad_norm if max_norm is None else float(max_norm or 0.0)
        if max_norm is not None and math.isfinite(limit):
            self.max_grad_norm = limit
        clip = 0 < limit < math.inf
        if self.accumulate:
            return self._flush_accumulated(limit, clip)
        owned = [p for p in self.owned.values() if p.grad is not None]
        for p in owned:
            if p.grad.is_sparse:
                raise RuntimeError(
                    "Unsloth: the CPU optimizer step (like AdamW) does not support sparse gradients."
                )
            self._adopt(p)
        small = [
            p
            for g in self.optimizer.param_groups
            for p in g["params"]
            if p.grad is not None and id(p) not in self.owned
        ]
        rest = owned + small
        if rest:
            self._account([p.grad for p in rest], [id(p) for p in rest])
        total = self._seen
        coef = self._coef(total, limit) if (clip and total is not None) else None
        for p in owned:
            self.engine.step_async(
                [p], [p.grad], hyperparameters(self.optimizer, self._group(p)), coef
            )
            self._dispatched.add(id(p))
            self.late_steps += 1
            p.grad = None
        if coef is not None and small:
            for g in (p.grad for p in small):
                g.mul_(coef.to(device = g.device, dtype = g.dtype))
        if total is not None:
            self._prev_sq, self._prev_total = self._cur_sq, total.detach()
        self._total = total
        self._flushed = True
        self.steps += 1
        return total.sqrt() if total is not None else torch.zeros((), device = self.engine.device)

    def _pre_step(self):
        self.flush()
        if self.engine is not None:
            self.engine.wait_all(torch.cuda.current_stream(self.engine.device))

    def total_norm(self):
        return self._total.sqrt() if self._total is not None else torch.tensor(0.0)

    def _saved_ids(self, saved_groups):
        """id(live weight) -> its id in a state dict's param_groups (torch pairs them by position)."""
        out = {}
        for live, saved in zip(self.optimizer.param_groups, saved_groups or []):
            for p, key in zip(live["params"], saved.get("params", [])):
                out[id(p)] = key
        return out

    def _eps(self, p):
        return float(self._group(p).get("eps", 1e-8))

    def _wrap_state_dict(self):
        optimizer = self.optimizer
        original_save = optimizer.state_dict
        original_load = optimizer.load_state_dict
        ref = weakref.ref(self)

        def state_dict(_optimizer, *args, **kwargs):
            this = ref()
            result = original_save(*args, **kwargs)
            if this is None or this.engine is None:
                return result
            this.engine.wait_all()
            ids = this._saved_ids(result.get("param_groups"))
            state = dict(result.get("state", {}))
            for key in this.owned:
                s = this.engine.slots.get(key)
                if s is not None and key in ids and _float(s.step) > 0:
                    state[ids[key]] = this.engine.state_of(s)
            result["state"] = state
            return result

        def load_state_dict(_optimizer, state_dict, *args, **kwargs):
            this = ref()
            if this is None or this.engine is None or not isinstance(state_dict, dict):
                return original_load(state_dict, *args, **kwargs)
            return this._load(original_load, state_dict, *args, **kwargs)

        self._override("state_dict", state_dict)
        self._override("load_state_dict", load_state_dict)
        self._hook_stock_load()

    def _hook_stock_load(self):
        optimizer = self.optimizer
        stash = {}

        def pre(_optimizer, state_dict):
            stash.clear()
            state = state_dict.get("state")
            if not isinstance(state, dict):
                return None
            kept = {}
            for index, entry in state.items():
                raw = {}
                if isinstance(entry, dict):
                    for key in _MOMENTS:
                        if torch.is_tensor(entry.get(key + "_absmax")):
                            raw[key] = entry[key]
                            raw[key + "_absmax"] = entry[key + "_absmax"]
                    if _is_q4_entry(entry):
                        raw.update({k: entry[k] for k in _Q4_KEYS if k in entry})
                    if _is_q8_blockwise_entry(entry):
                        raw.update({k: entry[k] for k in _Q8_BLOCKWISE_KEYS})
                if raw:
                    stash[index] = raw
                    entry = {k: v for k, v in entry.items() if k not in raw}
                kept[index] = entry
            if not stash:
                return None
            stash["_saved"] = [i for g in state_dict.get("param_groups", []) for i in g["params"]]
            return dict(state_dict, state = kept)

        def post(_optimizer):
            saved = stash.pop("_saved", None)
            if saved is None:
                return
            params = [p for g in _optimizer.param_groups for p in g["params"]]
            for index, raw in stash.items():
                if index in saved:
                    p = params[saved.index(index)]
                    if id(p) not in self.owned:
                        dense = (
                            _q8_blockwise_dense(raw, p.shape)
                            if _is_q8_blockwise_entry(raw)
                            else float_moments(raw, p.shape, _optimizer_eps(_optimizer, p))
                        )
                        raw = {
                            k: (
                                v.to(dtype = p.dtype, device = p.device)
                                if p.is_floating_point()
                                else v.to(p.device)
                            )
                            for k, v in dense.items()
                        }
                    _optimizer.state[p].update(raw)
            stash.clear()

        for register, hook in (
            (getattr(optimizer, "register_load_state_dict_pre_hook", None), pre),
            (getattr(optimizer, "register_load_state_dict_post_hook", None), post),
        ):
            if register is not None:
                self._handles.append(register(hook))

    def _load(self, load, state_dict, *args, **kwargs):
        self.engine.wait_all()
        ids = self._saved_ids(state_dict.get("param_groups"))
        mine = {ids[k]: k for k in self.owned if k in ids}
        state = dict(state_dict.get("state", {}))
        taken = {i: state.pop(i) for i in list(state) if i in mine}
        state = {i: _from_other_adam(v) for i, v in state.items()}
        state = float_moments_of(
            self.optimizer,
            state_dict,
            state,
            dense_8bit = isinstance(self.optimizer, (torch.optim.Adam, torch.optim.AdamW)),
        )
        result = load(dict(state_dict, state = state), *args, **kwargs)
        for key, p in self.owned.items():
            if adam_kind(self.optimizer, self._group(p)) != "adamw":
                raise RuntimeError(
                    "Unsloth: the loaded optimizer groups use options the CPU optimizer step does not reproduce "
                    "(amsgrad, maximize, L2 decay or device hyperparameters). Set UNSLOTH_CPU_OPTIMIZER_STEP=0."
                )
        for saved_id, key in mine.items():
            p = self.owned[key]
            s = self.engine.slot(p)
            # Decoded one weight at a time: torchao's moments grow 4x as float32.
            saved = (
                self.engine.detach_state(s, _from_other_adam(taken.pop(saved_id)))
                if saved_id in taken
                else None
            )
            self.engine.resync_master(p)
            self.engine.reset_state(s)
            if saved is not None:
                self.engine.load_state(s, saved, self._eps(p))
        self._prev_total = None
        self._acc_prev_total = None
        return result

    def load_on_host(self, load, state_dict):
        """Portable resume (models/portable_resume.py): the CPU weights' moments go straight to their host slots."""
        if self.engine is None:
            return load(state_dict)
        return self._load(load, state_dict)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        optimizer = self.optimizer
        for name, previous in reversed(self._overrides):
            if previous is _MISSING:
                optimizer.__dict__.pop(name, None)
            else:
                optimizer.__dict__[name] = previous
        self._overrides = []
        if optimizer.__dict__.get("_unsloth_cpu_optimizer_step") is self:
            del optimizer.__dict__["_unsloth_cpu_optimizer_step"]
        if self.engine is not None:
            self.engine.wait_all()
            self.engine.close()


_MISSING = object()


def _wrap_clip(trainer):
    """Route accelerator.clip_grad_norm_ to the trainer's current CPU step, looked up per call; installed once."""
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None or getattr(accelerator.clip_grad_norm_, "_unsloth_cpu_step", False):
        return
    original = accelerator.clip_grad_norm_
    owner = weakref.ref(trainer)

    def clip_grad_norm_(
        parameters,
        max_norm,
        norm_type = 2,
        *args,
        **kwargs,
    ):
        trainer = owner()
        this = (
            getattr(trainer, "_unsloth_cpu_optimizer_step", None) if trainer is not None else None
        )
        if this is None or this.engine is None or float(norm_type) != 2.0:
            return original(parameters, max_norm, norm_type, *args, **kwargs)
        return this.flush(max_norm)

    clip_grad_norm_.__wrapped__ = original
    clip_grad_norm_._unsloth_cpu_step = True
    accelerator.clip_grad_norm_ = clip_grad_norm_


def _world_size():
    try:
        size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    except ValueError:
        size = 1
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            size = max(size, dist.get_world_size())
    except Exception:
        pass
    return size


def _rocm():
    return bool(getattr(torch.version, "hip", None)) or "rocm" in str(torch.__version__).lower()


def _blocker(trainer, optimizer):
    args = getattr(trainer, "args", None)
    from .state_offload import optimizer_state_offload_enabled

    if os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "1").strip().lower() in _OFF:
        return "UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 (the CPU step rounds stochastically)"
    if optimizer_state_offload_enabled():
        return "UNSLOTH_OFFLOAD_OPTIMIZER_STATE is on (its own offload of the same state)"
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return "DeepSpeed / FSDP"
    if _world_size() > 1 or int(getattr(args, "n_gpu", 1) or 1) > 1:
        return "distributed or multi-GPU training"
    model = getattr(trainer, "model", None)
    if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        return "DataParallel / DistributedDataParallel"
    try:
        from .auto_fit import _scaler_active
    except Exception:
        _scaler_active = None
    if getattr(args, "fp16", False) or (_scaler_active is not None and _scaler_active(trainer)):
        return "fp16 mixed precision (the GradScaler unscales and skips steps)"
    if getattr(args, "enable_jit_checkpoint", False):
        return (
            "enable_jit_checkpoint (a checkpoint taken mid-step would hold partly stepped weights)"
        )
    if getattr(args, "auto_find_batch_size", False):
        return "auto_find_batch_size (a retry after running out of memory would start from partly stepped weights)"
    if model is not None and any(
        getattr(m, "_unsloth_block_swap", None) is not None for m in model.modules()
    ):
        return "block swap (offload_layers) rebinds the weights' storage"
    marked = (
        trainer.__dict__.get("_unsloth_cpu_step_marked", False)
        if hasattr(trainer, "__dict__")
        else False
    )
    if (getattr(trainer, _MARK, False) and not marked) or hasattr(optimizer, "_kind"):
        return "the auto-fit in-backward step is engaged (set UNSLOTH_AUTO_FIT_OPTIMIZER=0)"
    inner = _innermost(optimizer)
    if type(inner) not in (torch.optim.Adam, torch.optim.AdamW):
        return f"{type(inner).__name__} is not torch Adam / AdamW"
    if not torch.cuda.is_available() or _rocm():
        return "no CUDA device"
    if _master_mode() is None:
        return (
            f"{_ENV}_MASTER={os.environ.get(_ENV + '_MASTER')} is not bf16_sr (the one master mode)"
        )
    if _zoo_sr() is None:
        return "this unsloth_zoo has no CPU stochastic rounding step (update unsloth_zoo)"
    if len({p.device for p, _ in _select_owned(inner, model)}) > 1:
        return "the model's weights are split across GPUs"
    return None


_PRINTED = False


def install_cpu_optimizer_step(trainer):
    """Engage the CPU step once the trainer's optimizer is final (inside create_scheduler)."""
    if not cpu_optimizer_step_enabled():
        return False
    create_scheduler = trainer.create_scheduler
    if getattr(create_scheduler, "_unsloth_cpu_step", False):
        return True

    def _create_scheduler_cpu_step(*args, **kwargs):
        global _PRINTED
        scheduler = create_scheduler(*args, **kwargs)
        optimizer = kwargs.get("optimizer", args[1] if len(args) > 1 else None)
        optimizer = optimizer if optimizer is not None else getattr(trainer, "optimizer", None)
        if optimizer is None:
            return scheduler
        previous = getattr(trainer, "_unsloth_cpu_optimizer_step", None)
        if previous is not None:
            if previous.optimizer is _innermost(optimizer):
                return scheduler
            previous.close()
            trainer._unsloth_cpu_optimizer_step = None
        reason = _blocker(trainer, optimizer)
        if reason is not None:
            print(f"Unsloth: {_ENV}=1 ignored: {reason}.")
            return scheduler

        def is_final():
            # Read per call: accelerate's sync flag, and no step until a token-budget batch's last chunk.
            accelerator = getattr(trainer, "accelerator", None)
            state = getattr(accelerator, "gradient_state", None)
            return bool(getattr(state, "sync_gradients", True)) and not trainer.__dict__.get(
                "_unsloth_token_budget_partial", False
            )

        accumulate = int(
            getattr(trainer.args, "gradient_accumulation_steps", 1) or 1
        ) > 1 and ga_offload_enabled(trainer)
        wrapper = CpuOptimizerStep(
            optimizer,
            max_grad_norm = getattr(trainer.args, "max_grad_norm", 0.0) or 0.0,
            is_final = is_final,
            model = getattr(trainer, "model", None),
            seed = getattr(trainer.args, "seed", None),
            accumulate = accumulate,
        )
        trainer._unsloth_cpu_optimizer_step = wrapper
        if wrapper.engine is None:
            return scheduler
        # GA planners keep micro-batches whole when updates run during backward.
        setattr(trainer, _MARK, True)
        trainer._unsloth_cpu_step_marked = True
        _wrap_clip(trainer)
        if not _PRINTED:
            _PRINTED = True
            threads = (
                "threads measured on the first steps"
                if wrapper.engine._tune
                else f"{wrapper.engine.threads} threads"
            )
            print(
                f"Unsloth: AdamW steps {len(wrapper.owned)} bfloat16 weights on the CPU during backward ({threads}, "
                f"stochastic rounding; {_ENV}=1). The other trained weights stay on the GPU optimizer."
            )
            if cpu_step_fraction() < 1.0:
                print(
                    f"Unsloth: {_ENV}_FRACTION={cpu_step_fraction():g} keeps the first weights' AdamW state on the GPU."
                )
            if wrapper.accumulate:
                dtype = "float32" if wrapper.engine.acc_dtype == torch.float32 else "bfloat16"
                print(
                    f"Unsloth: gradient accumulation adds each micro-batch's gradients of those weights into {dtype} "
                    f"host buffers and frees them on the GPU ({_ENV}_GA_OFFLOAD=0 keeps them on the GPU: faster when they fit)."
                )
        return scheduler

    _create_scheduler_cpu_step._unsloth_cpu_step = True
    trainer.create_scheduler = _create_scheduler_cpu_step
    return True
