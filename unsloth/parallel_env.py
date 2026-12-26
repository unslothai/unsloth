# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One flag (or one line) for every parallel axis of an unmodified training script.

    UNSLOTH_PARALLEL="tp=2,cp=2" torchrun --nproc-per-node 8 train.py     # dp 2 (filled in) x cp 2 x tp 2
    UNSLOTH_PARALLEL="dp=2,pp=2,fsdp=1" torchrun --nproc-per-node 4 train.py

    import unsloth
    unsloth.parallelize(tp = 2, cp = 2)                                    # before from_pretrained

Keys: dp, tp, pp, cp (positive integers; dp may be omitted and then fills the world), cp_backend (auto, ulysses,
ring), fsdp (0 / 1: native FSDP2 over the data parallel ranks instead of DDP-style averaging; fsdp=N with N > 1
is dp_shard=N), dp_shard=N / dp_replicate=N (dp with FSDP2 / DDP), pp_schedule (gpipe, 1f1b, interleaved1f1b;
default 1f1b), pp_microbatches, pp_stages_per_rank (interleaved1f1b only, default 2; needs pp_microbatches and
UNSLOTH_PP_KEEP_REPLICA=0, and gradient accumulation is not folded into one schedule step).
ep=N (ep_size): expert parallel, N dividing the world size: the data parallel ranks each keep E / N of every MoE
block's routed experts (E / (N x M) with tp=M; with pp, the ranks of one stage share its experts). It takes one of
tp, pp, cp or fsdp=1 beside it. If ep=N alone is short of memory, add offload_layers = N to from_pretrained before
fsdp=1: on GPUs linked by PCIe it saves about as much, at no visible cost in time.
transformers' DistributedConfig names are accepted too (tp_size, pp_size, fsdp_size, cp_size, ep_size);
efsdp is reserved and refused. The flag is parsed once, at `import unsloth`, and translated to the variables
the existing paths read: UNSLOTH_TP_SIZE, UNSLOTH_PP_SIZE, UNSLOTH_FSDP2, UNSLOTH_PP_SCHEDULE,
UNSLOTH_PP_MICROBATCHES, UNSLOTH_PP_STAGES_PER_RANK, UNSLOTH_CP_SIZE and UNSLOTH_CP_BACKEND. Those variables keep working on their own; a
variable that disagrees with the flag is refused.

The world splits pp x dp x cp x tp, pp outermost and tp innermost (adjacent ranks share a tensor parallel group,
the fastest link). `root_mesh` builds that DeviceMesh once; tensor parallel takes mesh["tp"], pipeline parallel
mesh["pp"], context parallel mesh["cp"], and data parallel gradients (FSDP2 sharding or DDP-style averaging) the
flattened (dp, cp) mesh, because context parallel peers hold different tokens of the same rows. The data loader
splits over dp only. Size-1 axes are left out of the mesh, so they create no process group.

UNSLOTH_PARALLEL=auto (opt-in) picks DDP when the model and its training state fit on every GPU, DDP with
offload_layers = "auto" when a LoRA load is at most half over on PCIe-linked GPUs, expert parallel (with offload_layers
when memory is short) for MoE families measured with it, else native FSDP2, once per process at the first
from_pretrained (unsloth/parallel_auto.py).

Imports nothing heavy at module level: the flag is translated before transformers / accelerate read it.
"""

from __future__ import annotations

import math
import os
import sys
import warnings

__all__ = [
    "ParallelSpec",
    "parse_parallel_spec",
    "apply_parallel_env",
    "parallelize",
    "env_cp_size",
    "env_cp_backend",
    "CP_BACKENDS",
    "PP_SCHEDULES",
]

FLAG = "UNSLOTH_PARALLEL"
CP_BACKENDS = ("auto", "ulysses", "ring")
PP_SCHEDULES = ("gpipe", "1f1b", "interleaved1f1b")
# Several stages per rank (pp x pp_stages_per_rank stages).
_MULTI_STAGE_SCHEDULES = ("interleaved1f1b",)
DEFAULT_PP_SCHEDULE = "1f1b"  # UNSLOTH_PP_SCHEDULE unset (layout.schedule_auto)
_SIZE_KEYS = ("dp", "tp", "pp", "cp")
_ALIASES = {
    "microbatches": "pp_microbatches",
    "mb": "pp_microbatches",
    "stages_per_rank": "pp_stages_per_rank",
    "schedule": "pp_schedule",
    "backend": "cp_backend",
    "fsdp2": "fsdp",
    # transformers' DistributedConfig names (tp_size, fsdp_size, pp_size, ep_size) and the mesh axis names.
    "tp_size": "tp",
    "pp_size": "pp",
    "cp_size": "cp",
    "dp_size": "dp",
    "fsdp_size": "dp_shard",
    "ep_size": "ep",
}
# Kept for compatibility with transformers' naming; refused until Unsloth implements them.
_RESERVED = {
    "efsdp": "expert FSDP (efsdp) is not supported yet",
}
_KEYS = _SIZE_KEYS + (
    "ep",
    "dp_shard",
    "dp_replicate",
    "cp_backend",
    "fsdp",
    "pp_schedule",
    "pp_microbatches",
    "pp_stages_per_rank",
)
_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")
# The variables each key writes, in the form the legacy readers expect.
_LEGACY = {
    "tp": "UNSLOTH_TP_SIZE",
    "pp": "UNSLOTH_PP_SIZE",
    "cp": "UNSLOTH_CP_SIZE",
    "cp_backend": "UNSLOTH_CP_BACKEND",
    "fsdp": "UNSLOTH_FSDP2",
    "pp_schedule": "UNSLOTH_PP_SCHEDULE",
    "pp_microbatches": "UNSLOTH_PP_MICROBATCHES",
    "pp_stages_per_rank": "UNSLOTH_PP_STAGES_PER_RANK",
    "ep": "UNSLOTH_EP_SIZE",
}


class ParallelSpec(dict):
    """The parsed flag: {key: value} for the keys given (sizes as int, fsdp as bool)."""

    def sizes(self):
        return {k: self.get(k, 1) for k in ("pp", "tp", "cp")}

    def describe(self):
        return ",".join(f"{k}={_format(v)}" for k, v in self.items())


def _format(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _positive(key, raw, source):
    try:
        value = int(str(raw).strip())
    except ValueError:
        raise ValueError(f"Unsloth: {source}: {key}={raw!r} must be a positive integer.") from None
    if value < 1:
        raise ValueError(f"Unsloth: {source}: {key}={value} must be >= 1.")
    return value


def parse_parallel_spec(raw, source = FLAG):
    """'dp=2,tp=2,cp=2,cp_backend=ulysses' -> ParallelSpec; ValueError naming the bad part otherwise."""
    spec = ParallelSpec()
    if raw is None or not str(raw).strip():
        return spec
    if str(raw).strip().lower() == "auto":
        spec["auto"] = True  # DDP or FSDP2 by memory, resolved later (parallel_auto.py)
        return spec
    for part in str(raw).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f'Unsloth: {source}={raw!r}: {part!r} is not key=value (e.g. {FLAG}="dp=2,tp=2,cp=2").'
            )
        key, value = (x.strip() for x in part.split("=", 1))
        key = _ALIASES.get(key.lower(), key.lower())
        if key in _RESERVED:
            raise ValueError(f"Unsloth: {source}={raw!r}: {_RESERVED[key]}; drop {key}=.")
        if key == "fsdp" and value.strip().isdigit() and int(value) > 1:
            key = "dp_shard"  # fsdp=N: N FSDP2 shards (transformers' fsdp_size); fsdp=0 / 1 stays the switch
        if key not in _KEYS:
            raise ValueError(
                f"Unsloth: {source}={raw!r}: unknown key {key!r}; the keys are {', '.join(_KEYS)}."
            )
        if key in spec:
            raise ValueError(f"Unsloth: {source}={raw!r} gives {key} twice.")
        if key in _SIZE_KEYS or key in (
            "ep",
            "pp_microbatches",
            "pp_stages_per_rank",
            "dp_shard",
            "dp_replicate",
        ):
            spec[key] = _positive(key, value, source)
        elif key == "fsdp":
            low = value.lower()
            if low not in _TRUTHY + _FALSY:
                raise ValueError(f"Unsloth: {source}={raw!r}: fsdp={value!r} must be 0 or 1.")
            spec[key] = low in _TRUTHY
        elif key == "cp_backend":
            low = value.lower()
            if low not in CP_BACKENDS:
                raise ValueError(
                    f"Unsloth: {source}={raw!r}: cp_backend={value!r} must be one of {', '.join(CP_BACKENDS)}."
                )
            spec[key] = low
        else:  # pp_schedule
            low = value.lower().replace("-", "").replace("_", "")
            if low not in PP_SCHEDULES:
                hint = (
                    " (of the multi-stage schedules only interleaved1f1b is supported)"
                    if low.startswith("interleav") or low.startswith("looped") or "zb" in low
                    else ""
                )
                raise ValueError(
                    f"Unsloth: {source}={raw!r}: pp_schedule={value!r} must be one of "
                    f"{', '.join(PP_SCHEDULES)}{hint}."
                )
            spec[key] = low
    shard, replicate = spec.pop("dp_shard", None), spec.pop("dp_replicate", None)
    if shard is not None and replicate is not None and shard > 1 and replicate > 1:
        raise ValueError(
            f"Unsloth: {source}={raw!r}: dp_shard x dp_replicate (HSDP) is not supported by {FLAG} yet; give one."
        )
    if shard is not None or replicate is not None:
        # Together: a size-1 axis is inactive (dp_shard=1,dp_replicate=2 is plain DDP over 2 ranks).
        size = (shard or 1) * (replicate or 1)
        fsdp = True if (shard or 1) > 1 else False if (replicate or 1) > 1 else None
        if "dp" in spec and spec["dp"] != size:
            raise ValueError(
                f"Unsloth: {source}={raw!r}: dp={spec['dp']} disagrees with the dp_shard / dp_replicate size."
            )
        if fsdp is not None and "fsdp" in spec and spec["fsdp"] != fsdp:
            raise ValueError(
                f"Unsloth: {source}={raw!r}: fsdp={_format(spec['fsdp'])} disagrees with the dp_shard / dp_replicate key."
            )
        spec["dp"] = size
        if fsdp is not None:
            spec["fsdp"] = fsdp
    # cp_backend at cp=1 and pp_schedule / pp_microbatches at pp=1 are accepted unused (launchers write every axis).
    if "pp_stages_per_rank" in spec and spec.get("pp_schedule") not in _MULTI_STAGE_SCHEDULES:
        raise ValueError(
            f"Unsloth: {source}={raw!r}: pp_stages_per_rank needs pp_schedule=interleaved1f1b (gpipe and 1f1b run "
            "one stage per rank)."
        )
    return spec


def _world(environ):
    raw = environ.get("WORLD_SIZE")
    if raw is None or not str(raw).strip():
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _legacy_value(key, environ):
    name = _LEGACY[key]
    raw = environ.get(name)
    if raw is None or not str(raw).strip():
        return None
    raw = str(raw).strip()
    if key == "fsdp":
        low = raw.lower()
        return True if (low in _TRUTHY or low == "native") else (False if low in _FALSY else raw)
    if key == "cp_backend":
        return raw.lower()
    if key == "pp_schedule":
        return raw.lower().replace("-", "").replace("_", "")
    try:
        return int(raw)
    except ValueError:
        return raw


def translate(spec, environ = None):
    """Legacy {var: value} map; ValueError on world-size or set-var conflict; env only read."""
    environ = os.environ if environ is None else environ
    world = _world(environ)
    sizes = spec.sizes()
    model_ranks = math.prod(sizes.values())
    given = spec.describe()
    if "dp" in spec:
        need = spec["dp"] * model_ranks
        if world is not None and world != need:
            raise ValueError(
                f'Unsloth: {FLAG}="{given}" needs dp x pp x cp x tp = {need} ranks, but WORLD_SIZE={world}; '
                f"launch with torchrun --nproc-per-node {need}, or drop dp= to let it fill the world."
            )
    elif world is not None and world % model_ranks:
        raise ValueError(
            f'Unsloth: {FLAG}="{given}": pp x cp x tp = {model_ranks} must divide the number of ranks '
            f"(WORLD_SIZE={world}); launch with torchrun --nproc-per-node {model_ranks} (or a multiple of it)."
        )
    ep = spec.get("ep", 1)
    if ep > 1:
        # Experts shard over every rank; experts are token-local, so cp shards dispatch like dp rows.
        # tp: they shard over ep data parallel rows x tp, so every rank keeps E / (ep x tp).
        # pp: they shard over the ranks of one stage (its data parallel replicas).
        others = [f"{k}={v}" for k, v in sizes.items() if v > 1 and k not in ("cp", "tp", "pp")]
        for key in ("tp", "pp"):
            if sizes[key] > 1:
                extra = _ep_pair_extra(key, spec, sizes, environ)
                others += [f"both {key}={sizes[key]} and {o}" for o in extra]
        if sizes["cp"] > 1 and (spec.get("fsdp") or _legacy_value("fsdp", environ)):
            others.append(f"both cp={sizes['cp']} and fsdp=1")
        if others:
            raise ValueError(
                f'Unsloth: {FLAG}="{given}": expert parallel (ep) cannot be combined with {", ".join(others)} yet.'
                f' Instead: "ep={ep}" alone (its ranks are data parallel), "ep={ep},fsdp=1", or drop ep.'
            )
        # ep ranks share one copy of the experts (replica groups when ep < world).
        cp = sizes["cp"]  # an exported UNSLOTH_CP_SIZE that disagrees is refused below
        inner = sizes["tp"] * sizes["pp"]  # not both: refused above
        dp = spec.get("dp", None if world is None else world // (cp * inner))
        ranks = None if dp is None else dp * cp
        for key in ("tp", "pp"):
            if world is None or sizes[key] == 1:
                continue
            if world % sizes[key]:
                raise ValueError(
                    f'Unsloth: {FLAG}="{given}": {key}={sizes[key]} must divide the number of ranks (WORLD_SIZE={world}).'
                )
            # ep counts data parallel rows of tp ranks, or the ranks of one stage.
            world //= sizes[key]
        if (world is not None and (world % ep or (ranks is not None and ranks != world))) or (
            ranks is not None and ranks % ep
        ):
            raise ValueError(
                f'Unsloth: {FLAG}="{given}": ep={ep} must divide the number of ranks (dp x cp = '
                f"{ranks if ranks is not None else '?'}, WORLD_SIZE={world}); launch with torchrun "
                f"--nproc-per-node a multiple of {ep}."
            )
    out = {}
    wanted = {
        "tp": sizes["tp"],
        "pp": sizes["pp"],
        "cp": sizes["cp"],
    }
    for key in ("cp_backend", "fsdp", "pp_schedule", "pp_microbatches", "pp_stages_per_rank", "ep"):
        if key in spec:
            wanted[key] = spec[key]
    for key, value in wanted.items():
        current = _legacy_value(key, environ)
        if key in _SIZE_KEYS and current is None and value == 1:
            continue
        if (
            current is not None
            and current != value
            and not (key in _SIZE_KEYS and current == 1 and value == 1)
        ):
            raise ValueError(
                f'Unsloth: {FLAG}="{given}" sets {key}={_format(value)}, but {_LEGACY[key]}='
                f"{environ.get(_LEGACY[key])} asks for something else. Use one of the two forms: unset "
                f"{_LEGACY[key]}, or drop {FLAG}."
            )
        out[_LEGACY[key]] = _format(value)
    return out


def apply_parallel_env(environ = None):
    """`import unsloth` (and `parallelize`): translate UNSLOTH_PARALLEL into the legacy variables. Returns the
    spec, or None when the flag is not set. Idempotent: a second call sees its own values and no conflict."""
    environ = os.environ if environ is None else environ
    raw = environ.get(FLAG)
    if raw is None or not str(raw).strip():
        refuse_ep_composition(environ)
        return None
    spec = parse_parallel_spec(raw)
    if spec.get("auto"):
        from .parallel_auto import check_auto_env
        check_auto_env(environ)
        return spec
    out = translate(spec, environ)
    refuse_ep_composition({**environ, **out}, f'{FLAG}="{spec.describe()}"')
    environ.update(out)
    return spec


def _ep_pair_extra(key, spec, sizes, environ):
    """What a launch with ep and tp, or ep and pp, asks for besides the two."""
    out = [f"cp={sizes['cp']}"] if sizes["cp"] > 1 else []
    other = "pp" if key == "tp" else "tp"
    value = max(sizes[other], _legacy_value(other, environ) or 1)
    if value > 1:
        out.append(f"{other}={value}")
    if spec.get("fsdp") or _legacy_value("fsdp", environ):
        out.append("fsdp=1")
    return out


def refuse_ep_composition(environ = None, source = None):
    """ValueError when UNSLOTH_EP_SIZE meets a refused layout, before any model loads."""
    environ = os.environ if environ is None else environ
    ep = _legacy_value("ep", environ)
    if not isinstance(ep, int) or ep <= 1:
        return  # ep_native.ep_env_size refuses a non-integer value
    others = []
    for key in ("tp", "pp"):
        if (_legacy_value(key, environ) or 1) == 1:
            continue
        both = [
            ("cp", (_legacy_value("cp", environ) or 1) != 1),
            ("fsdp", _legacy_value("fsdp", environ)),
            ("pp", key == "tp" and (_legacy_value("pp", environ) or 1) != 1),
        ]
        others += [
            f"both {_LEGACY[key]}={environ.get(_LEGACY[key])} and {_LEGACY[k]}={environ.get(_LEGACY[k])}"
            for k, on in both
            if on
        ]
    if (_legacy_value("cp", environ) or 1) != 1 and _legacy_value("fsdp", environ):
        others.append(f"both UNSLOTH_CP_SIZE={environ.get('UNSLOTH_CP_SIZE')} and UNSLOTH_FSDP2=1")
    if others:
        given = f"UNSLOTH_EP_SIZE={environ.get('UNSLOTH_EP_SIZE')}" + (
            f" ({source})" if source else ""
        )
        raise ValueError(
            f"Unsloth: {given}: expert parallel (ep) cannot be combined with {', '.join(others)} yet; "
            "expert parallel shards the experts over data / context parallel ranks that each run the whole rest of "
            "the model (whole, or sharded by UNSLOTH_FSDP2=1). "
            "Unset UNSLOTH_EP_SIZE, or the other variables."
        )


_PROCESS_GROUP_BACKENDS = {"cuda": "nccl", "xpu": "cpu:gloo,xpu:xccl"}


def _local_accelerator(torch):
    if (
        os.environ.get("UNSLOTH_FORCE_CPU", "0") == "1"
        and os.environ.get("UNSLOTH_ALLOW_CPU", "0") != "1"
    ):
        return None
    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return None


def bind_local_cuda_device(environ = None):
    """Pin LOCAL_RANK's device; otherwise every rank opens a context on device 0."""
    environ = os.environ if environ is None else environ
    try:
        world = int(environ.get("WORLD_SIZE", "1") or "1")
        local = int(environ["LOCAL_RANK"])
    except (KeyError, ValueError):
        return None
    if world <= 1 or local <= 0 or environ.get("UNSLOTH_FORCE_CPU", "0") == "1":
        return None
    try:
        import torch

        accelerator = _local_accelerator(torch)
        backend = getattr(torch, accelerator) if accelerator is not None else None
        if backend is None or local >= backend.device_count():
            return None
        backend.set_device(local)
    except Exception:
        return None
    return local


ALLOCATOR_ENV = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")


def _allocator_env_value(torch, environ):
    """Value of the first set caching allocator env var, even if empty; None when unset."""
    hip = bool(getattr(torch.version, "hip", None))
    try:
        major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    except ValueError:
        major, minor = 2, 10
    if (major, minor) >= (2, 10):
        # c10/core/AllocatorConfig.cpp from 2.10: the legacy names still come first, on every platform.
        names = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    elif hip:
        # c10/cuda/CUDAAllocatorConfig.h: ROCm builds fall back to the HIP name when the CUDA one is unset.
        names = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
    else:
        names = ("PYTORCH_CUDA_ALLOC_CONF",)
    for name in names:
        if environ.get(name) is not None:
            return environ[name]
    return None


def cuda_started():
    """Whether CUDA (or HIP) has started in this process, without importing torch or starting it."""
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_initialized())
    except Exception:
        return False


def apply_late_allocator_env(before, environ = None):
    """Ranks > 0 start CUDA via bind_local_cuda_device before unsloth_zoo sets expandable_segments,
    so they lacked it; re-apply the ALLOCATOR_ENV vars that changed since before, after the zoo
    import; None if nothing changed or CUDA not started (torch reads env)."""
    environ = os.environ if environ is None else environ
    if all(environ.get(k) == before.get(k) for k in ALLOCATOR_ENV):
        return None
    try:
        import torch

        if not torch.cuda.is_initialized():
            return None
        setter = getattr(torch.cuda.memory, "_set_allocator_settings", None)
        if setter is None:
            return None
        value = _allocator_env_value(torch, environ) or ""
        had = _allocator_env_value(torch, before) or ""
        if "expandable_segments" not in value and "expandable_segments:true" in had.lower():
            value = ",".join(x for x in (value, "expandable_segments:False") if x)
        if not value:
            return None
        with warnings.catch_warnings():
            # torch 2.10+ deprecates the name (FutureWarning) but keeps it as an alias of the accelerator setter.
            warnings.simplefilter("ignore", FutureWarning)
            setter(value)
        return value
    except Exception:
        return None


def env_cp_size(environ = None):
    """UNSLOTH_CP_SIZE (1 when unset); ValueError on a non-positive / non-integer value."""
    environ = os.environ if environ is None else environ
    raw = environ.get("UNSLOTH_CP_SIZE")
    if raw is None or not str(raw).strip():
        return 1
    return _positive("UNSLOTH_CP_SIZE", raw, "UNSLOTH_CP_SIZE")


def env_cp_backend(environ = None):
    """UNSLOTH_CP_BACKEND (None when unset); ValueError outside auto / ulysses / ring."""
    environ = os.environ if environ is None else environ
    raw = environ.get("UNSLOTH_CP_BACKEND")
    if raw is None or not str(raw).strip():
        return None
    low = str(raw).strip().lower()
    if low not in CP_BACKENDS:
        raise ValueError(
            f"Unsloth: UNSLOTH_CP_BACKEND={raw!r} must be one of {', '.join(CP_BACKENDS)}."
        )
    return low


def parallelize(
    dp = None,
    tp = 1,
    pp = 1,
    cp = 1,
    cp_backend = None,
    fsdp = None,
    pp_schedule = None,
    pp_microbatches = None,
    ep = None,
    pp_stages_per_rank = None,
):
    """`UNSLOTH_PARALLEL` from Python: call after `import unsloth` and before `from_pretrained`, on every rank.

        import unsloth
        unsloth.parallelize(tp = 2, cp = 2)

    Returns the resolved {legacy variable: value}. Refused once a model has been loaded under another layout."""
    parts = []
    if dp is not None:
        parts.append(f"dp={dp}")
    for key, value in (("tp", tp), ("pp", pp), ("cp", cp), ("ep", ep)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"Unsloth: parallelize({key} = {value!r}): must be a positive integer."
            )
        if value > 1:
            parts.append(f"{key}={value}")
    if dp is not None and (isinstance(dp, bool) or not isinstance(dp, int) or dp < 1):
        raise ValueError(f"Unsloth: parallelize(dp = {dp!r}): must be a positive integer.")
    if cp_backend is not None:
        parts.append(f"cp_backend={cp_backend}")
    if fsdp is not None:
        parts.append(f"fsdp={1 if fsdp else 0}")
    if pp_schedule is not None:
        parts.append(f"pp_schedule={pp_schedule}")
    if pp_microbatches is not None:
        parts.append(f"pp_microbatches={pp_microbatches}")
    if pp_stages_per_rank is not None:
        parts.append(f"pp_stages_per_rank={pp_stages_per_rank}")
    raw = ",".join(parts)
    spec = parse_parallel_spec(raw, source = "unsloth.parallelize")
    current = os.environ.get(FLAG)
    ours = bool(current) and current == _SET_BY_PARALLELIZE[0]
    from_env = bool(current and current.strip()) and not ours
    if from_env and parse_parallel_spec(current) != spec:
        raise ValueError(
            f'Unsloth: unsloth.parallelize({raw}) disagrees with {FLAG}="{current}" from the environment; '
            "use one of the two."
        )
    # Our own earlier call: undo only what it wrote, so inherited variables it left alone stay.
    prior = dict(_SET_BY_PARALLELIZE[1]) if ours else {}
    environ = dict(os.environ)
    for name, value in prior.items():
        if value is None:
            environ.pop(name, None)
        else:
            environ[name] = value
    resolved = translate(spec, environ)
    # An inherited UNSLOTH_EP_SIZE beside the axes this call sets: refused before anything is written, as
    # `import unsloth` refuses it for UNSLOTH_PARALLEL.
    refuse_ep_composition({**environ, **resolved}, f"unsloth.parallelize({raw})")
    _refuse_after_layout_read(resolved, environ)
    for name, value in prior.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _SET_BY_PARALLELIZE[1] = {name: os.environ.get(name) for name in resolved}
    os.environ.update(resolved)
    os.environ[FLAG] = raw
    _SET_BY_PARALLELIZE[0] = raw
    from .nccl_env import apply_ulysses_graph_register_env

    if apply_ulysses_graph_register_env():
        # Ours too: a later parallelize() without Ulysses undoes it like the layout variables.
        _SET_BY_PARALLELIZE[1].setdefault("NCCL_GRAPH_REGISTER", None)
    _reinstall_after_import()
    return resolved


# The last call's flag value, and what each variable it wrote held before it.
_SET_BY_PARALLELIZE = [None, {}]


# What a loaded model was built for: every setting the load, expert parallel, native FSDP2 and the pipeline read.
_LOAD_KEYS = (
    "pp",
    "tp",
    "cp",
    "cp_backend",
    "ep",
    "fsdp",
    "pp_schedule",
    "pp_microbatches",
    "pp_stages_per_rank",
)


def layout_signature(environ = None):
    """{key: value} of the parallel settings in `environ` (unset sizes 1, fsdp a bool, pp_* only under pp)."""
    environ = os.environ if environ is None else environ
    out = {}
    for key in _LOAD_KEYS:
        value = _legacy_value(key, environ)
        if key in ("pp", "tp", "cp", "ep"):
            value = 1 if value is None else value
        elif key == "fsdp":
            value = value is True
        out[key] = value
    if out["pp"] == 1:
        out.update(pp_schedule = None, pp_microbatches = None, pp_stages_per_rank = None)
    if out["cp"] == 1:
        out["cp_backend"] = None
    return out


def _refuse_after_layout_read(resolved, environ = None):
    """A layout already read (a model loaded) cannot change under it, on any axis."""
    import sys

    tp_env = sys.modules.get("unsloth.models.tp_env")
    if tp_env is None:
        return
    layout = getattr(tp_env, "_LAYOUT", None)
    if layout is getattr(tp_env, "_UNSET", None):
        return
    before = getattr(tp_env, "_LAYOUT_SIGNATURE", None)
    if before is None:
        before = layout_signature()
    environ = os.environ if environ is None else environ
    after = layout_signature({**environ, **resolved})
    changed = [
        f"{key} {before[key]} -> {after[key]}" for key in _LOAD_KEYS if before[key] != after[key]
    ]
    if changed:
        raise RuntimeError(
            "Unsloth: unsloth.parallelize(...) must run before from_pretrained: a model was already loaded"
            f"{f' with {layout}' if layout is not None else ''}, and this call changes {', '.join(changed)}."
        )
    # The same layout: the one read at load stays, so a later call is still checked against it.


def _reinstall_after_import():
    """What `import unsloth` installs from these variables (it already ran when parallelize is called)."""
    import sys

    if "unsloth" not in sys.modules:
        return
    from .fsdp2_launch import apply_unsloth_fsdp2_launch_env, install_native_fsdp2_trainer_init

    apply_unsloth_fsdp2_launch_env()
    install_native_fsdp2_trainer_init()
    from .models.tp_env import install_tensor_parallel_env_trainer_init

    # The layout is read on first use (from_pretrained); one read before this call was refused above unless it
    # matches, and is kept.
    install_tensor_parallel_env_trainer_init()


def _int_env(name):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"Unsloth: {name}={raw!r} must be an integer.") from None
    if value < 1:
        raise ValueError(f"Unsloth: {name}={value} must be >= 1.")
    return value


def _pp_stages_per_rank(schedule, microbatches):
    """UNSLOTH_PP_STAGES_PER_RANK for `schedule` (None: one stage per rank); ValueError for what the env path cannot
    run: a multi-stage schedule is validated for one micro-batch count and has no whole-model replica."""
    v = _int_env("UNSLOTH_PP_STAGES_PER_RANK")
    if schedule not in _MULTI_STAGE_SCHEDULES:
        if v is not None and v != 1:
            raise ValueError(
                f"Unsloth: UNSLOTH_PP_STAGES_PER_RANK={v} needs UNSLOTH_PP_SCHEDULE=interleaved1f1b ({schedule} runs "
                "one stage per rank)."
            )
        return None
    v = 2 if v is None else v
    if v < 2:
        raise ValueError(
            f"Unsloth: UNSLOTH_PP_SCHEDULE={schedule} runs 2 or more stages per rank (UNSLOTH_PP_STAGES_PER_RANK={v})."
        )
    missing = []
    if microbatches is None:
        missing.append(
            "UNSLOTH_PP_MICROBATCHES (pp_microbatches=): the schedule is built for one micro-batch count, "
            "which must divide per_device_train_batch_size"
        )
    keep = os.environ.get("UNSLOTH_PP_KEEP_REPLICA", "1").strip().lower() not in _FALSY
    if keep:
        missing.append(
            "UNSLOTH_PP_KEEP_REPLICA=0: the whole-model replica (generate / merged export after training) needs "
            "one stage per rank; save the adapter instead"
        )
    if missing:
        raise ValueError(
            f"Unsloth: UNSLOTH_PP_SCHEDULE={schedule} also needs " + "; and ".join(missing) + "."
        )
    return v


class ParallelLayout:
    """world = pp x dp x cp x tp; `mesh()` builds (once) the root device mesh, initializing the process group
    if needed. (models/tp_env.TPEnvLayout is this class.)"""

    def __init__(
        self,
        tp,
        dp,
        world,
        fsdp2,
        pp = 1,
        microbatches = None,
        schedule = "gpipe",
        cp = 1,
        cp_backend = None,
        schedule_auto = False,
        ep = 1,
        stages_per_rank = None,
    ):
        self.tp, self.dp, self.world, self.fsdp2 = tp, dp, world, fsdp2
        self.ep = ep  # set only by the Trainer pre-check; read_layout keeps 1
        self.pp, self.microbatches, self.schedule = pp, microbatches, schedule
        # UNSLOTH_PP_SCHEDULE unset: 1F1B, run as GPipe on a step with fewer micro-batches than stages (no
        # fully masked filler rows); an explicit schedule is kept as given.
        self.schedule_auto = schedule_auto
        self.stages_per_rank = stages_per_rank  # interleaved1f1b: stages per pp rank (None: one)
        self.cp, self.cp_backend = cp, cp_backend
        self._mesh = None
        self._grad_mesh = None

    def __repr__(self):
        parts = [f"pp {self.pp}"] if self.pp > 1 else []
        if self.dp > 1:
            parts.append(f"dp {self.dp} ({'native FSDP2' if self.fsdp2 else 'DDP'})")
        if self.cp > 1:
            parts.append(f"cp {self.cp}")
        if self.tp > 1:
            parts.append(f"tp {self.tp}")
        return " x ".join(parts)

    @property
    def env_vars(self):
        """The environment variables that asked for this layout, e.g. "UNSLOTH_PP_SIZE=2 UNSLOTH_TP_SIZE=2"."""
        out = [f"UNSLOTH_PP_SIZE={self.pp}"] if self.pp > 1 else []
        if self.tp > 1:
            out.append(f"UNSLOTH_TP_SIZE={self.tp}")
        if self.cp > 1:
            out.append(f"UNSLOTH_CP_SIZE={self.cp}")
        return " ".join(out)

    @property
    def sharded_loading(self):
        if self.pp > 1:
            return False  # the pipeline split comes first, on whole layers (models/pp_env.py)
        return os.environ.get("UNSLOTH_TP_SHARDED_LOAD", "1").strip().lower() not in _FALSY

    @property
    def dims(self):
        dp_name = "dp_shard" if self.fsdp2 else "dp_replicate"
        dims = [("pp", self.pp), (dp_name, self.dp), ("cp", self.cp), ("tp", self.tp)]
        return [(name, size) for name, size in dims if size > 1]

    def check_backend(self):
        import torch
        import torch.distributed as dist

        if not dist.is_available() or dist.is_initialized():
            return
        accelerator = _local_accelerator(torch)
        if accelerator == "xpu":
            is_xccl_available = getattr(dist, "is_xccl_available", None)
            if is_xccl_available is not None and is_xccl_available():
                return
            raise RuntimeError(
                f"Unsloth: {self.env_vars} ({self}) runs its collectives over XCCL on Intel XPU, but this "
                "PyTorch build has no XCCL backend (torch.distributed.is_xccl_available() is False). Use a "
                "PyTorch XPU build with XCCL (2.8 or newer), or train on one XPU."
            )
        if accelerator != "cuda" or dist.is_nccl_available():
            return
        rocm = getattr(torch.version, "hip", None) is not None
        if (torch.version.cuda is None and not rocm) or not torch.cuda.is_available():
            return  # CPU (gloo) or a non-CUDA accelerator build
        backend, gpus = ("RCCL", "ROCm") if rocm else ("NCCL", "CUDA")
        raise RuntimeError(
            f"Unsloth: {self.env_vars} ({self}) runs its collectives over {backend} on {gpus} GPUs, but this "
            "PyTorch build has no NCCL backend (torch.distributed.is_nccl_available() is False; native Windows "
            f"builds ship without it). Use a PyTorch build with {backend} (Linux or WSL), or train on one GPU."
        )

    def mesh(self):
        if self._mesh is not None:
            return self._mesh
        import torch
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh

        self.check_backend()
        accelerator = _local_accelerator(torch)
        if accelerator is not None:
            getattr(torch, accelerator).set_device(int(os.environ.get("LOCAL_RANK", "0")))
        if not dist.is_initialized():
            # What the Trainer's accelerate state would create; it reuses an existing group.
            from .nccl_env import init_default_process_group
            init_default_process_group(_PROCESS_GROUP_BACKENDS.get(accelerator, "gloo"))
        if dist.get_world_size() != self.world:
            raise RuntimeError(
                f"Unsloth: {self.env_vars} read WORLD_SIZE={self.world}, but the process group has "
                f"{dist.get_world_size()} ranks."
            )
        device = accelerator or "cpu"
        dims = self.dims or [("tp", self.tp)]
        mesh = init_device_mesh(
            device, tuple(size for _, size in dims), mesh_dim_names = tuple(name for name, _ in dims)
        )
        if len(dims) > 1:
            from .models.pp_native import check_mesh_composition
            check_mesh_composition(
                {name: mesh[name] for name, _ in dims}, f"{self.env_vars} ({self})"
            )
        self._mesh = mesh
        if dist.get_rank() == 0:
            what = "pipeline" if self.pp > 1 else "tensor"
            if self.pp > 1 and self.tp > 1:
                what = "pipeline x tensor"
            print(f"Unsloth: {what} parallel from {self.env_vars}: {self} over {self.world} ranks.")
        return mesh

    def _dim(self, name):
        return self.mesh()[name] if any(n == name for n, _ in self.dims) else None

    @property
    def tp_mesh(self):
        return self._dim("tp")

    @property
    def pp_mesh(self):
        return self._dim("pp")

    @property
    def cp_mesh(self):
        return self._dim("cp")

    @property
    def data_mesh(self):
        """The data parallel ranks: they read different rows (cp / tp / pp peers read the same ones)."""
        return self._dim("dp_shard" if self.fsdp2 else "dp_replicate")

    @property
    def grad_size(self):
        return self.dp * self.cp

    @property
    def dp_mesh(self):
        """Mesh gradients reduce over: dp, plus cp when cp > 1 (cp peers hold distinct tokens)."""
        if self.cp == 1:
            return self.data_mesh
        if self.dp == 1:
            return self.cp_mesh
        if self._grad_mesh is None:
            dp_name = "dp_shard" if self.fsdp2 else "dp_replicate"
            self._grad_mesh = self.mesh()[(dp_name, "cp")]._flatten(f"{dp_name}_cp")
        return self._grad_mesh


def read_layout():
    """The layout UNSLOTH_TP_SIZE / UNSLOTH_PP_SIZE (and UNSLOTH_CP_SIZE beside them) ask for, or None."""
    pp = _int_env("UNSLOTH_PP_SIZE") or 1
    tp = _int_env("UNSLOTH_TP_SIZE") or 1
    if pp == 1 and tp == 1:
        return None  # context parallel alone is the CP manager's (context_parallel.py)
    cp = env_cp_size()
    cp_backend = env_cp_backend()
    try:
        world = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError:
        world = 1
    sizes = (("UNSLOTH_PP_SIZE", pp), ("UNSLOTH_CP_SIZE", cp), ("UNSLOTH_TP_SIZE", tp))
    names = " x ".join(name for name, size in sizes if size > 1)
    given = " ".join(f"{name}={size}" for name, size in sizes if size > 1)
    if world % (pp * tp * cp):
        what = (
            "data parallel x tensor parallel"
            if pp == 1
            else "data parallel x pipeline parallel" + (" x tensor parallel" if tp > 1 else "")
        )
        raise ValueError(
            f"Unsloth: {given}: {names} = {pp * tp * cp} must divide the number of ranks (WORLD_SIZE={world}); "
            f"launch with torchrun --nproc-per-node {pp * tp * cp} (or a multiple of {pp * tp * cp} for {what}), or "
            f"unset {' / '.join(name for name in names.split(' x '))}."
        )
    microbatches, schedule, schedule_auto, stages_per_rank = None, "gpipe", False, None
    if pp > 1:
        microbatches = _int_env("UNSLOTH_PP_MICROBATCHES")
        asked = (os.environ.get("UNSLOTH_PP_SCHEDULE") or "").strip()
        # Default 1F1B: on 2x T4 (pp=2, 4-bit LoRA, same micro-batches) it beat GPipe by 6-12% on Llama-3.2-1B
        # and Qwen3.5-2B / 4B and tied on Gemma-4-E2B (bound by its larger last stage), with the same losses
        # and a lower first-stage peak.
        schedule_auto = not asked
        schedule = (asked or DEFAULT_PP_SCHEDULE).lower().replace("-", "")
        schedule = schedule.replace("_", "")
        if schedule not in PP_SCHEDULES:
            raise ValueError(
                f"Unsloth: UNSLOTH_PP_SCHEDULE={os.environ.get('UNSLOTH_PP_SCHEDULE')!r} must be one of "
                f"{PP_SCHEDULES}."
            )
        stages_per_rank = _pp_stages_per_rank(schedule, microbatches)
        if schedule_auto and microbatches is not None and microbatches < pp:
            # Every step would fall back to GPipe: resolve it here so sharded loading records the same schedule.
            schedule = "gpipe"
        if (
            schedule == "1f1b"
            and microbatches is not None
            and microbatches < pp
            and not schedule_auto
        ):
            raise ValueError(
                f"Unsloth: UNSLOTH_PP_SCHEDULE=1f1b needs UNSLOTH_PP_MICROBATCHES >= UNSLOTH_PP_SIZE "
                f"({microbatches} < {pp})."
            )
        from .models.pp_native import _check_torch_pipelining

        try:
            _check_torch_pipelining()
        except RuntimeError as exc:
            raise RuntimeError(
                f"{exc} (UNSLOTH_PP_SIZE={pp}: unset it to run without pipeline parallel.)"
            ) from None
    from .fsdp2_launch import unsloth_fsdp2_requested

    fsdp2 = bool(unsloth_fsdp2_requested())
    backend = os.environ.get("UNSLOTH_FSDP2_BACKEND", "").strip().lower()
    if fsdp2 and backend in ("accelerate", "hf", "transformers"):
        what = "pipeline" if pp > 1 else "tensor"
        raise ValueError(
            f"Unsloth: {given} composes with native FSDP2 only (UNSLOTH_FSDP2=1); "
            f"UNSLOTH_FSDP2_BACKEND={backend} would hand the {what} parallel model to accelerate's FSDP. "
            "Unset UNSLOTH_FSDP2_BACKEND."
        )
    layout = ParallelLayout(
        tp,
        world // (pp * tp * cp),
        world,
        fsdp2,
        pp,
        microbatches,
        schedule,
        cp = cp,
        cp_backend = cp_backend,
        schedule_auto = schedule_auto,
        stages_per_rank = stages_per_rank,
    )
    from .parallel_capabilities import check_layout

    # Layout-only rules before any model loads (ring x tp is refused here, before the tp split).
    check_layout(layout, cells = False, cp_backend = cp_backend)
    layout.check_backend()
    return layout


def describe_trainer_layout(
    trainer,
    layout = None,
    cp_manager = None,
):
    """One line: mesh, schedule, micro-batches, effective batch, CP, attention, checkpointing."""
    world = _dist_value("get_world_size", 1)
    cp = cp_manager.size if cp_manager is not None else getattr(layout, "cp", 1)
    pp = getattr(layout, "pp", 1)
    tp = getattr(layout, "tp", 1)
    dp = getattr(layout, "dp", None) or max(world // max(pp * tp * cp, 1), 1)
    fsdp2 = getattr(layout, "fsdp2", None)
    if fsdp2 is None:
        from .fsdp2_launch import unsloth_fsdp2_native_requested
        try:
            fsdp2 = bool(unsloth_fsdp2_native_requested())
        except Exception:
            fsdp2 = False
    mesh = {
        "pp": pp,
        "dp_replicate": 1 if fsdp2 else dp,
        "dp_shard": dp if fsdp2 else 1,
        "cp": cp,
        "tp": tp,
    }
    parts = [f"mesh ({', '.join(f'{k} {v}' for k, v in mesh.items())}) over {world} ranks"]
    if pp > 1:
        mb = getattr(layout, "microbatches", None)
        parts.append(
            f"pp schedule {getattr(layout, 'schedule', 'gpipe')}"
            f"{' (default)' if getattr(layout, 'schedule_auto', False) else ''}, {mb or 'auto'} micro-batches"
        )
    args = getattr(trainer, "args", None)
    if args is not None:
        bs = getattr(args, "per_device_train_batch_size", 1)
        ga = getattr(args, "gradient_accumulation_steps", 1)
        parts.append(
            f"effective batch {bs} x {ga} accumulation x {dp} data parallel = {bs * ga * dp} rows"
        )
    if cp > 1:
        backend = (
            getattr(cp_manager, "backend", None) or getattr(layout, "cp_backend", None) or "auto"
        )
        parts.append(f"cp backend {backend}")
        if fsdp2 or getattr(cp_manager, "fsdp2_native", False):
            parts.append("FSDP2 shards and reduces over dp_shard x cp")
    model = getattr(trainer, "model", None)
    config = getattr(model, "config", None)
    attention = getattr(config, "_attn_implementation", None)
    if attention:
        parts.append(f"attention {attention}")
    gc = getattr(args, "gradient_checkpointing", None) if args is not None else None
    gc_mode = getattr(model, "_unsloth_gradient_checkpointing", None) or (
        "on" if gc else "off" if gc is not None else "unknown"
    )
    parts.append(f"gradient checkpointing {gc_mode}")
    return "; ".join(parts)


def announce(
    trainer,
    layout = None,
    cp_manager = None,
):
    """Rank 0 prints the resolved layout once per trainer."""
    if getattr(trainer, "__dict__", {}).get("_unsloth_parallel_announced"):
        return None
    line = "Unsloth: parallel layout: " + describe_trainer_layout(trainer, layout, cp_manager) + "."
    try:
        trainer.__dict__["_unsloth_parallel_announced"] = line
    except Exception:
        pass
    if _dist_value("get_rank", 0) == 0:
        print(line)
    return line


def _dist_value(name, default):
    try:
        import torch.distributed as dist
        return getattr(dist, name)() if dist.is_available() and dist.is_initialized() else default
    except Exception:
        return default
