# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import inspect
import os
import weakref

import torch

__all__ = [
    "own_8bit_enabled",
    "patch_bitsandbytes_optimizers",
    "match_installed_decay_order",
    "embedding_state_8bit",
    "v_floor",
    "floors_second_moment",
    "lift_loaded_zeros",
    "ROUTED",
]

_MARK = "_unsloth_own_8bit"
ROUTED = {
    "8bit": 0,
    "32bit": 0,
    "multi_tensor": 0,
    "lion_8bit": 0,
    "lion_32bit": 0,
    "ademamix_8bit": 0,
    "ademamix_32bit": 0,
}
FAMILIES = ("adam", "lion", "ademamix")
# Lion / AdEMAMix launch once per weight: smaller weights are launch bound and keep bitsandbytes' kernel (bit for
# bit the same result). UNSLOTH_OWN_8BIT_MIN_NUMEL=0 routes every size.
MIN_PER_WEIGHT_NUMEL = int(os.environ.get("UNSLOTH_OWN_8BIT_MIN_NUMEL", str(1 << 20)))
_SWITCH = {}
_DECAY_ENV = "UNSLOTH_BNB_DECAY_AFTER_STEP"
_ORIGINAL_32BIT = []
_DECAY_ORDER = []
_LION_DECAY = []


def _enabled_families():
    """UNSLOTH_OWN_8BIT_OPTIM: 1 (default) routes every family, 0 none, or a comma-separated list of
    families ("adam,lion") routes those. Read per call."""
    raw = os.environ.get("UNSLOTH_OWN_8BIT_OPTIM", "1")
    families = _SWITCH.get(raw)
    if families is None:
        value = raw.strip().lower()
        if value in ("0", "false", "no", "off"):
            families = frozenset()
        elif value in ("1", "true", "yes", "on", ""):
            families = frozenset(FAMILIES)
        else:
            families = frozenset(x.strip() for x in value.split(",")) & frozenset(FAMILIES)
        _SWITCH[raw] = families
    return families


def own_8bit_enabled(family = "adam"):
    return family in _enabled_families()


_STAND_IN = []


def _stand_in():
    # Never registered as `bitsandbytes`, which would shadow the real package.
    if not _STAND_IN:
        from ..bnb_shim.bitsandbytes.optim import optimizer as stand_in
        _STAND_IN.append(stand_in)
    return _STAND_IN[0]


_PLAIN = (torch.Tensor, torch.nn.Parameter)
_ROCM = [None]  # torch is a ROCm build: per process
# ROCm archs whose Triton backend compiles the Adam kernels (gfx1030's fails, which would only print a fallback)
_ROCM_ROUTE_ARCHS = ("gfx11", "gfx12", "gfx90a", "gfx94", "gfx95")
_ROCM_ARCH_OK = {}


def _rocm():
    if _ROCM[0] is None:
        _ROCM[0] = bool(_stand_in()._is_rocm_torch(torch))
    return _ROCM[0]


def _rocm_arch_ok(device):
    """ROCm Adam route for this device: bitsandbytes' ROCm 8-bit Adam launches one slow kernel per weight
    (0.3 s a step for 17M LoRA weights on a 7900 XTX), Unsloth's multi-tensor launch steps them in one."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    ok = _ROCM_ARCH_OK.get(index)
    if ok is None:
        try:
            arch = (
                str(torch.cuda.get_device_properties(index).gcnArchName)
                .split(":", 1)[0]
                .strip()
                .lower()
            )
        except Exception:
            arch = ""
        ok = _ROCM_ARCH_OK[index] = arch.startswith(_ROCM_ROUTE_ARCHS)
    return ok


def _native_32bit():
    # bitsandbytes' own optimizer_update_32bit, under the routing wrapper if it is installed
    if _ORIGINAL_32BIT:
        return _ORIGINAL_32BIT[0]
    import sys

    fn = getattr(sys.modules.get("bitsandbytes.functional"), "optimizer_update_32bit", None)
    return getattr(fn, "__wrapped__", fn) if getattr(fn, _MARK, False) else fn


def _installed_decay_order(device):
    """Which side of the step an installed bitsandbytes' CUDA Adam decays the weight on: "after" (<= 0.50) or
    "first" (>= 0.51, as torch.optim.AdamW; builds on either side of the change share a version string).
    One 1-element float32 step on bitsandbytes' own kernel gives 0.375 or 0.25. "retry" while that cannot run now
    (a CUDA graph capture on that device, out of memory), "unknown" when it cannot run at all."""
    update = _native_32bit()
    if update is None:
        return "unknown"
    if _tracing():
        return "retry"
    try:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return "retry"
            f32 = dict(device = device, dtype = torch.float32)
            p, g = torch.ones(1, **f32), torch.ones(1, **f32)
            s1, s2 = torch.zeros(1, **f32), torch.zeros(1, **f32)
            update("adam", g, p, s1, 0.9, 1e-8, 1, 0.5, state2 = s2, beta2 = 0.999, weight_decay = 0.5)
            value = p.item()
    except torch.cuda.OutOfMemoryError:
        return "retry"
    except Exception:
        return "retry" if _tracing() else "unknown"
    if abs(value - 0.375) < 1e-3:
        return "after"
    if abs(value - 0.25) < 1e-3:
        return "first"
    return "unknown"  # neither order (NaN, inf, an unchanged weight): never route


def _tracing():
    """torch.compile / FakeTensorMode: the probe's tensors would not run, so its result means nothing yet."""
    if torch.compiler.is_compiling():
        return True
    try:
        from torch._guards import detect_fake_mode
        return detect_fake_mode() is not None
    except Exception:
        return False


def match_installed_decay_order(device):
    """True once Unsloth's Adam kernels follow the installed bitsandbytes' decay order (probed once per process; sets
    UNSLOTH_BNB_DECAY_AFTER_STEP=1 for the old order unless already set). False: keep bitsandbytes' own kernel for
    this step (order not known yet, or never knowable)."""
    if not _DECAY_ORDER:
        order = _installed_decay_order(device)
        if order == "retry":
            return False
        _DECAY_ORDER.append(order)
        if order == "after":
            os.environ.setdefault(_DECAY_ENV, "1")
        import sys

        for name in (
            "unsloth.kernels.adam8bit_blockwise",
            "unsloth.optimizers.bf16_stochastic_rounding",
        ):
            reset = getattr(sys.modules.get(name), "reset_decay_order", None)
            if reset is not None:
                reset()
    return _DECAY_ORDER[0] in ("after", "first")


# Operands _kernels_for accepted, by id of the first state tensor. Later calls skip the type / device / paging
# checks; operand identity and addresses are rechecked by the kernel step (launch plan or _check).
_VERDICTS = {}


def _installed_lion_decay(device):
    """How an installed bitsandbytes' 32-bit Lion applies weight decay: "decoupled" (0.50+, p * (1 - lr * wd), as its
    8-bit kernel and Unsloth's) or "l2" (<= 0.49: wd * p added to the gradient). One 1-element float32 step with a zero
    gradient gives 0.75 or 0.5. "retry" while that cannot run now, "unknown" when it cannot run at all."""
    update = _native_32bit()
    if update is None:
        return "unknown"
    if _tracing():
        return "retry"
    try:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return "retry"
            f32 = dict(device = device, dtype = torch.float32)
            p, g, s1 = torch.ones(1, **f32), torch.zeros(1, **f32), torch.zeros(1, **f32)
            update("lion", g, p, s1, 0.9, 0.0, 1, 0.5, None, 0.99, weight_decay = 0.5)
            value = p.item()
            return "decoupled" if value == 0.75 else ("l2" if value == 0.5 else "unknown")
    except torch.cuda.OutOfMemoryError:
        return "retry"
    except Exception:
        return "unknown"


def _lion_decoupled(device):
    """True when the installed bitsandbytes' 32-bit Lion decays the weight as Unsloth's kernel does (probed once)."""
    if not _LION_DECAY:
        decay = _installed_lion_decay(device)
        if decay == "retry":
            return False
        _LION_DECAY.append(decay)
    return _LION_DECAY[0] == "decoupled"


def _kernels_for(
    p,
    g,
    tensors,
    family = "adam",
):
    if torch.compiler.is_compiling() or family not in _enabled_families():
        return None
    owner = tensors[0]
    key = id(owner)
    seen = _VERDICTS.get(key)
    if (
        seen is not None
        and seen[0]() is owner
        and seen[1]() is p
        and seen[2] == family
        and type(g) in _PLAIN
        and g.dtype is p.dtype is seen[3]
    ):
        stand_in = _stand_in()
        device = seen[4]
        if family == "adam":
            kernels = stand_in._triton_kernels(device)
        else:
            kernels = stand_in._lion_ademamix_kernels(device)
        if kernels is not None and not match_installed_decay_order(device):
            return None
        return kernels
    if type(p) not in _PLAIN or type(g) not in _PLAIN:
        return None
    device = p.device
    if device.type != "cuda" or g.device != device or getattr(p, "is_paged", False):
        return None
    for t in tensors:
        if t is None:
            continue
        if type(t) not in _PLAIN or t.device != device or getattr(t, "is_paged", False):
            return None
    if p.dtype not in (torch.float32, torch.float16, torch.bfloat16) or g.dtype != p.dtype:
        return None
    stand_in = _stand_in()
    if _rocm() and (family != "adam" or not _rocm_arch_ok(device)):
        # ROCm: Adam on the archs above only (Lion / AdEMAMix there are unmeasured)
        return None
    if p.dtype is torch.bfloat16 and not stand_in._bf16_triton_ok(device):
        return None
    if family == "adam":
        kernels = stand_in._triton_kernels(device)
    else:
        kernels = stand_in._lion_ademamix_kernels(device)
    # AdEMAMix follows the installed decay order; Lion takes the same gate
    if kernels is not None and not match_installed_decay_order(device):
        return None
    if kernels is not None and owner is not None:

        def drop(ref, key = key):
            old = _VERDICTS.get(key)
            if old is not None and old[0] is ref:
                del _VERDICTS[key]

        _VERDICTS[key] = (
            weakref.ref(owner, drop),
            weakref.ref(p),
            family,
            p.dtype,
            device,
        )
    return kernels


def _scalar(value):
    return float(value) if torch.is_tensor(value) else value


def _step_int(step):
    return int(step.item()) if torch.is_tensor(step) else int(step)


def _run_kernel(kernels, fn, args):
    try:
        fn(*args)
        return True
    except Exception as error:
        name = type(error).__name__
        if name in ("Adam8bitUnsupported", "Adam8bitUsageError"):
            return False
        if not _stand_in()._triton_failed(error):
            raise
        return False


def _binder(original):
    """Bind args by name: cheaper than Signature.bind on this per-weight, per-step path."""
    parameters = inspect.signature(original).parameters
    names = tuple(parameters)
    n = len(names)
    defaults = tuple(
        (k, v.default) for k, v in parameters.items() if v.default is not inspect.Parameter.empty
    )

    def bind(args, kwargs):
        if len(args) > n:
            return None
        a = dict(zip(names, args))
        if kwargs:
            for k in kwargs:
                if k not in parameters or k in a:
                    return None
            a.update(kwargs)
        if len(a) < n:
            for k, v in defaults:
                if k not in a:
                    a[k] = v
        return a if len(a) == n else None

    return bind


def _contiguous(*tensors):
    return all(t.is_contiguous() for t in tensors)


def _adam_8bit(a):
    if a.get("state2") is None:
        return False
    p, g = a["p"], a["g"]
    operands = (a["state1"], a["state2"], a["qmap1"], a["qmap2"], a["absmax1"], a["absmax2"])
    kernels = _kernels_for(p, g, operands, "adam")
    return (
        kernels is not None
        and operands[0].dtype == torch.uint8
        and _contiguous(*operands[:2])
        and _run_kernel(
            kernels,
            kernels.adam_8bit_blockwise_step,
            (p, g, *operands, _step_int(a["step"]), _scalar(a["lr"]), a["beta1"], a["beta2"], a["eps"],
             _scalar(a.get("weight_decay", 0.0)), _scalar(a.get("gnorm_scale", 1.0)))
            # s2_product_fma None, v_floor: only for 8-bit embedding state
            + ((None, True) if v_floor(p) else ()),
        )
    )  # fmt: skip


def _lion_8bit(a):
    if a.get("state2") is not None or a["p"].numel() < MIN_PER_WEIGHT_NUMEL:
        return False
    p, g = a["p"], a["g"]
    operands = (a["state1"], a["qmap1"], a["absmax1"])
    kernels = _kernels_for(p, g, operands, "lion")
    return kernels is not None and _run_kernel(
        kernels,
        kernels.lion_8bit_blockwise_step,
        (p, g, *operands, _step_int(a["step"]), _scalar(a["lr"]), a["beta1"], a["beta2"],
         _scalar(a.get("weight_decay", 0.0)), _scalar(a.get("gnorm_scale", 1.0))),
    )  # fmt: skip


def _ademamix_8bit(a):
    p, g = a["p"], a["g"]
    # n % 256 != 0: bitsandbytes' slow-EMA absmax slot overlaps the fast EMA's last block, Unsloth keeps
    # absmax1[1, b]; stay on bitsandbytes so a weight never mixes layouts. is_compiling first: no shape guard.
    if (
        a.get("state2") is None
        or torch.compiler.is_compiling()
        or p.numel() % 256
        or p.numel() < MIN_PER_WEIGHT_NUMEL
    ):
        return False
    operands = (a["state1"], a["state2"], a["qmap1"], a["qmap2"], a["absmax1"], a["absmax2"])
    kernels = _kernels_for(p, g, operands, "ademamix")
    return kernels is not None and _run_kernel(
        kernels,
        kernels.ademamix_8bit_blockwise_step,
        (p, g, *operands, _step_int(a["step"]), _scalar(a["lr"]), a["beta1"], a["beta2"],
         a.get("beta3", 0.0), a.get("alpha", 0.0), a["eps"], _scalar(a.get("weight_decay", 0.0)),
         _scalar(a.get("gnorm_scale", 1.0))),
    )  # fmt: skip


def _adam_32bit(a):
    if a.get("state2") is None:
        return False
    p, g = a["p"], a["g"]
    operands = (a["state1"], a["state2"])
    kernels = _kernels_for(p, g, operands, "adam")
    return (
        kernels is not None
        and all(t.dtype == torch.float32 and t.is_contiguous() for t in operands)
        and _run_kernel(
            kernels,
            kernels.adam_32bit_step,
            (p, g, *operands, _step_int(a["step"]), _scalar(a["lr"]), a["beta1"], a["beta2"], a["eps"],
             _scalar(a.get("weight_decay", 0.0)), _scalar(a.get("gnorm_scale", 1.0))),
        )
    )  # fmt: skip


def _lion_32bit(a):
    if a.get("state2") is not None or a["p"].numel() < MIN_PER_WEIGHT_NUMEL:
        return False
    p, g = a["p"], a["g"]
    kernels = _kernels_for(p, g, (a["state1"],), "lion")
    if kernels is None or (
        _scalar(a.get("weight_decay", 0.0)) > 0.0 and not _lion_decoupled(p.device)
    ):
        # bitsandbytes <= 0.49 32-bit Lion adds wd * p to the gradient
        return False
    return _run_kernel(
        kernels,
        kernels.lion_32bit_step,
        (p, g, a["state1"], _step_int(a["step"]), _scalar(a["lr"]), a["beta1"], a.get("beta2", 0.0),
         _scalar(a.get("weight_decay", 0.0)), _scalar(a.get("gnorm_scale", 1.0))),
    )  # fmt: skip


def _ademamix_32bit(a):
    if a.get("state2") is None or a["p"].numel() < MIN_PER_WEIGHT_NUMEL:
        return False
    p, g = a["p"], a["g"]
    operands = (a["state1"], a["state2"])
    kernels = _kernels_for(p, g, operands, "ademamix")
    return kernels is not None and _run_kernel(
        kernels,
        kernels.ademamix_32bit_step,
        (p, g, *operands, _step_int(a["step"]), _scalar(a["lr"]), a["beta1"], a.get("beta2", 0.0),
         a.get("beta3", 0.0), a.get("alpha", 0.0), a["eps"], _scalar(a.get("weight_decay", 0.0)),
         _scalar(a.get("gnorm_scale", 1.0))),
    )  # fmt: skip


# optimizer_name -> (route, ROUTED key). Other names (momentum, rmsprop, adagrad, lamb, lars) stay on bitsandbytes.
_ROUTES_8BIT = {
    "adam": (_adam_8bit, "8bit"),
    "lion": (_lion_8bit, "lion_8bit"),
    "ademamix": (_ademamix_8bit, "ademamix_8bit"),
}
_ROUTES_32BIT = {
    "adam": (_adam_32bit, "32bit"),
    "lion": (_lion_32bit, "lion_32bit"),
    "ademamix": (_ademamix_32bit, "ademamix_32bit"),
}


_EMBEDDING_ENV = "UNSLOTH_OWN_8BIT_EMBEDDING_STATE"


def _embedding_8bit_wanted():
    """UNSLOTH_OWN_8BIT_EMBEDDING_STATE=0 keeps the Trainer's 32-bit embedding state. Read per call."""
    return os.environ.get(_EMBEDDING_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _trainer_embedding_override(mng, override):
    """True when override is the {"optim_bits": 32} the Trainer registers on an nn.Embedding weight
    (bitsandbytes' StableEmbedding and per-parameter override_config calls keep theirs)."""
    if type(override) is not dict or override != {"optim_bits": 32}:
        return False
    for module, attr, config in getattr(mng, "module_weight_config_triple", ()):
        if config is override:
            return (
                attr == "weight"
                and isinstance(module, torch.nn.Embedding)
                and type(module).__name__ != "StableEmbedding"
            )
    return False


# Weights given 8-bit embedding state: id -> weakref. Their second moment keeps a nonzero code while positive.
_V_FLOOR = {}


def _mark_v_floor(p):
    key = id(p)
    old = _V_FLOOR.get(key)
    if old is not None and old() is p:
        return

    def drop(ref, key = key):
        if _V_FLOOR.get(key) is ref:
            del _V_FLOOR[key]

    _V_FLOOR[key] = weakref.ref(p, drop)


def floors_second_moment():
    """8-bit Adam / AdEMAMix keep a positive second moment on a nonzero code. bitsandbytes' CUDA kernels do not: a weight
    whose gradient stops (an expert no token is routed to) then steps by m / eps, hundreds of times the learning rate.
    UNSLOTH_8BIT_SECOND_MOMENT_FLOOR=0 keeps bitsandbytes' encoding bit for bit."""
    value = os.environ.get("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "1")
    return value.strip().lower() not in ("0", "false", "no", "off")


def v_floor(p):
    """True when p's 8-bit step keeps a positive second moment off the zero code. A small one shares its 256-element
    block's absmax with large ones (rare token rows, experts that get few tokens), so it can encode to 0 while m does
    not, and m / eps then throws the weight far off. Without the floor only weights embedding_state_8bit marked."""
    if floors_second_moment():
        return True
    ref = _V_FLOOR.get(id(p))
    return ref is not None and ref() is p


def _own_kernels_step(device, dtype):
    stand_in = _stand_in()
    if stand_in._is_rocm_torch(torch) or stand_in._triton_kernels(device) is None:
        return False
    return dtype is not torch.bfloat16 or stand_in._bf16_triton_ok(device)


def _param_on_own_kernel_device(p):
    """CUDA, not ROCm, with the Triton kernels loadable for p's dtype: where the floored kernel steps the
    weight (installed bitsandbytes' own CUDA kernel, the fallback otherwise, has no floor)."""
    return bool(p.is_cuda) and _own_kernels_step(p.device, p.dtype)


def plans_embedding_state_8bit(p, device = None):
    """embedding_state_8bit's answer before the optimizer exists. device: where p will train, if not yet moved."""
    if not own_8bit_enabled("adam") or not _embedding_8bit_wanted():
        return False
    if device is None:
        return _param_on_own_kernel_device(p)
    device = torch.device(device)
    return device.type == "cuda" and _own_kernels_step(device, p.dtype)


def embedding_state_8bit(optimizer, gindex, pindex, config):
    """Under 8-bit Adam / AdamW, give the Trainer's nn.Embedding weights (and a lm_head tied to one) 8-bit
    blockwise state instead of the 32-bit override when Unsloth's own 8-bit kernel steps them: on a
    150k-vocabulary model the 32-bit moments are ~1.2 GB of a 0.6B full finetune. config is the merged
    get_config dict; returned (updated in place)."""
    if (
        config.get("optim_bits") != 32
        or getattr(getattr(optimizer, "args", None), "optim_bits", 32) != 8
    ):
        return config
    if (
        getattr(optimizer, "optimizer_name", None) != "adam"
        or getattr(optimizer, "is_paged", False)
        # skip_zeros steps on bitsandbytes' own kernel, which has no floor
        or config.get("skip_zeros", False)
        or not own_8bit_enabled("adam")
        or not _embedding_8bit_wanted()
    ):
        return config
    mng = getattr(optimizer, "mng", None)
    if mng is None:
        return config
    p = optimizer.param_groups[gindex]["params"][pindex]
    override = mng.pid2config.get(id(p))
    if override is None:
        override = mng.index2config.get((gindex, pindex))
    if _trainer_embedding_override(mng, override) and _param_on_own_kernel_device(p):
        config["optim_bits"] = 8
        _mark_v_floor(p)
    return config


def _embedding_get_config(original):
    @functools.wraps(original)
    def get_config(self, gindex, pindex, group):
        return embedding_state_8bit(self, gindex, pindex, original(self, gindex, pindex, group))

    get_config.__dict__[_MARK] = True
    return get_config


# id(paged state tensor) -> (weakref to it, its CUDA alias): one alias per buffer, so verdicts and launch plans keyed
# on the state tensor stay valid from step to step.
_PAGED_ALIASES = {}


# torch < 2.9 imports on the memory's device (managed: where it was allocated), not the requested one.
_CAI_ON_REQUESTED_DEVICE = tuple(
    int(x) for x in torch.__version__.split("+")[0].split(".")[:2] if x.isdigit()
) >= (2, 9)


_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9


def _pointer_device(ptr):
    """The device a CUDA pointer was allocated on (managed memory: the device current then), which torch < 2.9
    imports a __cuda_array_interface__ onto before any .to(device); None if it cannot be queried."""
    import ctypes
    import sys

    try:
        name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        lib = ctypes.WinDLL(name) if sys.platform == "win32" else ctypes.CDLL(name)
        value = ctypes.c_int()
        attribute = _CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL
        if lib.cuPointerGetAttribute(ctypes.byref(value), attribute, ctypes.c_uint64(ptr)) != 0:
            return None
        return value.value
    except Exception:
        return None


class _ManagedMapping:
    """Holds the storage, not the state tensor, so the alias cache does not keep the state alive."""

    def __init__(self, t):
        self.storage = t.untyped_storage()
        self.__cuda_array_interface__ = {
            "shape": (t.numel() * t.element_size(),),
            "typestr": "|u1",
            "data": (t.data_ptr(), False),
            "version": 3,
            "strides": None,
        }


def _paged_alias(t, device):
    """A CUDA tensor over paged state `t` (managed memory on a CPU-typed tensor) on `device`, or None."""
    key = id(t)
    seen = _PAGED_ALIASES.get(key)
    if seen is not None and seen[0]() is t:
        return seen[1]
    alias = None
    # torch < 2.9 would copy memory of another device with .to(device): import only memory of `device`. The device
    # is always explicit, so a default device (torch.set_default_device / with torch.device) is never the target.
    if (
        t.is_contiguous()
        and t.numel() > 0
        and (_CAI_ON_REQUESTED_DEVICE or _pointer_device(t.data_ptr()) == device.index)
    ):
        try:
            with torch.cuda.device(device):
                raw = torch.as_tensor(_ManagedMapping(t), device = device)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            raw = None
        if raw is not None and raw.data_ptr() == t.data_ptr() and raw.device == device:
            alias = raw.view(t.dtype).view(t.shape)

    def drop(ref, key = key):
        old = _PAGED_ALIASES.get(key)
        if old is not None and old[0] is ref:
            del _PAGED_ALIASES[key]

    _PAGED_ALIASES[key] = (weakref.ref(t, drop), alias)
    return alias


def _paged_on_device(a):
    """bitsandbytes steps paged state one weight at a time with its own kernel (a weight it steps alone: a
    sharded FSDP2 / tensor parallel local shard, or a paged step the one-launch route declined). Hand Unsloth's
    kernel the same managed memory through a CUDA alias on the weight's device, so it steps that weight in
    place as bitsandbytes' kernel would (same pages, same prefetch and fences around it). Unchanged when the
    state is not paged or cannot be aliased (then the kernel gate keeps bitsandbytes)."""
    if torch.compiler.is_compiling():
        return a  # before reading is_paged, which would add a guard (and a recompile) to the traced graph
    keys = [k for k in ("state1", "state2") if getattr(a.get(k), "is_paged", False)]
    if not keys:
        return a
    p = a.get("p")
    if (
        type(p) not in _PLAIN
        or p.device.type != "cuda"
        or a.get("optimizer_name") not in _enabled_families()
        or _tracing()
    ):
        return a
    stand_in = _stand_in()
    paged_on = getattr(stand_in, "_paged_on", None)
    concurrent = getattr(stand_in, "_concurrent_managed_access", None)
    if paged_on is None or concurrent is None or not concurrent(p.device):
        return a
    out = dict(a)
    for k in keys:
        if not paged_on(a[k], p.device):
            return a
        alias = _paged_alias(a[k], p.device)
        if alias is None:
            return a
        out[k] = alias
    return out


def lift_zero_second_moment(state1, state2, qmap1):
    """The floor for codes another kernel wrote (bitsandbytes' own, a checkpoint from before the floor): a zero second
    moment beside a nonzero first one becomes the smallest code. state1 may hold AdEMAMix's two moments."""
    if not all(torch.is_tensor(t) for t in (state1, state2, qmap1)) or not floors_second_moment():
        return
    if state1.dtype != torch.uint8 or state2.dtype != torch.uint8 or not state2.numel():
        return
    with torch.no_grad():
        zero = (qmap1 == 0).to(torch.uint8).argmax().to(device = state1.device, dtype = torch.uint8)
        moving = state1 != zero
        if state1.numel() == 2 * state2.numel():
            moving = moving.reshape(2, -1).any(0)
        elif state1.numel() != state2.numel():
            return
        moving = moving.reshape(state2.shape).to(state2.device)
        state2.masked_fill_(moving & (state2 == 0), 1)


def lift_loaded_zeros(optimizer):
    """Before the first step after a load, for the states of an 8-bit bitsandbytes Adam or AdEMAMix. True if hooked."""
    if getattr(optimizer, "optimizer_name", None) not in ("adam", "ademamix"):
        return False
    if _lift_before_step not in optimizer._optimizer_step_pre_hooks.values():
        optimizer.register_step_pre_hook(_lift_before_step)
    optimizer.__dict__[_LIFTED] = False
    return True


_LIFTED = "_unsloth_v_floor_lifted"


def _lift_before_step(optimizer, args, kwargs):
    if optimizer.__dict__.get(_LIFTED) is not False:
        return
    optimizer.__dict__[_LIFTED] = True
    if len(optimizer._optimizer_step_pre_hooks) == 1:
        # Alone: gone after its one use, since the step folds the gradient clipping in only without hooks. A new dict,
        # because torch is iterating over this one.
        optimizer._optimizer_step_pre_hooks = type(optimizer._optimizer_step_pre_hooks)()
    for state in optimizer.state.values():
        s1, s2, qmap = (
            getattr(state.get(k), "_local_tensor", state.get(k))
            for k in ("state1", "state2", "qmap1")
        )
        lift_zero_second_moment(s1, s2, qmap)


def _route_8bit_blockwise(original):
    bind = _binder(original)

    @functools.wraps(original)
    def optimizer_update_8bit_blockwise(*args, **kwargs):
        a = bind(args, kwargs)
        if a is not None and not a.get("skip_zeros", False):
            step, counter = _ROUTES_8BIT.get(a.get("optimizer_name"), (None, None))
            if step is not None and step(_paged_on_device(a)):
                ROUTED[counter] += 1
                return None
        out = original(*args, **kwargs)
        if a is not None and a.get("optimizer_name") in ("adam", "ademamix"):
            a = _paged_on_device(a)
            lift_zero_second_moment(a.get("state1"), a.get("state2"), a.get("qmap1"))
        return out

    optimizer_update_8bit_blockwise.__dict__[_MARK] = True
    return optimizer_update_8bit_blockwise


def _unit_scale(scale):
    return type(scale) in (int, float) and scale == 1.0


def _route_32bit(original):
    bind = _binder(original)
    if not _ORIGINAL_32BIT:
        _ORIGINAL_32BIT.append(original)

    @functools.wraps(original)
    def optimizer_update_32bit(*args, **kwargs):
        a = bind(args, kwargs)
        if (
            a is not None
            and not a.get("skip_zeros", False)
            and (a.get("unorm_vec") is None or not a.get("max_unorm", 0.0) > 0.0)
            # half-precision grads: unit scale only (bnb rounds clipped ones); tensor scales are never read on host
            and (a["g"].dtype is torch.float32 or _unit_scale(a.get("gnorm_scale", 1.0)))
        ):
            step, counter = _ROUTES_32BIT.get(a.get("optimizer_name"), (None, None))
            if step is not None and step(_paged_on_device(a)):
                ROUTED[counter] += 1
                return None
        return original(*args, **kwargs)

    optimizer_update_32bit.__dict__[_MARK] = True
    return optimizer_update_32bit


def _fence_paged(optimizer):
    """bitsandbytes' paged step fences the current device only: also fence the devices its weights stepped on, so the
    host may read managed state right after step() as on one GPU. Nothing extra when they are the current device."""
    if not torch.cuda.is_available():
        return
    current = torch.cuda.current_device()
    devices = {
        p.device
        for g in optimizer.param_groups
        for p in g["params"]
        if p.grad is not None and p.is_cuda and p.device.index not in (None, current)
    }
    for device in devices:
        torch.cuda.synchronize(device)


def _flush_pending_clip(optimizer):
    # a clip_grad_norm_ multiply the stand-in deferred to this step, applied before a route that does not fold it in
    if "_unsloth_pending_clip" in optimizer.__dict__:
        _stand_in().flush_pending_clip(optimizer)


def _route_step(base2, base8):
    # Not on Optimizer8bit: unsloth_zoo and import_fixes replace its step later, dropping this wrapper.
    def step(self, closure = None):
        # Paged optimizers under torch.compile go straight to bitsandbytes, as before they were routed: the launch
        # declines while compiling anyway, and the device lookup below would add a graph break.
        if not own_8bit_enabled() or (
            getattr(self, "is_paged", False) and torch.compiler.is_compiling()
        ):
            if not torch.compiler.is_compiling():
                _flush_pending_clip(self)
            return base8.step(self, closure)
        loss = None
        if closure is not None:
            # a deferred clip multiply belongs to the gradients before the closure's backward
            _flush_pending_clip(self)
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            if not self.initialized:
                self.check_overrides()
                self.to_gpu()
                self.initialized = True
            # the device of the weights the launch would step, for the decay-order probe. Paged: of the weights with
            # gradients (the fence below needs it). Unpaged: the first CUDA weight's, as before, so a compiled
            # caller does not guard on gradient presence.
            paged = getattr(self, "is_paged", False)
            device = next(
                (
                    p.device
                    for g in self.param_groups
                    for p in g["params"]
                    if p.is_cuda and (not paged or p.grad is not None)
                ),
                None,
            )
            if (
                device is None
                or ((not _rocm() or _rocm_arch_ok(device)) and match_installed_decay_order(device))
            ) and _stand_in()._multi_tensor_step(self, base2 = base2, base8 = base8):
                ROUTED["multi_tensor"] += 1
                launched = self.__dict__.get("_unsloth_multi_tensor_device")
                if launched is not None and getattr(self, "is_paged", False):
                    # as bitsandbytes' paged step: the host may read managed state right after step(). The device
                    # the launch ran on (weights with gradients), not the first weight's.
                    torch.cuda.synchronize(launched)
                return loss
            # bitsandbytes' own step reads the gradients: give them the deferred clip multiply first
            _flush_pending_clip(self)
        base8.step(self)
        if paged:
            _fence_paged(self)
        return loss

    step.__dict__[_MARK] = True
    # its own code: a functools.wraps decorator copies the marks but not this code (deferred clipping checks it)
    step.__dict__["_unsloth_own_8bit_code"] = step.__code__
    step.__qualname__ = "Optimizer2State.step"
    return step


def patch_bitsandbytes_optimizers():
    import sys

    module = sys.modules.get("bitsandbytes")
    if module is None or getattr(module, "__unsloth_shim__", False):
        return False
    try:
        import bitsandbytes.functional as F
        import bitsandbytes.optim.optimizer as bnb_optimizer
    except Exception:
        return False
    base2 = getattr(bnb_optimizer, "Optimizer2State", None)
    base8 = getattr(bnb_optimizer, "Optimizer8bit", None)
    if base2 is None or base8 is None:
        return False
    patched = False
    for name, route in (
        ("optimizer_update_8bit_blockwise", _route_8bit_blockwise),
        ("optimizer_update_32bit", _route_32bit),
    ):
        fn = getattr(F, name, None)
        if callable(fn) and not getattr(fn, _MARK, False):
            setattr(F, name, route(fn))
            patched = True
    if "step" not in base2.__dict__ and callable(getattr(base8, "step", None)):
        base2.step = _route_step(base2, base8)
        patched = True
    get_config = base8.__dict__.get("get_config")
    if callable(get_config) and not getattr(get_config, _MARK, False):
        base8.get_config = _embedding_get_config(get_config)
        patched = True
    return patched
