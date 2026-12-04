# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import inspect
import os

import torch

__all__ = ["own_8bit_enabled", "patch_bitsandbytes_optimizers", "ROUTED"]

_MARK = "_unsloth_own_8bit"
ROUTED = {"8bit": 0, "32bit": 0, "multi_tensor": 0}
# read by unsloth/kernels/adam8bit_blockwise.py decay_first
_DECAY_ENV = "UNSLOTH_BNB_DECAY_AFTER_STEP"
_ORIGINAL_32BIT = []
_DECAY_ORDER = []


def own_8bit_enabled():
    value = os.environ.get("UNSLOTH_OWN_8BIT_OPTIM", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


_STAND_IN = []


def _stand_in():
    # Never registered as `bitsandbytes`, which would shadow the real package.
    if not _STAND_IN:
        from ..bnb_shim.bitsandbytes.optim import optimizer as stand_in
        _STAND_IN.append(stand_in)
    return _STAND_IN[0]


_PLAIN = (torch.Tensor, torch.nn.Parameter)


def _installed_decays_after_step(device):
    """bitsandbytes <= 0.50's CUDA Adam kernels decay the weight after the step; #2040 (0.51) decays it first, as
    torch.optim.AdamW. One 1-element step on bitsandbytes' own kernel tells them apart (0.375 vs 0.25); the version
    decides when that cannot run (CUDA graph capture, an unexpected signature)."""
    try:
        if _ORIGINAL_32BIT and not torch.cuda.is_current_stream_capturing():
            with torch.cuda.device(device):
                p, g = torch.ones(1, device = device), torch.ones(1, device = device)
                s1, s2 = torch.zeros(1, device = device), torch.zeros(1, device = device)
                update = _ORIGINAL_32BIT[0]
                update(
                    "adam", g, p, s1, 0.9, 1e-8, 1, 0.5, state2 = s2, beta2 = 0.999, weight_decay = 0.5
                )
                return bool(p.item() > 0.3125)
    except Exception:
        pass
    try:
        import importlib.metadata

        from packaging.version import Version
        return Version(importlib.metadata.version("bitsandbytes")) < Version("0.51.0.dev0")
    except Exception:
        return False


def _match_decay_order(device):
    # once per process, before the first routed step: the kernels follow the installed bitsandbytes' order
    if not _DECAY_ORDER:
        after = _installed_decays_after_step(device)
        _DECAY_ORDER.append(after)
        if after:
            os.environ.setdefault(_DECAY_ENV, "1")


def _kernels_for(p, g, tensors):
    if torch.compiler.is_compiling() or not own_8bit_enabled():
        return None
    if type(p) not in _PLAIN or type(g) not in _PLAIN or p.device.type != "cuda":
        return None
    for t in tensors:
        if t is None:
            continue
        if type(t) not in _PLAIN or t.device != p.device or getattr(t, "is_paged", False):
            return None
    if g.device != p.device or getattr(p, "is_paged", False):
        return None
    if p.dtype not in (torch.float32, torch.float16, torch.bfloat16) or g.dtype != p.dtype:
        return None
    stand_in = _stand_in()
    if stand_in._is_rocm_torch(torch):
        # ROCm steps with IEEE ops, not bitsandbytes' fast math: keep bitsandbytes' ROCm kernel
        return None
    if p.dtype is torch.bfloat16 and not stand_in._bf16_triton_ok(p.device):
        return None
    kernels = stand_in._triton_kernels(p.device)
    if kernels is not None:
        _match_decay_order(p.device)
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
    defaults = {
        k: v.default for k, v in parameters.items() if v.default is not inspect.Parameter.empty
    }

    def bind(args, kwargs):
        if len(args) > len(names) or any(k not in parameters for k in kwargs):
            return None
        a = dict(defaults)
        a.update(zip(names, args))
        a.update(kwargs)
        return a if len(a) == len(names) else None

    return bind


def _route_8bit_blockwise(original):
    bind = _binder(original)

    @functools.wraps(original)
    def optimizer_update_8bit_blockwise(*args, **kwargs):
        a = bind(args, kwargs)
        if a is None:
            return original(*args, **kwargs)
        if (
            a.get("optimizer_name") == "adam"
            and not a.get("skip_zeros", False)
            and a.get("state2") is not None
        ):
            p, g = a["p"], a["g"]
            operands = (
                a["state1"],
                a["state2"],
                a["qmap1"],
                a["qmap2"],
                a["absmax1"],
                a["absmax2"],
            )
            kernels = _kernels_for(p, g, operands)
            if (
                kernels is not None
                and operands[0].dtype == torch.uint8
                and operands[0].is_contiguous()
                and operands[1].is_contiguous()
                and _run_kernel(
                    kernels,
                    kernels.adam_8bit_blockwise_step,
                    (
                        p,
                        g,
                        *operands,
                        _step_int(a["step"]),
                        _scalar(a["lr"]),
                        a["beta1"],
                        a["beta2"],
                        a["eps"],
                        _scalar(a.get("weight_decay", 0.0)),
                        _scalar(a.get("gnorm_scale", 1.0)),
                    ),
                )  # fmt: skip
            ):
                ROUTED["8bit"] += 1
                return None
        return original(*args, **kwargs)

    optimizer_update_8bit_blockwise.__dict__[_MARK] = True
    return optimizer_update_8bit_blockwise


def _route_32bit(original):
    bind = _binder(original)
    if not _ORIGINAL_32BIT:
        _ORIGINAL_32BIT.append(original)

    @functools.wraps(original)
    def optimizer_update_32bit(*args, **kwargs):
        a = bind(args, kwargs)
        if a is None:
            return original(*args, **kwargs)
        if (
            a.get("optimizer_name") == "adam"
            and a.get("state2") is not None
            and not a.get("skip_zeros", False)
            and (a.get("unorm_vec") is None or not a.get("max_unorm", 0.0) > 0.0)
        ):
            p, g = a["p"], a["g"]
            operands = (a["state1"], a["state2"])
            kernels = _kernels_for(p, g, operands)
            if (
                kernels is not None
                and all(t.dtype == torch.float32 and t.is_contiguous() for t in operands)
                and _run_kernel(
                    kernels,
                    kernels.adam_32bit_step,
                    (
                        p,
                        g,
                        *operands,
                        _step_int(a["step"]),
                        _scalar(a["lr"]),
                        a["beta1"],
                        a["beta2"],
                        a["eps"],
                        _scalar(a.get("weight_decay", 0.0)),
                        _scalar(a.get("gnorm_scale", 1.0)),
                    ),
                )  # fmt: skip
            ):
                ROUTED["32bit"] += 1
                return None
        return original(*args, **kwargs)

    optimizer_update_32bit.__dict__[_MARK] = True
    return optimizer_update_32bit


def _route_step(base2, base8):
    # Not on Optimizer8bit: unsloth_zoo and import_fixes replace its step later, dropping this wrapper.
    def step(self, closure = None):
        if (
            not own_8bit_enabled()
            or getattr(self, "is_paged", False)
            or _stand_in()._is_rocm_torch(torch)
        ):
            return base8.step(self, closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            if not self.initialized:
                self.check_overrides()
                self.to_gpu()
                self.initialized = True
            if not _DECAY_ORDER and not torch.compiler.is_compiling():
                device = next(
                    (p.device for g in self.param_groups for p in g["params"] if p.is_cuda), None
                )
                if device is not None:
                    _match_decay_order(device)
            if _stand_in()._multi_tensor_step(self, base2 = base2, base8 = base8):
                ROUTED["multi_tensor"] += 1
                return loss
        base8.step(self)
        return loss

    step.__dict__[_MARK] = True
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
    return patched
