# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Steps an installed bitsandbytes' Adam / AdamW on Unsloth's Triton kernels, keeping its classes and state."""

import functools
import inspect
import os

import torch

__all__ = ["own_8bit_enabled", "patch_bitsandbytes_optimizers", "ROUTED"]

_MARK = "_unsloth_own_8bit"
ROUTED = {"8bit": 0, "32bit": 0, "multi_tensor": 0}


def own_8bit_enabled():
    value = os.environ.get("UNSLOTH_OWN_8BIT_OPTIM", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


_STAND_IN = []


def _stand_in():
    # Imported under Unsloth's package name, never registered as `bitsandbytes`.
    if not _STAND_IN:
        from ..bnb_shim.bitsandbytes.optim import optimizer as stand_in
        _STAND_IN.append(stand_in)
    return _STAND_IN[0]


_PLAIN = (torch.Tensor, torch.nn.Parameter)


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
        # ROCm steps with IEEE ops (not bitsandbytes' fast math): keep bitsandbytes' own ROCm kernel
        return None
    if p.dtype is torch.bfloat16 and not stand_in._bf16_triton_ok(p.device):
        return None
    return stand_in._triton_kernels(p.device)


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
    """Arguments by name, cheaper than Signature.bind per call (one call per weight per step)."""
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
    # Not on Optimizer8bit: unsloth_zoo and import_fixes replace its step later, which would drop this wrapper.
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
            if _stand_in()._multi_tensor_step(self, base2 = base2, base8 = base8):
                ROUTED["multi_tensor"] += 1
                return loss
        base8.step(self)
        return loss

    step.__dict__[_MARK] = True
    step.__qualname__ = "Optimizer2State.step"
    return step


def patch_bitsandbytes_optimizers():
    """Route an imported real bitsandbytes' Adam / AdamW to Unsloth's kernels (idempotent; no-op on the stand-in)."""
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
