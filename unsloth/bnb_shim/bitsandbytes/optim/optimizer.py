# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes optimizer base classes for Unsloth's bitsandbytes stand-in.

Optimizer8bit / Optimizer1State / Optimizer2State follow bitsandbytes' own classes: the same constructor arguments,
param-group config, GlobalOptimManager overrides, state layout and names (step, state1, state2,
qmap1, qmap2, absmax1, absmax2), the same state_dict (8-bit tensors wrapped for FSDP), so an
optimizer checkpoint moves between this and bitsandbytes both ways. Every optimizer runs Unsloth's Triton kernels
(on NVIDIA the same numbers as bitsandbytes' CUDA kernels; the differences: unsloth/kernels/one_state_lamb_8bit.py) or
torch on CPU tensors; 8-bit state is blockwise, about 1 to 3 bytes per
parameter; weights under min_8bit_size elements (and GlobalOptimManager optim_bits=32 overrides)
keep 32-bit state, as in bitsandbytes.

Paged optimizers (is_paged=True) keep their state in ordinary device memory: paging is part of
bitsandbytes' native library, so UNSLOTH_OFFLOAD_OPTIMIZER_STATE offloads it."""

import os
import struct
import weakref
from collections import abc as container_abcs, defaultdict
from copy import deepcopy
from itertools import chain

import torch

from .. import functional as F
from ..cextension import _is_rocm_torch
from ._adam_torch import adam_8bit_blockwise_torch, adam_8bit_many_torch, adam_32bit_torch
from ._lion_ademamix_torch import (
    ademamix_8bit_blockwise_torch,
    ademamix_32bit_torch,
    lion_8bit_blockwise_torch,
    lion_32bit_torch,
)

__all__ = [
    "GlobalOptimManager",
    "MockArgs",
    "Optimizer1State",
    "Optimizer2State",
    "Optimizer8bit",
    "torch_optimizer_fallback",
]


class MockArgs:
    def __init__(self, initial_data):
        for key in initial_data:
            setattr(self, key, initial_data[key])


class GlobalOptimManager:
    """Per-parameter config overrides (transformers' Trainer pins embeddings to 32-bit state)."""

    _instance = None

    def __init__(self):
        raise RuntimeError("Call get_instance() instead")

    def initialize(self):
        self.pid2config = {}
        self.index2config = {}
        self.optimizer = None
        self.uses_config_override = False
        self.module_weight_config_triple = []

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls.__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def register_parameters(self, params):
        param_groups = list(params)
        if not param_groups:
            return
        if not isinstance(param_groups[0], dict):
            param_groups = [{"params": param_groups}]
        for group_index, group in enumerate(param_groups):
            for p_index, p in enumerate(group["params"]):
                if id(p) in self.pid2config:
                    self.index2config[(group_index, p_index)] = self.pid2config[id(p)]

    def override_config(
        self,
        parameters,
        key = None,
        value = None,
        key_value_dict = None,
    ):
        self.uses_config_override = True
        if isinstance(parameters, torch.Tensor):
            parameters = [parameters]
        if key is not None and value is not None:
            assert key_value_dict is None
            key_value_dict = {key: value}
        if key_value_dict is not None:
            for p in parameters:
                if id(p) in self.pid2config:
                    self.pid2config[id(p)].update(key_value_dict)
                else:
                    self.pid2config[id(p)] = key_value_dict

    def register_module_override(self, module, param_name, config):
        self.module_weight_config_triple.append((module, param_name, config))


# UNSLOTH_BNB_SHIM_TRITON=0 steps with the torch path everywhere; read once, not inside traced code.
_KERNELS = {"module": None, "ok": None, "wanted": True}
# Triton releases the kernels are known to compile on (Triton 3.0 compile failures can end the
# process instead of raising, so older releases take the torch path without trying).
_MIN_TRITON = (3, 2)


def _triton_wanted():
    """UNSLOTH_BNB_SHIM_TRITON=0 steps with the torch path; read per call, outside traced code."""
    if not torch.compiler.is_compiling():
        _KERNELS["wanted"] = os.environ.get("UNSLOTH_BNB_SHIM_TRITON", "1") != "0"
    return _KERNELS["wanted"]


def _modes_active():
    """A TorchDispatchMode / TorchFunctionMode (make_fx, fake tensors, profilers) is on: raw-pointer
    Triton launches would bypass it, so the torch ops route steps instead. `with torch.device(...)`
    (a DeviceContext function mode) does not count."""
    for probe in (
        getattr(torch._C, "_len_torch_dispatch_stack", None),
        getattr(getattr(torch, "_ops", None), "_len_torch_dispatch_stack_pre_dispatch", None),
    ):
        try:
            if probe is not None and probe():
                return True
        except Exception:
            return True
    try:
        # vmap / grad / functionalize: wrapped tensors have no real data_ptr, so no raw-pointer launch
        level = getattr(getattr(torch._C, "_functorch", None), "maybe_current_level", None)
        if level is not None and level() is not None:
            return True
        if torch.jit.is_tracing():
            return True
    except Exception:
        return True
    length = getattr(torch._C, "_len_torch_function_stack", None)
    at = getattr(torch._C, "_get_function_stack_at", None)
    try:
        n = length() if length is not None else 0
        if not n:
            return False
        if at is None:
            return True
        from torch.utils._device import DeviceContext

        return any(not isinstance(at(i), DeviceContext) for i in range(n))
    except Exception:
        return True


def _triton_version_ok():
    try:
        import triton
        return tuple(int(x) for x in triton.__version__.split(".")[:2]) >= _MIN_TRITON
    except Exception:
        return False


def _triton_kernels(device):
    """unsloth/kernels/adam8bit_blockwise.py when it can run on `device`, else None."""
    if not _triton_wanted() or device.type != "cuda" or _KERNELS["ok"] is False:
        return None
    if not torch.compiler.is_compiling() and _modes_active():
        return None
    if _KERNELS["ok"] is None:
        if torch.compiler.is_compiling():
            return None
        try:
            if not _triton_version_ok():
                raise RuntimeError(f"needs Triton >= {_MIN_TRITON[0]}.{_MIN_TRITON[1]}")
            from unsloth.kernels import adam8bit_blockwise

            _KERNELS["module"] = adam8bit_blockwise
            _KERNELS["ok"] = True
        except Exception as error:
            _KERNELS["ok"] = False
            print(
                f"Unsloth: Triton 8-bit Adam kernels are unavailable ({type(error).__name__}: "
                f"{error}); the bitsandbytes stand-in steps Adam with torch ops."
            )
            return None
    return _KERNELS["module"]


def _lion_ademamix_kernels(device):
    if _triton_kernels(device) is None:
        return None
    if _KERNELS.get("lion_ademamix") is None:
        if torch.compiler.is_compiling():
            return None
        try:
            from unsloth.kernels import lion_ademamix_8bit
            _KERNELS["lion_ademamix"] = lion_ademamix_8bit
        except Exception as error:
            _KERNELS["ok"] = False
            print(
                f"Unsloth: Triton 8-bit Lion / AdEMAMix kernels are unavailable "
                f"({type(error).__name__}: {error}); the bitsandbytes stand-in steps with torch ops."
            )
            return None
    return _KERNELS["lion_ademamix"]


def _kernel_route(device, dtype):
    return not (dtype is torch.bfloat16 and device.type == "cuda" and not _bf16_triton_ok(device))


_BF16_OK = {}


def _bf16_triton_ok(device):
    """Triton refuses bfloat16 below sm80 (T4): such weights take the torch path there."""
    if _is_rocm_torch(torch):
        return True
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _BF16_OK:
        _BF16_OK[index] = torch.cuda.get_device_capability(index)[0] >= 8
    return _BF16_OK[index]


def _triton_failed(error):
    """A compile / launch failure (not OOM, not a tracing error) moves every later step to torch."""
    if isinstance(error, torch.cuda.OutOfMemoryError) or torch.compiler.is_compiling():
        return False
    if type(error).__name__ == "Adam8bitUsageError":  # the caller's operands / capture: raise it
        return False
    if type(error).__module__.startswith("torch._dynamo"):
        return False
    _KERNELS["ok"] = False
    print(
        f"Unsloth: the Triton 8-bit optimizer step failed ({type(error).__name__}: {error}); the "
        "bitsandbytes stand-in steps with torch ops from now on."
    )
    return True


def _torch_moments_to_32bit(entry):
    """A checkpoint from torch Adam / AdamW (what the stand-in ran before it kept 8-bit state, or
    any torch run): its moments become this optimizer's 32-bit state, same update rule from there."""
    if not isinstance(entry, dict) or "state1" in entry:
        return
    m, v = entry.get("exp_avg"), entry.get("exp_avg_sq")
    if not (torch.is_tensor(m) and torch.is_tensor(v)):
        return
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        entry.pop(key, None)
    entry["state1"] = m.float().contiguous()
    entry["state2"] = v.float().contiguous()
    step = entry.get("step", 0)
    entry["step"] = int(step.item() if torch.is_tensor(step) else step)


def _flat_state(t, p):
    """State shaped like p in memory order: bitsandbytes' kernels index state buffers flat, so a
    non-contiguous buffer (zeros_like of a transposed weight in a bitsandbytes checkpoint) is read
    in storage order, never permuted."""
    if t.is_contiguous():
        return t
    n = t.numel()
    storage = t.untyped_storage()
    if t.storage_offset() == 0 and storage.nbytes() == n * t.element_size():
        return torch.empty(0, dtype = t.dtype, device = t.device).set_(storage, 0, tuple(t.shape))
    return t.contiguous()


def _multi_tensor_wanted():
    # UNSLOTH_BNB_SHIM_MULTI_TENSOR=0 steps every weight with its own launch (update_step).
    return os.environ.get("UNSLOTH_BNB_SHIM_MULTI_TENSOR", "1") != "0"


_PLANS = "_unsloth_multi_tensor_plans"
_STEPS = "_unsloth_multi_tensor_steps"

# Deferred gradient clipping. transformers' Trainer clips (clip_grad_norm_: total norm, then every gradient
# multiplied in place by min(max_norm / (norm + 1e-6), 1)) right before optimizer.step(). When that step is this
# multi-tensor launch and nothing reads the gradients in between, the multiply is folded into the launch: the kernel
# reads the coefficient from the device and rounds g * coef to the gradient dtype as the in place multiply stores it,
# so weights and state match bit for bit, minus one pass over every gradient. UNSLOTH_DEFER_GRAD_CLIP=0 turns it off.
_PENDING_CLIP = "_unsloth_pending_clip"
CLIP_DEFERRED = [0]  # clip_grad_norm_ multiplies deferred to a step
CLIP_FOLDED = [0]  # deferred multiplies a launch folded in
_CLIP_PATCHED = False


def _defer_clip_wanted():
    return os.environ.get("UNSLOTH_DEFER_GRAD_CLIP", "1") != "0" and not _is_rocm_torch(torch)


def _scale_grads(grads, scale):
    """torch.nn.utils.clip_grads_with_norm_'s multiply: per (device, dtype) group, in place."""
    groups = {}
    for g in grads:
        groups.setdefault((g.device, g.dtype), []).append(g)
    for (device, _), group in groups.items():
        torch._foreach_mul_(group, scale.to(device))


class _PendingClip:
    __slots__ = ("scale", "records", "applied")

    def __init__(self, scale, records):
        self.scale = scale
        self.applied = False  # the multiply ran on the gradients (their versions moved)
        # [(param, weakref(grad), grad._version)] at clip time: a step GradScaler skipped must not keep the old
        # gradients alive through the next backward
        self.records = [(p, weakref.ref(g), v) for p, g, v in records]

    def take(self, optimizer):
        """The scale to fold into this step, or None. Gradients replaced or changed in place since the clip (zero_grad
        after a step GradScaler skipped, with or without set_to_none) drop it, as their multiplied values were dropped;
        the same unchanged gradients but a different set with gradients get the multiply now and step as before."""
        if any(
            p.grad is None or p.grad is not g() or p.grad._version != v for p, g, v in self.records
        ):
            self.records = []
            return None
        current = {
            id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None
        }
        if current != {id(p) for p, _, _ in self.records}:
            self.apply()
            return None
        return self.scale

    def apply(self):
        """The in place multiply clip_grad_norm_ skipped (once)."""
        records, self.records = self.records, []
        grads = [g() for _, g, _ in records]
        if grads and all(g is not None for g in grads):
            _scale_grads(grads, self.scale)
            self.applied = True


def _unwrapped(fn):
    """fn is the routed step itself (this module's, or own_8bit's by its own code: a functools.wraps decorator copies
    attributes, not code), reached through torch's own step wrappers only (hooks / profiling, LR scheduler counter)."""
    torch_dir = os.path.dirname(torch.__file__) + os.sep
    seen = 0
    while fn is not None and seen < 8:
        code = getattr(fn, "__code__", None)
        if fn is Optimizer8bit.step or (
            code is not None and getattr(fn, "__dict__", {}).get("_unsloth_own_8bit_code") is code
        ):
            return True
        if code is None or not code.co_filename.startswith(torch_dir):
            return False
        fn = getattr(fn, "__wrapped__", None)
        seen += 1
    return False


def _lr_counter_or_none(own, step):
    """No instance-level step, or only torch's LR scheduler step counter around the class's own `step` (transformers
    5.x builds the scheduler on accelerate's wrapper, so the counter sits there): it calls `step` unchanged."""
    if own is None:
        return True
    code = getattr(own, "__code__", None)
    return (
        getattr(own, "_wrapped_by_lr_sched", False) is True
        and getattr(own, "__wrapped__", None) is step
        and code is not None
        and code.co_filename.startswith(os.path.dirname(torch.__file__) + os.sep)
    )


def _codes(fn):
    codes = set()
    for _ in range(8):
        code = getattr(fn, "__code__", None)
        if code is not None:
            codes.add(code)
        fn = getattr(fn, "__wrapped__", None)
        if fn is None:
            break
    return codes


# transformers' Trainer: the methods that run the clip and then optimizer.step() (one per version), the clip helpers
# between them and accelerate; any of them overridden may clip again or touch the gradients in between
_STEP_SITES = ("_inner_training_loop", "_run_epoch")
_CLIP_HELPERS = ("_clip_grad_norm", "_get_grad_norm")


def _trainer_codes(base, names):
    codes = set()
    for name in names:
        codes |= _codes(getattr(base, name, None))
    return codes


# accelerator.clip_grad_norm_ wrappers that forward to accelerate's clip (fp16 unscale, a narrowed parameter
# list, bookkeeping): Unsloth's and unsloth_zoo's fast_grad_params
_CLIP_WRAPPER_NAMES = ("clip_grad_norm_", "_clip_grad_norm")


def _trainer_in_stack(frame):
    """transformers' Trainer whose stock training step (its loop or epoch method, Unsloth's rewrite installed on
    Trainer included) made this clip through its stock clip helpers, accelerate, torch and the forwarding accelerator
    clip wrappers only, with none of those methods overridden; None for any other caller (a clip in a custom
    training_step or override, a callback, user code), which is never deferred."""
    import sys

    base = getattr(sys.modules.get("transformers"), "Trainer", None)
    if base is None:
        return None
    sites = _trainer_codes(base, _STEP_SITES)
    helpers = _trainer_codes(base, _CLIP_HELPERS)
    depth = 0
    while frame is not None and depth < 16:
        code = frame.f_code
        if code in sites:
            trainer = frame.f_locals.get("self")
            if not isinstance(trainer, base) or not hasattr(trainer, "callback_handler"):
                return None
            for name in _STEP_SITES + _CLIP_HELPERS:
                if getattr(type(trainer), name, None) is not getattr(base, name, None):
                    return None
            return trainer
        top = (frame.f_globals.get("__name__") or "").split(".")[0]
        if not (
            code in helpers
            or top in ("torch", "accelerate")
            or (top in ("unsloth", "unsloth_zoo") and code.co_name in _CLIP_WRAPPER_NAMES)
        ):
            return None
        frame = frame.f_back
        depth += 1
    return None


def _has_step_hooks(optimizer):
    return bool(
        getattr(optimizer, "_optimizer_step_pre_hooks", None)
        or getattr(optimizer, "_optimizer_step_post_hooks", None)
    )


def _step_observer(hook):
    return getattr(hook, "_unsloth_step_observer", False) is True or (
        getattr(hook, "__module__", None) or ""
    ).startswith("unsloth.")


def _defer_target(trainer, params, total_norm):
    """The optimizer the next optimizer.step() of `trainer` runs, when it is this multi-tensor launch and nothing
    between the clip and its step reads or changes the gradients; else None."""
    import sys

    transformers = sys.modules.get("transformers")
    callback = getattr(transformers, "TrainerCallback", None)
    accelerator = getattr(trainer, "accelerator", None)
    kind = getattr(getattr(accelerator, "distributed_type", None), "value", None)
    # DDP all-reduces in backward, before the clip; FSDP / DeepSpeed / XLA scale their own (sharded) gradients
    if callback is None or kind not in ("NO", "MULTI_GPU"):
        return None
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return None
    if getattr(accelerator, "_optimizers", None) is not None and len(accelerator._optimizers) != 1:
        return None
    # on_pre_optimizer_step runs between the clip and the step, on_optimizer_step after the step but before
    # zero_grad: either may read the gradients, which keep their unscaled values when the multiply is folded in
    for cb in getattr(trainer.callback_handler, "callbacks", ()):
        for event in ("on_pre_optimizer_step", "on_optimizer_step"):
            # the bound method transformers calls, instance overrides included
            if getattr(getattr(cb, event, None), "__func__", None) is not getattr(callback, event):
                return None
    optimizer = getattr(trainer, "optimizer", None)
    wrapper_type = getattr(sys.modules.get("accelerate.optimizer"), "AcceleratedOptimizer", None)
    for _ in range(4):
        inner = getattr(optimizer, "optimizer", None)
        if inner is None or not isinstance(inner, torch.optim.Optimizer):
            break
        # only accelerate's forwarding wrapper, unhooked and with its own step; any other wrapper's step or hooks
        # may read or change the gradients before the routed step
        if (
            wrapper_type is None
            or type(optimizer) is not wrapper_type
            or not _lr_counter_or_none(vars(optimizer).get("step"), wrapper_type.step)
            or _has_step_hooks(optimizer)
        ):
            return None
        optimizer = inner
    if not isinstance(optimizer, torch.optim.Optimizer) or not optimizer.__dict__.get(_STEPS):
        return None
    # the step must be the routed one (its own pre-step hooks may read the gradients)
    # instance-level steps allowed: torch's LR scheduler counter and the optimizer's own bound step (accelerate's
    # GradScaler path stores it back after each step); anything else may read the gradients first
    own = vars(optimizer).get("step")
    if own is not None and not (
        # by code, from the outermost layer: a functools.wraps decorator around the counter copies its flag
        (getattr(own, "_wrapped_by_lr_sched", False) and _unwrapped(own))
        or (
            getattr(own, "__self__", None) is optimizer
            and _unwrapped(getattr(own, "__func__", None))
        )
    ):
        return None
    if not _unwrapped(type(optimizer).step):
        return None
    import torch.optim.optimizer as optim_module

    if _has_step_hooks(optimizer) or getattr(optim_module, "_global_optimizer_pre_hooks", None):
        return None
    # post hooks see the gradients after the step: only Unsloth's own step counters, which never read them
    if any(
        not _step_observer(h)
        for h in (getattr(optim_module, "_global_optimizer_post_hooks", None) or {}).values()
    ):
        return None
    if not (torch.is_tensor(total_norm) and total_norm.numel() == 1 and total_norm.is_cuda):
        return None
    records = []
    for p in params:
        g = p.grad
        if g is None:
            continue
        if (
            type(g) is not torch.Tensor
            or g.device != total_norm.device
            or g.dtype
            not in (
                torch.float32,
                torch.float16,
                torch.bfloat16,
            )
            # what the multi-tensor launch takes; anything else would be deferred only to be multiplied later
            or g.dtype != p.dtype
            or g.layout != torch.strided
            or not g.is_contiguous()
        ):
            return None
        # a 0-dim gradient times a 0-dim coefficient of another dtype multiplies in the promoted dtype, not the
        # gradient's (the kernel's order): such a step runs as torch's
        if g.dim() == 0 and g.dtype != total_norm.dtype:
            return None
        records.append((p, g, g._version))
    if not records:
        return None
    clipped = {id(p) for p, _, _ in records}
    with_grads = {
        id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None
    }
    if clipped != with_grads or len(clipped) != len(records):
        return None
    return optimizer, records


def _deferring_clip(original):
    import functools
    import sys

    @functools.wraps(original)
    def clip_grads_with_norm_(
        parameters,
        max_norm,
        total_norm,
        foreach = None,
    ):
        # foreach=False: torch's per-gradient multiply, as asked
        if foreach is False or torch.compiler.is_compiling() or not _defer_clip_wanted():
            return original(parameters, max_norm, total_norm, foreach)
        parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
        trainer = _trainer_in_stack(sys._getframe(1))
        target = None if trainer is None else _defer_target(trainer, parameters, total_norm)
        if target is None:
            return original(parameters, max_norm, total_norm, foreach)
        optimizer, records = target
        # a clip with no step since: replaced gradients drop it; the same ones get its multiply now, but total_norm
        # was measured before it, so this clip runs as torch's
        if flush_pending_clip(optimizer):
            return original(parameters, max_norm, total_norm, foreach)
        with torch.no_grad():
            # torch's own coefficient, same ops and dtypes (checked against its source at install)
            clip_coef = float(max_norm) / (total_norm + 1e-6)
            clip_coef_clamped = torch.clamp(clip_coef, max = 1.0)
        optimizer.__dict__[_PENDING_CLIP] = _PendingClip(clip_coef_clamped, records)
        CLIP_DEFERRED[0] += 1
        return None

    clip_grads_with_norm_._unsloth_deferring_clip = True
    return clip_grads_with_norm_


def _install_clip_deferral():
    """Route torch.nn.utils' clip_grads_with_norm_ (accelerate) and _clip_grads_with_norm_ (clip_grad_norm_) through
    _deferring_clip. Once, after the first multi-tensor launch; skipped when torch's multiply is not the one the
    kernel reproduces."""
    global _CLIP_PATCHED
    if not _defer_clip_wanted():
        return  # retried at a later launch, once enabled
    _CLIP_PATCHED = True
    try:
        import inspect

        import torch.nn.utils as utils
        import torch.nn.utils.clip_grad as clip_grad

        original = getattr(clip_grad, "_clip_grads_with_norm_", None)
        if original is None or getattr(original, "_unsloth_deferring_clip", False):
            return
        source = inspect.getsource(original)
        if (
            "clip_coef = max_norm / (total_norm + 1e-6)" not in source
            or "torch.clamp(clip_coef, max=1.0)" not in source
            or "_foreach_mul_(device_grads, clip_coef_clamped.to(device))" not in source
        ):
            return
        patched = _deferring_clip(original)
        for module, name in (
            (clip_grad, "_clip_grads_with_norm_"),
            (clip_grad, "clip_grads_with_norm_"),
            (utils, "clip_grads_with_norm_"),
        ):
            if getattr(module, name, None) is original:
                setattr(module, name, patched)
    except Exception:
        return


def _multi_tensor_step(
    optimizer,
    base2 = None,
    base8 = None,
):
    """_multi_tensor_launch, folding in a clip_grad_norm_ scale deferred to this step (see _defer_clip). Whatever does
    not take the launch gets its gradients scaled first, exactly as clip_grad_norm_ would have."""
    pending = optimizer.__dict__.pop(_PENDING_CLIP, None)
    clip = None if pending is None else pending.take(optimizer)
    if clip is None:
        done = _multi_tensor_launch(optimizer, base2, base8)
    else:
        # False: nothing launched (the gradients get the multiply, then the per tensor route); True: every
        # gradient was read scaled (a failed later launch scales the rest in _finish_rest)
        done = _multi_tensor_launch(optimizer, base2, base8, clip)
        if done:
            CLIP_FOLDED[0] += 1
        else:
            pending.apply()
    if done and not _CLIP_PATCHED:
        _install_clip_deferral()
    return done


def flush_pending_clip(optimizer):
    """Scale the gradients now by a clip_grad_norm_ scale deferred to `optimizer`'s step (a step route that does not
    fold it in calls this first)."""
    pending = optimizer.__dict__.pop(_PENDING_CLIP, None)
    if pending is None:
        return False
    if pending.take(optimizer) is not None:
        pending.apply()
    # take() applies it itself when the set of gradients changed: True whenever the gradients were multiplied
    return pending.applied


def _multi_tensor_launch(
    optimizer,
    base2 = None,
    base8 = None,
    clip = None,
):
    """Every weight of the step in one launch per (weight dtype, state kind): bitsandbytes' update,
    bit for bit, without a launch per tensor. Returns False (nothing changed) when the optimizer or a
    weight is not one it covers; then each weight takes update_step as before. Covered: plain
    contiguous CUDA weights and gradients of one device, float32 / float16 / bfloat16, Python int
    steps (not capturable), at most 4 param groups, no instance-level or subclass override of
    update_step (bf16 stochastic rounding's excepted) / init_state / get_config. base2 / base8:
    own_8bit passes real bitsandbytes' classes."""
    if not _multi_tensor_wanted() or getattr(optimizer, "capturable", False):
        return False
    # Under CUDA graph capture the gradient-pointer refresh (a host copy) cannot be recorded; a
    # captured non-capturable step takes the per-tensor route as it did before.
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    base2 = Optimizer2State if base2 is None else base2
    base8 = Optimizer8bit if base8 is None else base8
    cls = type(optimizer)
    args = getattr(optimizer, "args", None)
    if (
        not isinstance(optimizer, base2)
        or getattr(optimizer, "optimizer_name", None) != "adam"
        or any(k in vars(optimizer) for k in ("init_state", "get_config"))
        or ("update_step" in vars(optimizer) and _stochastic_seeds(optimizer) is None)
        or cls.update_step is not base2.update_step
        or cls.init_state is not base2.init_state
        or cls.get_config is not base8.get_config
        # bitsandbytes < 0.50 options this launch skips (gradient-norm history, max1 state)
        or getattr(args, "percentile_clipping", 100) < 100
        or not getattr(args, "block_wise", True)
        or torch.compiler.is_compiling()
    ):
        return False
    groups = optimizer.param_groups
    if len(groups) > 4:
        return False
    active = []
    device = None
    for gindex, group in enumerate(groups):
        for pindex, p in enumerate(group["params"]):
            g = p.grad
            if g is None:
                continue
            if (
                type(p) not in (torch.nn.Parameter, torch.Tensor)
                or type(g) is not torch.Tensor
                or p.device.type != "cuda"
                or g.device != p.device
                or (device is not None and p.device != device)
                or p.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or g.dtype != p.dtype
                or g.layout != torch.strided
                or not p.is_contiguous()
                or not g.is_contiguous()
            ):
                return False
            device = p.device
            active.append((gindex, pindex, group, p))
    if not active:
        return False
    if _paged_declined(optimizer, base2, device):
        return False
    if any(p.dtype is torch.bfloat16 for _, _, _, p in active) and not _bf16_triton_ok(device):
        return False
    kernels = _triton_kernels(device)
    if kernels is None:
        return False
    # Per-group scalars; a per-parameter override of any of them keeps the per-tensor route.
    scalars = {}
    for gindex, pindex, group, p in active:
        config = optimizer.get_config(gindex, pindex, group)
        if (
            len(config["betas"]) != 2
            or config["max_unorm"] > 0.0
            or config["skip_zeros"]
            or config.get("percentile_clipping", 100) < 100
            or not config.get("block_wise", True)
        ):
            return False
        lr = config["lr"]
        value = (
            float(lr) if torch.is_tensor(lr) else lr,
            *config["betas"],
            config["eps"],
            config["weight_decay"],
        )
        if scalars.setdefault(gindex, value) != value:
            return False
    fresh = _init_fresh(optimizer, active, device)
    parts = {}
    paged = []
    fresh_bytes = 0
    floored = _v_floor_check()
    for gindex, pindex, group, p in active:
        st = optimizer.state[p]
        if torch.is_tensor(st.get("step")) or isinstance(st.get("step"), bool):
            return False
        eight = st["state1"].dtype == torch.uint8
        keys = (
            ("state1", "state2", "absmax1", "absmax2", "qmap1", "qmap2")
            if eight
            else ("state1", "state2")
        )
        for k in keys:
            v = st.get(k)
            if not torch.is_tensor(v) or not v.is_contiguous():
                return False
            if v.device != device:
                if not _paged_on(v, device):
                    return False
                paged.append(v)
                if id(p) in fresh:
                    fresh_bytes += v.numel() * v.element_size()
        # 8-bit embedding state (own_8bit.embedding_state_8bit) launches apart with a floored second moment,
        # rounding the weight as the per-tensor V_FLOOR kernel does
        floor = eight and floored is not None and floored(p)
        parts.setdefault((p.dtype, eight, floor), []).append((gindex, p, st))
    # Before any plan is built: a declined step runs bitsandbytes' own, which advances the step counts the plans
    # check, so a plan built here would be rebuilt on every declined step.
    if paged and not _paged_fits(optimizer, paged, fresh_bytes, device):
        return False
    plans = optimizer.__dict__.setdefault(_PLANS, {})
    if any(
        plan.members_ids != _active_ids(parts.get(key, ())) for key, plan in plans.items()
    ) or set(parts) - set(plans):
        # (Re)building: one launch updates its weights concurrently, so no weight may appear twice
        # or share memory with another (the per-tensor route steps them one after another).
        if _overlapping([p for _, _, _, p in active]):
            return False
    order = sorted(scalars)
    group_scalars = [scalars[g] for g in order]
    slot = {g: i for i, g in enumerate(order)}
    launches = []
    key_of = {}
    for key, members in parts.items():
        plan = plans.get(key)
        if plan is None or not _plan_matches(plan, members, slot):
            if key[1] and not _same_qmaps(members):
                return False
            try:
                plan = kernels.MultiTensorPlan(
                    [p for _, p, _ in members],
                    [st for _, _, st in members],
                    [slot[g] for g, _, _ in members],
                    key[1],
                )
            except torch.cuda.OutOfMemoryError:
                plans.clear()
                return False
            plan.members = [
                [p, st, slot[g], _state_ids(st), int(st["step"]), p.data_ptr()]
                for g, p, st in members
            ]
            plan.members_ids = _active_ids(members)
            plans[key] = plan
        launches.append((plan, members))
        key_of[id(plan)] = key[2]
    if paged:
        _prefetch(paged)
    seed_for = _stochastic_seeds(optimizer)
    rounded = False
    # Before the first launch: a later failed launch still returns True via _finish_rest, which needs the fence too.
    optimizer.__dict__[_LAUNCH_DEVICE] = device
    for plan, members in launches:
        try:
            plan.set_grads([p.grad for _, p, _ in members])
            seeds = None
            if seed_for is not None and plan.dtype is torch.bfloat16:
                seeds = [seed_for(p, int(st["step"]) + 1) for _, p, st in members]
                seeds = [-1 if x is None else int(x) for x in seeds]
                seeds = seeds if any(x >= 0 for x in seeds) else None
            plan.set_seeds(seeds)
            rounded = rounded or seeds is not None
            plan.launch(group_scalars, v_floor = key_of[id(plan)], clip_scale = clip)
            kernels.bump_versions([p for _, p, _ in members])
        except Exception as error:
            # A failed launch leaves this plan's device step counts unknown: rebuild next time.
            plans.clear()
            if not _triton_failed(error):
                raise
            return (
                False if plan is launches[0][0] else _finish_rest(optimizer, launches, plan, clip)
            )
        for member in plan.members:
            member[1]["step"] += 1
            member[4] += 1
    optimizer.__dict__[_STEPS] = optimizer.__dict__.get(_STEPS, 0) + 1
    if rounded:
        optimizer.__dict__[_SR_STEPS] = optimizer.__dict__.get(_SR_STEPS, 0) + 1
    return True


_SR_STEPS = "_unsloth_sr_multi_tensor_steps"
# The device the last routed multi-tensor step launched on (its weights with gradients), for the caller's fence.
_LAUNCH_DEVICE = "_unsloth_multi_tensor_device"


def _init_fresh(optimizer, active, device):
    """init_state on `device`: bitsandbytes zero-fills it on the current device; the fit gate credits it to `device`."""
    # Once per weight: a weight listed twice in a group (torch only warns) would otherwise allocate two pairs of paged
    # moments, and bitsandbytes' page manager keeps the first pair after the second replaces it in the state.
    fresh, seen = [], set()
    for gindex, pindex, group, p in active:
        if len(optimizer.state[p]) == 0 and id(p) not in seen:
            seen.add(id(p))
            fresh.append((gindex, pindex, group, p))
    if fresh:
        with torch.cuda.device(device):
            for gindex, pindex, group, p in fresh:
                optimizer.init_state(group, p, gindex, pindex)
    return {id(p) for _, _, _, p in fresh}


def _paged_on(t, device):
    """Installed bitsandbytes' paged state: managed memory on a CPU-typed tensor, page_deviceid names the device."""
    return (
        getattr(t, "is_paged", False)
        and t.device.type == "cpu"
        and device.type == "cuda"
        and getattr(t, "page_deviceid", None) == device.index
    )


_CONCURRENT_MANAGED = {}
_CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS = 89


def _query_concurrent_managed(index):
    """CONCURRENT_MANAGED_ACCESS of torch's device index (CUDA_VISIBLE_DEVICES applies); None if unavailable."""
    import ctypes
    import sys

    name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    try:
        lib = ctypes.WinDLL(name) if sys.platform == "win32" else ctypes.CDLL(name)
        dev, value = ctypes.c_int(), ctypes.c_int()
        if lib.cuInit(0) != 0 or lib.cuDeviceGet(ctypes.byref(dev), int(index)) != 0:
            return None
        attribute = _CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS
        if lib.cuDeviceGetAttribute(ctypes.byref(value), attribute, dev) != 0:
            return None
        return bool(value.value)
    except Exception:
        return None


def _wsl_or_windows():
    import platform
    import sys

    try:
        release = platform.uname().release.lower()
    except Exception:
        release = ""
    return sys.platform == "win32" or "microsoft" in release


def _concurrent_managed_access(device):
    """concurrentManagedAccess: 0 on Windows and WSL2 (no host access to managed memory mid-kernel, no prefetch)."""
    index = torch.cuda.current_device() if device.index is None else device.index
    known = _CONCURRENT_MANAGED.get(index)
    if known is None:
        known = _query_concurrent_managed(index)
        if known is None:
            known = not _wsl_or_windows()
        _CONCURRENT_MANAGED[index] = known
    return known


def _paged_declined(optimizer, base2, device):
    """True when bitsandbytes' paged optimizer keeps its own step: no concurrent managed access on this device."""
    return (
        getattr(optimizer, "is_paged", False)
        and base2 is not Optimizer2State
        and not _concurrent_managed_access(device)
    )


def _paged_margin(total):
    return max(1 << 30, total // 10)


# (paged state tensor ids, free memory once all of it is on the card, torch's reserved memory) after a step that
# fits; None when unknown.
_PAGED_RESIDENT = "_unsloth_paged_resident"


def _paged_fits(optimizer, paged, fresh_bytes, device):
    """One launch touches every paged buffer at once: only while free memory holds the part of it not on the card
    plus a margin (max(1 GiB, 10% of the card)). Otherwise pages would thrash (2.6-3.3x slower steps on a T4 at 50%
    spill). Known on the card: state bitsandbytes just created (it zero-fills it with a kernel on the device), and
    state a step that fitted left there. Since that step, free + torch's reserved + this state's resident pages +
    everything else on the card is constant, so a change of free + reserved is pages leaving (or, unseen, another
    allocation coming or going): either direction counts as off the card. Device-wide usage is never credited by
    itself: it cannot be told apart from another process's allocation."""
    need = sum(t.numel() * t.element_size() for t in paged)
    try:
        free, total = torch.cuda.mem_get_info(device)
        reserved = torch.cuda.memory_reserved(device)
    except Exception:
        optimizer.__dict__[_PAGED_RESIDENT] = None
        return False
    margin = _paged_margin(total)
    if need + margin > total:
        # never all on the card with the margin free; creating it may have evicted its own first buffers
        optimizer.__dict__[_PAGED_RESIDENT] = None
        return False
    key = tuple(map(id, paged))
    last = optimizer.__dict__.get(_PAGED_RESIDENT)
    credited = 0
    if last is not None and last[0] == key:
        missing = min(need, abs(free - last[1] + reserved - last[2]))
    else:
        credited = min(need, fresh_bytes)
        missing = need - credited
    fits = free >= missing + margin
    # Either step (this launch or bitsandbytes' per weight) leaves all of it on the card when the missing part fits.
    # Creation credit holds only with the margin still free: a card it filled may have evicted earlier buffers.
    fits_now = free >= missing and (fits or not credited)
    optimizer.__dict__[_PAGED_RESIDENT] = (key, free - missing, reserved) if fits_now else None
    return fits


def _prefetch(paged):
    import sys

    prefetch = getattr(sys.modules.get("bitsandbytes.functional"), "prefetch_tensor", None)
    if prefetch is None:
        return
    for t in paged:
        prefetch(t)


def _v_floor_of(p):
    floored = _v_floor_check()
    return floored is not None and floored(p)


def _v_floor_check():
    """own_8bit.v_floor once Unsloth's own 8-bit routing is loaded (it alone marks weights), else None."""
    import sys
    return getattr(sys.modules.get("unsloth.optimizers.own_8bit"), "v_floor", None)


def _stochastic_seeds(optimizer):
    """bfloat16 stochastic rounding (unsloth/optimizers/bf16_stochastic_rounding.py) wraps this optimizer's
    update_step and leaves `seed_for(p, step) -> int | None`: the multi-tensor launch then rounds those weights
    itself, with the wrapper's own seeds and draws. None when update_step is overridden by anything else."""
    own = vars(optimizer).get("update_step")
    seed_for = vars(optimizer).get("_unsloth_sr_seed_for")
    if own is None or not getattr(own, "_unsloth_sr_bnb", False) or not callable(seed_for):
        return None
    active = getattr(seed_for, "active", None)
    if active is not None and not active():
        return None
    return seed_for


def _active_ids(members):
    return tuple(id(p) for _, p, _ in members)


_TOGETHER = "_unsloth_steps_together"


def _steps_together(optimizer, step):
    """Whether nobody can look at a weight between its update_step and the end of step()."""
    if (
        torch.is_tensor(step)
        or type(optimizer).update_step is not Optimizer2State.update_step
        or "update_step" in vars(optimizer)
    ):
        return False
    if not vars(optimizer)[_TOGETHER]:
        # Weights that share memory, 32-bit state included, step in order; a strided one is copied by its update_step.
        active = [
            p for group in optimizer.param_groups for p in group["params"] if p.grad is not None
        ]
        if not all(p.is_contiguous() for p in active) or _overlapping(active):
            vars(optimizer)[_TOGETHER] = None
            return False
    return True


def _step_together(optimizer, members):
    """The 8-bit Adam steps update_step left for the end of step(), without Triton: same bits as one by one."""
    if not members:
        return
    # A loaded checkpoint holds one copy of the codes per weight.
    for key, name in (("qmap1", "dynamic"), ("qmap2", "udynamic")):
        for _, _, state, *_ in members:
            own = optimizer.name2qmap.get(name)
            if own is not None and state[key] is not own:
                own = optimizer.name2qmap[name] = own.to(state[key].device)
                if torch.equal(state[key], own):
                    state[key] = own
    groups = {}
    for p, grad, state, *scalars in members:
        maps = state["qmap1"], state["qmap2"]
        key = (p.device, p.dtype, id(maps[0]), id(maps[1]), *scalars)
        tensors = (
            p,
            grad,
            state["state1"],
            state["state2"],
            *maps,
            state["absmax1"],
            state["absmax2"],
        )
        groups.setdefault(key, []).append(tensors)
    for key, tensors in groups.items():
        *scalars, floor = key[4:]
        adam_8bit_many_torch(tensors, *scalars, v_floor = floor)


def _overlapping(params):
    """Any weight listed twice, or two weights whose memory overlaps."""
    if len({id(p) for p in params}) != len(params):
        return True
    spans = sorted(
        (p.data_ptr(), p.data_ptr() + p.numel() * p.element_size()) for p in params if p.numel()
    )
    return any(spans[i][0] < spans[i - 1][1] for i in range(1, len(spans)))


def _state_ids(st):
    # address too: Tensor.set_ / `.data =` keep the object but move the memory the plan points at
    return tuple(
        (id(t), t.data_ptr() if torch.is_tensor(t) else None)
        for t in (st.get(k) for k in ("state1", "state2", "absmax1", "absmax2", "qmap1", "qmap2"))
    )


def _plan_matches(plan, members, slot):
    if len(plan.members) != len(members):
        return False
    for (p0, st0, g0, ids0, step0, ptr0), (g, p, st) in zip(plan.members, members):
        if (
            p0 is not p
            or st0 is not st
            or g0 != slot[g]
            or ids0 != _state_ids(st)
            or step0 != st["step"]
            or ptr0 != p.data_ptr()
        ):
            return False
    return True


def _same_qmaps(members):
    q1, q2 = members[0][2]["qmap1"], members[0][2]["qmap2"]
    for _, _, st in members[1:]:
        if st["qmap1"] is not q1 and not torch.equal(st["qmap1"], q1):
            return False
        if st["qmap2"] is not q2 and not torch.equal(st["qmap2"], q2):
            return False
    return True


def _finish_rest(
    optimizer,
    launches,
    failed,
    clip = None,
):
    """A later launch failed after earlier ones stepped their weights: step the rest per tensor (their gradients
    scaled first by a deferred clip scale the earlier launches folded in)."""
    done = set()
    for plan, members in launches:
        if plan is failed:
            break
        done.update(id(p) for _, p, _ in members)
    if clip is not None:
        _scale_grads(
            [
                p.grad
                for group in optimizer.param_groups
                for p in group["params"]
                if p.grad is not None and id(p) not in done
            ],
            clip,
        )
    for gindex, group in enumerate(optimizer.param_groups):
        for pindex, p in enumerate(group["params"]):
            if p.grad is not None and id(p) not in done:
                optimizer.update_step(group, p, gindex, pindex)
    return True


class Optimizer8bit(torch.optim.Optimizer):
    _FSDP_WRAPPED_QUANT_STATE_KEY = "__bnb_optimizer_quant_state__"
    # percentile_clipping from args (set by Optimizer1State / Optimizer2State; read per weight in get_config)
    _percentile_clipping = 100
    # is_paged is cosmetic here: state_offload and parallel_auto read this to still offload the state.
    _unsloth_state_not_paged = True

    def __init__(
        self,
        params,
        defaults,
        optim_bits = 32,
        is_paged = False,
    ):
        super().__init__(params, defaults)
        self.initialized = False
        self.name2qmap = {}
        # Paged state lives in ordinary device memory here (bitsandbytes pages via its native library).
        self.is_paged = is_paged
        self.page_mng = None
        self.mng = GlobalOptimManager.get_instance()
        self.non_castable_tensor_keys = {
            "qmap1",
            "qmap2",
            "max1",
            "max2",
            "new_max1",
            "new_max2",
            "state1",
            "state2",
            "gnorm_vec",
            "absmax1",
            "absmax2",
            "unorm_vec",
        }
        if optim_bits == 8:
            self.fill_qmap()

    def fill_qmap(self):
        self.name2qmap["dynamic"] = F.create_dynamic_map(signed = True)
        self.name2qmap["udynamic"] = F.create_dynamic_map(signed = False)

    def state_dict(self):
        """bitsandbytes' layout: the 8-bit tensors of each parameter wrapped in one nested dict
        (hidden from FSDP's gather), the step a Python int."""
        state_dict = super().state_dict()
        state_dict["state"] = {
            k: {kk: vv for kk, vv in v.items()} if isinstance(v, dict) else v
            for k, v in state_dict["state"].items()
        }
        for param_state in state_dict["state"].values():
            if isinstance(param_state, dict):
                step = param_state.get("step")
                if torch.is_tensor(step):  # capturable: bitsandbytes counts steps in an int
                    param_state["step"] = int(step.item())
                quant_state = {}
                for key in [k for k in param_state if k in self.non_castable_tensor_keys]:
                    quant_state[key] = param_state.pop(key)
                if quant_state:
                    param_state[self._FSDP_WRAPPED_QUANT_STATE_KEY] = quant_state
        return state_dict

    def __setstate__(self, state):
        super().__setstate__(state)

    def load_state_dict(
        self,
        state_dict,
        move_to_device = True,
    ):
        state_dict = deepcopy(state_dict)
        for param_state in state_dict["state"].values():
            if isinstance(param_state, dict) and self._FSDP_WRAPPED_QUANT_STATE_KEY in param_state:
                param_state.update(param_state.pop(self._FSDP_WRAPPED_QUANT_STATE_KEY))
        groups = self.param_groups
        saved_groups = state_dict["param_groups"]
        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        param_lens = (len(g["params"]) for g in groups)
        saved_lens = (len(g["params"]) for g in saved_groups)
        if any(p_len != s_len for p_len, s_len in zip(param_lens, saved_lens)):
            raise ValueError(
                "loaded state dict contains a parameter group that doesn't match the size of "
                "optimizer's group",
            )
        id_map = {
            old_id: p
            for old_id, p in zip(
                chain.from_iterable(g["params"] for g in saved_groups),
                chain.from_iterable(g["params"] for g in groups),
            )
        }

        def cast(param, value):
            if isinstance(value, torch.Tensor):
                if param.is_floating_point() and value.dtype != torch.uint8:
                    value = value.to(param.dtype)
                return value
            elif isinstance(value, dict):
                for k, v in value.items():
                    if k in self.non_castable_tensor_keys:
                        if move_to_device:
                            value[k] = v.to(param.device)
                    else:
                        value[k] = cast(param, v)
                return value
            elif isinstance(value, container_abcs.Iterable):
                return type(value)(cast(param, v) for v in value)
            else:
                return value

        state = defaultdict(dict)
        for k, v in state_dict["state"].items():
            if k in id_map:
                param = id_map[k]
                if getattr(self, "optimizer_name", None) == "adam":
                    _torch_moments_to_32bit(v)
                state[param] = cast(param, v)
                self._load_step(param, state[param])
            else:
                state[k] = v

        def update_group(group, new_group):
            new_group["params"] = group["params"]
            return new_group

        param_groups = [update_group(g, ng) for g, ng in zip(groups, saved_groups)]
        self.__setstate__({"state": state, "param_groups": param_groups})

    def _load_step(self, param, entry):
        # bitsandbytes counts in a Python int; a float tensor step (torch-style) is read as one.
        step = entry.get("step") if isinstance(entry, dict) else None
        if torch.is_tensor(step) and not getattr(self, "capturable", False):
            entry["step"] = int(step.item())
        elif getattr(self, "capturable", False) and step is not None:
            entry["step"] = torch.tensor(
                float(step.item() if torch.is_tensor(step) else step),
                dtype = torch.float32,
                device = param.device,
            )

    def to_gpu(self):
        for gindex, group in enumerate(self.param_groups):
            for pindex, p in enumerate(group["params"]):
                if p.device.type == "cpu":
                    continue
                if p in self.state:
                    values = self.state[p]
                    for k, v in values.items():
                        if isinstance(v, torch.Tensor):
                            self.state[p][k] = v.to(p.device)

    def _unsloth_preflight_overrides(self):
        """Refuse unsupported overrides before any weight steps, so a refusal can't leave earlier weights stepped."""
        if not self.initialized:
            self.check_overrides()
        if any(
            _unsupported(c, self) or c.get("optim_bits", 32) not in (8, 32)
            for d in (self.mng.index2config, self.mng.pid2config)
            for c in d.values()
        ):
            for gindex, group in enumerate(self.param_groups):
                for pindex, p in enumerate(group["params"]):
                    if p.grad is not None:
                        config = self.get_config(gindex, pindex, group)
                        _refuse_unsupported(config, self)
                        # init_state's refusal of other state widths, raised before an earlier weight steps
                        if config["optim_bits"] not in (8, 32) and not self.state.get(p):
                            raise NotImplementedError(
                                f"Amount of optimizer bits not supported: {config['optim_bits']}"
                            )

    def check_overrides(self):
        for module, attr, config in self.mng.module_weight_config_triple:
            pmodule = getattr(module, attr)
            assert pmodule is not None
            assert isinstance(pmodule, torch.Tensor)
            found = False
            for gindex, group in enumerate(self.param_groups):
                if found:
                    break
                for pindex, p in enumerate(group["params"]):
                    if found:
                        break
                    if id(p) == id(pmodule):
                        self.mng.pid2config[id(p)] = config
                        self.mng.index2config[(gindex, pindex)] = self.mng.pid2config[id(p)]
                        found = True

    # Eager, like bitsandbytes' ctypes step: a compiled caller graph-breaks here once instead of
    # recompiling on every Python int step count. Traced code reaches the kernels as opaque ops.
    @torch._disable_dynamo
    @torch.no_grad()
    def step(self, closure = None):
        loss = None
        if closure is not None:
            # a deferred clip multiply belongs to the gradients before the closure's backward
            flush_pending_clip(self)
            with torch.enable_grad():
                loss = closure()
        if not self.initialized:
            self.check_overrides()
            self.to_gpu()
            self.initialized = True
        self._unsloth_preflight_overrides()
        if self._step_all():
            return loss
        self.__dict__[_TOGETHER] = []
        try:
            for gindex, group in enumerate(self.param_groups):
                for pindex, p in enumerate(group["params"]):
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        self.init_state(group, p, gindex, pindex)
                    self.prefetch_state(p)
                    self.update_step(group, p, gindex, pindex)
        finally:
            # also after an error: the weights before it have their step counted
            _step_together(self, self.__dict__.pop(_TOGETHER))
        # No per-parameter device sync: the kernels run on the current stream (nothing is paged).
        return loss

    def _step_all(self):
        """One launch for all weights; False: nothing changed, each weight takes update_step."""
        return _multi_tensor_step(self)

    def get_config(self, gindex, pindex, group):
        config = {}
        config["betas"] = group["betas"]
        config["eps"] = group["eps"]
        config["weight_decay"] = group["weight_decay"]
        config["lr"] = group["lr"]
        config["alpha"] = group.get("alpha", 0.0)
        config["t_alpha"] = group.get("t_alpha", None)
        config["t_beta3"] = group.get("t_beta3", None)
        config["optim_bits"] = self.args.optim_bits
        config["min_8bit_size"] = self.args.min_8bit_size
        config["max_unorm"] = self.args.max_unorm
        config["skip_zeros"] = self.args.skip_zeros
        config["percentile_clipping"] = self._percentile_clipping
        if (gindex, pindex) in self.mng.index2config:
            config.update(self.mng.index2config[(gindex, pindex)])
        p = self.param_groups[gindex]["params"][pindex]
        if id(p) in self.mng.pid2config:
            config.update(self.mng.pid2config[id(p)])
        if config["optim_bits"] == 32 and self.args.optim_bits == 8:
            # The Trainer's 32-bit embedding override: 8-bit state where Unsloth's kernel steps it. Only once
            # Unsloth's GPU init loaded own_8bit: importing the unsloth package here fails on a CPU-only host.
            import sys
            own = sys.modules.get("unsloth.optimizers.own_8bit")
            if own is not None:
                own.embedding_state_8bit(self, gindex, pindex, config)
        return config

    def init_state(self, group, p, gindex, pindex):
        raise NotImplementedError("init_state method needs to be overridden")

    def update_step(self, group, p, gindex, pindex):
        raise NotImplementedError("The update_step method needs to be overridden")

    def get_state_buffer(
        self,
        p,
        dtype = torch.float32,
    ):
        # Paged or not: ordinary memory on the parameter's device, contiguous whatever p's strides
        # (the kernels index state flat, as bitsandbytes' do).
        return torch.zeros(p.shape, dtype = dtype, device = p.device)

    def prefetch_state(self, p):
        return None


# Constructor arguments of older bitsandbytes releases: accepted at their defaults only.
_LEGACY_DEFAULTS = {"percentile_clipping": 100, "block_wise": True}


def _check_legacy(name, kwargs):
    for key, value in list(kwargs.items()):
        if key not in _LEGACY_DEFAULTS:
            raise TypeError(f"{name}.__init__() got an unexpected keyword argument '{key}'")
        if value != _LEGACY_DEFAULTS[key]:
            raise ValueError(
                f"Unsloth: `{name}({key}={value!r})` needs the bitsandbytes package; the stand-in "
                f"supports {key}={_LEGACY_DEFAULTS[key]!r}."
            )


class Optimizer2State(Optimizer8bit):
    _NAMES = ("adam", "ademamix")  # lamb.py adds its own

    def __init__(
        self,
        optimizer_name,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999),
        eps = 1e-8,
        weight_decay = 0.0,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 0.0,
        skip_zeros = False,
        is_paged = False,
        alpha = 0.0,
        t_alpha = None,
        t_beta3 = None,
        capturable = False,
        **legacy,
    ):
        """bitsandbytes' Optimizer2State. capturable=True (Unsloth, Adam only) keeps step and a tensor lr on device for CUDA graphs.
        Adam also takes max_unorm and the older bitsandbytes' percentile_clipping (see _clipping_scales)."""
        percentile_clipping = legacy.pop("percentile_clipping", 100)
        _check_legacy(type(self).__name__, legacy)
        if optimizer_name not in self._NAMES:
            raise RuntimeError(
                f"Unsloth: the bitsandbytes stand-in steps Adam / AdamW / AdEMAMix only, not "
                f"`{optimizer_name}`. Install bitsandbytes for it."
            )
        if capturable and optimizer_name != "adam":
            raise ValueError("Unsloth: capturable=True is supported for Adam / AdamW only")
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if isinstance(betas, str):
            betas = betas.replace("(", "").replace(")", "").strip().split(",")
            betas = [float(b) for b in betas]
        for i in range(len(betas)):
            if not 0.0 <= betas[i] < 1.0:
                raise ValueError(f"Invalid beta parameter at index {i}: {betas[i]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        _refuse_unsupported(
            dict(
                max_unorm = max_unorm,
                skip_zeros = skip_zeros,
                percentile_clipping = percentile_clipping,
            ),
            None,
            optimizer_name,
            capturable,
        )
        defaults = dict(
            lr = lr,
            betas = betas,
            eps = eps,
            weight_decay = weight_decay,
            alpha = alpha,
            t_alpha = t_alpha,
            t_beta3 = t_beta3,
        )
        super().__init__(params, defaults, optim_bits, is_paged)
        if args is None:
            args = {}
            args["optim_bits"] = optim_bits
            args["min_8bit_size"] = min_8bit_size
            args["max_unorm"] = max_unorm
            args["skip_zeros"] = skip_zeros
            args["percentile_clipping"] = percentile_clipping
            args["block_wise"] = True
            self.args = MockArgs(args)
        else:
            self.args = args
        self._percentile_clipping = getattr(self.args, "percentile_clipping", 100)
        self.optimizer_name = optimizer_name
        self.capturable = bool(capturable)

    def _device_lr(self, gindex, lr, device):
        # capturable: the kernel reads the rate from device memory. A float fills a per-group
        # buffer (inside a captured graph that value is fixed; pass a tensor lr to schedule it).
        if torch.is_tensor(lr):
            return lr if lr.device == device else lr.to(device)
        bufs = self.__dict__.setdefault("_unsloth_lr_buffers", {})
        buf = bufs.get((gindex, device))
        if buf is None:
            buf = bufs[(gindex, device)] = torch.empty((), dtype = torch.float32, device = device)
        return buf.fill_(lr)

    @torch.no_grad()
    def init_state(self, group, p, gindex, pindex):
        config = self.get_config(gindex, pindex, group)
        if config["optim_bits"] == 32:
            dtype = torch.float32
        elif config["optim_bits"] == 8:
            dtype = torch.uint8
        else:
            raise NotImplementedError(
                f"Amount of optimizer bits not supported: {config['optim_bits']}"
            )
        if p.numel() < config["min_8bit_size"]:
            dtype = torch.float32
        state = self.state[p]
        state["step"] = (
            torch.zeros((), dtype = torch.float32, device = p.device) if self.capturable else 0
        )
        if dtype == torch.float32:
            state["state1"] = self.get_state_buffer(p, dtype = torch.float32)
            state["state2"] = self.get_state_buffer(p, dtype = torch.float32)
        else:
            if "dynamic" not in self.name2qmap:
                self.fill_qmap()
            self.name2qmap["dynamic"] = self.name2qmap["dynamic"].to(p.device)
            self.name2qmap["udynamic"] = self.name2qmap["udynamic"].to(p.device)
            state["state1"] = self.get_state_buffer(p, dtype = torch.uint8)
            state["qmap1"] = self.name2qmap["dynamic"]
            state["state2"] = self.get_state_buffer(p, dtype = torch.uint8)
            state["qmap2"] = self.name2qmap["udynamic"]
            blocksize = 256
            n = p.numel()
            blocks = (n // blocksize) + bool(n % blocksize)
            state["absmax1"] = torch.zeros((blocks,), dtype = torch.float32, device = p.device)
            state["absmax2"] = torch.zeros((blocks,), dtype = torch.float32, device = p.device)
        # bitsandbytes' history vectors (same keys, shapes and dtypes, so checkpoints cross)
        if config.get("percentile_clipping", 100) < 100:
            state["gnorm_vec"] = torch.zeros((100,), dtype = torch.float32, device = p.device)
        if config["max_unorm"] > 0.0:
            state["unorm_vec"] = torch.zeros((1,), dtype = torch.float32, device = p.device)

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        p.data = p.data.contiguous()
        p.grad = p.grad.contiguous()
        state = self.state[p]
        grad = p.grad
        for key in ("state1", "state2"):
            if not state[key].is_contiguous():
                state[key] = _flat_state(state[key], p)
        config = self.get_config(gindex, pindex, group)
        _refuse_unsupported(config, self)
        _check_dtypes(self.optimizer_name, p, grad)
        if self.optimizer_name == "ademamix":
            state["step"] += 1
            betas = config["betas"]
            _ademamix_update(
                p,
                grad,
                state,
                config,
                betas[2] if len(betas) >= 3 else 0.0,
                config.get("alpha", 0.0),
            )
            return
        if torch.is_tensor(state["step"]):
            state["step"].add_(1)
        else:
            state["step"] += 1
        step = state["step"]
        beta1, beta2 = config["betas"][0], config["betas"][1]
        eps, lr, weight_decay = config["eps"], config["lr"], config["weight_decay"]
        if torch.is_tensor(step):
            lr = self._device_lr(gindex, lr, p.device)
        elif torch.is_tensor(lr):
            lr = float(lr)  # bitsandbytes reads a tensor learning rate as a float too
        eight = state["state1"].dtype == torch.uint8
        kernels = _triton_kernels(p.device)
        if kernels is not None and p.dtype is torch.bfloat16 and not _bf16_triton_ok(p.device):
            kernels = None
        if config.get("percentile_clipping", 100) < 100 or (
            config["max_unorm"] > 0.0 and not eight
        ):
            _clipped_adam_step(p, grad, state, config, step, lr, eight, kernels)
            return
        if kernels is not None:
            try:
                if eight:
                    kernels.compiled_safe_8bit_step(
                        p,
                        grad,
                        state["state1"],
                        state["state2"],
                        state["qmap1"],
                        state["qmap2"],
                        state["absmax1"],
                        state["absmax2"],
                        step,
                        lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                        v_floor = _v_floor_of(p),
                    )
                else:
                    kernels.compiled_safe_32bit_step(
                        p,
                        grad,
                        state["state1"],
                        state["state2"],
                        step,
                        lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                    )
                return
            except Exception as error:
                # a dtype / layout the kernels do not take steps this weight with torch ops
                if type(error).__name__ != "Adam8bitUnsupported" and not _triton_failed(error):
                    raise
        together = self.__dict__.get(_TOGETHER)
        if eight and together is not None and _steps_together(self, step):
            together.append(
                (p, grad, state, step, lr, beta1, beta2, eps, weight_decay, _v_floor_of(p))
            )
        elif eight:
            adam_8bit_blockwise_torch(
                p,
                grad,
                state["state1"],
                state["state2"],
                state["qmap1"],
                state["qmap2"],
                state["absmax1"],
                state["absmax2"],
                step,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                v_floor = _v_floor_of(p),
            )
        else:
            adam_32bit_torch(
                p, grad, state["state1"], state["state2"], step, lr, beta1, beta2, eps, weight_decay
            )


def _check_dtypes(name, p, grad):
    if p.dtype not in (torch.float32, torch.float16, torch.bfloat16) or grad.dtype != p.dtype:
        raise ValueError(
            f"Unsloth: bitsandbytes {name} needs float32 / float16 / bfloat16 weights with "
            f"gradients of the same dtype, got weight {p.dtype} and gradient {grad.dtype}"
        )


def _python_lr(lr):
    return float(lr) if torch.is_tensor(lr) else lr


def _ademamix_update(p, grad, state, config, beta3, alpha):
    step = state["step"]
    beta1, beta2 = config["betas"][0], config["betas"][1]
    lr, eps, weight_decay = _python_lr(config["lr"]), config["eps"], config["weight_decay"]
    eight = state["state1"].dtype == torch.uint8
    kernels = _lion_ademamix_kernels(p.device)
    if kernels is not None and _kernel_route(p.device, p.dtype):
        try:
            if eight:
                kernels.compiled_safe_ademamix_8bit_step(
                    p, grad, state["state1"], state["state2"], state["qmap1"], state["qmap2"],
                    state["absmax1"], state["absmax2"], step, lr, beta1, beta2, beta3, alpha, eps,
                    weight_decay,
                )  # fmt: skip
            else:
                kernels.compiled_safe_ademamix_32bit_step(
                    p, grad, state["state1"], state["state2"], step, lr, beta1, beta2, beta3,
                    alpha, eps, weight_decay,
                )  # fmt: skip
            return
        except Exception as error:
            # Torch ops for an unsupported dtype / layout or a kernel failure; other errors re-raise.
            if type(error).__name__ != "Adam8bitUnsupported" and not _triton_failed(error):
                raise
    if eight:
        ademamix_8bit_blockwise_torch(
            p, grad, state["state1"], state["state2"], state["qmap1"], state["qmap2"],
            state["absmax1"], state["absmax2"], step, lr, beta1, beta2, beta3, alpha, eps,
            weight_decay,
        )  # fmt: skip
    else:
        ademamix_32bit_torch(
            p, grad, state["state1"], state["state2"], step, lr, beta1, beta2, beta3, alpha, eps,
            weight_decay,
        )  # fmt: skip


class Optimizer1State(Optimizer8bit):
    _NAMES = ("lion",)  # sgd.py, rmsprop.py, adagrad.py and lars.py add theirs

    def __init__(
        self,
        optimizer_name,
        params,
        lr = 1e-3,
        betas = (0.9, 0.0),
        eps = 1e-8,
        weight_decay = 0.0,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 0.0,
        skip_zeros = False,
        is_paged = False,
        **legacy,
    ):
        _check_legacy(type(self).__name__, legacy)
        if optimizer_name not in self._NAMES:
            raise RuntimeError(
                f"Unsloth: the bitsandbytes stand-in steps Lion as its one-state optimizer, not "
                f"`{optimizer_name}`. Install bitsandbytes for it."
            )
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        for i in range(len(betas)):
            if not 0.0 <= betas[i] < 1.0:
                raise ValueError(f"Invalid beta parameter at index {i}: {betas[i]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if max_unorm > 0.0 or skip_zeros:
            raise ValueError(
                "Unsloth: max_unorm and skip_zeros need the bitsandbytes package; the stand-in "
                "supports max_unorm=0.0, skip_zeros=False."
            )
        defaults = dict(lr = lr, betas = betas, eps = eps, weight_decay = weight_decay)
        super().__init__(params, defaults, optim_bits, is_paged)
        if args is None:
            args = {}
            args["optim_bits"] = optim_bits
            args["min_8bit_size"] = min_8bit_size
            args["max_unorm"] = max_unorm
            args["skip_zeros"] = skip_zeros
            args["percentile_clipping"] = 100
            args["block_wise"] = True
            self.args = MockArgs(args)
        else:
            self.args = args
        self._percentile_clipping = getattr(self.args, "percentile_clipping", 100)
        self.optimizer_name = optimizer_name

    @torch.no_grad()
    def init_state(self, group, p, gindex, pindex):
        config = self.get_config(gindex, pindex, group)
        if config["optim_bits"] == 32:
            dtype = torch.float32
        elif config["optim_bits"] == 8:
            dtype = torch.uint8
        else:
            raise NotImplementedError(
                f"Amount of optimizer bits not supported: {config['optim_bits']}"
            )
        if p.numel() < config["min_8bit_size"]:
            dtype = torch.float32
        state = self.state[p]
        state["step"] = 0
        if dtype == torch.float32:
            state["state1"] = self.get_state_buffer(p, dtype = torch.float32)
        else:
            if "dynamic" not in self.name2qmap:
                self.fill_qmap()
            self.name2qmap["dynamic"] = self.name2qmap["dynamic"].to(p.device)
            state["state1"] = self.get_state_buffer(p, dtype = torch.uint8)
            state["qmap1"] = self.name2qmap["dynamic"]
            n = p.numel()
            blocks = (n // 256) + bool(n % 256)
            state["absmax1"] = torch.zeros((blocks,), dtype = torch.float32, device = p.device)

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        p.data = p.data.contiguous()
        p.grad = p.grad.contiguous()
        state = self.state[p]
        grad = p.grad
        if not state["state1"].is_contiguous():
            state["state1"] = _flat_state(state["state1"], p)
        config = self.get_config(gindex, pindex, group)
        _refuse_unsupported(config, self)
        _check_dtypes(self.optimizer_name, p, grad)
        state["step"] += 1
        step = state["step"]
        beta1, beta2 = config["betas"][0], config["betas"][1]
        lr, weight_decay = _python_lr(config["lr"]), config["weight_decay"]
        eight = state["state1"].dtype == torch.uint8
        kernels = _lion_ademamix_kernels(p.device)
        if kernels is not None and _kernel_route(p.device, p.dtype):
            try:
                if eight:
                    kernels.compiled_safe_lion_8bit_step(
                        p, grad, state["state1"], state["qmap1"], state["absmax1"], step, lr,
                        beta1, beta2, weight_decay,
                    )  # fmt: skip
                else:
                    kernels.compiled_safe_lion_32bit_step(
                        p, grad, state["state1"], step, lr, beta1, beta2, weight_decay
                    )
                return
            except Exception as error:
                if type(error).__name__ != "Adam8bitUnsupported" and not _triton_failed(error):
                    raise
        if eight:
            lion_8bit_blockwise_torch(
                p, grad, state["state1"], state["qmap1"], state["absmax1"], step, lr, beta1,
                beta2, weight_decay,
            )  # fmt: skip
        else:
            lion_32bit_torch(p, grad, state["state1"], step, lr, beta1, beta2, weight_decay)


def _unsupported(
    config,
    optimizer = None,
    name = None,
    capturable = None,
):
    """skip_zeros always; max_unorm / percentile_clipping except on non-capturable Adam; max_unorm on LAMB / LARS."""
    if config.get("skip_zeros", False):
        return True
    clipping = config.get("percentile_clipping", 100)
    if type(clipping) is not int or not 0 <= clipping <= 100:
        return True  # refused by _refuse_unsupported
    if config.get("max_unorm", 0.0) > 0.0 or clipping < 100:
        if optimizer is not None:
            name = getattr(optimizer, "optimizer_name", None)
            capturable = getattr(optimizer, "capturable", False)
        trust = clipping == 100 and name in ("lamb", "lars")
        return not (name == "adam" or trust) or bool(capturable)
    return False


def _refuse_unsupported(
    config,
    optimizer = None,
    name = None,
    capturable = None,
):
    clipping = config.get("percentile_clipping", 100)
    if (
        clipping == 100
        and not config.get("skip_zeros", False)
        and not config.get("max_unorm", 0.0) > 0.0
    ):
        return  # per weight, per step: the plain case first
    if type(clipping) is not int or not 0 <= clipping <= 100:
        raise ValueError(
            f"Unsloth: percentile_clipping must be an int in [0, 100], got {clipping!r}"
        )
    if _unsupported(config, optimizer, name, capturable):
        raise ValueError(
            "Unsloth: skip_zeros needs the bitsandbytes package; the stand-in supports "
            "skip_zeros=False, percentile_clipping only for Adam / AdamW without capturable=True, and "
            "max_unorm for those, LAMB and LARS (also as a per-parameter override)."
        )


# Set by a loader (FSDP2 / TP) that allocated gnorm_vec but restored no saved history into it.
_GNORM_UNSEEDED = "_unsloth_gnorm_vec_unseeded"


def _clipping_scales(p, grad, state, config, step, beta1, beta2, eps):
    """(gnorm_scale, update_scale) on device, None when off. A fresh history is filled with this grad, not zeros."""
    gnorm_scale = None
    percentile = config.get("percentile_clipping", 100)
    if percentile < 100:
        gnorm_vec = state.get("gnorm_vec")
        seed = state.pop(_GNORM_UNSEEDED, False) or gnorm_vec is None
        if gnorm_vec is None:
            gnorm_vec = state["gnorm_vec"] = torch.zeros(
                (100,), dtype = torch.float32, device = p.device
            )
        norm2 = torch.linalg.vector_norm(grad, dtype = torch.float32).square()
        slot = step % 100
        if step == 1:
            gnorm_vec[slot] = 0.0
            gnorm_vec.add_(norm2)
        elif seed:
            gnorm_vec.copy_(norm2.expand(100))
        else:
            gnorm_vec[slot] = norm2
        current = torch.sqrt(gnorm_vec[slot])
        clip = torch.sqrt(torch.sort(gnorm_vec).values[percentile])
        gnorm_scale = torch.where(current > clip, clip / current, 1.0)
    max_unorm = config["max_unorm"]
    if max_unorm <= 0.0 or state["state1"].dtype == torch.uint8:
        return gnorm_scale, None
    unorm_vec = state.get("unorm_vec")
    if unorm_vec is None:
        unorm_vec = state["unorm_vec"] = torch.zeros((1,), dtype = torch.float32, device = p.device)
    param_norm = torch.linalg.vector_norm(p, dtype = torch.float32)
    # float32 scalars, as the CUDA kernel's (a float64 beta2 moves the norm by ~1e-5)
    beta1, beta2, eps = (_f32(x) for x in (beta1, beta2, eps))
    s1 = grad.float() if grad.dtype != torch.float32 else grad.clone()
    if gnorm_scale is not None:
        s1.mul_(gnorm_scale)
        if grad.dtype != torch.float32:  # the kernel's scaled gradient, stored back in its dtype
            s1 = s1.to(grad.dtype).float()
    s2 = torch.mul(s1, s1).mul_(_f32(1.0 - beta2)).add_(state["state2"], alpha = beta2)
    s1.mul_(_f32(1.0 - beta1)).add_(state["state1"], alpha = beta1)
    s1.mul_(_f32(1.0 / _f32(1.0 - _f32(beta1**step))))
    s2.mul_(_f32(1.0 / _f32(1.0 - _f32(beta2**step)))).sqrt_().add_(eps)
    unorm_vec.copy_(torch.linalg.vector_norm(s1.div_(s2)).square().reshape(1))
    del s1, s2
    current = torch.sqrt(unorm_vec[0])
    limit = max_unorm * param_norm
    return gnorm_scale, torch.where(current > limit, limit / current, 1.0)


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _clipped_adam_step(p, grad, state, config, step, lr, eight, kernels):
    """percentile_clipping decays after the step (bitsandbytes < 0.50's order); otherwise decay_first() decides."""
    beta1, beta2 = config["betas"][0], config["betas"][1]
    eps, weight_decay = config["eps"], config["weight_decay"]
    gnorm_scale, update_scale = _clipping_scales(p, grad, state, config, step, beta1, beta2, eps)
    decay_before = False if config.get("percentile_clipping", 100) < 100 else None
    if eight:
        args = (p, grad, state["state1"], state["state2"], state["qmap1"], state["qmap2"],
                state["absmax1"], state["absmax2"], step, lr, beta1, beta2, eps, weight_decay)  # fmt: skip
        scale = 1.0 if gnorm_scale is None else gnorm_scale
        if kernels is not None:
            try:
                kernels.adam_8bit_blockwise_step(
                    *args, scale, v_floor = _v_floor_of(p), decay_before = decay_before
                )
                return
            except Exception as error:
                if type(error).__name__ != "Adam8bitUnsupported" and not _triton_failed(error):
                    raise
        adam_8bit_blockwise_torch(*args, scale, v_floor = _v_floor_of(p), decay_before = decay_before)
        return
    args = (p, grad, state["state1"], state["state2"], step, lr, beta1, beta2, eps, weight_decay)
    if kernels is not None:
        one = torch.ones((), dtype = torch.float32, device = p.device)
        scales = torch.stack(
            [
                one if gnorm_scale is None else gnorm_scale,
                one if update_scale is None else update_scale,
            ]
        )
        try:
            kernels.adam_32bit_step(*args, scales, decay_before = decay_before)
            return
        except Exception as error:
            if type(error).__name__ != "Adam8bitUnsupported" and not _triton_failed(error):
                raise
    adam_32bit_torch(
        *args,
        1.0 if gnorm_scale is None else gnorm_scale,
        update_scale = update_scale,
        round_g = gnorm_scale is not None,
        decay_before = decay_before,
    )


_NOTICED = set()
# bitsandbytes-only constructor arguments, dropped for the torch optimizer.
_BNB_ONLY = (
    "optim_bits",
    "args",
    "min_8bit_size",
    "percentile_clipping",
    "block_wise",
    "is_paged",
    "max_unorm",
    "skip_zeros",
)
# Keys only bitsandbytes optimizer state has: such a checkpoint cannot resume a torch optimizer.
_BNB_STATE_KEYS = ("state1", "state2", "qmap1", "qmap2", "absmax1", "absmax2")


def _materialize(params):
    """List of parameters or of param-group dicts, every generator consumed exactly once."""
    out = []
    for item in params:
        if isinstance(item, dict):
            group = dict(item)
            group_params = group.get("params", ())
            if isinstance(group_params, torch.Tensor):
                group_params = [group_params]
            group["params"] = list(group_params)
            out.append(group)
        else:
            out.append(item)
    return out


def _parameters(params):
    for item in params:
        if isinstance(item, dict):
            yield from item["params"]
        else:
            yield item


def _refuse_bnb_state(optimizer, state_dict):
    for state in (state_dict.get("state") or {}).values():
        if isinstance(state, dict) and any(key in state for key in _BNB_STATE_KEYS):
            raise RuntimeError(
                "Unsloth: this optimizer checkpoint holds bitsandbytes 8-bit state, which the "
                "bitsandbytes stand-in's torch optimizer cannot resume. Resume with bitsandbytes "
                "installed, or start the optimizer fresh."
            )


def torch_optimizer_fallback(name, base):
    """A `base` subclass named `name` whose construction returns a plain `base` (torch) optimizer,
    ignoring bitsandbytes-only arguments (SGD / RMSprop / Adagrad: no 8-bit state here)."""

    def __new__(cls, params, *args, **kwargs):
        for key in _BNB_ONLY:
            kwargs.pop(key, None)
        params = _materialize([params] if isinstance(params, torch.Tensor) else params)
        if any(
            getattr(p, "dtype", None) is torch.float16 and p.requires_grad
            for p in _parameters(params)
        ):
            # bitsandbytes keeps fp32 math for fp16 weights; torch state in fp16 overflows.
            raise RuntimeError(
                f"Unsloth: `{name}` without bitsandbytes runs torch.optim.{base.__name__}, which "
                "cannot step float16 parameters safely. Train float32 / bfloat16 parameters, "
                "or install bitsandbytes."
            )
        if name not in _NOTICED:
            _NOTICED.add(name)
            # print, not warnings.warn: training scripts commonly silence warnings.
            print(
                f"Unsloth: bitsandbytes is unavailable, so `{name}` runs torch.optim."
                f"{base.__name__} with full precision optimizer states (more memory than 8-bit "
                "states, same update rule). Install bitsandbytes for 8-bit optimizers."
            )
        optimizer = base(params, *args, **kwargs)
        hook = getattr(optimizer, "register_load_state_dict_pre_hook", None)
        if hook is not None:
            hook(_refuse_bnb_state)
        return optimizer

    # A torch.optim subclass, so transformers >= 5 (which calls anything else a factory) builds it
    # like a class; __new__ hands back the plain `base` instance, so __init__ here never runs.
    return type(
        name,
        (base,),
        {"__new__": __new__, "__module__": "bitsandbytes.optim", "__qualname__": name},
    )
