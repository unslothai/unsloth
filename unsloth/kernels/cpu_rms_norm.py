# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fused RMSNorm forward/backward for standard (Llama-style) RMSNorm modules on CPU, rounding where the module does."""

import inspect
import os
import sys
import threading
import time

import torch

_MIN_ROWS = 64  # below this, compiled calls cost about what the eager ops do
_LOCK = threading.Lock()
STATE = [0.0, None]
PLAN = {"compile": False, "last": 0.0, "step": None}
# Saved seconds per eager forward-norm second (only the forward is timed); 1.5 is below the measured ~1.9x.
_SAVED_PER_FORWARD_SECOND = 1.5
ENGAGED = [0]
_PATCHED = {}

_CANONICAL = (
    "input_dtype = hidden_states.dtype",
    "hidden_states = hidden_states.to(torch.float32)",
    "variance = hidden_states.pow(2).mean(-1, keepdim=True)",
    "hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)",
    "return self.weight * hidden_states.to(input_dtype)",
)


def _mode():
    value = os.environ.get("UNSLOTH_CPU_FUSED_RMS_NORM", "").strip().lower()
    if value in ("0", "false", "no", "off"):
        return None
    if value in ("1", "true", "yes", "on"):
        return "always"
    return "auto"


def _compile_seconds():
    # Measured cold compile of both graphs in a training run: 12-14 s.
    return 15.0


def _step_end(global_step, max_steps):
    if STATE[1] is not None or PLAN["compile"] or _mode() != "auto":
        return
    spent, PLAN["last"] = STATE[0] - PLAN["last"], STATE[0]
    if global_step < 2:  # step 1 pays for warm-up: never measured
        return
    PLAN["step"] = spent if PLAN["step"] is None else min(PLAN["step"], spent)
    left = (max_steps or 0) - global_step
    if PLAN["step"] > 0 and left * PLAN["step"] * _SAVED_PER_FORWARD_SECOND > _compile_seconds():
        PLAN["compile"] = True


def _callback_class():
    from transformers import TrainerCallback
    class UnslothCPUFusedRMSNormCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            PLAN["last"], PLAN["step"] = STATE[0], None

        def on_step_end(self, args, state, control, **kwargs):
            _step_end(state.global_step, state.max_steps)

    return UnslothCPUFusedRMSNormCallback


def _install_callback():
    """Every later Trainer gets the callback: transformers instantiates DEFAULT_CALLBACKS per Trainer."""
    try:
        import transformers.trainer as trainer
        callbacks = trainer.DEFAULT_CALLBACKS
    except Exception:
        return False
    if not any(getattr(c, "__name__", "") == "UnslothCPUFusedRMSNormCallback" for c in callbacks):
        callbacks.append(_callback_class())
    return True


def _forward(x, weight, eps: float):
    h = x.to(torch.float32)
    rstd = torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + eps)
    return weight * (h * rstd).to(x.dtype), rstd


def _backward(grad, x, weight, rstd, weight_grad: bool):
    h = x.to(torch.float32)
    normed = h * rstd
    # Rounded to the input dtype first, as the module's autograd does.
    dn = (grad * weight).to(x.dtype).to(torch.float32)
    dot = (dn * normed).sum(-1, keepdim = True) * (1.0 / x.shape[-1])
    dx = ((dn - normed * dot) * rstd).to(x.dtype)
    if not weight_grad:
        return dx, None
    dw = (grad.to(torch.float32) * normed.to(x.dtype).to(torch.float32)).sum(0).to(weight.dtype)
    return dx, dw


def _compile_possible():
    # Mirrors kernels/gguf_reference.py; this module cannot import it (unsloth.kernels pulls in the GPU stack).
    if os.environ.get("TORCHDYNAMO_DISABLE", "").strip().lower() in ("1", "true"):
        return False
    if os.environ.get("UNSLOTH_CPU_COMPILE", "").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        import torch._dynamo
        if getattr(torch._dynamo.config, "disable", False):
            return False
        if sys.platform == "win32":
            from unsloth_zoo.cpu.loader import _load_msvc_environment
            return bool(_load_msvc_environment())
    except Exception:
        return False
    return True


def _rounds_like_eager(
    kernels,
    rows = 128,
    width = 256,
):
    """Kernels if they keep the bf16 rounding points, else False: Inductor's CPU codegen drops them before torch 2.13."""
    try:
        with torch.no_grad(), torch.inference_mode(False), torch.autocast("cpu", enabled = False):
            gen = torch.Generator().manual_seed(0)
            x = torch.randn(rows, width, generator = gen).to(torch.bfloat16)
            w = (1 + 0.1 * torch.randn(width, generator = gen)).to(torch.bfloat16)
            g = torch.randn(rows, width, generator = gen).to(torch.bfloat16)
            out, rstd = kernels[0](x, w, 1e-6)
            dx, dw = kernels[1](g, x, w, rstd, True)
            ref_out, ref_rstd = _forward(x, w, 1e-6)
            ref_dx, ref_dw = _backward(g, x, w, ref_rstd, True)
            # Only the float32 row sums may reorder: a stray ulp, never a fraction of the outputs.
            off = max(
                (a != b).float().mean().item()
                for a, b in ((out, ref_out), (dx, ref_dx), (dw, ref_dw))
            )
    except Exception:
        return False
    return kernels if off <= 1e-2 else False


def _compiled():
    state = STATE[1]
    if state is None:
        with _LOCK:
            if STATE[1] is None:
                kernels = False
                if _compile_possible():
                    options = {"emulate_precision_casts": True}
                    try:  # torch without the option raises here
                        kernels = (
                            torch.compile(_forward, dynamic = True, options = options),
                            torch.compile(_backward, dynamic = True, options = options),
                        )
                    except Exception:
                        pass
                STATE[1] = kernels and _rounds_like_eager(kernels)
        state = STATE[1]
    return state


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, kernels):
        x2 = x.reshape(-1, x.shape[-1])
        with torch.no_grad(), torch.autocast("cpu", enabled = False):
            out, rstd = kernels[0](x2, weight, eps)
        ctx.save_for_backward(x2, weight, rstd)
        ctx.kernels, ctx.shape, ctx.eps = kernels, x.shape, eps
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        x2, weight, rstd = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad2 = grad.reshape(-1, grad.shape[-1]).contiguous()
        try:
            with torch.no_grad(), torch.autocast("cpu", enabled = False):
                dx, dw = ctx.kernels[1](grad2, x2, weight, rstd, bool(need_w))
        except Exception:
            STATE[1] = False
            with torch.enable_grad():
                xr = x2.detach().requires_grad_(need_x)
                wr = weight.detach().requires_grad_(need_w)
                h = xr.to(torch.float32)
                h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + ctx.eps)
                inputs = [t for t, need in ((xr, need_x), (wr, need_w)) if need]
                grads = iter(torch.autograd.grad(wr * h.to(xr.dtype), inputs, grad2))
                dx = next(grads) if need_x else None
                dw = next(grads) if need_w else None
        return (
            (dx.view(ctx.shape) if need_x and dx is not None else None),
            (dw if need_w else None),
            None,
            None,
        )


def _usable(module, x):
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu":
        return False
    weight = getattr(module, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dim() != 1
        or x.dim() < 2
        or weight.shape[0] != x.shape[-1]
    ):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or weight.device.type != "cpu":
        return False
    if x.numel() < _MIN_ROWS * x.shape[-1] or torch.is_inference_mode_enabled() or x.is_inference():
        return False
    return type(getattr(module, "variance_epsilon", None)) in (int, float)


def _make_forward(original):
    def forward(self, hidden_states, *args, **kwargs):
        # is_compiling() first: a traced call must not read STATE (a guard on it recompiles the whole model).
        if torch.compiler.is_compiling() or args or kwargs or STATE[1] is False:
            return original(self, hidden_states, *args, **kwargs)
        if not _usable(self, hidden_states):
            return original(self, hidden_states)
        kernels = STATE[1]
        if kernels is None:
            if not PLAN["compile"] and _mode() != "always":
                start = time.perf_counter()
                out = original(self, hidden_states)
                STATE[0] += time.perf_counter() - start
                return out
            kernels = _compiled()
            if kernels is False:
                return original(self, hidden_states)
        eps = float(self.variance_epsilon)
        try:
            if torch.is_grad_enabled() and (
                hidden_states.requires_grad or self.weight.requires_grad
            ):
                out = _FusedRMSNorm.apply(hidden_states, self.weight, eps, kernels)
            else:
                x2 = hidden_states.reshape(-1, hidden_states.shape[-1])
                with torch.autocast("cpu", enabled = False):
                    out = kernels[0](x2, self.weight, eps)[0]
                out = out.view(*hidden_states.shape[:-1], out.shape[-1])
        except Exception:
            STATE[1] = False
            return original(self, hidden_states)
        ENGAGED[0] += 1
        return out

    forward._unsloth_cpu_fused_rms_norm = True
    forward._unsloth_original = original
    return forward


def _is_standard(cls):
    forward = getattr(cls, "forward", None)
    if forward is None or getattr(forward, "_unsloth_cpu_fused_rms_norm", False):
        return False
    try:
        lines = inspect.getsource(forward).splitlines()
    except (OSError, TypeError):
        return False
    body = []
    for line in lines[1:]:
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith(('"""', "'''")):
            body.append(line)
    return tuple(body) == _CANONICAL and lines[0].strip().startswith(
        "def forward(self, hidden_states"
    )


def patch_model_rms_norms(model):
    """Patch the class of every standard RMSNorm module in model. Returns the patched class names."""
    if _mode() is None:
        return []
    patched = []
    for module in model.modules():
        cls = type(module)
        if cls in _PATCHED:
            continue
        if not cls.__name__.endswith("RMSNorm") or not _is_standard(cls):
            continue
        _PATCHED[cls] = cls.forward
        cls.forward = _make_forward(cls.forward)
        patched.append(cls.__name__)
    if _PATCHED:
        _install_callback()
    return patched
