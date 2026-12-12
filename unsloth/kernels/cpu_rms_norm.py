# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fused RMSNorm forward/backward for standard (Llama-style) RMSNorm modules on CPU, rounding where the module does."""

import inspect
import os
import sys
import threading
import time
import types

import torch

_MIN_ROWS = 64  # below this, compiled calls cost about what the eager ops do
_LOCK = threading.Lock()
STATE = [0.0, None]
PLAN = {
    "compile": False,
    "last": 0.0,
    "step": None,
    "start": 0,
}  # start: global_step at train begin (resume)
# Saved seconds per eager forward-norm second (only the forward is timed); 1.5 is below the measured ~1.9x.
_SAVED_PER_FORWARD_SECOND = 1.5
ENGAGED = [0]
_FUSED_FORWARDS = {}  # class -> fused forward, None if its forward is not the standard one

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
    # Cold compile of both graphs plus the probe (empty Inductor cache, torch 2.14, 4 threads): 14.7-20.8 s on a
    # loaded shared host, so 25 s keeps short runs from paying for a compile they never earn back.
    return 25.0


def _block_compile(model):
    """unsloth_zoo's CPU decoder-layer compile on model: "pending" (not decided yet), "compiled" or None."""
    base = getattr(model, "base_model", None)
    for candidate in (model, base, getattr(base, "model", None)):
        state = getattr(candidate, "__dict__", {})
        if state.get("_unsloth_cpu_compiled", False):
            return "compiled"
        if state.get("_unsloth_cpu_compile_pending", False):
            return "pending"
    return None


def _layer_decide_step():
    gate = sys.modules.get("unsloth_zoo.cpu.trainer")
    step = getattr(gate, "_COMPILE_DECIDE_STEP", 2)
    return step if type(step) is int else 2


def _step_end(
    global_step,
    max_steps,
    model = None,
):
    if STATE[1] is not None or PLAN["compile"] or _mode() != "auto":
        return
    spent, PLAN["last"] = STATE[0] - PLAN["last"], STATE[0]
    seen = global_step - PLAN["start"]  # steps of this train() call, as the zoo gate counts them
    if seen < 2:  # step 1 pays for warm-up: never measured
        return
    PLAN["step"] = spent if PLAN["step"] is None else min(PLAN["step"], spent)
    # The layer compile traces the module forward, so it leaves only norms outside the layers (the final norm):
    # never pay a second compile next to it. Its gate (unsloth_zoo's CPU SFTTrainer) decides at the end of step
    # _layer_decide_step(), after this callback; still pending later means no gate runs (a plain Trainer).
    layer_compile = _block_compile(model)
    if layer_compile == "compiled" or (layer_compile == "pending" and seen <= _layer_decide_step()):
        return
    left = (max_steps or 0) - global_step
    if PLAN["step"] > 0 and left * PLAN["step"] * _SAVED_PER_FORWARD_SECOND > _compile_seconds():
        PLAN["compile"] = True


def _callback_class():
    from transformers import TrainerCallback
    class UnslothCPUFusedRMSNormCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            PLAN["last"], PLAN["step"] = STATE[0], None
            PLAN["start"] = getattr(state, "global_step", 0) or 0

        def on_step_end(self, args, state, control, **kwargs):
            _step_end(state.global_step, state.max_steps, kwargs.get("model"))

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


def _torch_keeps_rounding():
    """Inductor's CPU codegen before torch 2.13 drops the bf16 rounding points, so the probe always rejected it:
    skip the compile instead of paying for it."""
    try:
        major, minor = (int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    except ValueError:
        return True
    return (major, minor) >= (2, 13)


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
    eps = 1e-6,
    trainable = True,
):
    """Kernels if they keep the bf16 rounding points, else False: Inductor's CPU codegen drops them before torch 2.13."""
    try:
        # inference_mode(False) turns grad mode on, so no_grad comes after it: the kernels always run with grad
        # mode off, and a probe compiled with it on would make the first real calls recompile.
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled = False):
            # A probe with rows == width would compile the row count as the width: static rows, recompiles.
            rows = rows + 1 if rows == width else rows
            gen = torch.Generator().manual_seed(0)
            x = torch.randn(rows, width, generator = gen).to(torch.bfloat16)
            w = (1 + 0.1 * torch.randn(width, generator = gen)).to(torch.bfloat16)
            g = torch.randn(rows, width, generator = gen).to(torch.bfloat16)
            weight = torch.nn.Parameter(
                w, requires_grad = trainable
            )  # as the modules pass it: see _plain
            out, rstd = kernels[0](*_plain(x), weight, eps)
            dx, dw = kernels[1](*_plain(g, x), weight, rstd, True)
            ref_out, ref_rstd = _forward(x, w, eps)
            ref_dx, ref_dw = _backward(g, x, w, ref_rstd, True)
            # Only the float32 row sums may reorder: a stray ulp, never a fraction of the outputs.
            off = max(
                (a != b).float().mean().item()
                for a, b in ((out, ref_out), (dx, ref_dx), (dw, ref_dw))
            )
    except Exception:
        return False
    return kernels if off <= 1e-2 else False


def _compiled(
    width = 256,
    eps = 1e-6,
    trainable = True,
):
    """Compiles and probes the kernels at the first fused call's width, epsilon and weight kind, so the probed kernels
    are the ones the calls use. Rows are dynamic; each width gets its own kernels (see _plain)."""
    state = STATE[1]
    if state is None:
        with _LOCK:
            if STATE[1] is None:
                kernels = False
                if _torch_keeps_rounding() and _compile_possible():
                    options = {"emulate_precision_casts": True}
                    try:  # torch without the option raises here
                        kernels = (
                            torch.compile(_forward, dynamic = True, options = options),
                            torch.compile(_backward, dynamic = True, options = options),
                        )
                    except Exception:
                        pass
                STATE[1] = kernels and _rounds_like_eager(
                    kernels, width = width, eps = eps, trainable = trainable
                )
        state = STATE[1]
    return state


def _plain(*tensors):
    """Detached: requires_grad and view guards that differ from the probe's inputs would make Dynamo recompile.
    The weight is passed as is: Dynamo keeps a parameter's shape static, so each width gets its own kernels (a
    width-generic weight-gradient reduction measured 4-15% slower), with no per-call shape marking."""
    return tuple(t.detach() if t.requires_grad else t for t in tensors)


def _eager_backward(grad, x, weight, eps, need_x, need_w, create_graph):
    with torch.enable_grad():
        if not create_graph or not x.requires_grad:
            x = x.detach().requires_grad_(need_x)
        if not create_graph or not weight.requires_grad:
            weight = weight.detach().requires_grad_(need_w)
        x2 = x.reshape(-1, x.shape[-1])
        h = x2.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + eps)
        inputs = [t for t, need in ((x, need_x), (weight, need_w)) if need]
        grads = iter(
            torch.autograd.grad(weight * h.to(x2.dtype), inputs, grad, create_graph = create_graph)
        )
        dx = next(grads) if need_x else None
        dw = next(grads) if need_w else None
    return dx, dw


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, kernels):
        with torch.no_grad(), torch.autocast("cpu", enabled = False):
            out, rstd = kernels[0](*_plain(x.reshape(-1, x.shape[-1])), weight, eps)
        # x itself, not its reshape: a double backward differentiates through the saved x.
        ctx.save_for_backward(x, weight, rstd)
        # The weight object too: the kernels need the parameter itself, not its saved-tensor unpacking (see _plain).
        ctx.kernels, ctx.shape, ctx.eps, ctx.weight = kernels, x.shape, eps, weight
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        x, weight, rstd = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad2 = grad.reshape(-1, grad.shape[-1]).contiguous()
        if torch.is_grad_enabled():
            # create_graph = True: the module's own ops, so the gradient can be differentiated again.
            dx, dw = _eager_backward(grad2, x, weight, ctx.eps, need_x, need_w, create_graph = True)
        else:
            try:
                with torch.autocast("cpu", enabled = False):
                    dx, dw = ctx.kernels[1](
                        *_plain(grad2, x.reshape(-1, x.shape[-1])), ctx.weight, rstd, bool(need_w)
                    )
            except Exception:
                STATE[1] = False
                dx, dw = _eager_backward(
                    grad2, x, weight, ctx.eps, need_x, need_w, create_graph = False
                )
        return (
            (dx.reshape(ctx.shape) if need_x and dx is not None else None),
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
            kernels = _compiled(
                hidden_states.shape[-1], float(self.variance_epsilon), self.weight.requires_grad
            )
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
                    out = kernels[0](*_plain(x2), self.weight, eps)[0]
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
    """Give every standard RMSNorm module in model the fused forward, as an instance attribute: modules of other
    models keep their class's forward. Returns the patched class names."""
    if _mode() is None:
        return []
    patched = set()
    for module in model.modules():
        cls = type(module)
        if not cls.__name__.endswith("RMSNorm") or "forward" in vars(module):
            continue  # already patched, or forward replaced by someone else (accelerate hooks)
        if cls not in _FUSED_FORWARDS:
            _FUSED_FORWARDS[cls] = _make_forward(cls.forward) if _is_standard(cls) else None
        fused = _FUSED_FORWARDS[cls]
        if fused is not None:
            module.forward = types.MethodType(fused, module)
            patched.add(cls.__name__)
    if patched:
        _install_callback()
    return sorted(patched)
