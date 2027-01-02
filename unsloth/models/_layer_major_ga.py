# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Layer-major gradient accumulation for offload_layers: must match standard accumulation bitwise."""

import copy
import functools
import inspect
import os
import statistics
import sys
import time
import threading
from collections.abc import Mapping

import torch

__all__ = ["patch_layer_major_gradient_accumulation", "layer_major_ineligible"]

try:
    from unsloth_zoo.block_swap_layer_major import (
        boundary_bytes,
        layer_major_mode,
        run_layer_major,
        stall_fraction,
        swap_totals,
    )
except Exception:  # unsloth_zoo without layer-major windows
    run_layer_major = None
try:
    from unsloth_zoo.block_swap_layer_major import (
        ZERO_CONSUMPTION,
        rng_consumption,
        rng_same,
        rng_snapshot,
    )
except Exception:  # unsloth_zoo whose windows cannot follow standard accumulation's random draws
    rng_snapshot = None
try:
    from unsloth_zoo.block_swap_layer_major import COMPILED_IN_WINDOW, compile_epoch
except Exception:  # unsloth_zoo whose windows do not watch torch.compile
    compile_epoch = None
try:
    from ._layer_major_fsdp2 import (
        FSDP2LayerMajorProvider,
        fsdp2_decoder_units,
        fsdp2_layer_major_blocker,
        fsdp2_replicated_grad_hook,
    )
except ImportError:
    FSDP2LayerMajorProvider = None

_NOISE_WIDTH_KEY = "_unsloth_width_before_graphs"  # _block_compile.NOISE_WIDTH_KEY
_TLS = threading.local()
# UNSLOTH_OFFLOAD_LAYER_MAJOR: unset = "auto" (after copy stalls, if inputs fit), "1" if eligible, "0" never.
_DEFAULT_MODE = "auto"
# Hooks from any other package could draw random numbers or keep state that the window would reorder.
_TRUSTED_HOOK_PACKAGES = ("unsloth", "unsloth_zoo", "transformers", "peft", "accelerate", "torch")
_AUTO_STALL = 0.05
_AUTO_PROBE_STEPS = 2
_COMPILE_ABORT_MAX = 2
_COMPILE_RETRY_STEPS = 50
# Windows can cost more than the reads they save, so auto times them against standard steps.
_TIMING_WINDOWS = 3
_TIMING_CONTROLS = 2
_TIMING_MARGIN = 0.05
_TIMING_CLEAR = 0.25
_DROPOUT_KEYS = (
    "attention_dropout",
    "hidden_dropout",
    "dropout",
    "resid_pdrop",
    "attn_pdrop",
    "embd_pdrop",
)
# Expert counts: a mixture-of-experts window also holds every layer's recorded router logits.
_MOE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")


def _engine_rng():
    """Whether unsloth_zoo's window takes a random-draw plan (micro-batches start where standard ones would)."""
    if run_layer_major is None or rng_snapshot is None:
        return False
    key = id(run_layer_major)
    if key not in _ENGINE_RNG:
        try:
            _ENGINE_RNG[key] = "rng_plan" in inspect.signature(run_layer_major).parameters
        except (TypeError, ValueError):
            _ENGINE_RNG[key] = False
    return _ENGINE_RNG[key]


_ENGINE_RNG = {}


def _engine_module():
    return (
        sys.modules.get(getattr(run_layer_major, "__module__", None) or "")
        if run_layer_major is not None
        else None
    )


def _mode():
    if not os.environ.get("UNSLOTH_OFFLOAD_LAYER_MAJOR", "").strip():
        return _DEFAULT_MODE
    return layer_major_mode()


def _fsdp2_mode():
    v = os.environ.get("UNSLOTH_FSDP2_LAYER_MAJOR", "auto").strip().lower()
    if v in ("0", "false", "off", "no"):
        return "off"
    if v in ("1", "true", "on", "yes", "force"):
        return "on"
    return "auto"


def _engine_provider():
    if run_layer_major is None or FSDP2LayerMajorProvider is None:
        return False
    try:
        return "provider" in inspect.signature(run_layer_major).parameters
    except (TypeError, ValueError):
        return False


def _fsdp2_root(model):
    FSDPModule = None
    try:
        from torch.distributed.fsdp import FSDPModule
    except Exception:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except Exception:
            return None
    return (
        model
        if isinstance(model, FSDPModule) and getattr(model, "_unsloth_fsdp2_native", False)
        else None
    )


def _fsdp2_sharded_layout(model):
    layout = getattr(model, "_unsloth_fsdp2_layout", None)
    return isinstance(layout, dict) and not layout.get("fits") and not layout.get("root_only")


def _fsdp2_candidate(trainer):
    if _world_size() < 2 or not _engine_provider():
        return False
    mode = _fsdp2_mode()
    if mode == "off":
        return False
    root = _fsdp2_root(getattr(trainer, "model", None))
    if root is None:
        return False
    return mode == "on" or _fsdp2_sharded_layout(root)


def _say_once(trainer, key, message):
    said = trainer.__dict__.setdefault("_unsloth_layer_major_said", set())
    if key not in said:
        said.add(key)
        print(message)


def _block_swap_layers(model):
    """(decoder ModuleList, BlockSwap) of the model's active block swap, or (None, None)."""
    for module in model.modules():
        swapper = module.__dict__.get("_unsloth_block_swap")
        if swapper is not None and isinstance(module, torch.nn.ModuleList):
            return module, swapper
    return None, None


def _text_config(model):
    config = getattr(model, "config", None)
    get = getattr(config, "get_text_config", None)
    if callable(get):
        try:
            return get()
        except Exception:
            pass
    return config


def _audited_trainer_classes():
    """Trainer classes, matched by identity, whose per-micro-batch methods are proven against standard accumulation."""
    audited = set()
    for module, name in (
        ("trl.trainer.sft_trainer", "SFTTrainer"),
        ("trl", "SFTTrainer"),
        ("unsloth.trainer", "UnslothTrainer"),
    ):
        cls = sys.modules.get(module).__dict__.get(name) if module in sys.modules else None
        if isinstance(cls, type):
            audited.update(cls.__mro__)
    return audited


def _trainer_ok(trainer):
    """Every class above transformers.Trainer must be audited or override no Trainer attribute except __init__."""
    import transformers

    base = transformers.Trainer
    audited = _audited_trainer_classes()
    for cls in type(trainer).__mro__:
        if cls is base:
            return True
        if cls in audited:
            continue
        for name in cls.__dict__:
            if name.startswith("__") and name.endswith("__") and name != "__call__":
                continue
            if hasattr(base, name):
                return False
    return True


# These wrappers run outside training steps, so a layer-major window cannot reorder them.
_INSTANCE_OK = (
    "train",
    "_prepare_dataset",
    "_load_optimizer_and_scheduler",
    "_save_optimizer_and_scheduler",
    "get_train_dataloader",
    # optimizers/auto_fit.py: builds the optimizer; an in-backward step it engages is refused on its own.
    "create_optimizer",
    # state_offload.py, cpu_offload_step.py, _async_checkpoint.py, trainer.py's unpacked evaluation batches.
    "create_scheduler",
    "_save_checkpoint",
    "_load_best_model",
    "_sorted_checkpoints",
    "get_eval_dataloader",
    "get_test_dataloader",
)


def _instance_overrides(trainer):
    """Name of an instance attribute that shadows a Trainer method and is not known to be safe, or None."""
    cls = type(trainer)
    for name, value in trainer.__dict__.items():
        attr = getattr(cls, name, None)
        if (
            not (callable(value) and callable(attr))
            or isinstance(attr, type)
            or name in _INSTANCE_OK
        ):
            continue
        if (
            name == "training_step"
            and getattr(value, "_unsloth_layer_major_observer", None) is value
        ):
            continue
        # Our own wrappers outside the step (offload_layers host promotion's evaluate / predict demotion).
        if getattr(value, "_unsloth_layer_major_safe", False):
            continue
        return name
    return None


def _operator_modes_active():
    """These modes are thread-local, so the window's worker threads would not see them."""
    for probe in (
        getattr(torch._C, "_len_torch_function_stack", None),
        getattr(torch._C, "_len_torch_dispatch_stack", None),
        getattr(getattr(torch, "_ops", None), "_len_torch_dispatch_stack_pre_dispatch", None),
    ):
        try:
            if probe is not None and probe():
                return True
        except Exception:
            return True
    return False


def _caller_autocast():
    """Autocast entered around training_step (the trainer enters its own inside it)."""
    for device in ("cuda", "cpu"):
        try:
            if torch.is_autocast_enabled(device):
                return device
        except TypeError:
            if device == "cuda" and torch.is_autocast_enabled():
                return device
    return None


def _dropout_modules(model):
    """Dropout of any kind with p > 0 (the _DropoutNd family, or any class named like one): its draws would be
    taken in another order across micro-batches."""
    dropout_nd = getattr(torch.nn.modules.dropout, "_DropoutNd", torch.nn.Dropout)
    for name, module in model.named_modules():
        if isinstance(module, dropout_nd) or "dropout" in type(module).__name__.lower():
            p = getattr(module, "p", None)
            if not isinstance(p, (int, float)) or p > 0:
                return f"{type(module).__name__}(p = {p}) in {name or 'the model'}"
    return None


def _unsloth_compiled_patch(module):
    """Unsloth's own compiled class patches are safe: standard accumulation runs the same compiled function."""
    if "forward" in module.__dict__:
        return False
    forward = type(module).__dict__.get("forward")
    original = getattr(forward, "_torchdynamo_orig_callable", None)
    if original is None or isinstance(original, functools.partial) or hasattr(original, "__self__"):
        return False
    owner = getattr(original, "__module__", "") or ""
    return owner.split(".")[0] in ("unsloth", "unsloth_zoo")


def _compiled_in_layers(layers):
    """Foreign torch.compile in a layer: the window can use up the recompile budget the standard retry needs."""
    optimized = getattr(getattr(torch, "_dynamo", None), "OptimizedModule", None)
    for module in layers.modules():
        if getattr(module, "_compiled_call_impl", None) is not None:
            return True
        if optimized is not None and isinstance(module, optimized):
            return True
        if hasattr(
            getattr(module, "forward", None), "_torchdynamo_orig_callable"
        ) and not _unsloth_compiled_patch(module):
            return True
    return False


def _compiled_code(layers):
    for module in layers.modules():
        if getattr(module, "_compiled_call_impl", None) is not None:
            return True
        if "unsloth_compiled" in (getattr(type(module), "__module__", "") or ""):
            return True
        for owner in (module, type(module)):
            forward = getattr(owner, "forward", None)
            # Unsloth's block compile marks the forward it installs, because the compiled call is inside it.
            if (
                getattr(forward, "_unsloth_block_compiled", False)
                or hasattr(forward, "_torchdynamo_orig_callable")
                or _calls_compiled(forward)
            ):
                return True
    return False


def _calls_compiled(forward):
    """Generated compiled-cache modules: `def forward(self, x):` calls a torch.compile'd function by global name."""
    forward = getattr(forward, "__func__", forward)
    code = getattr(forward, "__code__", None)
    names = getattr(forward, "__globals__", None)
    if code is None or not isinstance(names, dict):
        return False
    for name in code.co_names:
        callee = names.get(name)
        if callable(callee) and (
            hasattr(callee, "_torchdynamo_orig_callable")
            or hasattr(getattr(callee, "__wrapped__", None), "_torchdynamo_orig_callable")
        ):
            return True
    return False


def _compile_settled(trainer, layers):
    """A window that compiles could pick other graphs than standard accumulation, so wait until nothing compiles."""
    state = trainer.__dict__.get("_unsloth_layer_major_compile")
    if state is not None and state.get("settled") is not None:
        return state["settled"]
    return compile_epoch is None or compile_epoch() is None or not _compiled_code(layers)


def _compile_step_begin(trainer):
    """At each step's start: settled when nothing compiled since the previous step's start."""
    if compile_epoch is None:
        return
    state = trainer.__dict__.setdefault(
        "_unsloth_layer_major_compile", {"epoch": None, "settled": None, "steps": 0}
    )
    epoch = compile_epoch()
    if state["steps"]:
        state["settled"] = epoch == state["epoch"]
    state["epoch"] = epoch
    state["steps"] += 1


def _timing_live(trainer, state):
    """Timing boundaries sync the device only while auto's timing decision is still open."""
    if state["decided"] or trainer.__dict__.get("_unsloth_layer_major_off") or _mode() != "auto":
        return False
    auto = trainer.__dict__.get("_unsloth_layer_major_auto")
    return auto is not None and auto["steps"] > 0 and auto["on"] is not False


def _timing_devices(trainer):
    model = getattr(trainer, "model", None)
    if model is None:
        return ()
    tensors = list(model.parameters()) + list(model.buffers())
    return tuple(
        sorted(
            {t.device for t in tensors if t.device.type not in ("cpu", "meta")},
            key = lambda d: (d.type, d.index if d.index is not None else -1),
        )
    )


def _timing_sync(trainer, state):
    # Sync only the model's devices: synchronizing another visible card would create a context (memory) on it.
    if state.get("devices") is None:
        state["devices"] = _timing_devices(trainer)
    for device in state["devices"]:
        module = getattr(torch, device.type, None)
        if module is not None and hasattr(module, "synchronize"):
            module.synchronize(device)


def _timing_step_begin(trainer, samples = None):
    """Files the previous step's time unless torch.compile ran or it was an epoch's short remainder step."""
    state = trainer.__dict__.setdefault(
        "_unsloth_layer_major_timing",
        {
            "t": None,
            "epoch": None,
            "kind": "std",
            "std": [],
            "win": [],
            "controls": 0,
            "decided": False,
            "warm": False,
            "end": None,
            "full": True,
        },
    )
    if _timing_live(trainer, state):
        _timing_sync(trainer, state)
    now = time.perf_counter()
    epoch = compile_epoch() if compile_epoch is not None else None
    if (
        state["t"] is not None
        and state["end"] is not None
        and state["full"]
        and epoch == state["epoch"]
        and state["warm"]
    ):
        state["win" if state["kind"] == "win" else "std"].append(state["end"] - state["t"])
    if state["t"] is not None:
        # Skip only the first step, which pays one-time costs; skipping later ones forces control steps.
        state["warm"] = True
    state["t"], state["epoch"], state["kind"], state["end"] = now, epoch, "std", None
    ga = getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", None)
    state["full"] = not isinstance(samples, list) or not isinstance(ga, int) or len(samples) >= ga
    state["n"], state["calls"] = len(samples) if isinstance(samples, list) else 1, 0


def _timing_step_end(trainer):
    state = trainer.__dict__.get("_unsloth_layer_major_timing")
    if state is not None:
        state["calls"] += 1
        # Only after the last micro-batch: a sync per micro-batch would serialise the standard steps' overlap.
        if state["calls"] >= state["n"] and _timing_live(trainer, state):
            _timing_sync(trainer, state)
        state["end"] = time.perf_counter()


def _timing_hold(trainer):
    state = trainer.__dict__.get("_unsloth_layer_major_timing")
    if state is None or state["decided"] or len(state["win"]) < _TIMING_WINDOWS:
        return False
    if state["controls"] == 0 and state["std"]:
        if statistics.median(state["win"]) < statistics.median(state["std"]) * (1 - _TIMING_CLEAR):
            state["decided"] = True
            return False
    if state["controls"] < _TIMING_CONTROLS:
        state["controls"] += 1
        _say_once(
            trainer,
            "timing-control",
            f"Unsloth: offload_layers runs up to {_TIMING_CONTROLS} steps' micro-batches one after another to time "
            "them against the layer-major steps, and keeps layer-major windows only if they are not slower.",
        )
        return True
    state["decided"] = True
    if not state["std"]:
        return False
    std_mid, win_mid = statistics.median(state["std"]), statistics.median(state["win"])
    if win_mid > std_mid * (1 + _TIMING_MARGIN):
        _say_once(
            trainer,
            "timing-off",
            f"Unsloth: offload_layers layer-major steps took {win_mid:.2f}s against {std_mid:.2f}s for steps run "
            "one after another (the swapped layers are fetched fast enough here), so micro-batches run one after "
            "another from here on. UNSLOTH_OFFLOAD_LAYER_MAJOR = 1 keeps layer-major on.",
        )
        trainer._unsloth_layer_major_off = True
        return True
    return False


def _compile_paused(trainer):
    state = trainer.__dict__.get("_unsloth_layer_major_compile")
    return state is not None and state.get("steps", 0) <= state.get("pause_until", -1)


def _compile_abort(trainer, state, why):
    if state.get("retry"):
        _say_once(
            trainer,
            "compile-off",
            f"Unsloth: offload_layers layer-major gradient accumulation stopped ({why}, again after a pause): its "
            "windows need torch.compile graphs that standard steps do not build, so micro-batches run one after "
            "another from here on.",
        )
        trainer._unsloth_layer_major_off = True
        return
    state["aborts"] = state.get("aborts", 0) + 1
    if state["aborts"] >= _COMPILE_ABORT_MAX:
        state["aborts"] = 0
        state["retry"] = True
        state["pause_until"] = state.get("steps", 0) + _COMPILE_RETRY_STEPS
        _say_once(
            trainer,
            "compile-pause",
            f"Unsloth: offload_layers layer-major windows rolled back {_COMPILE_ABORT_MAX} steps in a row because "
            f"they would compile ({why}); micro-batches run one after another for the next {_COMPILE_RETRY_STEPS} "
            "steps, then windows get one more try.",
        )


def _compiled(module):
    optimized = getattr(getattr(torch, "_dynamo", None), "OptimizedModule", None)
    # Attribute lookup finds a forward compiled on the instance or on the class.
    forward = getattr(module, "forward", None)
    return (
        (optimized is not None and isinstance(module, optimized))
        or getattr(module, "_compiled_call_impl", None) is not None
        or hasattr(forward, "_torchdynamo_orig_callable")
    )


def _compiled_around(model, layers):
    """With torch.compile around the layers, the window's layer interceptor would run inside the compiled graph."""
    if _compiled(model):
        return True
    for name, module in model.named_modules():
        if module is layers:
            parts = name.split(".") if name else []
            for k in range(len(parts)):
                try:
                    if _compiled(model.get_submodule(".".join(parts[:k]))):
                        return True
                except AttributeError:
                    return True
            return False
    return False


def _hidden_first(cls):
    """The window swaps only the hidden states and passes every other layer argument through unchanged."""
    forward = getattr(cls, "forward", None)
    try:
        params = list(inspect.signature(forward).parameters.values())[1:]
    except (TypeError, ValueError):
        return False
    if any(p.name == "hidden_states" for p in params):
        return True
    return bool(params) and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.VAR_POSITIONAL,
    )


def _structural_blocker(model, layers):
    """Why the decoder stack cannot run layer by layer, or None; unsloth_zoo's window checks the rest on every call."""
    if not isinstance(layers, torch.nn.ModuleList) or not len(layers):
        return "the block swap is not on a decoder layer list"
    config = _text_config(model)
    shared = getattr(config, "num_kv_shared_layers", 0)
    if isinstance(shared, int) and shared > 0:
        return f"decoder layers share key / value states (num_kv_shared_layers = {shared})"
    for layer in layers:
        for module in layer.modules():
            if getattr(module, "is_kv_shared_layer", False) is True:
                return "decoder layers share key / value states (KV sharing)"
    # Block attention residuals (Inkling-2): the window would only abort after running several layers' forwards.
    block = getattr(config, "n_layers_per_attn_res_block", None)
    if isinstance(block, int) and not isinstance(block, bool) and block > 0:
        return (
            "decoder layers read earlier layers' outputs through block attention residuals "
            f"(n_layers_per_attn_res_block = {block})"
        )
    for cls in {type(layer) for layer in layers}:
        if not _hidden_first(cls):
            return f"{cls.__name__}.forward does not take the hidden states first"
    return None


_VISUAL_KEYS = ("pixel_values", "pixel_values_videos")


def _has_visual_inputs(sample):
    """Images or video in a micro-batch: raw pixels, or already encoded features (mm_encoder_outputs)."""
    if not isinstance(sample, Mapping):
        return False
    if any(isinstance(sample.get(k), torch.Tensor) for k in _VISUAL_KEYS):
        return True
    encoded = sample.get("mm_encoder_outputs")
    if isinstance(encoded, Mapping):
        return any(v is not None for v in encoded.values())
    return encoded is not None


def _between_layers_blocker(model, samples):
    """Deepstack edits hidden states between layers, but the window passes each layer's output on unchanged."""
    if not any(_has_visual_inputs(s) for s in samples):
        return None
    for module in model.modules():
        if callable(getattr(type(module), "_deepstack_process", None)):
            return (
                f"{type(module).__name__} adds visual features to the hidden states between decoder layers "
                "(deepstack) for micro-batches with images or video"
            )
    return None


def _hook_package(fn):
    while isinstance(fn, functools.partial):
        fn = fn.func
    fn = getattr(fn, "__func__", fn)
    module = getattr(fn, "__module__", None) or getattr(type(fn), "__module__", "") or ""
    return module.split(".")[0]


def _untrusted_forward_hooks(model):
    from torch.nn.modules import module as nn_module

    if getattr(nn_module, "_global_forward_pre_hooks", None) or getattr(
        nn_module, "_global_forward_hooks", None
    ):
        return "global module forward hooks"
    for name, module in model.named_modules():
        for kind in ("_forward_pre_hooks", "_forward_hooks"):
            for hook in getattr(module, kind, {}).values():
                if _hook_package(hook) not in _TRUSTED_HOOK_PACKAGES:
                    return f"a forward hook on {name or 'the model'} ({_hook_package(hook) or 'unknown'})"
    return None


def _private_generator(model):
    """The window's cursors follow only default CPU / CUDA generators, so it would reorder a private one's draws."""
    defaults = {id(torch.default_generator)}
    try:
        defaults.update(id(g) for g in getattr(torch.cuda, "default_generators", ()))
    except Exception:
        pass
    for name, module in model.named_modules():
        for attr, value in vars(module).items():
            if isinstance(value, torch.Generator) and id(value) not in defaults:
                return f"{name or 'the model'}.{attr}"
    return None


def _optimizer_train_hook(trainer):
    """Under a window, Trainer's optimizer.train() calls run before the previous micro-batch's decoder gradients."""
    optimizer = getattr(trainer, "optimizer", None)
    for _ in range(4):
        if optimizer is None:
            return False
        if type(optimizer).__name__ == "AcceleratedOptimizer" and "train" not in vars(optimizer):
            optimizer = getattr(optimizer, "optimizer", None)
            continue
        return callable(getattr(optimizer, "train", None))
    return True


def _window_blocker(
    trainer,
    model,
    layers = None,
    grad_hook_ok = None,
):
    """Checked every step, because these blockers can appear after the first."""
    control = getattr(trainer, "control", None)
    if control is not None and (
        getattr(control, "should_epoch_stop", False)
        or getattr(control, "should_training_stop", False)
    ):
        # The loop leaves after this micro-batch: a window would run the step's other micro-batches too.
        return "the trainer was asked to stop the epoch or training"
    if _optimizer_train_hook(trainer):
        return "an optimizer with a per-micro-batch train() hook (schedule-free)"
    found = _untrusted_forward_hooks(model)
    if found is not None:
        return found
    found = _private_generator(model)
    if found is not None:
        return f"a private torch.Generator ({found}) the window cannot keep in standard order"
    if _operator_modes_active():
        return "a TorchFunctionMode / TorchDispatchMode is active"
    device = _caller_autocast()
    if device is not None:
        return f"{device} autocast entered around training_step"
    if getattr(trainer, "compute_loss_func", None) is not None:
        # A window would run compute_loss_func with the first micro-batch's accelerator sync state.
        return "a custom compute_loss_func"
    if any(
        p.requires_grad and getattr(p, "_post_accumulate_grad_hooks", None)
        for p in model.parameters()
    ):
        return "post-accumulate-grad hooks (an optimizer step inside backward)"
    if any(
        p.requires_grad
        and getattr(p, "_backward_hooks", None)
        and not (grad_hook_ok is not None and grad_hook_ok(p))
        for p in model.parameters()
    ):
        # They run inside backward, where they would see the window's accumulation state, not their micro-batch's.
        return "gradient hooks on trainable parameters"
    from torch.nn.modules import module as nn_module

    if (
        getattr(nn_module, "_global_backward_hooks", None)
        or getattr(nn_module, "_global_backward_pre_hooks", None)
        or any(m._backward_hooks or m._backward_pre_hooks for m in model.modules())
    ):
        return "module backward hooks"
    if layers is not None and _compiled_around(model, layers):
        return "torch.compile over the whole model"
    if layers is not None and _compiled_in_layers(layers):
        return "torch.compile on a decoder layer (other than Unsloth's block compile)"
    # The window bypasses instance-level wrappers for the micro-batches after the first.
    name = _instance_overrides(trainer)
    if name is not None:
        return f"an instance-level {name} wrapper"
    handler = getattr(trainer, "callback_handler", None)
    try:
        from transformers import TrainerCallback
        base = TrainerCallback.on_substep_end
    except Exception:
        base = None
    for callback in getattr(handler, "callbacks", ()):
        # The method Transformers dispatches: on the instance (an assigned handler), else the class's.
        fn = getattr(callback, "on_substep_end", base)
        if base is not None and getattr(fn, "__func__", fn) is not base:
            # on_substep_end runs between micro-batches: under a window it would see all micro-batches' gradients at once.
            return f"{type(callback).__name__}.on_substep_end"
    return None


def _world_size():
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def _ddp_of(model):
    ddp = getattr(torch.nn.parallel, "DistributedDataParallel", None)
    return model if ddp is not None and isinstance(model, ddp) else None


def _engine_votes():
    try:
        return "agree" in inspect.signature(run_layer_major).parameters
    except (TypeError, ValueError):
        return False


def _ddp_ineligible(trainer, ddp, layers):
    """Why the DDP-wrapped model cannot run windows (the manual reduce must equal DDP's own), or None."""
    from ._ddp_defaults import _plain_ddp

    if not _engine_votes():
        return "unsloth_zoo is too old for layer-major windows under DDP"
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None and not _plain_ddp(accelerator):
        return f"accelerate distributed type {getattr(accelerator, 'distributed_type', None)}"
    if type(ddp) is not torch.nn.parallel.DistributedDataParallel or "forward" in ddp.__dict__:
        return "a DDP subclass or a replaced DDP forward"
    if (
        ddp._forward_hooks
        or ddp._forward_pre_hooks
        or ddp._backward_hooks
        or ddp._backward_pre_hooks
    ):
        # The window runs the module inside DDP, so hooks on the wrapper itself would be skipped.
        return "hooks on the DDP wrapper"
    dist = torch.distributed
    if dist.get_world_size(ddp.process_group) != dist.get_world_size():
        return "DDP over a subgroup (other parallel dimensions)"
    if getattr(ddp, "require_backward_grad_sync", True):
        # Trainer runs a step's first micro-batch under no_sync; without it the window cannot defer the reduce.
        return "the step's first micro-batch runs outside DDP no_sync"
    for attr, why in (
        ("find_unused_parameters", "DDP find_unused_parameters = True"),
        ("static_graph", "DDP static_graph"),
        ("_comm_hooks", "a DDP communication hook"),
        ("_delay_all_reduce_all_params", "DDP delayed all-reduce"),
        ("_use_python_reducer", "DDP's Python reducer (compiled autograd)"),
    ):
        if getattr(ddp, attr, None):
            return why
    if getattr(ddp, "mixed_precision", None) is not None:
        return "DDP mixed precision"
    if getattr(getattr(ddp, "_join_config", None), "enable", False):
        return "DDP join"
    if (
        hasattr(ddp, "buffer_hook")
        or not hasattr(ddp, "_sync_buffers")
        or not hasattr(ddp, "_check_sync_bufs_pre_fwd")
    ):
        return "a DDP buffer hook, or a torch DDP without the buffer sync this needs"
    if getattr(ddp, "broadcast_buffers", False) and (
        sum(b.numel() * b.element_size() for b in ddp.module.buffers()) > _BUFFER_SNAPSHOT_MAX
    ):
        return f"over {_BUFFER_SNAPSHOT_MAX >> 20} MiB of DDP-broadcast buffers to snapshot"
    if getattr(ddp.module, "_unsloth_ddp_tower_params", None):
        return "vision / audio towers or token selectors averaged outside DDP"
    return None


def layer_major_ineligible(
    trainer,
    model,
    layers,
    swapper,
    ddp = None,
    fsdp = False,
):
    """Why a window cannot run, or None. With `fsdp`, `model` is the native FSDP2 root."""
    if fsdp:
        if not _engine_provider() or not _engine_votes():
            return "unsloth_zoo is too old for FSDP2 layer-major windows"
        if _world_size() < 2:
            return "FSDP2 windows need 2+ ranks"
        why = fsdp2_layer_major_blocker(model, layers)
        if why is not None:
            return why
        tied = getattr(_engine_module(), "_tied_trainable_io", None)
        if callable(tied) and tied(model):
            # unsloth_zoo refuses this inside a window, where ranks would first drain their forward gathers
            return "the input embedding and the output head share a trainable weight"
    elif run_layer_major is None or not hasattr(swapper, "hold"):
        return "unsloth_zoo is too old for layer-major windows"
    elif not getattr(swapper, "indices", None):
        return "no layer is swapped"
    elif getattr(swapper, "total", len(layers)) != len(layers):
        return "the block swap does not cover the decoder layer list"
    if fsdp:
        pass
    elif _world_size() > 1:
        if ddp is None:
            return "distributed training other than DDP"
        why = _ddp_ineligible(trainer, ddp, layers)
        if why is not None:
            return why
    else:
        accelerator = getattr(trainer, "accelerator", None)
        kind = str(getattr(accelerator, "distributed_type", "NO"))
        if not kind.endswith("NO"):
            return f"accelerate distributed type {kind}"
    args = getattr(trainer, "args", None)
    if getattr(args, "n_gpu", 1) > 1:
        return "DataParallel over several GPUs"
    if getattr(args, "activation_offloading", False):
        return "activation_offloading"
    if getattr(args, "torch_compile", False):
        return "torch_compile over the whole model"
    optim = str(getattr(args, "optim", "")).lower()
    if (
        "lomo" in optim
        or "layerwise" in optim
        or getattr(trainer, "_unsloth_updates_in_backward", False)
    ):
        return "this optimizer updates the weights inside every backward"
    if "_unsloth_token_budget_splits" in trainer.__dict__:
        # Its instance-level training_step splits micro-batches into chunks the window never sees.
        return "UNSLOTH_TOKEN_BUDGET"
    if not _trainer_ok(trainer):
        return f"{type(trainer).__name__} overrides training_step or compute_loss"
    why = _structural_blocker(model, layers)
    if why is not None:
        return why
    config = _text_config(model)
    if _engine_module() is not None and not (
        getattr(_engine_module(), "MOE_ROUTER_LOSSES", False)
        or hasattr(_engine_module(), "_thread_forwards")
    ):
        for key in _MOE_KEYS:
            value = getattr(config, key, 0)
            if isinstance(value, int) and value > 0:
                return "a mixture-of-experts model (unsloth_zoo is too old to carry router losses through windows)"
    if not _engine_rng():
        # Without random-draw plans, a window would draw in another order across micro-batches.
        why = _random_draws_expected(trainer, model)
        if why is not None:
            return f"{why} (unsloth_zoo is too old to keep random draws in standard order)"
    return None


# Decoders proven on unsloth_zoo engines without random-draw plans (class name: model_type).
_LEGACY_AUTO_LAYERS = {
    "LlamaDecoderLayer": ("llama",),
    "Qwen2DecoderLayer": ("qwen2",),
    "Qwen3DecoderLayer": ("qwen3",),
    "MistralDecoderLayer": ("mistral",),
    "Gemma2DecoderLayer": ("gemma2",),
    "Gemma3DecoderLayer": ("gemma3_text",),
}


def _legacy_auto_layers(model, layers):
    """None when every decoder layer is one the engines without random-draw plans were proven on, else its class."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    for cls in {type(layer) for layer in layers}:
        owner = getattr(cls, "__module__", "") or ""
        if model_type not in _LEGACY_AUTO_LAYERS.get(cls.__name__, ()) or not (
            owner.startswith("transformers.models.") or "unsloth_compiled_module" in owner
        ):
            return cls.__name__
    return None


def _random_draws_expected(trainer, model):
    """A hint only: a window learns each micro-batch shape's draws from a standard step first."""
    config = _text_config(model)
    for key in _DROPOUT_KEYS:
        value = getattr(config, key, 0)
        if isinstance(value, (int, float)) and value > 0:
            return f"{key} = {value}"
    found = _dropout_modules(model)
    if found is not None:
        return f"dropout {found}"
    if getattr(getattr(trainer, "args", None), "neftune_noise_alpha", None):
        return "NEFTune embedding noise"
    return None


# Draws depend on micro-batch shapes: learned per signature from standard steps, passed to the window as its plan.
_RNG_VOLATILE_MAX = 2


def _signature(inputs):
    if not isinstance(inputs, Mapping):
        return None
    out = []
    for key in sorted(inputs, key = str):
        value = inputs[key]
        if isinstance(value, torch.Tensor):
            out.append((str(key), tuple(value.shape), str(value.dtype), str(value.device)))
        elif value is None or isinstance(value, (bool, int, float, str)):
            out.append((str(key), value))
        else:
            out.append((str(key), type(value).__name__))
    return tuple(out)


def _rng_state(trainer):
    return trainer.__dict__.setdefault(
        "_unsloth_layer_major_rng",
        {"ledger": {}, "draws": False, "volatile": 0, "records": [], "off": None},
    )


def _rng_off(trainer, why):
    state = _rng_state(trainer)
    if state["off"] is None:
        state["off"] = why
        _say_once(
            trainer,
            "rng-off",
            f"Unsloth: offload_layers runs micro-batches one after another from here on: {why}.",
        )


def _rng_learn(trainer, sig, consumption):
    state = _rng_state(trainer)
    if consumption is None:
        _rng_off(
            trainer,
            "random draws that a draw count cannot replay (a reseed or cached normal samples)",
        )
        return
    if consumption != ZERO_CONSUMPTION:
        state["draws"] = True
    known = state["ledger"].get(sig)
    if known is not None and known != consumption:
        state["volatile"] += 1
        if state["volatile"] >= _RNG_VOLATILE_MAX:
            _rng_off(
                trainer, "the random draws of a micro-batch depend on its data, not only its shapes"
            )
    state["ledger"][sig] = consumption


def _rng_flush(trainer):
    state = trainer.__dict__.get("_unsloth_layer_major_rng")
    if not state or not state["records"]:
        return
    records, state["records"] = state["records"], []
    for (sig, before, after), nxt in zip(records, records[1:] + [None]):
        if len(before[1]) != len(after[1]):
            continue  # CUDA came up during the step: its generators were not in the first snapshot
        _rng_learn(trainer, sig, rng_consumption(before, after))
        if nxt is not None and len(nxt[1][1]) == len(after[1]) and not rng_same(after, nxt[1]):
            # A window runs every micro-batch's step back to back; draws between them would move.
            _rng_off(trainer, "random numbers are drawn between the micro-batches of a step")


def _rng_recording(trainer):
    if not _engine_rng():
        return False
    if trainer.__dict__.get("_unsloth_layer_major_fsdp2") is not None:
        return _fsdp2_mode() != "off" and _rng_state(trainer)["off"] is None
    if _mode() == "off":
        return False
    cached = trainer.__dict__.get("_unsloth_layer_major_target")
    return cached is not None and cached[2] is not None and _rng_state(trainer)["off"] is None


def _rng_plan(trainer, model, samples):
    """(plan, None) for a window over `samples`, or (None, message) when a shape's draws are unknown."""
    state = _rng_state(trainer)
    if state["off"] is not None:
        return None, None
    plan = []
    for sample in samples[:-1]:
        known = state["ledger"].get(_signature(sample))
        if known is None:
            if state["draws"] or _random_draws_expected(trainer, model) is not None:
                return None, (
                    "Unsloth: offload_layers runs micro-batches one after another for a micro-batch shape whose "
                    "random draws (dropout, noise) it has not seen yet; it learns them from this step."
                )
            known = ZERO_CONSUMPTION
        plan.append(known)
    return plan, None


def _tokens(sample):
    for key in ("input_ids", "inputs_embeds", "labels", "attention_mask"):
        value = sample.get(key) if isinstance(sample, Mapping) else None
        if isinstance(value, torch.Tensor) and value.dim() >= 2:
            return int(value.shape[0]) * int(value.shape[1])
    return None


def _usable_cuda_bytes(device):
    from ._utils import usable_cuda_bytes
    return usable_cuda_bytes(device)


def _cuda_devices(model):
    return sorted({p.device for p in model.parameters() if p.is_cuda}, key = str)


def _peak_probe_start(model):
    """Peak counters are not reset: they are process-wide and other code reports them."""
    if not torch.cuda.is_available():
        return None
    return {device: torch.cuda.memory_allocated(device) for device in _cuda_devices(model)}


def _peak_probe_end(start):
    """Upper bound per card on what the step allocated: the process-wide peak may come from an earlier phase."""
    if not start:
        return None
    return {
        device: max(0, torch.cuda.max_memory_allocated(device) - before)
        for device, before in start.items()
    }


def _requests_router_logits(trainer, samples):
    """TRL turns router logits on per call (aux_loss_enabled), and a micro-batch can ask for them."""
    return bool(getattr(trainer, "aux_loss_enabled", False)) or any(
        isinstance(s, Mapping) and s.get("output_router_logits") is True for s in samples
    )


@functools.lru_cache(maxsize = 1)
def _residual_stream_width_fn():
    try:
        from ._residual_width import residual_stream_width
    except ImportError:  # loaded by path (tests): load the sibling by path too
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_unsloth_residual_width",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "_residual_width.py"),
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        residual_stream_width = module.residual_stream_width
    return residual_stream_width


def _fits(
    model,
    layers,
    samples,
    step_peak = None,
    router_logits = False,
):
    """With `step_peak`, the held layer inputs must also fit beside a standard step's own peak."""
    tokens = [_tokens(s) for s in samples]
    if any(t is None for t in tokens):
        return False, "unknown micro-batch shapes"
    config = _text_config(model)
    hidden = getattr(config, "hidden_size", None)
    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    weight = getattr(embeddings, "weight", None)
    if hidden is None or weight is None:
        return False, "unknown hidden size"
    element = (
        torch.empty((), dtype = weight.dtype).element_size() if weight.dtype.is_floating_point else 2
    )
    # Qwen4 hyper-connections: layer inputs are hidden_size * hc_count wide.
    need = boundary_bytes(tokens, _residual_stream_width_fn()(config, hidden), len(layers), element)
    if router_logits or getattr(config, "output_router_logits", False):
        # Router logits of every layer and micro-batch are kept for the load-balancing loss's gradient.
        experts = max(
            [v for v in (getattr(config, k, 0) for k in _MOE_KEYS) if isinstance(v, int)] + [0]
        )
        need += sum(tokens) * experts * len(layers) * 4
    if not torch.cuda.is_available():
        return True, need
    devices = {p.device for p in layers.parameters() if p.is_cuda}
    if weight.device.type == "cuda":
        devices.add(weight.device)
    if not devices:
        devices.add(torch.device("cuda", torch.cuda.current_device()))
    # Includes the allocator cap (set_per_process_memory_fraction).
    free = min(_usable_cuda_bytes(device) for device in devices)
    if need > 0.6 * free:
        return (
            False,
            f"{need / 2**30:.2f} GiB of layer inputs for {len(samples)} micro-batches vs {free / 2**30:.2f} GiB free",
        )
    for device, peak in (step_peak or {}).items():
        if device not in devices:
            continue
        usable = _usable_cuda_bytes(device)
        if need + peak > 0.9 * usable:
            return (
                False,
                f"{need / 2**30:.2f} GiB of layer inputs for {len(samples)} micro-batches on top of the standard "
                f"step's {peak / 2**30:.2f} GiB peak vs {usable / 2**30:.2f} GiB free on {device}",
            )
    return True, need


def _auto_state(trainer):
    return trainer.__dict__.setdefault(
        "_unsloth_layer_major_auto",
        {"steps": 0, "since": None, "on": None, "peak_start": None, "peak": None},
    )


def _auto_ready(
    trainer,
    swapper,
    model = None,
):
    """On after two standard steps if the second's swap copies stalled the GPU, or if stalls are not measured."""
    state = _auto_state(trainer)
    if state["on"] is not None:
        return state["on"]
    timing = getattr(sys.modules.get(type(swapper).__module__), "_TIMING", True)
    state["steps"] += 1
    if state["steps"] == _AUTO_PROBE_STEPS:
        state["since"] = swap_totals(swapper) if timing else None
        state["peak_start"] = _peak_probe_start(model) if model is not None else None
    if state["steps"] <= _AUTO_PROBE_STEPS:
        return False
    state["peak"] = _peak_probe_end(state["peak_start"])
    if not timing:
        state["on"] = True
        return True
    frac = (
        stall_fraction(state["since"], swap_totals(swapper)) if state["since"] is not None else None
    )
    state["on"] = frac is not None and frac > _AUTO_STALL
    if not state["on"]:
        _say_once(
            trainer,
            "hidden",
            "Unsloth: offload_layers copies already hide behind compute "
            f"({100 * (frac or 0):.1f}% stall), so micro-batches stay one after another.",
        )
    return state["on"]


def _micro_step(trainer, model, inputs, num_items_in_batch, args, kwargs):
    _TLS.passthrough = True
    try:
        # The class chain: instance-level wrappers already saw this micro-batch's outer call.
        return type(trainer).training_step(
            trainer, model, inputs, num_items_in_batch, *args, **kwargs
        )
    finally:
        _TLS.passthrough = False


def _all_ranks_agree(flag, group, device):
    value = torch.tensor([int(bool(flag))], dtype = torch.int32, device = device)
    torch.distributed.all_reduce(value, op = torch.distributed.ReduceOp.MIN, group = group)
    return bool(value.item())


def _collective_device(group):
    backend = str(torch.distributed.get_backend(group)).lower()
    if "gloo" in backend and "nccl" not in backend:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    # xccl / hccl groups take no CPU tensors: use the current accelerator.
    accel = getattr(torch, "accelerator", None)
    current = accel.current_accelerator() if accel is not None and accel.is_available() else None
    if current is not None:
        return torch.device(current.type, torch.get_device_module(current.type).current_device())
    return torch.device("cpu")


_DDP_REDUCES = [0]
_OTHER_RANK = (
    "Unsloth: offload_layers runs micro-batches one after another this step: another rank cannot run a "
    "layer-major window."
)


def _reduce_like_ddp(ddp):
    """Average gradients as DDP's reducer does; a weight no rank gave a gradient keeps None."""
    dist = torch.distributed
    group = ddp.process_group
    ignore = set(getattr(ddp, "parameters_to_ignore", ()) or ())
    params = [p for n, p in ddp.module.named_parameters() if p.requires_grad and n not in ignore]
    if not params:
        return
    world = dist.get_world_size(group)
    device = _collective_device(group)
    used = torch.tensor([p.grad is not None for p in params], dtype = torch.int32, device = device)
    dist.all_reduce(used, group = group)
    cap = int(getattr(ddp, "bucket_bytes_cap", 25 * 2**20) or 25 * 2**20)
    buckets, size = [[]], 0
    for p, u in zip(params, used.tolist()):
        if not u:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        g = p.grad
        if buckets[-1] and (
            size + g.numel() * g.element_size() > cap
            or buckets[-1][-1].dtype != g.dtype
            or buckets[-1][-1].device != g.device
        ):
            buckets.append([])
            size = 0
        buckets[-1].append(g)
        size += g.numel() * g.element_size()
    for grads in buckets:
        if not grads:
            continue
        flat = torch._utils._flatten_dense_tensors(grads)
        flat.mul_(
            1.0 / world
        )  # DDP multiplies by 1 / world size while copying into its bucket, then sums
        dist.all_reduce(flat, group = group)
        for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(s)
        del flat
    _DDP_REDUCES[0] += 1


# Most DDP-broadcast buffer bytes a window snapshots.
_BUFFER_SNAPSHOT_MAX = 256 * 2**20


def _ddp_buffers(ddp, layers):
    """(buffer, version, copy); the copy undoes an abandoned window's writes before the standard retry."""
    if not ddp._check_sync_bufs_pre_fwd():
        return []
    return [(b, b._version, b.detach().clone()) for b in ddp.module.buffers()]


def _restore_buffers(buffers):
    with torch.no_grad():
        for b, version, saved in buffers:
            if b._version != version:
                b.copy_(saved)


def _plan(trainer, model, ddp, samples, mode):
    """(layers, swapper, need) for a window over `samples`, or (None, message key, message)."""
    if trainer.__dict__.get("_unsloth_layer_major_off"):
        return None, None, None
    cached = trainer.__dict__.get("_unsloth_layer_major_target")
    # Re-planned swaps (offload_layers = "auto") install a new BlockSwap on the same layer list.
    if (
        cached is not None
        and cached[0] == id(model)
        and (cached[1] is None or cached[1].__dict__.get("_unsloth_block_swap") is cached[2])
    ):
        _, layers, swapper = cached
    else:
        layers, swapper = _block_swap_layers(model)
        trainer._unsloth_layer_major_target = (id(model), layers, swapper)
    if swapper is None:
        return None, None, None
    why = layer_major_ineligible(trainer, model, layers, swapper, ddp = ddp)
    if why is not None:
        return None, "why", f"Unsloth: offload_layers runs micro-batches one after another: {why}."
    blocker = _window_blocker(trainer, model, layers)
    if blocker is not None:
        return (
            None,
            "blocker",
            f"Unsloth: offload_layers runs micro-batches one after another: {blocker}.",
        )
    between = _between_layers_blocker(model, samples)
    if between is not None:
        return (
            None,
            "between",
            f"Unsloth: offload_layers runs micro-batches one after another: {between}.",
        )
    if mode == "auto" and not _engine_rng():
        name = _legacy_auto_layers(model, layers)
        if name is not None:
            return (
                None,
                "old-engine",
                f"Unsloth: offload_layers layer-major windows for {name} need a newer unsloth_zoo (one that keeps "
                "random draws in standard order); set UNSLOTH_OFFLOAD_LAYER_MAJOR=1 to run them anyway.",
            )
    if mode == "auto" and not _auto_ready(trainer, swapper, model):
        return None, None, None
    peak = _auto_state(trainer)["peak"] if mode == "auto" else None
    router = _requests_router_logits(trainer, samples)
    ok, need = _fits(model, layers, samples, peak, router)
    trainer.__dict__.pop("_unsloth_layer_major_group", None)
    if not ok:
        group = _fitting_group(model, layers, samples, peak, router) if ddp is None else None
        if group is None:
            return (
                None,
                "fit",
                f"Unsloth: offload_layers runs micro-batches one after another this step: {need}.",
            )
        group, need = group
        trainer._unsloth_layer_major_group = group
    return layers, swapper, need


def _fitting_group(model, layers, samples, peak, router):
    for size in range(len(samples) - 1, 1, -1):
        need = 0
        for i in range(0, len(samples), size):
            ok, n = _fits(model, layers, samples[i : i + size], peak, router)
            if not ok:
                break
            need = max(need, n)
        else:
            return size, need
    return None


def fewer_windows_than(passes, trainer, samples, peak):
    """Whether fewer than `passes` windows can run this step's micro-batches, asked before their probe: `peak` is an estimate."""
    mode, model = _mode() if run_layer_major is not None else "off", trainer.model
    if mode == "off" or "_unsloth_layer_major_batch" not in trainer.__dict__:
        return False
    layers, swapper = _block_swap_layers(model)
    if (
        swapper is None
        or layer_major_ineligible(trainer, model, layers, swapper) is not None
        or _window_blocker(trainer, model, layers) is not None
        or _between_layers_blocker(model, samples) is not None
        or (mode == "auto" and not _engine_rng() and _legacy_auto_layers(model, layers) is not None)
    ):
        return False
    router = _requests_router_logits(trainer, samples)
    if _fits(model, layers, samples, peak, router)[0]:
        return True
    group = _fitting_group(model, layers, samples, peak, router)
    return group is not None and -(-len(samples) // group[0]) < passes


def windows_refused(trainer):
    """Whether windows are off for the rest of the run."""
    return bool(trainer.__dict__.get("_unsloth_layer_major_off")) or (
        _mode() == "auto" and _auto_state(trainer)["on"] is False
    )


_FSDP2_PREFIX = "Unsloth: FSDP2 runs micro-batches one after another"
_FSDP2_NOT_STARTED = "the FSDP2 root has not run a forward yet"


def _auto_ready_fsdp2(trainer, model):
    state = _auto_state(trainer)
    if state["on"] is not None:
        return state["on"]
    state["steps"] += 1
    if state["steps"] == _AUTO_PROBE_STEPS:
        state["peak_start"] = _peak_probe_start(model)
    if state["steps"] <= _AUTO_PROBE_STEPS:
        return False
    state["peak"] = _peak_probe_end(state["peak_start"])
    state["on"] = True
    return True


def _plan_fsdp2(trainer, model, samples, mode):
    if trainer.__dict__.get("_unsloth_layer_major_off"):
        return None, None, None
    if mode == "auto":
        if not _fsdp2_sharded_layout(model):
            return None, None, None
        from .fsdp2_native import _ga_mode
        if _ga_mode(model) == "defer":
            return None, None, None
    cached = trainer.__dict__.get("_unsloth_layer_major_fsdp2")
    if cached is not None and cached[0] == id(model):
        layers = cached[1]
    else:
        layers = fsdp2_decoder_units(model)
        trainer._unsloth_layer_major_fsdp2 = (id(model), layers)
    why = layer_major_ineligible(trainer, model, layers, None, fsdp = True)
    if why == _FSDP2_NOT_STARTED:
        return (
            None,
            None,
            None,
        )  # FSDP2 initialises in its first forward; reporting it once would hide later reasons
    if why is not None:
        return None, "why", f"{_FSDP2_PREFIX}: {why}."
    blocker = _window_blocker(trainer, model, layers, grad_hook_ok = fsdp2_replicated_grad_hook)
    if blocker is not None:
        return None, "blocker", f"{_FSDP2_PREFIX}: {blocker}."
    between = _between_layers_blocker(model, samples)
    if between is not None:
        return None, "between", f"{_FSDP2_PREFIX}: {between}."
    if mode == "auto" and not _engine_rng():
        name = _legacy_auto_layers(model, layers)
        if name is not None:
            return (
                None,
                "old-engine",
                f"{_FSDP2_PREFIX}: {name} needs a newer unsloth_zoo for windows.",
            )
    if mode == "auto" and not _auto_ready_fsdp2(trainer, model):
        return None, None, None
    peak = _auto_state(trainer)["peak"] if mode == "auto" else None
    ok, need = _fits(model, layers, samples, peak, _requests_router_logits(trainer, samples))
    if not ok:
        return None, "fit", f"{_FSDP2_PREFIX} this step: {need}."
    return layers, FSDP2LayerMajorProvider(model, layers), need


def _after_rollback(trainer, why, rolled, ddp, fsdp, vetoed):
    if why.startswith("another layer-major window"):
        return None
    if (
        (ddp is not None or fsdp is not None)
        and why.startswith("another rank stopped")
        and not vetoed
    ):
        # Another rank decides for itself whether to stop windows; the next step's agreement follows it.
        return None
    if compile_epoch is not None and why.startswith(COMPILED_IN_WINDOW):
        # Not a protocol break: the standard retry compiles in standard order, later steps can window.
        _say_once(
            trainer,
            "compile-abort",
            f"Unsloth: offload_layers ran this step's micro-batches one after another: {why}. Layer-major "
            "windows resume once torch.compile has the graphs.",
        )
        state = trainer.__dict__.setdefault(
            "_unsloth_layer_major_compile", {"epoch": None, "settled": None, "steps": 0}
        )
        state["settled"] = False
        _compile_abort(trainer, state, why)
        return None
    if why.startswith("random draws"):
        _say_once(
            trainer,
            "rng-rollback",
            f"Unsloth: offload_layers ran this step's micro-batches one after another: {why}.",
        )
        state = _rng_state(trainer)
        for sample in rolled:
            state["ledger"].pop(_signature(sample), None)
        state["volatile"] += 1
        if state["volatile"] >= _RNG_VOLATILE_MAX:
            _rng_off(
                trainer,
                "the random draws of a micro-batch depend on its data, not only its shapes",
            )
        return None
    _say_once(
        trainer,
        "abort",
        f"Unsloth: {'FSDP2' if fsdp is not None else 'offload_layers'} layer-major gradient accumulation "
        f"stopped ({why}); micro-batches run one after another from here on.",
    )
    trainer._unsloth_layer_major_off = True
    return None


def _layer_major_step(trainer, model, inputs, num_items_in_batch, args, kwargs):
    """The loss of micro-batch `inputs` if a layer-major window ran (or runs now) for it, else None."""
    window = trainer.__dict__.get("_unsloth_layer_major_window")
    if window is not None:
        samples, losses, k = window
        if k < len(samples) and samples[k] is inputs:
            trainer._unsloth_layer_major_window = (
                (samples, losses, k + 1) if k + 1 < len(samples) else None
            )
            return losses[k]
        # The window already accumulated this micro-batch: running different inputs would count its data twice.
        trainer._unsloth_layer_major_window = None
        raise RuntimeError(
            "Unsloth: offload_layers layer-major gradient accumulation already ran micro-batch "
            f"{k} of this step, but training_step got different inputs for it. "
            "Set UNSLOTH_OFFLOAD_LAYER_MAJOR=0 to turn it off."
        )
    # Popped so the trainer keeps no prefetched batch past the step's first call.
    batch = trainer.__dict__.pop("_unsloth_layer_major_batch", None)
    if batch is None:
        return None
    samples, items = batch
    if len(samples) < 2 or samples[0] is not inputs or items is not num_items_in_batch:
        return None
    ddp = _ddp_of(model) if _world_size() > 1 else None
    fsdp = _fsdp2_root(model) if _world_size() > 1 and ddp is None else None
    if fsdp is not None and "_unsloth_layer_major_timing" in trainer.__dict__:
        trainer._unsloth_layer_major_timing["decided"] = (
            True  # FSDP2 keeps its windows: nothing to time
        )
    if fsdp is not None:
        mode = _fsdp2_mode() if _engine_provider() else "off"
    else:
        mode = _mode() if run_layer_major is not None else "off"
    # After an evaluation the model is still in eval mode here; the trainer's training_step switches it back.
    if mode == "off" or (
        not getattr(model, "training", True) and not getattr(trainer, "is_in_train", False)
    ):
        return None
    # Above: identical on every rank. Below: this rank's decision, then agreed on.
    if _world_size() > 1 and ddp is None and fsdp is None:
        _say_once(
            trainer,
            "why",
            "Unsloth: offload_layers runs micro-batches one after another: distributed training other than DDP.",
        )
        return None
    inner = ddp.module if ddp is not None else model
    provider = None
    if fsdp is not None:
        plan = _plan_fsdp2(trainer, inner, samples, mode)
        provider = plan[1] if plan[0] is not None else None
        swapper = None
    else:
        plan = _plan(trainer, inner, ddp, samples, mode)
    if plan[0] is None and plan[1] is not None:
        _say_once(trainer, plan[1], plan[2])
    layers, swapper, need = plan
    if fsdp is not None:
        swapper = None
    rng_plan = None
    if layers is not None and _engine_rng():
        _rng_flush(trainer)
        rng_plan, message = _rng_plan(trainer, inner, samples)
        if rng_plan is None:
            if message is not None:
                _say_once(trainer, "rng-learn", message)
            layers = swapper = None
    if layers is not None and _compile_paused(trainer):
        layers = swapper = None
    if layers is not None and mode == "auto" and fsdp is None and _timing_hold(trainer):
        layers = swapper = None
    if layers is not None and not _compile_settled(trainer, layers):
        _say_once(
            trainer,
            "compile",
            "Unsloth: offload_layers runs micro-batches one after another while torch.compile is still building "
            "graphs; layer-major windows start after a step that compiles nothing.",
        )
        layers = swapper = None
    agree = None
    local_veto = [False]
    if fsdp is not None:
        device = _collective_device(None)
        # one decision for every rank, or their collectives would differ
        if not _all_ranks_agree(layers is not None, None, device):
            if layers is not None:
                _say_once(
                    trainer,
                    "rank",
                    f"{_FSDP2_PREFIX} this step: another rank cannot run a layer-major window.",
                )
            return None
        buffers = []

        def agree(ok, stage):
            return _all_ranks_agree(ok, None, device)

    elif ddp is not None:
        group, device = ddp.process_group, _collective_device(ddp.process_group)
        if not _all_ranks_agree(layers is not None, group, device):
            if layers is not None:
                _say_once(trainer, "rank", _OTHER_RANK)
            return None
        # The window's forwards bypass DDP, which would broadcast these before a step's first forward.
        buffers = _ddp_buffers(ddp, layers)
        if buffers:
            ddp._sync_buffers()
            buffers = _ddp_buffers(ddp, layers)

        def agree(ok, stage):
            if stage == "commit" and ok:
                # DDP would re-broadcast a changed buffer (BatchNorm, dynamic RoPE) before the next micro-batch.
                ok = all(b._version == v for b, v, _ in buffers)
                if not ok:
                    local_veto[0] = True
            return _all_ranks_agree(ok, group, device)

    else:
        buffers = []
        if layers is None:
            return None
    fns = [
        functools.partial(_micro_step, trainer, inner, s, num_items_in_batch, args, kwargs)
        for s in samples
    ]
    # The loss parts update TRL's metrics and token count; an abort retries those micro-batches.
    counters = {
        k: copy.deepcopy(trainer.__dict__[k])
        for k in ("_metrics", "_total_train_tokens")
        if k in trainer.__dict__
    }
    rng_trace = []
    # Not `group`: the DDP branch's agree() closes over that name for the process group.
    per_window = trainer.__dict__.pop("_unsloth_layer_major_group", None)
    if per_window is None or ddp is not None or fsdp is not None:
        per_window = len(fns)
    losses, why, rolled_back = [], None, False
    for start in range(0, len(fns), per_window):
        end = min(start + per_window, len(fns))
        if start and end - start < 2:
            break
        if start:
            # A later group that rolls back puts back only its own loss parts' metrics.
            counters = {
                k: copy.deepcopy(trainer.__dict__[k])
                for k in ("_metrics", "_total_train_tokens")
                if k in trainer.__dict__
            }
        try:
            vote = {"agree": agree} if agree is not None else {}
            if rng_plan is not None:
                vote.update(
                    rng_plan = rng_plan[start : end - 1],
                    rng_trace = rng_trace if end == len(fns) else [],
                )
            if provider is not None:
                vote["provider"] = provider
            elif (
                ddp is None
                and mode == "auto"
                and getattr(inner, "_unsloth_gguf_packed", False)
                and _engine_provider()
            ):
                from ..kernels import dequant_cache
                peak = _auto_state(trainer)["peak"]
                if (
                    peak
                    and len(peak) == 1
                    and (dequant_cache.KEEPING[0] or dequant_cache.WINDOWS_MAY_KEEP[0])
                    and dequant_cache._WINDOW_GGUF_ENABLED
                ):
                    device, transient = next(iter(peak.items()))
                    room = int(0.9 * _usable_cuda_bytes(device)) - transient - need - (256 << 20)
                    if room > 0:
                        vote["provider"] = dequant_cache._WindowGGUF(device, room)
                        dequant_cache.KEEPING[0] = True  # until this training step ends
            part, why = run_layer_major(
                layers, fns[start:end], swapper = swapper, model = inner, **vote
            )
        except BaseException:
            trainer.__dict__.update(counters)  # the engine already put back gradients and RNG
            _restore_buffers(buffers)
            raise
        if part is None:
            rolled_back = True
            break
        losses += part
    if rolled_back:
        trainer.__dict__.update(counters)
        _restore_buffers(buffers)
        _after_rollback(trainer, why, samples[start:end], ddp, fsdp, local_veto[0])
    if losses and len(losses) < len(samples):
        trainer.__dict__["_unsloth_last_micro_step"] = getattr(
            getattr(trainer, "state", None), "global_step", None
        )
        trainer.__dict__.pop("_unsloth_earlier_micro_batches", None)
    if losses and rolled_back:
        timing = trainer.__dict__.get("_unsloth_layer_major_timing")
        if timing is not None:
            timing["full"] = False
        trainer._unsloth_layer_major_window = (samples[: len(losses)], losses, 1)
        return losses[0]
    if not losses:
        return None
    if per_window < len(fns):
        _say_once(
            trainer,
            "group",
            f"Unsloth: offload_layers runs layer-major windows over groups of {per_window} micro-batches on steps whose "
            f"{len(fns)} micro-batches' layer inputs do not fit the card together.",
        )
    if ddp is not None:
        # The step's only gradient reduction: the window ran inside no_sync and outside DDP's forward.
        _reduce_like_ddp(ddp)
    if rng_trace:
        # The last micro-batch had no plan entry: learn its shape's draws from the window itself.
        sig = _signature(samples[-1])
        if sig not in _rng_state(trainer)["ledger"]:
            before, after = rng_trace[-1]
            if before is not None and after is not None and len(before[1]) == len(after[1]):
                _rng_learn(trainer, sig, rng_consumption(before, after))
    if fsdp is not None:
        _say_once(
            trainer,
            "on",
            f"Unsloth: FSDP2 runs the {len(samples)} micro-batches of each step layer by layer, so each sharded "
            f"decoder unit is gathered once per step for the forward and once for the backward instead of "
            f"{len(samples)} times each, and reduce-scattered once ({need / 2**30:.2f} GiB of layer inputs held). "
            "UNSLOTH_FSDP2_LAYER_MAJOR = 0 turns it off.",
        )
    else:
        _say_once(
            trainer,
            "on",
            f"Unsloth: offload_layers runs the {len(samples)} micro-batches of each step layer by layer, so each "
            f"swapped layer is fetched once per step instead of {len(samples)} times "
            f"({need / 2**30:.2f} GiB of layer inputs held). UNSLOTH_OFFLOAD_LAYER_MAJOR = 0 turns it off.",
        )
    state = trainer.__dict__.get("_unsloth_layer_major_compile")
    if state is not None:
        state["aborts"] = 0
        state["retry"] = False
    timing = trainer.__dict__.get("_unsloth_layer_major_timing")
    if timing is not None:
        timing["kind"] = "win"
    trainer._unsloth_layer_major_ran = trainer.__dict__.get("_unsloth_layer_major_ran", 0) + 1
    # A last micro-batch without a group runs as a standard one; auto still times the step as a layer-major one.
    trainer._unsloth_layer_major_window = (samples[: len(losses)], losses, 1)
    return losses[0]


def patch_layer_major_gradient_accumulation(Trainer):
    if getattr(Trainer.training_step, "_unsloth_layer_major", False):
        return
    if not hasattr(Trainer, "get_batch_samples") or run_layer_major is None:
        return
    get_batch_samples = Trainer.get_batch_samples
    training_step = Trainer.training_step
    train = Trainer.train

    def _clear_state(trainer):
        for name in [k for k in trainer.__dict__ if k.startswith("_unsloth_layer_major_")]:
            trainer.__dict__.pop(name, None)

    @functools.wraps(train)
    def _train(self, *args, **kwargs):
        # An abort's switch-off, the auto probe and the pending window must not outlive a train() call.
        _clear_state(self)
        try:
            return train(self, *args, **kwargs)
        finally:
            _clear_state(self)

    @functools.wraps(get_batch_samples)
    def _get_batch_samples(self, *args, **kwargs):
        out = get_batch_samples(self, *args, **kwargs)
        _compile_step_begin(self)
        _timing_step_begin(self, out[0] if isinstance(out, tuple) and out else None)
        if "_unsloth_layer_major_rng" in self.__dict__:
            _rng_flush(self)  # per step: draws between steps (optimizer, logging) are not checked
        self.__dict__.pop("_unsloth_layer_major_window", None)
        self.__dict__.pop("_unsloth_layer_major_batch", None)
        try:
            samples, items = out
        except (TypeError, ValueError):
            return out
        # Only for trainers whose training_step reaches the wrapper below, which consumes it each step.
        if (
            isinstance(samples, list)
            and len(samples) > 1
            and (_mode() != "off" or _fsdp2_candidate(self))
        ):
            ok = _trainer_ok(self) and _instance_overrides(self) is None
            # Each batch has its own noise level, and a window mixes their forwards.
            if ok and getattr(self.args, "neftune_noise_alpha", None):
                ok = not any(_NOISE_WIDTH_KEY in sample for sample in samples)
            if _world_size() > 1:
                # Every rank stashes or none does, or some ranks would wait forever in the window agreement.
                agreed = _all_ranks_agree(ok, None, _collective_device(None))
                if ok and not agreed:
                    _say_once(self, "rank", _OTHER_RANK)
                ok = agreed
            if ok:
                self._unsloth_layer_major_batch = (samples, items)
        return out

    @functools.wraps(training_step)
    def _training_step(
        self,
        model,
        inputs,
        num_items_in_batch = None,
        *args,
        **kwargs,
    ):
        if getattr(_TLS, "passthrough", False):
            return training_step(self, model, inputs, num_items_in_batch, *args, **kwargs)
        loss = _layer_major_step(self, model, inputs, num_items_in_batch, args, kwargs)
        if loss is not None:
            _timing_step_end(self)
            return loss
        before = rng_snapshot() if _rng_recording(self) else None
        loss = training_step(self, model, inputs, num_items_in_batch, *args, **kwargs)
        if before is not None:
            _rng_state(self)["records"].append((_signature(inputs), before, rng_snapshot()))
        _timing_step_end(self)
        return loss

    _get_batch_samples._unsloth_layer_major = True
    _training_step._unsloth_layer_major = True
    _train._unsloth_layer_major = True
    Trainer.get_batch_samples = _get_batch_samples
    Trainer.training_step = _training_step
    if not getattr(train, "_unsloth_layer_major", False):
        Trainer.train = _train
