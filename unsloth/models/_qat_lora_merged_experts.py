# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged QAT-LoRA on packed 3-D MoE expert stacks (qat_lora_merged = True with PEFT `target_parameters` LoRA).

Base-only QAT rounds a frozen expert stack once (qat_expert_stacks._round_stack), so the adapter trains on
Q(W) + delta and the export, merge then quantize, writes Q(W + delta): not the trained model. Here each frozen
stack under one plain LoRA adapter trains on Q(M), M = W + delta, with W the unrounded 16-bit stack, exactly as
_qat_lora_merged.py does for LoRA Linear layers, and the export writes that Q(M).

How: the registered parameter holds the residual R = Q(M) - delta (no grad). Every training forward adds the
adapter's delta to the registered parameter: unsloth_zoo's separated path computes x @ R + LoRA(x), PEFT's own
fold reads parametrizations[name].original + delta, the compiled fold swaps R + delta into _parameters, so each
computes Q(M) up to the 16-bit rounding of R. The LoRA factors get the ordinary LoRA gradients and dX = G Q(M)
(straight through Q). R is recomputed when the adapter changes (storage or version of lora_A / lora_B, or an optimizer
step) by a forward pre-hook on the outermost PEFT wrapper of the experts module, before any of
those paths reads the parameter. The recomputed R is a new tensor swapped into _parameters, never written in place:
a backward still pending (a reference forward under disable_adapter between the policy forward and its backward)
keeps the R its forward used.

Cost: the master W (the unrounded stack, in its own dtype), one extra stack-sized copy per stack (warned once at
prepare with the size), plus one stack quantization per stack per optimizer step. The master is only read when R is
recomputed, so it may live in host memory (see UNSLOTH_QAT_LORA_MASTER below): each refresh then copies it to the GPU
one expert chunk at a time, one host to GPU copy of the stack per optimizer step.

Where the master lives (UNSLOTH_QAT_LORA_MASTER):
- "auto" (default): beside the stack, as a non-persistent buffer of the experts module, except for stacks in host
  memory (loaded there, or swapped there by offload_layers): their master stays in (pinned) host memory too, or
  offloading a layer would leave its master, a whole stack, on the GPU. With a layer count passed as
  get_peft_model's offload_layers every master starts in host memory: QAT runs before the swap is installed, and
  masters made on the GPU first could not fit beside the whole model the swap is there to relieve.
- "host": every master in (pinned) host memory: Qwen3-30B-A3B's experts are about 58 GB of bf16 masters.
- "device": every master beside its stack, as before (offload_layers then keeps the swapped layers' masters on the
  GPU).
A host master is a plain attribute, not a buffer: module.to() and offload_layers never move it to the GPU.

state_dict() emits W, not R, and load_state_dict() refreshes the master and R, so checkpoints hold the downloaded
weights. The export (unsloth_zoo merge_and_overwrite_lora) merges the adapter onto the checkpoint W as usual, then
unsloth_zoo.saving_utils.MERGED_WEIGHT_HOOK replaces each merged expert tensor by the trained Q(M) slice; Q(M) is
16-bit representable, so the cast the merge ends with rounds nothing.

Adapter disabled (disable_adapter(), a reference model) or no active adapter: the stack computes Q(W), the
base-only QAT behaviour. Adapter merged into the stack (PEFT merge_adapter): the stack holds R + delta, Q(M) up to
16-bit rounding, and is left alone. Refused at prepare (ValueError): several adapters, lora_dropout > 0, DoRA or
another variant, lora_bias, fake quantized adapter weights, a trainable stack, a meta / packed / non-float stack."""

import contextlib
import os
import warnings
from collections import OrderedDict

import torch

__all__ = [
    "MERGED_WEIGHT_HOOK",
    "expert_stack_lora_wrappers",
    "merged_expert_stack_refusal",
    "install_merged_expert_stack",
    "lora_merged_expert_stats",
    "is_lora_merged_expert_stack",
    "lora_merged_expert_stack_count",
]

MERGED_WEIGHT_HOOK = "_unsloth_merged_weight"  # unsloth_zoo.saving_utils.MERGED_WEIGHT_HOOK
_PLAN = "_unsloth_qat_lora_merged_stacks"  # experts module __dict__: {attr: _MergedStack}
_OUTER = (
    "_unsloth_qat_lora_merged_outer"  # outermost wrapper __dict__: experts modules it refreshes
)
_MASTER = "_unsloth_qat_master_"  # + attr: the 16-bit master W (a non-persistent buffer, or a host attribute)
_MASTER_ENV = "UNSLOTH_QAT_LORA_MASTER"
_MASTER_MODES = ("auto", "host", "device")
_LOADING = "_unsloth_qat_lora_merged_loading"
_CHUNK = 1 << 24  # elements per quantization chunk: bounds the float32 temporaries
_STATS = {"stacks": 0, "refreshes": 0, "master_bytes": 0, "host_master_bytes": 0}
# Optimizer steps seen: part of the refresh key, since an optimizer that writes the factors through raw pointers
# (bitsandbytes 8-bit) leaves their _version unchanged.
_STEPS = {"count": 0, "hooked": False}


def _count_step(optimizer, args, kwargs):
    _STEPS["count"] += 1


def _hook_optimizer_steps():
    if _STEPS["hooked"]:
        return
    try:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        register_optimizer_step_post_hook(_count_step)
        _STEPS["hooked"] = True
    except Exception:
        pass


def lora_merged_expert_stats():
    return dict(_STATS)


def master_mode():
    """UNSLOTH_QAT_LORA_MASTER: "auto" (default), "host" or "device" (see the module docstring)."""
    value = os.environ.get(_MASTER_ENV, "auto").strip().lower() or "auto"
    if value not in _MASTER_MODES:
        raise ValueError(f"Unsloth: {_MASTER_ENV} must be one of {_MASTER_MODES}, got {value!r}.")
    return value


_OFFLOAD_PLANNED = [False]


@contextlib.contextmanager
def offload_planned(offload_layers):
    """get_peft_model's QAT prepare when offload_layers is a layer count (not "auto", not 0): the masters made here
    start in host memory ("auto" mode)."""
    planned = offload_layers not in (None, False, 0, "auto") and not (
        isinstance(offload_layers, (int, float)) and offload_layers <= 0
    )
    previous = _OFFLOAD_PLANNED[0]
    _OFFLOAD_PLANNED[0] = bool(planned)
    try:
        yield
    finally:
        _OFFLOAD_PLANNED[0] = previous


def _host_copy(t):
    """`t` copied into page-locked host memory (pageable when pinning is unavailable or fails)."""
    t = t.detach()
    host = None
    if torch.cuda.is_available():
        try:
            host = torch.empty(t.shape, dtype = t.dtype, pin_memory = True)
        except Exception:
            host = None
    if host is None:
        host = torch.empty(t.shape, dtype = t.dtype)
    host.copy_(t)
    return host


def _swaps_of(param):
    """The offload_layers controllers (unsloth_zoo BlockSwap) that swap `param` to host memory."""
    try:
        from unsloth_zoo.block_swap import _swapped_blocks_of
    except Exception:
        return []
    try:
        return [sw for sw, _ in _swapped_blocks_of([param])]
    except Exception:
        return []


def _swap_adopts_rebinds(swap):
    """unsloth_zoo's BlockSwap adopts a weight a module rebinds to a new Parameter (merged QAT-LoRA's refresh)."""
    return callable(getattr(type(swap), "_rekey", None))


def is_master_on_host(owner, attr):
    state = (owner.__dict__.get(_PLAN) or {}).get(attr)
    return state is not None and state.master_on_host()


def is_lora_merged_expert_stack(owner, attr):
    return attr in (owner.__dict__.get(_PLAN) or {})


def lora_merged_expert_stack_count(model):
    return sum(len(m.__dict__.get(_PLAN) or {}) for m in model.modules())


def _innermost(module):
    while hasattr(module, "base_layer"):
        module = module.base_layer
    return module


def _is_param_wrapper(module):
    try:
        from peft.tuners.lora import ParamWrapper
    except Exception:
        return False
    return isinstance(module, ParamWrapper)


def expert_stack_lora_wrappers(model):
    """{(id(experts module), parameter name): (wrappers, outermost wrapper)} for every PEFT ParamWrapper LoRA."""
    wrappers = [m for m in model.modules() if _is_param_wrapper(m)]
    inner = {id(m.base_layer) for m in wrappers}
    outermost = {}
    for w in wrappers:
        if id(w) not in inner:
            outermost[id(_innermost(w))] = w
    out = {}
    for w in wrappers:
        owner = _innermost(w)
        key = (id(owner), getattr(w, "parameter_name", None))
        entry = out.setdefault(key, ([], outermost.get(id(owner))))
        entry[0].append(w)
    return out


def _expert_parallel_refusal(param):
    """apply_expert_parallel cannot cut the merged whole-stack master buffer, so it would shard no MoE block."""
    from .ep_native import _EP, ep_env_size

    if getattr(param, _EP, None) is not None:
        return "is sharded by expert parallel"
    size = ep_env_size()
    if size > 1:
        return (
            f"would be sharded by expert parallel (UNSLOTH_EP_SIZE={size}), which cannot shard the whole-stack "
            "master copy merged QAT-LoRA keeps"
        )
    return None


def merged_expert_stack_refusal(wrappers, param, name):
    """Why merged QAT-LoRA cannot train this stack, or None."""
    ep = _expert_parallel_refusal(param)
    if ep is not None:
        return f"{name} {ep}"
    if len(wrappers) != 1:
        return f"{name} is wrapped by {len(wrappers)} LoRA wrappers; merged QAT-LoRA trains one"
    wrapper = wrappers[0]
    if type(param) is not torch.nn.Parameter or param.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return f"{name} is a packed or quantized stack ({type(param).__name__}, {param.dtype})"
    if param.device.type == "meta":
        return f"{name} is on the meta device (offloaded)"
    if param.requires_grad:
        return f"{name} is trainable as well as LoRA adapted; merged QAT-LoRA trains frozen stacks"
    if len(wrapper.lora_A) != 1:
        return f"{name} has {len(wrapper.lora_A)} adapters; merged QAT-LoRA trains one"
    adapter = next(iter(wrapper.lora_A))
    dropout = wrapper.lora_dropout[adapter] if adapter in wrapper.lora_dropout else None
    if dropout is not None and float(getattr(dropout, "p", 0.0) or 0.0) > 0.0:
        return f"{name} uses lora_dropout = {dropout.p}; merged QAT-LoRA needs lora_dropout = 0"
    if adapter in (getattr(wrapper, "lora_variant", None) or {}) or (
        getattr(wrapper, "use_dora", None) or {}
    ).get(adapter, False):
        return f"{name} uses DoRA or another LoRA variant; merged QAT-LoRA supports plain LoRA"
    for factor in (wrapper.lora_A[adapter], wrapper.lora_B[adapter]):
        if getattr(factor, "bias", None) is not None:
            return f"{name} uses lora_bias; merged QAT-LoRA supports adapters without a bias"
        if factor._modules.get("weight_fake_quantizer") is not None:
            return f"{name} fake quantizes its adapter weights (UNSLOTH_QAT_FAKE_QUANTIZE_LORA=1)"
    if int(getattr(wrapper, "num_experts", 0) or 0) != param.shape[0]:
        return f"{name} has {param.shape[0]} experts but its adapter {getattr(wrapper, 'num_experts', None)}"
    try:
        shape = _delta_shape(wrapper, adapter)
    except Exception as exc:
        return f"{name}: the adapter's delta cannot be formed ({exc!r})"
    if shape != tuple(param.shape):
        return (
            f"{name}: the adapter's delta {shape} is not in the stack's layout {tuple(param.shape)}"
        )
    return None


def _sliceable_delta(wrapper):
    """PEFT's ParamWrapper.get_delta_weight or unsloth_zoo's layout patch: sliceable per expert."""
    if int(getattr(wrapper, "num_experts", 0) or 0) <= 1:
        return False
    fn = getattr(type(wrapper), "get_delta_weight", None)
    if fn is None:
        return False
    if getattr(fn, "_unsloth_moe_layout_patched", False):
        return True
    return (
        getattr(fn, "__module__", "") == "peft.tuners.lora.layer"
        and getattr(fn, "__qualname__", "") == "ParamWrapper.get_delta_weight"
    )


def _lora_b_grouped(wrapper, adapter):
    """lora_B packed (out, experts, rank), mirroring when unsloth_zoo's patched get_delta_weight reads it so."""
    if not getattr(type(wrapper).get_delta_weight, "_unsloth_moe_layout_patched", False):
        return False
    try:
        from unsloth_zoo.temporary_patches.moe_utils import (
            LORA_B_LAYOUT_GROUPED_BY_EXPERT,
            _legacy_lora_b_layout_requested,
            moe_lora_b_layout_for_wrapper,
        )
    except Exception:
        return False
    return _legacy_lora_b_layout_requested() and (
        moe_lora_b_layout_for_wrapper(wrapper, adapter) == LORA_B_LAYOUT_GROUPED_BY_EXPERT
    )


def _delta_shape(wrapper, adapter):
    """get_delta_weight(adapter).shape without forming the delta."""
    if not _sliceable_delta(wrapper):
        with torch.no_grad():
            return tuple(wrapper.get_delta_weight(adapter).shape)
    num = int(wrapper.num_experts)
    A = wrapper.lora_A[adapter].weight
    B = wrapper.lora_B[adapter].weight
    if A.dim() != 2 or B.dim() != 2 or A.shape[0] % num or A.shape[0] != B.shape[1]:
        raise ValueError(
            f"lora_A {tuple(A.shape)} and lora_B {tuple(B.shape)} do not split into {num} experts"
        )
    if getattr(wrapper, "_did_swap_in_out_features", False):
        return (num, B.shape[0], A.shape[1])
    return (num, A.shape[1], B.shape[0])


def _delta_slice(wrapper, adapter, start, stop):
    """get_delta_weight(adapter)[start:stop] from factor slices, bit identical to slicing the whole delta."""
    if not _sliceable_delta(wrapper):
        return wrapper.get_delta_weight(adapter)[start:stop]
    num = int(wrapper.num_experts)
    weight_A = wrapper.lora_A[adapter].weight
    weight_B = wrapper.lora_B[adapter].weight
    weight_A = weight_A.reshape(num, -1, weight_A.shape[-1])[start:stop]
    if _lora_b_grouped(wrapper, adapter):
        weight_B = weight_B.reshape(weight_B.shape[0], num, -1)[:, start:stop]
        spec = "o e r, e r i -> "
    else:
        weight_B = weight_B.reshape(weight_B.shape[0], -1, num)[:, :, start:stop]
        spec = "o r e, e r i -> "
    spec += "e o i" if getattr(wrapper, "_did_swap_in_out_features", False) else "e i o"
    delta = torch.einsum(spec, weight_B, weight_A) * wrapper.scaling[adapter]
    param = wrapper.get_param()
    try:
        from peft.tuners.lora.layer import ALLOWED_COMPUTE_DTYPES
        allowed = param.dtype in ALLOWED_COMPUTE_DTYPES
    except Exception:
        allowed = param.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if allowed:
        return delta.to(param.device, param.dtype)
    return delta.to(param.device)


class _MergedStack:
    """One stack's state. Bound to its experts module (`owner`), so a deep copy carries its own."""

    def __init__(self, owner, attr, wrapper, quantizer, transposed):
        self.owner = owner
        self.attr = attr
        self.wrapper = wrapper
        self.quantizer = quantizer
        self.transposed = transposed
        self.key = None

    @property
    def master(self):
        buffer = self.owner._buffers.get(_MASTER + self.attr)
        return buffer if buffer is not None else self.owner.__dict__[_MASTER + self.attr]

    def master_on_host(self):
        return _MASTER + self.attr not in self.owner._buffers

    def master_to_host(self):
        """Move the master from the experts module's buffers into host memory. Returns the bytes moved off a GPU."""
        owner, name = self.owner, _MASTER + self.attr
        buffer = owner._buffers.get(name)
        if buffer is None:
            return 0
        host = _host_copy(buffer)
        del owner._buffers[name]
        owner.__dict__[name] = host
        nbytes = host.numel() * host.element_size()
        _STATS["host_master_bytes"] += nbytes
        return nbytes if buffer.device.type != "cpu" else 0

    def follow_swap(self):
        """offload_layers swaps this stack to host memory: keep the master there too ("auto"), after checking that
        the swap adopts the R each refresh rebinds. Returns the bytes moved off a GPU."""
        param = self.owner._parameters.get(self.attr)
        if param is None:
            return 0
        swaps = _swaps_of(param)
        if not swaps:
            return 0
        if not all(_swap_adopts_rebinds(sw) for sw in swaps):
            raise ValueError(
                f"Unsloth: offload_layers swaps the {self.attr} MoE expert stack to host memory, but merged QAT-LoRA "
                "re-creates that stack from its master after every optimizer step and this unsloth_zoo's offload "
                "cannot adopt the new stack: it would stay on the GPU beside the swapped one. Update unsloth_zoo, or "
                "pass offload_layers = 0, or qat_lora_mode = 'base'."
            )
        if master_mode() == "device" or self.master_on_host():
            return 0
        return self.master_to_host()

    def _device(self):
        """Where R is computed: the adapter's device (offload_layers keeps a swapped stack as an empty placeholder,
        and a host master lives on the CPU)."""
        for factor in self.wrapper.lora_A.values():
            return factor.weight.device
        return self.master.device

    def adapter(self):
        """The adapter name whose delta the stack trains with, or None (disabled / not active)."""
        w = self.wrapper
        if w.disable_adapters:
            return None
        active = [a for a in w.active_adapters if a in w.lora_A]
        if len(active) > 1 or len(w.lora_A) > 1:
            raise RuntimeError(
                f"Unsloth: merged QAT-LoRA trains one adapter on the {self.attr} expert stack, but "
                f"{len(w.lora_A)} are loaded. Train one adapter per model with qat_lora_merged = True."
            )
        return active[0] if active else None

    def wanted_key(self):
        return self.key_for(self.adapter())

    def key_for(self, adapter):
        """What Q(W + delta) (adapter given) or Q(W) depends on: the master and, for an adapter, its factors by
        storage and version, the optimizer step count and its scaling."""
        master = self.master
        base = (master.data_ptr(), master._version, master.dtype)
        if adapter is None:
            return (None,) + base  # base only: no adapter name can be None
        A, B = self.wrapper.lora_A[adapter].weight, self.wrapper.lora_B[adapter].weight
        return (
            (adapter, A.data_ptr(), A._version, B.data_ptr(), B._version, _STEPS["count"])
            + base
            + (float(self.wrapper.scaling[adapter]),)
        )

    def _delta(self, adapter, start, stop):
        """Experts start..stop-1 of the delta, outside autocast so the refresh (inside a mixed-precision forward)
        and the export form the same Q(W + delta)."""
        device = self.wrapper.lora_A[adapter].weight.device.type
        with torch.no_grad(), torch.autocast(device_type = device, enabled = False):
            return _delta_slice(self.wrapper, adapter, start, stop).detach()

    def quantized(
        self,
        adapter,
        residual = False,
    ):
        """Q(W + delta) (adapter given) or Q(W), in the stack's dtype; with residual, Q(W + delta) - delta.
        One expert chunk at a time: the quantization is per expert, so chunking changes no bit."""
        from .qat_expert_stacks import _quantize_stack

        W = self.master
        device = self._device()
        out = torch.empty(W.shape, dtype = W.dtype, device = device)
        per = max(1, _CHUNK // max(1, W[0].numel()))
        with torch.no_grad():
            for s in range(0, W.shape[0], per):
                w = W[s : s + per]
                if w.device != device:  # a host master: one chunk at a time on the GPU
                    w = w.to(device, non_blocking = w.is_pinned())
                if adapter is None:
                    out[s : s + per] = _quantize_stack(w, self.quantizer, self.transposed)
                    continue
                d = self._delta(adapter, s, s + per).to(device).float()
                q = _quantize_stack((w.float() + d).to(W.dtype), self.quantizer, self.transposed)
                out[s : s + per] = (q.float() - d).to(W.dtype) if residual else q
        return out

    def install_for(self, adapter):
        """Put R for `adapter` (or Q(W) for None) in the slot now, whatever the forward-time adapter state: PEFT's
        merge merges the adapters it is given even while they are disabled."""
        if self.attr not in self.owner._parameters:
            return
        value = self.quantized(adapter, residual = adapter is not None)
        self.owner._parameters[self.attr] = torch.nn.Parameter(value, requires_grad = False)
        self.key = self.key_for(adapter)
        _STATS["refreshes"] += 1

    def detach_to_base(self):
        """PEFT unload without merging: the plain model keeps Q(W), the base-only QAT weights, and this stack
        leaves merged QAT-LoRA (no master, no export hook, state dicts write the live Q(W))."""
        owner = self.owner
        if self.attr in owner._parameters:
            owner._parameters[self.attr] = torch.nn.Parameter(
                self.quantized(None), requires_grad = False
            )
        plan = owner.__dict__.get(_PLAN) or {}
        plan.pop(self.attr, None)
        owner._buffers.pop(_MASTER + self.attr, None)
        owner.__dict__.pop(_MASTER + self.attr, None)
        if not plan:
            owner.__dict__.pop(MERGED_WEIGHT_HOOK, None)

    def refresh(self, force = False):
        """Swap a fresh R (or Q(W)) into _parameters when the adapter or the master changed."""
        owner = self.owner
        w = self.wrapper
        if (
            self.attr not in owner._parameters
        ):  # parametrized right now (PEFT's fold): never mid-forward
            return False
        if w.merged:
            if not w.disable_adapters:
                return False  # the stack holds R + delta = Q(M): leave it
            w.unmerge()
        key = self.wanted_key()
        if not force and key == self.key:
            return False
        if self.follow_swap():
            key = self.wanted_key()  # the master moved
        adapter = key[0]
        # A refresh inside inference_mode (generation between steps) must still leave a normal tensor: the next
        # training forward reuses it and autograd saves it for the input gradient.
        with torch.inference_mode(False), torch.no_grad():
            value = self.quantized(adapter, residual = adapter is not None)
            owner._parameters[self.attr] = torch.nn.Parameter(value, requires_grad = False)
        self.key = self.wanted_key()
        _STATS["refreshes"] += 1
        return True


def _refresh_owners(module, args):
    for owner in module.__dict__.get(_OUTER, ()):
        for state in (owner.__dict__.get(_PLAN) or {}).values():
            state.refresh()


try:
    _refresh_owners = torch.compiler.disable(_refresh_owners)
except Exception:
    pass


_EXPORT_CACHE = (
    OrderedDict()
)  # (experts module, attr, key) -> Q(M): at most 2 stacks for the whole export


def release_export_cache():
    """Drop the Q(M) stacks the export cached; qat_expert_stacks.release_export_caches calls it when an export ends."""
    _EXPORT_CACHE.clear()


class _MergedWeightHook:
    """unsloth_zoo.saving_utils.MERGED_WEIGHT_HOOK: the trained Q(M) in place of a merged expert tensor.

    `merged` is the export's merged tensor (checkpoint W plus the adapter's delta): a fused (E, d1, d2) stack or one
    expert's (out, in) gate / up / down weight. Returns Q(M) in that layout, None for stacks this module does not
    train merged, and raises when Q(M) cannot be mapped onto `merged` (the export is then stopped)."""

    def __init__(self, owner):
        self.owner = owner

    def _stack(self, state):
        adapter = next(
            iter(state.wrapper.lora_A)
        )  # the export merges the adapter whatever its enabled state
        key = (
            state.attr,
            state.key_for(adapter),
        )  # the merged adapter's own key, even while it is disabled
        key = (id(self.owner),) + key
        stack = _EXPORT_CACHE.get(key)
        if stack is None:
            stack = state.quantized(adapter)
            _EXPORT_CACHE[key] = stack
            while (
                len(_EXPORT_CACHE) > 2
            ):  # across the whole model: the export walks the stacks in turn
                _EXPORT_CACHE.popitem(last = False)
        return stack

    def release(self):
        release_export_cache()

    def __call__(
        self,
        parameter_name,
        merged,
        role,
        expert_idx = None,
    ):
        from .qat_expert_stacks import _layout_mismatch, _stack_in_checkpoint_layout

        state = (self.owner.__dict__.get(_PLAN) or {}).get(parameter_name)
        if state is None:
            return None
        stack = self._stack(state)
        trained = _stack_in_checkpoint_layout(
            stack, state.transposed, merged, role, expert_idx, parameter_name
        )
        if _layout_mismatch(trained, merged):
            raise RuntimeError(
                f"Unsloth: merged QAT-LoRA trained the {parameter_name} expert stack as Q(W + delta), but the "
                "checkpoint stores these experts in a layout this export cannot match it to (checkpoint "
                f"{tuple(merged.shape)}, stack {tuple(stack.shape)}, {role}). The export was stopped rather than "
                "write weights the model never trained on."
            )
        return trained.to(merged.device)


class _RefreshThenMerge:
    """The wrapper's `merge` (merge_adapter / merge_and_unload): bring R up to date first. The residual refreshes
    on the next forward, so after an optimizer step it is still R_old, and PEFT would merge R_old + delta_new instead
    of Q(W + delta_new). A class bound to its wrapper (not a closure) so deep copies stay bound to their own copy."""

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.states = []

    def __call__(self, *args, **kwargs):
        w = self.wrapper
        names = kwargs.get("adapter_names", args[1] if len(args) > 1 else None)
        names = [a for a in (names if names is not None else w.active_adapters) if a in w.lora_A]
        for state in self.states:
            if w.merged:
                continue  # already merged: PEFT skips it too
            if len(names) == 1:
                state.install_for(names[0])
            else:
                state.refresh()
        return type(w).merge(w, *args, **kwargs)


class _UnloadKeepsBase:
    """The wrapper's `unload_and_optionally_merge_module`. With merge, the patched `merge` already put R in place.
    Without merge (`model.unload()`), the stacks under this wrapper chain return to Q(W) and leave merged QAT-LoRA,
    instead of keeping an adapter-dependent R with no hook left to refresh it."""

    def __init__(self, wrapper):
        self.wrapper = wrapper

    def __call__(self, merge, *args, **kwargs):
        if not merge:
            m = self.wrapper
            while hasattr(m, "base_layer"):
                hook = m.__dict__.get("merge")
                for state in list(getattr(hook, "states", ())):
                    state.detach_to_base()
                m = m.base_layer
        return type(self.wrapper).unload_and_optionally_merge_module(
            self.wrapper, merge, *args, **kwargs
        )


def install_merged_expert_stack(owner, attr, wrapper, outermost, quantizer, transposed):
    """Train `owner.<attr>` as Q(W + delta) (see the module docstring). Returns the master's size in bytes."""
    plan = owner.__dict__.setdefault(_PLAN, {})
    if attr in plan:
        return 0
    _hook_optimizer_steps()
    p = owner._parameters[attr]
    mode = master_mode()
    if mode == "host" or (mode == "auto" and (p.device.type == "cpu" or _OFFLOAD_PLANNED[0])):
        # A buffer would be moved to the GPU by module.to() and by offload_layers, which places host buffers.
        owner.__dict__[_MASTER + attr] = _host_copy(p)
        _STATS["host_master_bytes"] += p.numel() * p.element_size()
    else:
        owner.register_buffer(_MASTER + attr, p.detach().clone(), persistent = False)
    state = plan[attr] = _MergedStack(owner, attr, wrapper, quantizer, transposed)
    state.refresh(force = True)
    merge = wrapper.__dict__.get("merge")
    if not isinstance(merge, _RefreshThenMerge):
        merge = wrapper.__dict__["merge"] = _RefreshThenMerge(wrapper)
    merge.states.append(state)
    outer_unload = outermost if outermost is not None else wrapper
    for w in (wrapper, outer_unload):
        if not isinstance(w.__dict__.get("unload_and_optionally_merge_module"), _UnloadKeepsBase):
            w.__dict__["unload_and_optionally_merge_module"] = _UnloadKeepsBase(w)
    _STATS["stacks"] += 1
    nbytes = p.numel() * p.element_size()
    _STATS["master_bytes"] += nbytes
    del p
    outer = outermost if outermost is not None else wrapper
    owners = outer.__dict__.get(_OUTER)
    if owners is None:
        owners = outer.__dict__[_OUTER] = []
        outer.register_forward_pre_hook(_refresh_owners)
    if not any(o is owner for o in owners):
        owners.append(owner)
    if len(plan) > 1:
        return nbytes
    owner.__dict__[MERGED_WEIGHT_HOOK] = _MergedWeightHook(owner)

    def emit_master(module, state_dict, prefix, local_metadata):
        for name, st in (module.__dict__.get(_PLAN) or {}).items():
            key = prefix + name
            if key in state_dict and not st.wrapper.merged:
                state_dict[key] = (
                    st.master
                    if isinstance(state_dict[key], torch.nn.Parameter)
                    else st.master.detach()
                )

    def before_load(module, state_dict, prefix, local_metadata, *args):
        module.__dict__[_LOADING] = [
            name for name in (module.__dict__.get(_PLAN) or {}) if prefix + name in state_dict
        ]

    def after_load(module, incompatible_keys):
        for name in module.__dict__.pop(_LOADING, None) or ():
            st = module.__dict__[_PLAN][name]
            loaded = module._parameters.get(name)
            if loaded is None:
                continue
            with torch.no_grad():
                st.master.copy_(loaded.detach())
            if loaded.requires_grad:
                loaded.requires_grad_(False)
            st.refresh(force = True)

    owner._register_state_dict_hook(emit_master)
    owner._register_load_state_dict_pre_hook(before_load, with_module = True)
    owner.register_load_state_dict_post_hook(after_load)
    return nbytes


def place_masters_for_offload(model):
    """After offload_layers swapped layers to host memory: the masters of the swapped stacks follow them (unless
    UNSLOTH_QAT_LORA_MASTER=device), and a swap that cannot adopt the refreshed stacks is refused (ValueError).
    Returns the bytes moved off the GPUs."""
    moved = 0
    for module in model.modules():
        for state in list((module.__dict__.get(_PLAN) or {}).values()):
            moved += state.follow_swap()
    return moved


def warn_master_memory(
    count,
    nbytes,
    host = 0,
):
    if count:
        where = (
            "in host memory"
            if host >= nbytes
            else f"beside the residual it computes with ({host / 2**30:.2f} GB of it in host memory)"
            if host
            else f"beside the residual it computes with ({_MASTER_ENV}=host keeps them in host memory, at one host to "
            "GPU copy per stack per optimizer step)"
        )
        warnings.warn(
            f"Unsloth: merged QAT-LoRA trains {count} MoE expert stack(s) as Q(W + LoRA delta); each keeps a "
            f"master copy of its unrounded weights {where}, {nbytes / 2**30:.2f} GB in total.",
            stacklevel = 3,
        )
