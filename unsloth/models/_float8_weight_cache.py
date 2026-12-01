# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Cast each float8_training weight to fp8 once per optimizer step instead of on every use.

torchao's Float8Linear casts its high precision weight to fp8 (an amax reduction plus a scaled cast over the
whole weight) in every forward and again in backward for the input gradient. Under gradient checkpointing and
gradient accumulation that is 3 casts per micro-batch (forward, checkpoint replay, backward), so 3 x GA per
optimizer step, although the weight only changes in optimizer.step(). With tensorwise weight scaling the forward
and the input-gradient cast are the same tensor (one scalar scale, the same target dtype), so one fp8 copy per
step serves every GEMM that reads the weight; the weight gradient still flows to the high precision parameter.
The cached copy is exactly what torchao computes, so losses and gradients are bitwise unchanged.

UNSLOTH_FLOAT8_WEIGHT_CACHE:
  auto (default)  on in single process training; nothing is cached before the first optimizer step, and after
                  every optimizer step the cache may only grow into memory left free at the run's own peak:
                  free + reserved-unused - 2 x (largest step peak above resident memory) - max(1 GiB, 5%).
  0 / off         off: torchao's own forward runs unchanged.
  1 / on          on without the memory limit.
A cached weight costs 1 byte per parameter. Entries are keyed on the optimizer step count, the weight's version
counter and storage, so an optimizer step (fused optimizers included), load_state_dict or any in place write under
torch.no_grad() casts again; a write through .data does neither and must call clear_float8_weight_cache(model).
Skipped (torchao's forward runs): torch.compile traces, eval mode (which also drops the module's entry), inference
mode, rowwise or other non-tensorwise weight scaling, weights that are tensor subclasses (DTensor, FSDP float8
all-gather), weights with a post-accumulate-grad hook (optimizers stepping inside backward: auto-fit,
UNSLOTH_CPU_OPTIMIZER_STEP), and any run with a torch.distributed process group (FSDP2 with or without CPU
offload, DeepSpeed and tensor parallelism regather or rewrite weights between uses). A CUDA out of memory error
while caching turns the cache off for the rest of the process."""

import inspect
import os
import weakref

import torch

__all__ = [
    "install_float8_weight_cache",
    "clear_float8_weight_cache",
    "float8_weight_cache_stats",
    "STATS",
]

_ENV = "UNSLOTH_FLOAT8_WEIGHT_CACHE"
STATS = {"modules": 0, "fills": 0, "hits": 0, "declined": 0, "evictions": 0, "eval_drops": 0}
_MARGIN_MIN = 1 << 30
_MARGIN_FRACTION = 0.05
_TRANSIENT_SLACK = 2.0
_ENTRY = "_unsloth_float8_weight_cache"
_MODULES = weakref.WeakSet()
# Process state: optimizer steps seen; disabled for good after an out of memory error.
_STATE = {"steps": 0, "disabled": False, "hook": False}
_BUDGET = {}  # device index -> bytes the cache may hold (None: unlimited)
_HELD = {}  # device index -> bytes held
_TRANSIENT = {}  # device index -> largest step peak above resident memory seen so far
_SEEN = set()  # device indices of eligible weights


def _mode():
    raw = os.environ.get(_ENV, "auto").strip().lower()
    if raw in ("0", "off", "false", "no", "none"):
        return None
    if raw in ("1", "on", "true", "yes"):
        return "on"
    return "auto"


def _distributed():
    # Any process group, also a world of one: FSDP2 (CPU offload included), DeepSpeed and tensor parallelism
    # regather or rewrite weights between uses outside optimizer.step().
    dist = torch.distributed
    return dist.is_available() and dist.is_initialized()


def float8_weight_cache_stats():
    out = dict(STATS)
    out["bytes"] = sum(_HELD.values())
    out["disabled"] = _STATE["disabled"]
    return out


def _nbytes(entry):
    return entry[1]._data.numel() * entry[1]._data.element_size()


def _drop(module):
    entry = module.__dict__.pop(_ENTRY, None)
    if entry is not None:
        index = entry[0][3]
        _HELD[index] = max(_HELD.get(index, 0) - _nbytes(entry), 0)
    return entry is not None


def clear_float8_weight_cache(model = None):
    """Drop every cached fp8 weight (of `model`, or of every model when None)."""
    modules = list(_MODULES) if model is None else list(model.modules())
    for module in modules:
        _drop(module)


def _evict(index, target):
    for module in list(_MODULES):
        if _HELD.get(index, 0) <= target:
            break
        entry = module.__dict__.get(_ENTRY)
        if entry is not None and entry[0][3] == index:
            _drop(module)
            STATS["evictions"] += 1


def _fraction(index):
    """torch.cuda.set_per_process_memory_fraction of the device (1.0 when unset or unknown)."""
    get = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if get is not None:
        try:
            return float(get(index))
        except Exception:
            pass
    return 1.0


def _on_optimizer_step(optimizer, args, kwargs):
    """Safe point: the step's activations are freed, so its peak above resident memory is measurable."""
    _STATE["steps"] += 1
    if _STATE["disabled"] or not _MODULES:
        return
    unlimited = _mode() == "on"
    for index in list(_SEEN):
        if unlimited:
            _BUDGET[index] = None
            continue
        try:
            free, total = torch.cuda.mem_get_info(index)
            stats = torch.cuda.memory_stats(index)
        except Exception:
            _BUDGET[index] = 0
            continue
        allocated = stats.get("allocated_bytes.all.current", 0)
        reserved = stats.get("reserved_bytes.all.current", 0)
        peak = stats.get("allocated_bytes.all.peak", 0)
        transient = max(_TRANSIENT.get(index, 0), peak - allocated)
        _TRANSIENT[index] = transient
        usable = free + max(reserved - allocated, 0)
        fraction = _fraction(index)
        if fraction < 1.0:
            # The allocator stops at fraction x total, free or not.
            total = int(fraction * total)
            usable = min(usable, total - allocated)
        margin = max(_MARGIN_MIN, int(_MARGIN_FRACTION * total))
        held = _HELD.get(index, 0)
        budget = max(held + usable - int(_TRANSIENT_SLACK * transient) - margin, 0)
        if held > budget:
            _evict(index, budget)
        _BUDGET[index] = budget


def _install_step_hook():
    if _STATE["hook"]:
        return
    from torch.optim.optimizer import register_optimizer_step_post_hook

    register_optimizer_step_post_hook(_on_optimizer_step)
    _STATE["hook"] = True


_CAST_KWARGS = None


def _cast_kwargs():
    """Extra keyword arguments torchao's weight cast takes in this release (allow_in_graph in newer ones)."""
    global _CAST_KWARGS
    if _CAST_KWARGS is None:
        from torchao.float8 import float8_linear
        try:
            params = inspect.signature(float8_linear.hp_tensor_to_float8_dynamic).parameters
        except (TypeError, ValueError):
            params = {}
        _CAST_KWARGS = ("allow_in_graph",) if "allow_in_graph" in params else ()
    return _CAST_KWARGS


def _cast_weight_t(module, weight):
    """torchao's forward weight cast of weight.t(), bit for bit."""
    from torchao.float8 import float8_linear
    from torchao.float8.float8_scaling_utils import get_maybe_axiswise_dim
    from torchao.float8.float8_training_tensor import GemmInputRole

    c = module.config
    cast = c.cast_config_weight
    extra = {}
    if "allow_in_graph" in _cast_kwargs():
        extra["allow_in_graph"] = getattr(c, "_autograd_fn_allow_in_graph", True)
    with torch.no_grad():
        return float8_linear.hp_tensor_to_float8_dynamic(
            weight.t(),
            cast.target_dtype,
            module.linear_mm_config,
            gemm_input_role = GemmInputRole.WEIGHT,
            scaling_granularity = cast.scaling_granularity,
            axiswise_dim = get_maybe_axiswise_dim(0, cast.scaling_granularity),
            round_scales_to_power_of_2 = c.round_scales_to_power_of_2,
            **extra,
        )


def _impl_function():
    from torchao.float8 import float8_linear
    return getattr(
        float8_linear,
        "_matmul_with_hp_or_float8_args_impl",
        float8_linear.matmul_with_hp_or_float8_args,
    )


class _CachedWeightMatmul(torch.autograd.Function):
    """torchao's matmul with the weight already cast: its forward and backward skip a weight that is already fp8,
    and the weight gradient (grad_output x input, no weight read) goes to the high precision parameter."""

    @staticmethod
    def forward(ctx, x, weight_hp_t, weight_fp8_t, linear_mm_config, config):
        return _impl_function().forward(ctx, x, weight_fp8_t, linear_mm_config, config)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input, grad_weight_t, *_ = _impl_function().backward(ctx, grad_output)
        return grad_input, grad_weight_t, None, None, None


def _cacheable_config(config):
    from torchao.float8.config import ScalingGranularity, ScalingType
    cast = config.cast_config_weight
    return (
        cast.scaling_type is ScalingType.DYNAMIC
        and cast.scaling_granularity is ScalingGranularity.TENSORWISE
        and config.cast_config_weight_for_grad_input == cast
        and not getattr(config, "enable_fsdp_float8_all_gather", False)
    )


def _cached_weight(module, weight):
    """The fp8 copy of weight.t() for this optimizer step, or None (torchao's own path)."""
    index = weight.device.index
    _SEEN.add(index)
    key = (_STATE["steps"], weight._version, weight.data_ptr(), index)
    entry = module.__dict__.get(_ENTRY)
    if entry is not None:
        if entry[0] == key:
            STATS["hits"] += 1
            return entry[1]
        _drop(module)  # stale: freed before the new cast
    if _STATE["steps"] == 0:
        return None  # the first step runs as without the cache and measures the run's own peak
    budget = _BUDGET.get(index, 0) if _mode() == "auto" else None
    need = weight.numel()  # fp8: one byte per element
    if budget is not None and _HELD.get(index, 0) + need > budget:
        STATS["declined"] += 1
        return None
    try:
        weight_fp8_t = _cast_weight_t(module, weight)
    except torch.cuda.OutOfMemoryError:
        _STATE["disabled"] = True
        clear_float8_weight_cache()
        return None
    entry = (key, weight_fp8_t)
    module.__dict__[_ENTRY] = entry
    _HELD[index] = _HELD.get(index, 0) + _nbytes(entry)
    STATS["fills"] += 1
    return weight_fp8_t


def _forward(self, input):
    weight = self.weight
    if (
        torch.compiler.is_compiling()
        or _STATE["disabled"]
        or not self.training
        or torch.is_inference_mode_enabled()
        or type(weight) is not torch.nn.Parameter
        or type(weight.data) is not torch.Tensor
        or not weight.is_cuda
        or weight.is_inference()
        or _mode() is None
        or _distributed()
        # A post-accumulate-grad hook may step the weight inside backward (auto-fit's in-backward optimizer,
        # UNSLOTH_CPU_OPTIMIZER_STEP), possibly through a kernel that does not bump its version counter.
        or bool(weight._post_accumulate_grad_hooks)
    ):
        if not self.training and _ENTRY in self.__dict__ and not torch.compiler.is_compiling():
            _drop(self)
            STATS["eval_drops"] += 1
        return type(self)._unsloth_float8_original_forward(self, input)
    weight_fp8_t = _cached_weight(self, weight)
    if weight_fp8_t is None:
        return type(self)._unsloth_float8_original_forward(self, input)
    if torch.is_autocast_enabled():
        input = input.to(torch.get_autocast_gpu_dtype())
    output = _CachedWeightMatmul.apply(
        input, weight.t(), weight_fp8_t, self.linear_mm_config, self.config
    )
    if self.bias is not None:
        output = output + self.bias.to(output.dtype)
    return output


_CLASS = []


def _cached_class():
    """A Float8Linear subclass (so isinstance and MRO checks still see Float8Linear) whose forward reads the
    cache."""
    if not _CLASS:
        from torchao.float8.float8_linear import Float8Linear
        _CLASS.append(
            type(
                "UnslothCachedFloat8Linear",
                (Float8Linear,),
                {
                    "forward": _forward,
                    "_unsloth_float8_original_forward": Float8Linear.forward,
                    "__module__": __name__,
                    "__doc__": "torchao Float8Linear casting its weight once per optimizer step.",
                },
            )
        )
    return _CLASS[0]


def __getattr__(name):
    # Unpickling a model in a fresh process looks the class up here before any install built it.
    if name == "UnslothCachedFloat8Linear":
        return _cached_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def install_float8_weight_cache(model, module_names = None):
    """Give model's torchao Float8Linear layers (all, or those named) the per step weight cast cache. Returns the
    number of layers covered (0 when UNSLOTH_FLOAT8_WEIGHT_CACHE=0 or nothing is tensorwise)."""
    if _mode() is None:
        return 0
    try:
        from torchao.float8.float8_linear import Float8Linear
    except Exception:
        return 0
    names = None if module_names is None else set(module_names)
    count = 0
    for name, module in model.named_modules():
        if names is not None and name not in names:
            continue
        # Exactly torchao's class: a subclass may override forward or the casts.
        if type(module) is not Float8Linear or not _cacheable_config(module.config):
            continue
        module.__class__ = _cached_class()
        _MODULES.add(module)
        count += 1
    if count:
        _install_step_hook()
        STATS["modules"] += count
    return count
