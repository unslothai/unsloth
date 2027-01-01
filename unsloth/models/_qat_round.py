# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rounds eligible frozen LoRA bases to their weight-only QAT grid once; UNSLOTH_QAT_ROUND_INPLACE=0 disables."""

import functools
import heapq
import os

import torch

__all__ = [
    "round_frozen_qat_weights",
    "qat_round_stats",
    "honour_enabled",
]

_ENV = "UNSLOTH_QAT_ROUND_INPLACE"
_FLAG = "_unsloth_qat_rounded"
_RECORD = "_unsloth_qat_round_record"
_HOOK = "_unsloth_qat_round_load_hook"
_SAME = "_unsloth_qat_round_same_load"
_META = "unsloth_qat_rounded"  # state dict metadata key: checksum of this module's rounded weight
_PRIME = (1 << 31) - 1
_CHUNK = 1 << 22
_STATS = {"rounded": 0, "bytes": 0, "skipped": {}}
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)


def _enabled():
    return os.environ.get(_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def qat_round_stats():
    return {
        "rounded": _STATS["rounded"],
        "bytes": _STATS["bytes"],
        "skipped": dict(_STATS["skipped"]),
    }


def _weight_only_quantizer(quantizer):
    """True when the torchao quantizer's output depends only on the weight it is given."""
    try:
        from torchao.quantization.qat.fake_quantizer import (
            Int4WeightFakeQuantizer,
            IntxFakeQuantizer,
        )
    except Exception:
        return False
    cls = type(quantizer)
    if cls is Int4WeightFakeQuantizer:
        return True
    if cls is IntxFakeQuantizer:
        config = quantizer.config
        return bool(getattr(config, "is_dynamic", True)) and not bool(
            getattr(config, "range_learning", False)
        )
    return False


def honour_enabled():
    """torchao before 0.18 has no `enabled` on its INT4 weight quantizer: it rounds at every forward."""
    try:
        from torchao.quantization.qat.fake_quantizer import Int4WeightFakeQuantizer as quantizer_cls
    except Exception:
        return
    forward = inner = quantizer_cls.forward
    while inner is not None:  # below the weight memo's wrapper
        if "enabled" in inner.__code__.co_names:
            return
        inner = getattr(inner, "__wrapped__", None)

    @functools.wraps(forward)
    def forward_if_enabled(self, w):
        return forward(self, w) if self.enabled else w

    quantizer_cls.enabled = True
    quantizer_cls.forward = forward_if_enabled


def _span(tensor):
    """[start, end) bytes a strided tensor can touch."""
    if tensor.numel() == 0:
        return None
    extent = 1 + sum(
        (size - 1) * abs(stride) for size, stride in zip(tensor.shape, tensor.stride())
    )
    start = tensor.data_ptr()
    return start, start + extent * tensor.element_size()


def _shared_memory_keys(model):
    spans = []
    for module in model.modules():
        for store in (module._parameters, module._buffers):
            for name, tensor in store.items():
                if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
                    continue
                try:
                    span = _span(tensor)
                except Exception:
                    continue
                if span is not None:
                    spans.append((span[0], span[1], tensor.device, (id(module), name)))
    spans.sort(key = lambda x: (str(x[2]), x[0]))
    shared = set()
    active = []
    device = None
    for start, end, dev, key in spans:
        if dev != device:
            active, device = [], dev
        while active and active[0][0] <= start:
            heapq.heappop(active)
        others = [k for _, k in active if k != key]
        if others:
            shared.add(key)
            shared.update(others)
        heapq.heappush(active, (end, key))
    return shared


def _skip(reason):
    _STATS["skipped"][reason] = _STATS["skipped"].get(reason, 0) + 1


def _weight_state(weight):
    """Inference tensors carry no version counter."""
    if not isinstance(weight, torch.Tensor):
        return None
    return (weight.data_ptr(), None if weight.is_inference() else weight._version)


def _checksum(weight):
    """Exact, device independent: position weighted sum of the bits mod 2**31 - 1."""
    with torch.no_grad():
        flat = weight.detach().contiguous().reshape(-1)
        size = flat.element_size()
        if size == 2:
            flat = flat.view(torch.int16)
        elif size == 1:
            flat = flat.view(torch.uint8)
        else:
            # Compare bits, not values: float64 |x| < 1 became 0, so all such weights matched.
            flat = flat.view(torch.int32)
        total = 0
        for start in range(0, flat.numel(), _CHUNK):
            part = flat[start : start + _CHUNK].to(torch.int64).remainder_(_PRIME)
            mult = torch.arange(
                start + 1, start + 1 + part.numel(), device = part.device, dtype = torch.int64
            )
            mult.mul_(2654435761).remainder_(_PRIME)
            # Each product < 2**62 and each chunk sums < 2**53: no int64 overflow.
            total += int(part.mul_(mult).remainder_(_PRIME).sum())
        return (str(weight.dtype), tuple(weight.shape), total % _PRIME)


class _RoundRecord:
    """A copy or unpickled model holds an already rounded new tensor, so its record resets and adopts it."""

    __slots__ = ("state", "checksum")

    def __init__(self, state = None):
        self.state = state
        self.checksum = None

    def __deepcopy__(self, memo):
        return _RoundRecord()

    def __reduce__(self):
        return (_RoundRecord, ())


def _rewritten(quantizer, weight):
    """True if a rounded weight has since been replaced or written in place (a version bump)."""
    record = quantizer.__dict__.get(_RECORD)
    state = _weight_state(weight)
    if not isinstance(record, _RoundRecord) or record.state is None:
        quantizer.__dict__[_RECORD] = _adopted_record(weight, state)
        return False
    if state == record.state and not _unversioned_write(record, weight, state):
        return False
    return not _same_rounded_values(record, weight, state)


def _unversioned_write(record, weight, state):
    """Inference tensors have no version counter, so compare values to the checksum."""
    if (
        state is None
        or state[1] is not None
        or not isinstance(record, _RoundRecord)
        or record.checksum is None
    ):
        return False
    try:
        return list(_checksum(weight)) != list(record.checksum[1])
    except Exception:
        return False


def _adopted_record(weight, state):
    record = _RoundRecord(state)
    try:
        record.checksum = (state, _checksum(weight))
    except Exception:
        pass
    return record


def _same_rounded_values(record, weight, state):
    """A device move changes the state but not the values."""
    if record.checksum is None:
        return False
    try:
        now = _checksum(weight)
    except Exception:
        return False
    if list(now) != list(record.checksum[1]):
        return False
    record.state = state
    record.checksum = (state, now)
    return True


def _unround(quantizer):
    quantizer.enabled = True
    quantizer.__dict__[_FLAG] = False
    quantizer.__dict__.pop(_RECORD, None)


def _round_into(module, quantizer, weight):
    with torch.no_grad():
        rounded = quantizer(weight)
        if rounded.dtype != weight.dtype or rounded.shape != weight.shape:
            _skip("output_mismatch")
            return False
        if weight.is_inference():
            with torch.inference_mode():
                weight.copy_(rounded)
        else:
            weight.copy_(rounded)
        del rounded
    quantizer.enabled = False
    quantizer.__dict__[_FLAG] = True
    record = _RoundRecord(_weight_state(weight))
    try:
        record.checksum = (record.state, _checksum(weight))
    except Exception:
        pass
    quantizer.__dict__[_RECORD] = record
    if not module.__dict__.get(_HOOK, False):
        try:
            register_pre = getattr(module, "register_load_state_dict_pre_hook", None)
            if register_pre is not None:  # torch >= 2.5
                register_pre(_before_load)
            else:
                module._register_load_state_dict_pre_hook(_before_load, with_module = True)
            module.register_load_state_dict_post_hook(_after_load)
            register_save = getattr(module, "register_state_dict_post_hook", None)
            if register_save is not None:  # torch >= 2.5
                register_save(_mark_rounded)
            else:
                module._register_state_dict_hook(_mark_rounded)
            module.__dict__[_HOOK] = True
        except Exception:
            pass
    return True


def _recipe(quantizer):
    """Identifies the grid the weight was rounded to."""
    return f"{type(quantizer).__name__}:{getattr(quantizer, 'config', None)!r}"


def _mark_rounded(module, state_dict, prefix, local_metadata):
    quantizer = module._modules.get("weight_fake_quantizer")
    if quantizer is None or not quantizer.__dict__.get(_FLAG, False):
        return
    record = quantizer.__dict__.get(_RECORD)
    weight = module._parameters.get("weight")
    state = _weight_state(weight)
    if state is None or not isinstance(record, _RoundRecord):
        return
    # A reset record (copied or unpickled model) adopts its tensor, which is already rounded.
    if (
        record.state is not None
        and record.state != state
        and not _same_rounded_values(record, weight, state)
    ):
        return
    try:
        if record.checksum is None or record.checksum[0] != state:
            record.checksum = (state, _checksum(weight))
        local_metadata[_META] = tuple(record.checksum[1]) + (_recipe(quantizer),)
    except Exception:
        pass


def _before_load(
    module,
    state_dict,
    prefix,
    local_metadata = None,
    *args,
):
    module.__dict__.pop(_SAME, None)
    quantizer = module._modules.get("weight_fake_quantizer")
    if quantizer is None or not quantizer.__dict__.get(_FLAG, False):
        return
    incoming = state_dict.get(prefix + "weight")
    weight = module._parameters.get("weight")
    if not isinstance(incoming, torch.Tensor) or not isinstance(weight, torch.Tensor):
        return  # no weight in this load (adapter only)
    marker = local_metadata.get(_META) if isinstance(local_metadata, dict) else None
    try:
        same = incoming.shape == weight.shape
        if same:
            # An incoming weight counts if checksum and recipe match and the cast is exact, or it equals the held weight.
            marked = isinstance(marker, (tuple, list)) and list(marker) == [
                *_checksum(incoming),
                _recipe(quantizer),
            ]
            converted = incoming.to(device = weight.device, dtype = weight.dtype)
            if marked and converted.dtype != incoming.dtype:
                marked = torch.equal(converted.to(incoming.dtype), incoming.to(converted.device))
            same = marked or torch.equal(converted, weight)
    except Exception:
        same = False
    module.__dict__[_SAME] = (bool(same), _weight_state(weight))


def _after_load(module, incompatible_keys):
    info = module.__dict__.pop(_SAME, None)
    quantizer = module._modules.get("weight_fake_quantizer")
    if info is None or quantizer is None or not quantizer.__dict__.get(_FLAG, False):
        return
    same, before = info
    weight = module._parameters.get("weight")
    state = _weight_state(weight)
    if state == before and not _unversioned_write(quantizer.__dict__.get(_RECORD), weight, state):
        return  # not written (for example a failed shape check)
    if same:
        # Rounded values are already on the grid; int8 / cactus fake quant is not idempotent.
        quantizer.__dict__[_RECORD] = _adopted_record(weight, state)
        return
    _unround(quantizer)
    # Same storage keeps the eligibility checks passed before; a new tensor waits for round_frozen_qat_weights.
    if (
        _enabled()
        and before is not None
        and type(weight) in _PLAIN_TENSOR_TYPES
        and not weight.requires_grad
        and weight.data_ptr() == before[0]
    ):
        _round_into(module, quantizer, weight)


def round_frozen_qat_weights(model):
    if not _enabled():
        return 0
    try:
        from ._utils import _is_lora_adapter_name
    except Exception:
        _is_lora_adapter_name = lambda fqn: any(p.startswith("lora_") for p in fqn.split("."))

    on_accelerator = any(p.device.type not in ("cpu", "meta") for p in model.parameters())
    # Residual-init resume rebases the base in place; DoRA reads W unquantized.
    residual = {
        f"{name}.base_layer" if name else "base_layer"
        for name, module in model.named_modules()
        if getattr(module, "_unsloth_initial_lora", None)
        or any((getattr(module, "use_dora", None) or {}).values())
    }
    candidates = []
    for name, module in model.named_modules():
        quantizer = module._modules.get("weight_fake_quantizer")
        if quantizer is None:
            continue
        if quantizer.__dict__.get(_FLAG, False):
            if not _rewritten(quantizer, module._parameters.get("weight")):
                continue
            _unround(quantizer)
        if not getattr(quantizer, "enabled", True):
            continue
        # Plain Linears convert from memory, where a rounded int8 / cactus weight would requantize differently.
        if _is_lora_adapter_name(name) or name.rsplit(".", 1)[-1] != "base_layer":
            continue
        if name in residual:
            _skip("residual_init")
            continue
        if module._modules.get("activation_fake_quantizer") is not None:
            _skip("activation_quantized")
            continue
        if not _weight_only_quantizer(quantizer):
            _skip("quantizer_type")
            continue
        weight = module._parameters.get("weight")
        if weight is None or "weight" in vars(module):
            _skip("no_plain_weight")
            continue
        if type(weight) not in _PLAIN_TENSOR_TYPES:
            _skip("tensor_subclass")
            continue
        if weight.requires_grad:
            _skip("trainable")
            continue
        if (
            weight.device.type == "meta"
            or (weight.device.type == "cpu" and on_accelerator)
            or weight.dim() != 2
        ):
            _skip("device")
            continue
        candidates.append((name, module, quantizer, weight))
    if not candidates:
        return 0

    shared = _shared_memory_keys(model)
    count = 0
    nbytes = 0
    for name, module, quantizer, weight in candidates:
        if (id(module), "weight") in shared:
            _skip("shared_memory")
            continue
        if not _round_into(module, quantizer, weight):
            continue
        count += 1
        nbytes += weight.numel() * weight.element_size()

    _STATS["rounded"] += count
    _STATS["bytes"] += nbytes
    if count:
        try:
            from ..precision import record
            record(model, "qat_round_inplace", count)
        except Exception:
            pass
        print(
            f"Unsloth: QAT rounded {count} frozen base weights onto the fake quantization grid once "
            f"({nbytes / 2**30:.2f} GB), so training stops fake quantizing them per forward and "
            f"vLLM rollouts read the same weights. {_ENV}=0 disables this."
        )
    return count
