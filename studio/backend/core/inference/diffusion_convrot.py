# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable, Optional

from .diffusion_load_stop import raise_if_load_stopped

# Unknown rotation kinds are refused so a future scheme is never misread as this one.
CONVROT_KIND = "convrot_hadamard_v1"
ROTATION_KEY = "activation_rotation"
ROTATION_GROUP_KEY = "activation_rotation_group"
ROTATION_FQNS_KEY = "activation_rotation_fqns"

# Largest power of 4 dividing every quantized H3 axis.
DEFAULT_CONVROT_GROUPSIZE = 256

CONVROT_ATTR = "_unsloth_activation_rotation"


def is_power_of_four(size: Any) -> bool:
    if not isinstance(size, int) or isinstance(size, bool):
        return False
    n = size
    if n < 4 or n & (n - 1):
        return False
    return (n.bit_length() - 1) % 2 == 0


# Must stay bit-identical to the kron(H4, ...) construction hosted checkpoints were rotated with.
_HADAMARD_CACHE: dict = {}


def _convrot_sign_bits(size: int) -> Any:
    """Bool ``[size, size]`` tensor, True where the unnormalized kron power of H4 is -1."""
    import torch

    idx = torch.arange(size, dtype = torch.int64)
    both = idx[:, None] ^ idx[None, :]
    threes = both & (both >> 1) & 0x5555555555555555
    parity = torch.zeros_like(threes)
    for _ in range((size.bit_length() - 1) // 2):
        parity ^= threes & 1
        threes = threes >> 2
    return parity.bool()


def build_convrot_hadamard(
    size: int,
    device: Any = "cpu",
    dtype: Any = None,
) -> Any:
    import torch

    if dtype is None:
        dtype = torch.float32
    key = (size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if not is_power_of_four(size):
        raise ValueError(f"ConvRot group size must be a power of 4, got {size}")
    scale = 2.0 ** -((size.bit_length() - 1) // 2)
    negative = _convrot_sign_bits(size).to(device)
    h = torch.full((size, size), scale, dtype = dtype, device = device)
    h = h.masked_fill(negative, -scale)
    _HADAMARD_CACHE[key] = h
    return h


def rotate_convrot_activation(x: Any, h: Any, group_size: int) -> Any:
    features = x.shape[-1]
    if features % group_size != 0:
        raise ValueError(f"features {features} not divisible by ConvRot group {group_size}")
    blocks = x.reshape(-1, features // group_size, group_size)
    return (blocks @ h.to(device = x.device, dtype = x.dtype)).reshape(x.shape)


def rotate_convrot_weight_(module: Any, group_size: int) -> None:
    """Float32: a bfloat16 dot product would spend the error rotation saves."""
    import torch

    weight = module.weight.data
    out_features, in_features = weight.shape
    if in_features % group_size:
        raise ValueError(
            f"in_features {in_features} is not divisible by the ConvRot group {group_size}"
        )
    h = build_convrot_hadamard(group_size, device = weight.device, dtype = torch.float32)
    blocks = weight.float().reshape(out_features, in_features // group_size, group_size)
    module.weight.data = (blocks @ h.T).reshape(out_features, in_features).to(weight.dtype)


def quantize_convrot_int8_weight(weight: Any, group_size: int) -> tuple[Any, Any]:
    """Must match comfy-kitchen quantize_int8_convrot_weight: float32 with TF32 off."""
    import torch

    out_features, in_features = weight.shape
    if in_features % group_size:
        raise ValueError(
            f"in_features {in_features} is not divisible by the ConvRot group {group_size}"
        )
    h = build_convrot_hadamard(group_size, device = weight.device, dtype = torch.float32)
    blocks = weight.float().reshape(out_features, in_features // group_size, group_size)
    matmul = torch.backends.cuda.matmul
    # torch >= 2.9: allow_tf32 raises once fp32_precision was set.
    if hasattr(matmul, "fp32_precision"):
        name, off = "fp32_precision", "ieee"
    else:
        name, off = "allow_tf32", False
    tf32 = getattr(matmul, name)
    setattr(matmul, name, off)
    try:
        rotated = (blocks @ h.T).reshape(out_features, in_features)
    finally:
        setattr(matmul, name, tf32)
    del blocks
    scale = (rotated.abs().amax(dim = -1, keepdim = True) / 127.0).clamp(min = 1e-30)
    codes = rotated.div_(scale).round_().clamp_(-128.0, 127.0).to(torch.int8)
    return codes, scale


@lru_cache(maxsize = None)
def convrot_linear_class() -> Any:
    """Cached: a fresh class per call makes torch.compile retrace every rotated block."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class ConvRotLinear(nn.Linear):
        convrot_groupsize: int = DEFAULT_CONVROT_GROUPSIZE

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            group = self.convrot_groupsize
            h = build_convrot_hadamard(group, device = x.device, dtype = x.dtype)
            return F.linear(rotate_convrot_activation(x, h, group), self.weight, self.bias)

        def extra_repr(self) -> str:  # pragma: no cover - debug aid
            return f"{super().extra_repr()}, convrot(group={self.convrot_groupsize})"

    return ConvRotLinear


def is_rotated_linear(module: Any) -> bool:
    return type(module).__name__ == "ConvRotLinear" and hasattr(module, "convrot_groupsize")


def _install_rotation(module: Any, group_size: int) -> None:
    module.convrot_groupsize = int(group_size)
    module.__class__ = convrot_linear_class()


def warm_rotation_cache(transformer: Any, device: Any, dtype: Any) -> int:
    """Dynamo guards on key absence, so a cold cache recompiles on call 2."""
    import torch

    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    groups = {int(m.convrot_groupsize) for m in transformer.modules() if is_rotated_linear(m)}
    for group in groups:
        build_convrot_hadamard(group, device = device, dtype = dtype)
    return len(groups)


def declares_rotation(metadata: Any) -> bool:
    return isinstance(metadata, dict) and metadata.get(ROTATION_KEY) not in (None, "")


def rotation_metadata_error(metadata: Any) -> Optional[str]:
    if not declares_rotation(metadata):
        return None
    kind = metadata.get(ROTATION_KEY)
    if kind != CONVROT_KIND:
        return f"unsupported activation rotation {kind!r} (this build implements {CONVROT_KIND!r})"
    group = metadata.get(ROTATION_GROUP_KEY)
    if not is_power_of_four(group):
        return (
            f"activation rotation group {group!r} is not a power of 4; the Hadamard is built as a "
            "kron power of H4"
        )
    fqns = metadata.get(ROTATION_FQNS_KEY)
    if not isinstance(fqns, (list, tuple)) or not fqns:
        # Empty list refused: it would load clean and render garbage.
        return f"activation rotation records no fqns ({ROTATION_FQNS_KEY} is {fqns!r})"
    if not all(isinstance(fqn, str) and fqn for fqn in fqns):
        return f"activation rotation {ROTATION_FQNS_KEY} has non-string entries"
    if len(set(fqns)) != len(fqns):
        return f"activation rotation {ROTATION_FQNS_KEY} has duplicates"
    return None


def rotation_metadata(group_size: int, fqns: Iterable[str]) -> dict:
    return {
        ROTATION_KEY: CONVROT_KIND,
        ROTATION_GROUP_KEY: int(group_size),
        ROTATION_FQNS_KEY: sorted(fqns),
    }


def rotatable_fqns(
    transformer: Any,
    filter_fn: Any,
    group_size: int = DEFAULT_CONVROT_GROUPSIZE,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from torch import nn

    rotatable: list[str] = []
    not_divisible: list[str] = []
    for fqn, module in transformer.named_modules():
        if not isinstance(module, nn.Linear) or not filter_fn(module, fqn):
            continue
        (rotatable if module.in_features % group_size == 0 else not_divisible).append(fqn)
    return tuple(rotatable), tuple(not_divisible)


def rotate_linears_(
    transformer: Any,
    fqns: Iterable[str],
    group_size: int = DEFAULT_CONVROT_GROUPSIZE,
) -> tuple[str, ...]:
    """Call before quantize_ on a dense model."""
    from torch import nn

    if not is_power_of_four(group_size):
        raise ValueError(f"ConvRot group size must be a power of 4, got {group_size!r}")
    modules = dict(transformer.named_modules())
    rotated: list[str] = []
    for fqn in fqns:
        raise_if_load_stopped()
        module = modules.get(fqn)
        if not isinstance(module, nn.Linear):
            raise ValueError(f"cannot rotate {fqn!r}: not an nn.Linear on this model")
        rotate_convrot_weight_(module, group_size)
        _install_rotation(module, group_size)
        rotated.append(fqn)
    return tuple(rotated)


def apply_activation_rotation(
    transformer: Any,
    metadata: Any,
    *,
    logger: Any = None,
) -> tuple[str, ...]:
    """Run after load_state_dict and before apply_small_m_padding."""
    if not declares_rotation(metadata):
        return ()
    problem = rotation_metadata_error(metadata)
    if problem:
        raise ValueError(problem)

    from torch import nn

    group_size = int(metadata[ROTATION_GROUP_KEY])
    fqns = list(metadata[ROTATION_FQNS_KEY])
    modules = dict(transformer.named_modules())
    missing = [fqn for fqn in fqns if fqn not in modules]
    if missing:
        raise ValueError(
            f"activation rotation names {len(missing)} fqn(s) this model does not have "
            f"(e.g. {missing[0]!r}); the checkpoint and this build disagree about the model"
        )
    for fqn in fqns:
        module = modules[fqn]
        if not isinstance(module, nn.Linear):
            raise ValueError(f"activation rotation target {fqn!r} is not an nn.Linear")
        if is_rotated_linear(module):
            raise ValueError(f"activation rotation target {fqn!r} is already rotated")
        if module.in_features % group_size:
            raise ValueError(
                f"activation rotation target {fqn!r} has in_features {module.in_features}, "
                f"which the recorded group {group_size} does not divide"
            )
    # validate every target before swapping ANY: a partial install still renders, just wrongly
    for fqn in fqns:
        _install_rotation(modules[fqn], group_size)
    try:
        setattr(
            transformer,
            CONVROT_ATTR,
            {"kind": CONVROT_KIND, "group": group_size, "linears": len(fqns)},
        )
    except Exception:  # noqa: BLE001 -- the marker is a diagnostic, never the mechanism
        pass
    if logger is not None:
        logger.info(
            "diffusion.convrot: installed %s on %d linears at group %d",
            CONVROT_KIND,
            len(fqns),
            group_size,
        )
    return tuple(fqns)
