# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rotate a hosted int8 denoiser that was published without ConvRot, while it loads.

Krea-2-Turbo's hosted int8 file holds plain codes. One channel of a Krea-2 activation is up to 71 times the row's RMS,
so the per-row int8 scale spends its range on that channel. ConvRot (``diffusion_convrot``) spreads it: the stored codes
are dequantised, rotated and quantised again, and the Linear rotates its input. That second rounding of the weights
costs far less than the input rounding it removes.

The prompt Linears keep their int8 weights and take their input unquantised. They run once per image.

On by itself on the RTX Spark / DGX Spark chip, where it also halves the time per picture. An RTX 3090 gets the same
accuracy but renders 3 to 4% slower and loads longer, so other NVIDIA cards keep the file as published unless
``UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED=1``. Never on ROCm (the file is not read), B200, MPS or CPU.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

ROTATE_HOSTED_ENV = "UNSLOTH_DIFFUSION_INT8_ROTATE_HOSTED"
# Compute capabilities that rotate by default: measured faster and closer to 16-bit (RTX Spark, sm_121).
_DEFAULT_CAPABILITIES = ((12, 1),)
# Float32 bytes of one slice of rows: the only extra card memory (about three slices live at once).
_SLICE_BYTES = 64 << 20
# Host RAM left free when the rotated codes replace a memory-mapped file.
_HOST_RESERVE_MIB = 4096


def rotate_hosted_enabled() -> bool:
    from .diffusion_transformer_quant import INT8_CONVROT_ENV
    off = ("0", "off", "false", "no")
    return not any(
        (os.environ.get(name) or "").strip().lower() in off
        for name in (ROTATE_HOSTED_ENV, INT8_CONVROT_ENV)
    )


def _on_by_default(capability: tuple) -> bool:
    forced = (os.environ.get(ROTATE_HOSTED_ENV) or "").strip().lower() in ("1", "on", "true", "yes")
    return forced or capability in _DEFAULT_CAPABILITIES


def _work_device(model: Any, device: Any) -> Optional[Any]:
    """The NVIDIA card the rotation runs on, else None (also where it is not on by default). ``model``: the transformer
    or its class name. Not below sm_80 (no fused rotation there), and B200 (sm_100) only for the models its fused
    rotation knows."""
    import torch

    from . import diffusion_int8_sm100 as sm100
    from .diffusion_transformer_quant import _hop_device
    from .rocm_bf16 import is_rocm_torch

    work = None if is_rocm_torch(torch) else _hop_device(device)
    if work is None:
        return None
    capability = tuple(torch.cuda.get_device_capability(work))
    if not _on_by_default(capability):
        return None
    if capability < (8, 0) or (sm100.arch_ok(capability) and not sm100.family_ok(model)):
        return None
    return work


def will_rotate(family: Any, device: Any) -> bool:
    """Whether a load of ``family``'s hosted int8 file rotates it here: its kernels are then built early."""
    return bool(
        getattr(getattr(family, "profile", None), "int8_rotate_hosted", ())
        and rotate_hosted_enabled()
        and _work_device(getattr(family, "transformer_class", None), device) is not None
    )


def _targets(transformer: Any, family: Optional[str]) -> tuple[list, list]:
    """``(rotated, weight-only)`` Linears of the family's hosted file as ``(fqn, module)``."""
    from torch import nn

    from .diffusion_convrot import DEFAULT_CONVROT_GROUPSIZE, is_rotated_linear
    from .diffusion_int8_fused import _plain_int8_weight
    from .family_profile import profile_table

    key = str(family or "").strip().lower()
    suffixes = profile_table("int8_rotate_hosted").get(key, ())
    prompt = profile_table("int8_hosted_weight_only").get(key, ())
    rotated: list = []
    weight_only: list = []
    for fqn, module in transformer.named_modules():
        if not isinstance(module, nn.Linear) or not _plain_int8_weight(module.weight):
            continue
        if any(fqn.startswith(p) for p in prompt):
            weight_only.append((fqn, module))
        elif (
            any(fqn.endswith("." + s) for s in suffixes)
            and module.in_features % DEFAULT_CONVROT_GROUPSIZE == 0
            and not is_rotated_linear(module)
        ):
            rotated.append((fqn, module))
    return rotated, weight_only


def _host_has_room(modules: list, *, copies: int) -> bool:
    """Codes kept in host RAM: rotated ones are private memory, the file's own pages were reclaimable."""
    from .diffusion_memory import _available_system_memory_mib

    need = sum(m.weight.qdata.numel() for _n, m in modules if m.weight.qdata.device.type == "cpu")
    if not need:
        return True
    free = _available_system_memory_mib()
    return free is not None and free >= copies * (need >> 20) + _HOST_RESERVE_MIB


def _rotate_weight_(weight: Any, group: int, work: Any) -> None:
    """Codes and scale of ``W @ blockdiag(H).T`` from the stored int8 rows, slice by slice in float32. Into new tensors
    (one weight of extra memory): a failure leaves this weight as published, and a host tensor can be the file itself."""
    import torch

    from .diffusion_convrot import quantize_convrot_int8_weight

    codes, scale = weight.qdata, weight.scale
    rows, cols = codes.shape
    out = torch.empty_like(codes)
    new_scale = torch.empty((rows, 1), dtype = torch.float32, device = codes.device)
    step = max(1, _SLICE_BYTES // (4 * cols))
    for a in range(0, rows, step):
        part = slice(a, min(a + step, rows))
        dense = codes[part].to(work).float().mul_(scale[part].to(work).float())
        q, s = quantize_convrot_int8_weight(dense, group)
        out[part].copy_(q)
        new_scale[part].copy_(s)
    weight.qdata, weight.scale = out, new_scale


def rotate_hosted_int8(
    transformer: Any,
    scheme: str,
    family: Optional[str],
    metadata: Any,
    *,
    device: Any,
    host_copy_follows: bool = False,
    logger: Any = None,
) -> int:
    """Rotated Linears of a plain hosted int8 build, 0 when it stays as published. Call after ``load_state_dict`` and
    before the small-M padding. Each layer is valid either way, so a failure part way keeps the rest as published."""
    import torch

    from .diffusion_convrot import (
        CONVROT_ATTR,
        CONVROT_KIND,
        DEFAULT_CONVROT_GROUPSIZE,
        _install_rotation,
        declares_rotation,
    )

    if scheme != "int8" or declares_rotation(metadata) or not rotate_hosted_enabled():
        return 0
    rotated, weight_only = _targets(transformer, family)
    if not rotated:
        return 0
    work = _work_device(transformer, device)
    if work is None:
        return 0
    if not _host_has_room(rotated, copies = 2 if host_copy_follows else 1):
        if logger is not None:
            logger.info(
                "diffusion.convrot: too little free RAM to rotate the hosted int8 weights of %s; they run as published",
                family,
            )
        return 0
    group = DEFAULT_CONVROT_GROUPSIZE
    t0 = time.perf_counter()
    done = 0
    with torch.no_grad():
        for fqn, module in rotated:
            try:
                _rotate_weight_(module.weight, group, work)
            except Exception as exc:  # noqa: BLE001 - out of memory: the file as published still renders
                if logger is not None:
                    logger.warning(
                        "diffusion.convrot: stopped rotating the hosted int8 weights of %s at %s (%d of %d done): %s",
                        family,
                        fqn,
                        done,
                        len(rotated),
                        exc,
                    )
                break
            _install_rotation(module, group)
            done += 1
        if not done:
            return 0
        for _fqn, module in weight_only:
            module.weight.act_quant_kwargs = None
    setattr(
        transformer,
        CONVROT_ATTR,
        {"kind": CONVROT_KIND, "group": group, "linears": done},
    )
    if logger is not None:
        logger.info(
            "diffusion.convrot: rotated %d hosted int8 linears of %s at group %d in %.1f s, %d prompt linears "
            "take unquantised inputs",
            done,
            family,
            group,
            time.perf_counter() - t0,
            len(weight_only),
        )
    return done
