# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux: embed from the checkpoint mapping, no table copy; UNSLOTH_DIFFUSION_TE_EMBED_HOST=0 disables."""

from __future__ import annotations

import os
import sys
from typing import Any, Optional

EMBED_HOST_ENV = "UNSLOTH_DIFFUSION_TE_EMBED_HOST"
ATTR = "_unsloth_te_embed_host"
TARGET_ATTR = "_unsloth_te_embed_target"
# Holds the compute dtype when only the gathered rows widen.
WIDEN_ATTR = "_unsloth_te_embed_widen"


def enabled() -> bool:
    return (os.environ.get(EMBED_HOST_ENV) or "").strip().lower() not in ("0", "false", "no", "off")


def merge_tied_token_tables(model: Any) -> int:
    """Shares T5/UMT5's duplicate embedding tables; call before hooks go on."""
    if not enabled():
        return 0
    try:
        import torch

        emb = model.get_input_embeddings()
        if type(emb) is not torch.nn.Embedding:
            return 0

        def plain(module: Any) -> bool:
            return not (
                "forward" in module.__dict__
                or module._forward_hooks
                or module._forward_pre_hooks
                or module._buffers
                or hasattr(module, "_diffusers_hook")
                or hasattr(module, "_hf_hook")
            )

        def lookup(module: Any) -> tuple:
            return (
                module.padding_idx,
                module.max_norm,
                module.norm_type,
                module.scale_grad_by_freq,
                module.sparse,
            )

        if not plain(emb):
            return 0
        twins = [
            (parent, name)
            for parent in model.modules()
            for name, child in parent._modules.items()
            if type(child) is torch.nn.Embedding
            and child is not emb
            and child.weight is emb.weight
            and plain(child)
            and lookup(child) == lookup(emb)
        ]
        for parent, name in twins:
            parent._modules[name] = emb
        return len(twins)
    except Exception:  # noqa: BLE001
        return 0


def file_mapped(tensor: Any) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        if tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.is_pinned():
            return False
        start = int(tensor.data_ptr())
        end = start + tensor.numel() * tensor.element_size()
        if end <= start:
            return False
        with open("/proc/self/maps", "r", encoding = "utf-8", errors = "replace") as fh:
            for line in fh:
                fields = line.split(None, 5)
                if len(fields) < 6:
                    continue
                lo, _, hi = fields[0].partition("-")
                if int(lo, 16) <= start and end <= int(hi, 16):
                    return fields[4] != "0" and fields[5].strip().startswith("/")
    except (OSError, ValueError, RuntimeError, AttributeError):
        return False
    return False


def is_host_embedding(module: Any) -> bool:
    return bool(getattr(module, "__dict__", {}).get(ATTR))


def plain_host_table(tensor: Any) -> bool:
    try:
        return (
            tensor.device.type == "cpu"
            and tensor.is_contiguous()
            and not tensor.is_pinned()
            and tensor.numel() > 0
        )
    except (RuntimeError, AttributeError):
        return False


def keep_on_host(model: Any, mapped_only: bool = True) -> int:
    """Callers that copy or move the encoder's host tensors must skip ``is_host_embedding`` modules."""
    if not enabled() or model is None:
        return 0
    try:
        import torch

        emb = model.get_input_embeddings()
        if not isinstance(emb, torch.nn.Embedding):
            return 0
        if is_host_embedding(emb):
            return int(emb.weight.numel() * emb.weight.element_size())
        weight = emb.weight
        if (
            type(weight) not in (torch.nn.Parameter, torch.Tensor)
            or type(weight.data) is not torch.Tensor
        ):
            return 0  # a quantized / wrapped table: not a plain file view
        if not (file_mapped(weight.data) if mapped_only else plain_host_table(weight.data)):
            return 0

        def before(module: Any, args: Any) -> Any:
            home = module.weight.device
            return tuple(a.to(home) if torch.is_tensor(a) and a.device != home else a for a in args)

        def after(module: Any, _args: Any, out: Any) -> Any:
            target = module.__dict__.get(TARGET_ATTR)
            return out if target is None or out.device == target else out.to(target)

        handles = [emb.register_forward_pre_hook(before), emb.register_forward_hook(after)]
        emb.__dict__[ATTR] = handles
        return int(weight.numel() * weight.element_size())
    except Exception:  # noqa: BLE001 - an optimisation: the encoder keeps its usual placement
        return 0


def widens_rows(module: Any) -> bool:
    return WIDEN_ATTR in getattr(module, "__dict__", {})


def widen_rows(emb: Any, compute_dtype: Any) -> bool:
    """Returns False when the caller must widen the table."""
    try:
        import torch
        import torch.nn.functional as F

        if compute_dtype is not torch.float32 or not isinstance(emb, torch.nn.Embedding):
            return False
        if widens_rows(emb):
            return emb.__dict__[WIDEN_ATTR] is compute_dtype
        weight = emb.weight
        if weight.dtype not in (torch.bfloat16, torch.float16) or emb.max_norm is not None:
            return False
        if "forward" in emb.__dict__ or emb._forward_hooks or emb._forward_pre_hooks:
            return False
        scaled = type(emb).forward is not torch.nn.Embedding.forward
        if scaled:
            scale = emb.__dict__.get("_buffers", {}).get("embed_scale")
            if not torch.is_tensor(scale) or scale.numel() != 1:
                return False

        def forward(input_ids: Any) -> Any:
            rows = F.embedding(
                input_ids,
                emb.weight,
                emb.padding_idx,
                None,
                emb.norm_type,
                emb.scale_grad_by_freq,
                emb.sparse,
            ).to(compute_dtype)
            return rows * emb.embed_scale.to(compute_dtype) if scaled else rows

        with torch.no_grad():
            ids = torch.arange(min(8, int(weight.shape[0])), device = weight.device)
            expected = torch.func.functional_call(
                emb, {"weight": weight[: ids.numel()].to(compute_dtype)}, (ids,)
            )
            got = forward(ids)
        if got.dtype != expected.dtype or not torch.equal(got, expected):
            return False
        emb.__dict__["forward"] = forward
        emb.__dict__[WIDEN_ATTR] = compute_dtype
        return True
    except Exception:  # noqa: BLE001
        return False


def unwiden_rows(emb: Any, dtype: Any) -> None:
    import torch

    emb.__dict__.pop("forward", None)
    emb.__dict__.pop(WIDEN_ATTR, None)
    with torch.no_grad():
        emb.weight.data = emb.weight.data.to(dtype)


def set_device(model: Any, device: Any) -> bool:
    """Call per encode; the device is never inferred, as layer streaming leaves layers on the host."""
    try:
        import torch

        emb = model.get_input_embeddings()
        if not is_host_embedding(emb):
            return False
        emb.__dict__[TARGET_ATTR] = torch.device(device)
        return True
    except Exception:  # noqa: BLE001
        return False


def release(model: Any) -> bool:
    try:
        emb = model.get_input_embeddings()
    except Exception:  # noqa: BLE001
        return False
    getattr(emb, "__dict__", {}).pop(TARGET_ATTR, None)
    handles = getattr(emb, "__dict__", {}).pop(ATTR, None)
    for handle in handles or ():
        handle.remove()
    return handles is not None
