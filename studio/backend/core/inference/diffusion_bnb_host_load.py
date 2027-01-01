# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read a pre-quantized bnb 4-bit pipeline into host RAM, not straight to cuda, when the card is too small and the host can take it."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import os
import threading
from typing import Any, Iterator, Optional

BNB_HOST_LOAD_ENV = "UNSLOTH_DIFFUSION_BNB_HOST_LOAD"
_LOAD_RESERVE_MIB = 1024
_HOST_MAP = {"": "cpu"}
_ACTIVE: contextvars.ContextVar[Optional["HostLoad"]] = contextvars.ContextVar(
    "unsloth_bnb_host_load", default = None
)
_PATCH_LOCK = threading.Lock()
_PATCHED = "_unsloth_bnb_host_load"


class HostLoad:
    """One armed load. ``components`` counts the 4-bit models sent to the host."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self.components = 0

    def settle(
        self,
        pipe: Any,
        logger: Any = None,
    ) -> int:
        """Move the 4-bit quant states to the card; group offload re-points ``.data`` only and never moves them."""
        if not self.components:
            return 0
        moved = 0
        for module in (getattr(pipe, "components", None) or {}).values():
            parameters = getattr(module, "parameters", None)
            if not callable(parameters):
                continue
            for param in parameters():
                state = getattr(param, "quant_state", None)
                if state is not None and callable(getattr(state, "to", None)):
                    state.to(self.device)
                    moved += 1
        if logger is not None:
            logger.info(
                "diffusion.bnb_host_load: %d bitsandbytes 4-bit component(s) read into host RAM (%d weights); "
                "the card cannot hold the whole pipeline and the plan offloads it",
                self.components,
                moved,
            )
        return moved


def _host_shortfall(weights_mib: int) -> Optional[str]:
    from .diffusion_small_host import host_commit_mib, host_ram_mib, host_reserve_mib

    total, available = host_ram_mib()
    if available is None:
        return "free host RAM is unreadable"
    commit = host_commit_mib()
    room = available if commit is None else min(available, commit)
    need = weights_mib + host_reserve_mib(total)
    return None if need <= room else f"it needs {need} MiB of free host RAM and {room} MiB is free"


def wanted(
    plan: Any,
    device: Any,
    logger: Any = None,
) -> bool:
    if (os.environ.get(BNB_HOST_LOAD_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        import torch

        if torch.device(device).type != "cuda":
            return False
        if getattr(plan, "offload_policy", "none") == "none":
            return False
        weights = (getattr(plan, "estimates", None) or {}).get("model_dense_mib")
        if weights is None:
            return False
        from .diffusion_memory import cuda_mem_get_info

        free, _total = cuda_mem_get_info(torch.device(device))
        # Blocks this process already holds idle serve the load too.
        idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if int(weights) + _LOAD_RESERVE_MIB <= (int(free) + max(0, int(idle))) >> 20:
            return False
        shortfall = _host_shortfall(int(weights))
        if shortfall is not None and logger is not None:
            logger.info("diffusion.bnb_host_load: stock load kept, %s", shortfall)
        return shortfall is None
    except Exception:  # noqa: BLE001
        return False


def _patch(cls: type) -> None:
    if cls.__dict__.get(_PATCHED):
        return
    update, validate = cls.update_device_map, cls.validate_environment

    def update_device_map(self: Any, device_map: Any) -> Any:
        active = _ACTIVE.get()
        if active is None or device_map is not None or not getattr(self, "pre_quantized", False):
            return update(self, device_map)
        active.components += 1
        return dict(_HOST_MAP)

    def validate_environment(self: Any, *args: Any, **kwargs: Any) -> Any:
        # diffusers refuses a "cpu" entry; validate the host map as None instead.
        if _ACTIVE.get() is not None and kwargs.get("device_map") == _HOST_MAP:
            kwargs["device_map"] = None
        return validate(self, *args, **kwargs)

    cls.update_device_map, cls.validate_environment = update_device_map, validate_environment
    setattr(cls, _PATCHED, True)


def _quantizers() -> list[type]:
    from diffusers.quantizers.bitsandbytes import BnB4BitDiffusersQuantizer
    from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    return [BnB4BitDiffusersQuantizer, Bnb4BitHfQuantizer]


@contextlib.contextmanager
def host_bnb_load(
    plan: Any,
    device: Any,
    logger: Any = None,
) -> Iterator[HostLoad]:
    """Arm the host read for this thread's ``from_pretrained`` calls; a no-op unless ``wanted``."""
    load = HostLoad(device)
    armed = wanted(plan, device, logger)
    if armed:
        try:
            with _PATCH_LOCK:
                for cls in _quantizers():
                    _patch(cls)
        except Exception as exc:  # noqa: BLE001
            armed = False
            if logger is not None:
                logger.debug("diffusion.bnb_host_load: not armed (%s)", exc)
    token = _ACTIVE.set(load if armed else None)
    try:
        yield load
    finally:
        _ACTIVE.reset(token)


_DTYPE_MARK = "_unsloth_bnb_prompt_dtype"


def match_prompt_dtype(pipe: Any, logger: Any = None) -> bool:
    """Give a 4-bit Qwen-Image denoiser float32 prompt embeddings, matching its float32 plain layers. Idempotent."""
    import torch

    original = getattr(pipe, "_get_qwen_prompt_embeds", None)
    denoiser, encoder = getattr(pipe, "transformer", None), getattr(pipe, "text_encoder", None)
    if not callable(original) or not callable(getattr(denoiser, "parameters", None)):
        return False
    if getattr(original, _DTYPE_MARK, False):
        return True
    params = list(denoiser.parameters())
    if not any(getattr(p, "quant_state", None) is not None for p in params):
        return False
    plain = {p.dtype for p in params if p.dtype.is_floating_point}
    if plain != {torch.float32} or getattr(encoder, "dtype", torch.float32) == torch.float32:
        return False

    @functools.wraps(original)
    def _get_qwen_prompt_embeds(*args: Any, **kwargs: Any) -> Any:
        embeds, *rest = original(*args, **kwargs)
        return (embeds.to(torch.float32), *rest)

    setattr(_get_qwen_prompt_embeds, _DTYPE_MARK, True)
    from .diffusion_prompt_cache import is_transparent_wrapper, mark_transparent_wrapper

    if is_transparent_wrapper(original) or (
        inspect.ismethod(original) and original.__self__ is pipe
    ):
        mark_transparent_wrapper(_get_qwen_prompt_embeds)
    pipe._get_qwen_prompt_embeds = _get_qwen_prompt_embeds
    if logger is not None:
        logger.info(
            "diffusion.bnb_host_load: prompt embeddings go to the 4-bit denoiser in float32"
        )
    return True
