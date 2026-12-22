# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read a pre-quantized bitsandbytes 4-bit pipeline into host RAM when the card cannot hold all of it.

diffusers and transformers send a bnb checkpoint straight to ``cuda`` when no ``device_map`` is given, one component
after the other, before Studio's offload plan is applied. ``unsloth/Qwen-Image-2512-unsloth-bnb-4bit`` is 6.4 GiB of
text encoder plus 10.7 GiB of transformer, so a 12-16 GB card runs out of memory inside ``from_pretrained`` although
the plan offloads both.

Inside ``host_bnb_load`` the two 4-bit quantizers answer ``{"": "cpu"}`` instead. ``settle`` then moves each weight's
``quant_state`` (scales and lookup tables, about 3% of the weight) to the card, which is where the stock load leaves
it: group offload re-points ``.data`` only and never moves that state. Loads that fit the card are untouched, and so
are loads the free host RAM cannot hold: the card's clean out-of-memory error beats a killed process."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import os
import threading
from typing import Any, Iterator, Optional

BNB_HOST_LOAD_ENV = "UNSLOTH_DIFFUSION_BNB_HOST_LOAD"
# Room beside the weights while they load: CUDA context growth, allocator rounding and the loader's staging copies.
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
        """Move the 4-bit weights' quant states to the card; the packed codes stay on the host. Returns the count."""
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
    """Why the free host RAM (and Windows commit) cannot take ``weights_mib`` beside the usual reserve, or None."""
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
    """The plan offloads, the card's free memory is short of the pipeline's stored bytes and the free host RAM is not.
    False when unreadable."""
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
        free, _total = torch.cuda.mem_get_info(torch.device(device))
        # Blocks this process already holds idle serve the load too.
        idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if int(weights) + _LOAD_RESERVE_MIB <= (int(free) + max(0, int(idle))) >> 20:
            return False
        shortfall = _host_shortfall(int(weights))
        if shortfall is not None and logger is not None:
            logger.info("diffusion.bnb_host_load: stock load kept, %s", shortfall)
        return shortfall is None
    except Exception:  # noqa: BLE001 - unreadable: the stock load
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
        # diffusers refuses any "cpu" entry; the map is ours and the whole model goes there, still 4-bit.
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
        except Exception as exc:  # noqa: BLE001 - no such quantizer here: the stock load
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
    """Hand a Qwen-Image 4-bit denoiser its prompt embeddings in the dtype of its unquantized layers. Idempotent.

    An fp16-only card loads this family in float32. diffusers converts the denoiser's unquantized layers, but
    transformers keeps a pre-quantized encoder in the bf16 it was stored in, and the pipeline takes the latents' dtype
    from the embeddings, so the first render failed with "mat1 and mat2 must have the same dtype"."""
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
