# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
from typing import Any, Iterable

HOLD_MARGIN_BYTES = 2 * 2**30


def module_bytes(module: Any) -> int:
    from .diffusion_memory import CARD_BYTES_ATTR
    try:
        return sum(
            getattr(p, CARD_BYTES_ATTR, 0) or p.numel() * p.element_size()
            for p in module.parameters()
        )
    except Exception:  # noqa: BLE001 -- not a module (tests / absent component)
        return 0


def _denoisers(pipe: Any) -> list:
    try:
        from .diffusion_cuda_graph import _denoiser_modules
        return list(_denoiser_modules(pipe))
    except Exception:  # noqa: BLE001 -- no denoiser found: nothing to hold
        return []


def companions_fit_beside_denoiser(pipe: Any, companions: Iterable[Any]) -> bool:
    try:
        import torch

        dits = _denoisers(pipe)
        param = next(dits[0].parameters()) if dits else None
        if param is None or param.device.type != "cuda":
            return False
        from .diffusion_memory import (
            _user_budget_reserve_mib,
            cuda_mem_get_info,
            cuda_reusable_cache_bytes,
        )

        free, total = cuda_mem_get_info(param.device)

        idle = cuda_reusable_cache_bytes(param.device)

        reserve = _user_budget_reserve_mib(int(total) >> 20) << 20
    except Exception:  # noqa: BLE001 -- no CUDA / no denoiser: keep the stock offload
        return False
    need = sum(module_bytes(m) for m in companions if m is not None) + HOLD_MARGIN_BYTES
    return free + max(0, idle) - reserve >= need


@contextlib.contextmanager
def hold_denoiser_between_calls(
    pipe: Any,
    runner: Any,
    companions: Iterable[Any] = (),
):
    """pipe owns the offload hooks; a derived runner has none, so it never offloads at its end."""
    companions = tuple(companions)
    if not getattr(pipe, "_all_hooks", None):
        yield
        return
    if runner is not pipe:
        try:
            yield
        finally:
            if not companions_fit_beside_denoiser(pipe, companions):
                pipe.maybe_free_model_hooks()
        return
    original = pipe.maybe_free_model_hooks
    had_own = "maybe_free_model_hooks" in getattr(pipe, "__dict__", {})

    def at_call_end() -> None:
        if not companions_fit_beside_denoiser(pipe, companions):
            original()
            return
        for component in getattr(pipe, "components", {}).values():
            if hasattr(component, "_reset_stateful_cache"):
                component._reset_stateful_cache()

    pipe.maybe_free_model_hooks = at_call_end
    try:
        yield
    finally:
        if had_own:
            pipe.maybe_free_model_hooks = original
        else:
            del pipe.maybe_free_model_hooks


ENCODE_ONCE_MEMO_ATTR = "_unsloth_encode_once_memo"


@contextlib.contextmanager
def encode_once(runner: Any):
    encode = getattr(runner, "encode_prompt", None)
    if not callable(encode):
        yield
        return
    had_own = "encode_prompt" in getattr(runner, "__dict__", {})
    memo: dict[str, Any] = {}

    def encode_prompt(*args: Any, **kwargs: Any) -> Any:
        import torch

        if args or any(isinstance(v, torch.Tensor) for v in kwargs.values()):
            return encode(*args, **kwargs)
        key = repr(sorted((k, repr(v)) for k, v in kwargs.items()))
        if key in memo:
            return memo[key]
        out = encode(**kwargs)
        if isinstance(out, tuple):
            # A device copy: the first call may edit its own tensors in place.
            memo[key] = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in out)
        return out

    runner.encode_prompt = encode_prompt
    # Read by LTX-2.5's connector reuse, which releases the memo's prompt rows.
    exposed = getattr(runner, "__dict__", None)
    if isinstance(exposed, dict):
        exposed[ENCODE_ONCE_MEMO_ATTR] = memo
    try:
        yield
    finally:
        memo.clear()
        if isinstance(exposed, dict) and exposed.get(ENCODE_ONCE_MEMO_ATTR) is memo:
            del exposed[ENCODE_ONCE_MEMO_ATTR]
        if had_own:
            runner.encode_prompt = encode
        else:
            try:
                del runner.encode_prompt
            except AttributeError:
                pass
