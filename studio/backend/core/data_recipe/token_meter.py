# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Applies the token limit inside a recipe's own process."""

from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional

from auth.storage import validate_api_key_account
from core.inference import usage_cap
from utils.account_context import arun_as, current_account, run_as

_refusal: Optional[str] = None
_inside = ContextVar("recipe_model_call", default = False)


def refusal() -> Optional[str]:
    return _refusal


@functools.lru_cache
def _is_our_key(key: str) -> bool:
    return validate_api_key_account(key, touch = False) is not None


@contextmanager
def _metered(facade, messages):
    global _refusal
    if _inside.get() or not usage_cap.enabled():
        yield None
        return
    provider = facade.model_provider
    # Studio's own API charges its calls.
    ours = _is_our_key(provider.api_key or "")
    source = None if ours else usage_cap.source_of(provider.endpoint)
    token = _inside.set(True)
    try:
        if ours:
            usage_cap.check(usage_cap.EVERYTHING)
            yield None
        else:
            payload = {"messages": [message.to_dict() for message in messages]}
            with usage_cap.ModelCall(source, payload) as call:
                yield call
    except Exception:
        _refusal = usage_cap.refusal(source) or _refusal
        raise
    finally:
        _inside.reset(token)


def _note(call, response):
    if call is not None:
        call.hear(response.message.content)
        call.read({"usage": vars(response.usage) if response.usage else {}})
    return response


def install() -> None:
    from data_designer.engine.models.facade import ModelFacade

    if getattr(ModelFacade, "_studio_metered", False):
        return
    account = current_account()  # The recipe engine's threads do not inherit it.
    complete, acomplete = ModelFacade.completion, ModelFacade.acompletion

    @functools.wraps(complete)
    def completion(facade, messages, *args, **kwargs):
        def run():
            with _metered(facade, messages) as call:
                return _note(call, complete(facade, messages, *args, **kwargs))

        return run_as(account, run)

    @functools.wraps(acomplete)
    async def acompletion(facade, messages, *args, **kwargs):
        async def run():
            with _metered(facade, messages) as call:
                return _note(call, await acomplete(facade, messages, *args, **kwargs))

        return await arun_as(account, run())

    ModelFacade.completion, ModelFacade.acompletion = completion, acompletion
    ModelFacade._studio_metered = True
