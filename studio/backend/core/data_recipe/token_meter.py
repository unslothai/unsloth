# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Applies the token limit to a recipe's model calls, which leave from the job's own process."""

from __future__ import annotations

import functools

from auth.storage import API_KEY_PREFIX
from core.inference import usage_cap
from utils.account_context import arun_as, current_account, run_as


def install() -> None:
    from data_designer.engine.models.facade import ModelFacade

    account = current_account()  # The recipe engine's threads do not inherit it.
    complete, acomplete = ModelFacade.completion, ModelFacade.acompletion

    def is_studio(facade) -> bool:
        """Studio's own API charges its calls. Checking here too gives the reason the engine drops from its 429."""
        if not (facade.model_provider.api_key or "").startswith(API_KEY_PREFIX):
            return False
        usage_cap.check(usage_cap.LOCAL)
        return True

    def metered_call(facade, messages) -> usage_cap.ModelCall:
        source = usage_cap.source_of(facade.model_provider.endpoint)
        return usage_cap.ModelCall(source, {"messages": [m.to_dict() for m in messages]})

    def note(metered, response):
        metered.hear(response.message.content)
        metered.read({"usage": vars(response.usage) if response.usage else {}})
        return response

    @functools.wraps(complete)
    def completion(facade, messages, *args, **kwargs):
        def run():
            if is_studio(facade):
                return complete(facade, messages, *args, **kwargs)
            with metered_call(facade, messages) as metered:
                return note(metered, complete(facade, messages, *args, **kwargs))

        return run_as(account, run)

    @functools.wraps(acomplete)
    async def acompletion(facade, messages, *args, **kwargs):
        async def run():
            if is_studio(facade):
                return await acomplete(facade, messages, *args, **kwargs)
            async with metered_call(facade, messages) as metered:
                return note(metered, await acomplete(facade, messages, *args, **kwargs))

        return await arun_as(account, run())

    ModelFacade.completion, ModelFacade.acompletion = completion, acompletion
