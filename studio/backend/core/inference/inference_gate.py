# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import inspect
import weakref

import httpx


def holds_inference(fn):
    """The archive's gap worker stays paused while fn runs (generators: until exhausted or closed)."""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def coroutine(*args, **kwargs):
            import asyncio

            from core.rag.conversation_archive import _pause_prewarm, hold_inference

            release = hold_inference()
            try:
                await asyncio.to_thread(_pause_prewarm)
                return await fn(*args, **kwargs)
            finally:
                release()

        return coroutine

    if inspect.isgeneratorfunction(fn):

        @functools.wraps(fn)
        def generator(*args, **kwargs):
            from core.rag.conversation_archive import inference_running
            with inference_running():
                yield from fn(*args, **kwargs)

        return generator

    @functools.wraps(fn)
    def call(*args, **kwargs):
        from core.rag.conversation_archive import inference_running
        with inference_running():
            return fn(*args, **kwargs)

    return call


def pauses_background_embedding(fn):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        from core.rag.conversation_archive import _busy

        # Held so a stream ending during the start cannot restart the worker.
        with _busy(restart = False):
            return fn(*args, **kwargs)

    return call


def gated_async_client(*args, **kwargs):
    """Embedding stays paused until the client is aclosed or collected."""
    from core.rag.conversation_archive import hold_inference

    client = httpx.AsyncClient(*args, **kwargs)
    release = weakref.finalize(client, hold_inference())
    close = client.aclose
    send = getattr(client, "send", None)

    async def gated_send(*send_args, **send_kwargs):
        from core.rag.conversation_archive import _pause_prewarm, prewarm_running
        if prewarm_running():
            import asyncio
            await asyncio.to_thread(_pause_prewarm)
        return await send(*send_args, **send_kwargs)

    async def aclose():
        try:
            return await close()
        finally:
            release()

    client.aclose = aclose
    if inspect.iscoroutinefunction(send):
        client.send = gated_send
    return client
