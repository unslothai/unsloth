# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""HTTP stream cleanup shared by local and external OpenAI transports."""

from core.inference.sse import SSE_LINE_END as SSE_LINE_END, SSELineDecoder


async def aiter_sse_lines(response):
    if not hasattr(response, "aiter_text"):
        # Not an httpx response: its own lines are already whole.
        lines = response.aiter_lines()
        try:
            async for line in lines:
                yield line
        finally:
            await lines.aclose()
        return
    decoder = SSELineDecoder()
    # Closed here, not by the finalizer in another task (see routes.inference passthrough).
    chunks = response.aiter_text()
    try:
        async for text in chunks:
            for line in decoder.feed(text):
                yield line
    finally:
        await chunks.aclose()
    for line in decoder.flush():
        yield line


async def closing_response_lines(response):
    """Close the HTTP response before the line iterator, including cancellation."""
    lines = aiter_sse_lines(response)
    try:
        async for line in lines:
            yield line
    finally:
        await response.aclose()
        await lines.aclose()
