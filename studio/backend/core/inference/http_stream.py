# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from core.inference.sse import SSE_LINE_END as SSE_LINE_END, SSELineDecoder


async def aiter_sse_lines(response):
    if not hasattr(response, "aiter_text"):
        lines = response.aiter_lines()
        try:
            async for line in lines:
                yield line
        finally:
            await lines.aclose()
        return
    decoder = SSELineDecoder()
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
    lines = aiter_sse_lines(response)
    try:
        async for line in lines:
            yield line
    finally:
        await response.aclose()
        await lines.aclose()
