# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import re

# SSE lines end only at CRLF, LF or CR; splitlines() also cuts at U+2028, U+2029 and U+0085.
SSE_LINE_END = re.compile(r"\r\n|\r|\n")


async def aiter_sse_lines(response):
    if not hasattr(response, "aiter_text"):
        lines = response.aiter_lines()
        try:
            async for line in lines:
                yield line
        finally:
            await lines.aclose()
        return
    pending = ""
    chunks = response.aiter_text()
    try:
        async for text in chunks:
            held_cr = pending.endswith("\r")
            pending += text
            if not held_cr and "\n" not in text and "\r" not in text:
                continue
            # A trailing CR may be half of a CRLF.
            cut = len(pending) - pending.endswith("\r")
            *lines, rest = SSE_LINE_END.split(pending[:cut])
            pending = rest + pending[cut:]
            for line in lines:
                yield line
    finally:
        await chunks.aclose()
    if pending:
        lines = SSE_LINE_END.split(pending)
        if lines[-1] == "":
            lines.pop()
        for line in lines:
            yield line


async def closing_response_lines(response):
    lines = aiter_sse_lines(response)
    try:
        async for line in lines:
            yield line
    finally:
        await response.aclose()
        await lines.aclose()
