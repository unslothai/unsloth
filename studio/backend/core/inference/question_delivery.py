# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Acknowledge question answers only after their inference request succeeds."""

import asyncio
import codecs
import json
from contextvars import ContextVar
from functools import wraps
from threading import Lock

_delivery = ContextVar("question_answer_delivery", default = None)


class _Delivery:
    def __init__(self):
        self.pending = {}
        self.lock = Lock()

    def stage(self, thread_id, versions):
        with self.lock:
            self.pending.setdefault(thread_id, {}).update((item[0], item) for item in versions)

    def commit(self):
        from .user_questions import mark_received_versions
        with self.lock:
            for thread_id, versions in self.pending.items():
                if versions:
                    mark_received_versions(thread_id, list(versions.values()))
            self.pending.clear()


def stage_received(thread_id, versions):
    delivery = _delivery.get()
    if delivery is not None and thread_id and versions:
        delivery.stage(thread_id, versions)


def preserve_question_answers(generate):
    """Cover validation, non-streaming responses, worker threads and streamed errors."""

    @wraps(generate)
    async def wrapped(*args, **kwargs):
        from starlette.responses import StreamingResponse

        delivery = _Delivery()
        token = _delivery.set(delivery)
        try:
            response = await generate(*args, **kwargs)
        finally:
            _delivery.reset(token)
        if isinstance(response, StreamingResponse):
            source = aiter(response.body_iterator)

            async def stream():
                failed = response.status_code >= 400
                finished = False
                buffered = ""
                decoder = codecs.getincrementaldecoder("utf-8")()
                try:
                    while True:
                        token = _delivery.set(delivery)
                        try:
                            chunk = await anext(source)
                        except StopAsyncIteration:
                            break
                        finally:
                            _delivery.reset(token)
                        if not delivery.pending:
                            yield chunk
                            continue
                        text = decoder.decode(chunk) if isinstance(chunk, bytes) else chunk
                        buffered = (buffered + text).replace("\r\n", "\n")
                        while "\n\n" in buffered:
                            frame, buffered = buffered.split("\n\n", 1)
                            data = "\n".join(
                                line[5:].lstrip()
                                for line in frame.splitlines()
                                if line.startswith("data:")
                            )
                            if data == "[DONE]":
                                finished = True
                                if not failed:
                                    await asyncio.to_thread(delivery.commit)
                                continue
                            try:
                                event = json.loads(data)
                            except (ValueError, TypeError):
                                continue
                            if not isinstance(event, dict):
                                continue
                            failed |= bool(event.get("error"))
                            choices = event.get("choices")
                            for choice in choices if isinstance(choices, list) else []:
                                if not isinstance(choice, dict):
                                    continue
                                reason = choice.get("finish_reason")
                                failed |= reason == "error"
                                finished |= reason is not None
                        yield chunk
                    if finished and not failed:
                        await asyncio.to_thread(delivery.commit)
                finally:
                    close = getattr(source, "aclose", None)
                    if close is not None:
                        await close()

            response.body_iterator = stream()
        else:
            body = getattr(response, "body", None)
            if body is not None:
                try:
                    body = json.loads(body)
                except (ValueError, TypeError):
                    body = None
            elif hasattr(response, "model_dump"):
                body = response.model_dump()
            else:
                body = response
            if (
                getattr(response, "status_code", 200) < 400
                and isinstance(body, dict)
                and body.get("choices")
                and not body.get("error")
                and not any(
                    isinstance(choice, dict) and choice.get("finish_reason") == "error"
                    for choice in body["choices"]
                )
            ):
                await asyncio.to_thread(delivery.commit)
        return response

    return wrapped
