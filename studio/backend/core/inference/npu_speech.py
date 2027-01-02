# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Speech requests to the FastFlowLM server that the NPU chat model shares."""

from __future__ import annotations

import http.client
import json
import threading
from typing import Mapping, NamedTuple, Optional

from core.inference import npu_backend
from core.inference.npu_backend import NpuBusy, NpuError
from core.inference.stt_sidecar import _close_connection_on_cancel

_TIMEOUT_SECONDS = 600.0
_running: set[tuple[str, threading.Event]] = set()


class SpeechCancelled(NpuError):
    pass


class SpeechRefused(NpuError):
    """FastFlowLM's own 4xx message."""


class SpeechReply(NamedTuple):
    content: bytes
    headers: Mapping[str, str]


def cancel_running(role: str) -> None:
    for running_role, event in list(_running):
        if running_role == role:
            event.set()


def post(
    role: str,
    path: str,
    body: bytes,
    content_type: str,
    cancel_event: Optional[threading.Event] = None,
) -> SpeechReply:
    """Cancelling closes the connection: the NPU runs one request at a time, so chat waits behind this one."""
    npu = npu_backend.get_npu_backend()
    port, api_key, _tag = npu.speech_endpoint(role)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout = _TIMEOUT_SECONDS)
    done = threading.Event()
    cancel_event = cancel_event or threading.Event()
    cancelled = cancel_event.is_set
    _running.add((role, cancel_event))
    threading.Thread(
        target = _close_connection_on_cancel, args = (connection, cancel_event, done), daemon = True
    ).start()
    try:
        connection.request(
            "POST",
            path,
            body = body,
            headers = {"Content-Type": content_type, "Authorization": f"Bearer {api_key}"},
        )
        response = connection.getresponse()
        status, raw, headers = response.status, response.read(), response.headers
    except (OSError, http.client.HTTPException) as exc:
        if cancelled():
            raise SpeechCancelled("Cancelled.") from exc
        npu.forget_speech()
        raise NpuBusy("The NPU runtime stopped answering. Try again.") from exc
    finally:
        _running.discard((role, cancel_event))
        done.set()
        connection.close()
    if cancelled():
        raise SpeechCancelled("Cancelled.")
    if status == 200:
        return SpeechReply(raw, headers)
    if status in (502, 503):
        # flm serve died: forget its models, so the next request starts it again.
        npu.forget_speech()
        raise NpuBusy("The NPU speech model stopped. Try again.")
    try:
        message = json.loads(raw)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = None
    if 400 <= status < 500:
        raise SpeechRefused(message or "FastFlowLM refused this request.")
    raise NpuError(message or f"FastFlowLM returned HTTP {status}.")
