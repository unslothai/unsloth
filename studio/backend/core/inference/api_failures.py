# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Saves API requests that fail before the API monitor sees them, so usage history can count them."""

from __future__ import annotations

import json
import logging
import time
import uuid

from storage.api_usage_db import ApiUsageReceipt, canonical_api_model, enqueue_api_usage
from utils.account_context import current_account, run_as


logger = logging.getLogger(__name__)

# Only the model name is read from a failed request, so a larger body is not kept.
MAX_BODY_BYTES = 1024 * 1024

_CALLER_KEY = "_unsloth_api_caller"
_MONITORED_KEY = "_unsloth_api_monitored"


def note_api_caller(scope, subject: str) -> None:
    """Call once an API key, or keyless access, is accepted and its account is bound."""
    if isinstance(scope, dict):
        scope[_CALLER_KEY] = (subject, current_account())


def note_monitored(scope) -> None:
    """The monitor saves its own receipt, so this request must not be counted twice."""
    if isinstance(scope, dict):
        scope[_MONITORED_KEY] = True


def record_unmonitored_failure(scope, body: bytes) -> None:
    caller = scope.get(_CALLER_KEY)
    if caller is None or scope.get(_MONITORED_KEY):
        return
    path = str(scope.get("path") or "")
    if path.endswith("count_tokens"):
        return
    try:
        model = json.loads(body).get("model")
    except (ValueError, AttributeError, RecursionError):
        model = None
    subject, account = caller
    try:
        run_as(
            account,
            enqueue_api_usage,
            ApiUsageReceipt(
                id = f"apierr_{uuid.uuid4().hex}",
                subject = subject,
                endpoint = path,
                model = canonical_api_model(model if isinstance(model, str) else None),
                status = "error",
                prompt_tokens = 0,
                completion_tokens = 0,
                total_tokens = 0,
                created_at = int(time.time() * 1000),
            ),
        )
    except Exception:  # noqa: BLE001 - usage accounting cannot break a response.
        logger.warning("api failure receipt was not queued", exc_info = True)
