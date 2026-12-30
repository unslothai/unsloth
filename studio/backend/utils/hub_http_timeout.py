# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 15.0
READ_TIMEOUT_S = 60.0


def _bound_read(request) -> None:
    timeout = request.extensions.get("timeout")
    if not isinstance(timeout, dict) or any(value is not None for value in timeout.values()):
        return
    # Uploads and commits keep no bound: the Hub may work on a large one for minutes.
    if request.method not in ("GET", "HEAD") and "/paths-info/" not in request.url.path:
        return
    request.extensions = {
        **request.extensions,
        "timeout": {
            "connect": CONNECT_TIMEOUT_S,
            "read": READ_TIMEOUT_S,
            "write": READ_TIMEOUT_S,
            "pool": READ_TIMEOUT_S,
        },
    }


def install() -> bool:
    try:
        from huggingface_hub import set_client_factory
        from huggingface_hub.utils._http import default_client_factory
    except ImportError:
        return False

    def bounded_client():
        client = default_client_factory()
        hooks = client.event_hooks
        client.event_hooks = {**hooks, "request": [*hooks.get("request", ()), _bound_read]}
        # Register replay at the same public creation point as our timeout.
        # Avoid importing inference modules during bootstrap or CLI-only use.
        import sys

        replay = sys.modules.get("core.inference.hub_replay")
        if replay is not None and hasattr(replay, "_replay_through"):
            replay._replay_through(client)
        return client

    set_client_factory(bounded_client)
    return True
