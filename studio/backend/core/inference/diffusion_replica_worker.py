# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Child process of diffusion_card_replicas: one one-card image backend (the card is its only visible device) that
loads the parent's model and renders the requests the parent sends, one at a time. Started by the parent only."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any


def _connect() -> Any:
    from multiprocessing.connection import Client

    host, _, port = (os.environ.get("UNSLOTH_IMAGE_REPLICA_ADDRESS") or "").rpartition(":")
    key = bytes.fromhex(os.environ.get("UNSLOTH_IMAGE_REPLICA_KEY") or "")
    # The key is only for this connection; nothing the backend starts inherits it.
    os.environ.pop("UNSLOTH_IMAGE_REPLICA_KEY", None)
    return Client((host, int(port)), authkey = key)


def _wait_loaded(backend: Any) -> dict[str, Any]:
    while True:
        loading = getattr(backend, "_loading", None)
        if loading is not None and getattr(loading, "error", None):
            raise RuntimeError(str(loading.error))
        if loading is None:
            if getattr(backend, "_state", None) is None:
                raise RuntimeError("the load ended without a pipeline")
            status = backend.status()
            return {
                "repo_id": status.get("repo_id"),
                "family": status.get("family"),
                "memory_mode": status.get("memory_mode"),
                "offload_policy": status.get("offload_policy"),
                "transformer_quant": status.get("transformer_quant"),
                "pid": os.getpid(),
            }
        time.sleep(0.2)


def _cancel(backend: Any) -> None:
    event = getattr(backend, "_active_generate_cancel", None)
    if event is not None:
        event.set()


def main() -> int:
    conn = _connect()
    from core.inference.diffusion import get_diffusion_backend

    backend = get_diffusion_backend()
    message = conn.recv()
    if not message or message[0] != "load":
        return 2
    try:
        backend.begin_load(**message[1])
        conn.send(("loaded", _wait_loaded(backend)))
    except BaseException as exc:  # noqa: BLE001 -- reported to the parent, which keeps serving on its own card
        conn.send(("load_failed", f"{type(exc).__name__}: {exc}"))
        return 1
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return 0
        kind = message[0] if message else None
        if kind == "stop":
            _cancel(backend)
            return 0
        if kind != "generate":
            continue
        box: dict[str, Any] = {}

        def _render(
            kwargs: dict[str, Any] = message[1],
            account: Any = message[2] if len(message) > 2 else None,
        ) -> None:
            from utils.account_context import AccountContext, bind_account, reset_account
            token = bind_account(AccountContext(**account)) if account else None
            try:
                box["result"] = backend.generate(**kwargs)
            except BaseException as exc:  # noqa: BLE001 -- sent to the parent
                box["error"] = exc
            finally:
                if token is not None:
                    reset_account(token)

        worker = threading.Thread(target = _render, name = "image-replica-render", daemon = True)
        worker.start()
        stop = False
        while worker.is_alive():
            worker.join(0.05)
            try:
                if conn.poll(0):
                    control = conn.recv()
                    if control and control[0] in ("cancel", "stop"):
                        _cancel(backend)
                        stop = stop or control[0] == "stop"
            except (EOFError, OSError):
                _cancel(backend)
                stop = True
        if "error" in box:
            exc = box["error"]
            conn.send(("err", type(exc).__name__, str(exc)[:4000]))
        else:
            try:
                conn.send(("ok", box.get("result")))
            except Exception as exc:  # noqa: BLE001 -- an unpicklable field fails this request only
                conn.send(("err", type(exc).__name__, f"result not sendable: {exc}"[:4000]))
        if stop:
            return 0


if __name__ == "__main__":
    sys.exit(main())
