# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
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


def _cancel(backend: Any, ticket: Any = None) -> None:
    # The ticket also reaches an event the render binds later, before the slot publishes it.
    if ticket is not None:
        ticket.stop()
    event = getattr(backend, "_active_generate_cancel", None)
    if event is not None:
        event.set()


def main() -> int:
    conn = _connect()
    # As main.py does in the parent: nothing here imports unsloth, and Windows has no bitsandbytes package.
    from utils.bnb_stand_in import install_bnb_stand_in
    from utils.subprocess_compat import survive_refused_windows_libraries

    survive_refused_windows_libraries()
    install_bnb_stand_in()
    from core.inference.diffusion import get_diffusion_backend
    from utils.windows_power import full_speed_without_window

    full_speed_without_window()
    backend = get_diffusion_backend()
    message = conn.recv()
    if not message or message[0] != "load":
        return 2
    load_account = message[2] if len(message) > 2 else None
    try:
        from utils.account_context import AccountContext, bind_account, reset_account
        from utils.hf_cache_settings import media_hub_cache

        load_token = bind_account(AccountContext(**load_account)) if load_account else None
        try:
            with media_hub_cache(message[3] if len(message) > 3 else None):
                backend.begin_load(**message[1])
        finally:
            if load_token is not None:
                reset_account(load_token)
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
        from core.inference.generation_ticket import GenerationTicket, generation_ticket

        box: dict[str, Any] = {}
        ticket = GenerationTicket()

        def _render(
            kwargs: dict[str, Any] = message[1],
            account: Any = message[2] if len(message) > 2 else None,
            cached_loras: bool = len(message) > 3 and message[3],
        ) -> None:
            from core.inference.diffusion_lora import cache_only_loras
            from utils.account_context import AccountContext, bind_account, reset_account

            token = bind_account(AccountContext(**account)) if account else None
            try:
                only_cached = cache_only_loras() if cached_loras else contextlib.nullcontext()
                with generation_ticket(ticket), only_cached:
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
                        _cancel(backend, ticket)
                        stop = stop or control[0] == "stop"
            except (EOFError, OSError):
                _cancel(backend, ticket)
                stop = True
        if "error" in box:
            exc = box["error"]
            # The base class names too: the parent re-raises a request error (any ValueError) as one.
            kinds = tuple(c.__name__ for c in type(exc).__mro__)
            conn.send(("err", type(exc).__name__, str(exc)[:4000], kinds))
        else:
            try:
                conn.send(("ok", box.get("result")))
            except Exception as exc:  # noqa: BLE001 -- an unpicklable field fails this request only
                conn.send(("err", type(exc).__name__, f"result not sendable: {exc}"[:4000]))
        if stop:
            return 0


if __name__ == "__main__":
    sys.exit(main())
