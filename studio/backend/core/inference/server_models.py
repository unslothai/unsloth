# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which models a connected server holds in memory, and its own calls to load and unload them."""

import asyncio
from typing import Any, Optional
from urllib.parse import quote

import httpx

from core.inference import external_provider

# Hosted providers have nothing to unload; only these can point at one of the four servers.
SERVER_MODEL_PROVIDERS = frozenset({"ollama", "llama_cpp", "custom"})
_STATE_TIMEOUT_S = 5.0
_UNLOAD_TIMEOUT_S = 60.0
# Ollama and LM Studio answer a load once the weights are in memory.
_LOAD_TIMEOUT_S = 600.0
_MAX_MODELS = 500
# Ollama and older llama-server builds answer an unload while the model is still stopping.
_UNLOADED_POLLS = 10
_UNLOADED_POLL_S = 0.5


class UnknownServerModel(ValueError):
    """The server does not list this model, or has no call for the action."""


def _rows(body: Any, field: str) -> Optional[list[dict]]:
    listed = body.get(field) if isinstance(body, dict) else None
    if not isinstance(listed, list):
        return None
    return [row for row in listed if isinstance(row, dict)]


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _state(server: str, can_load: bool, models: dict[str, str]) -> dict:
    rows = [{"id": model, "state": state} for model, state in models.items() if model]
    # The cap must never cut a loaded model off.
    rows.sort(key = lambda row: row["state"] in ("unloaded", "failed"))
    return {"server": server, "can_load": can_load, "models": rows[:_MAX_MODELS]}


def _llama_swap(body: Any) -> Optional[dict]:
    rows = _rows(body, "running")
    if rows is None:
        return None
    states = {"ready": "loaded", "starting": "loading", "stopping": "unloading"}
    models = {_text(r.get("model")): states.get(_text(r.get("state"))) for r in rows}
    return _state("llama_swap", False, {m: s for m, s in models.items() if s})


def _llama_router(body: Any) -> Optional[dict]:
    # A server with one model lists it without a status, and has no load or unload call.
    rows = [r for r in _rows(body, "data") or [] if isinstance(r.get("status"), dict)]
    if not rows:
        return None
    # A sleeping model still has its process. Unfinished downloads cannot be loaded.
    states = {
        "loaded": "loaded",
        "sleeping": "loaded",
        "loading": "loading",
        "unloaded": "unloaded",
    }
    models = {}
    for row in rows:
        status = row["status"]
        state = states.get(_text(status.get("value")))
        if state:
            failed = state == "unloaded" and status.get("failed") is True
            models[_text(row.get("id"))] = "failed" if failed else state
    return _state("llama_server", True, models)


def _lm_studio(body: Any) -> Optional[dict]:
    rows = _rows(body, "models")
    if rows is None or not all(isinstance(r.get("loaded_instances"), list) for r in rows):
        return None
    return _state(
        "lm_studio",
        True,
        {_text(r.get("key")): "loaded" if r["loaded_instances"] else "unloaded" for r in rows},
    )


def _ollama(running: Any, installed: Any) -> Optional[dict]:
    rows = _rows(running, "models")
    if rows is None:
        return None
    # An embedding model has no generate call to load it with.
    models = {
        _text(row.get("name")): "unloaded"
        for row in _rows(installed, "models") or []
        if not isinstance(row.get("capabilities"), list) or "completion" in row["capabilities"]
    }
    models.update({_text(row.get("name") or row.get("model")): "loaded" for row in rows})
    return _state("ollama", True, models)


class ServerModels:
    def __init__(self, client: external_provider.ExternalProviderClient):
        self._provider = client
        self._timed_out: Optional[httpx.TimeoutException] = None
        self._lm_studio_rows: list[dict] = []

    async def _send(
        self,
        method: str,
        path: str,
        timeout: float,
        body: Optional[dict] = None,
    ) -> httpx.Response:
        # The saved key goes to the saved address only, so a redirect is an error and is not followed.
        response = await external_provider._client().request(
            method,
            external_provider._native_server_path(self._provider.base_url, path),
            headers = self._provider._auth_headers(),
            timeout = httpx.Timeout(timeout, connect = _STATE_TIMEOUT_S),
            follow_redirects = False,
            **({} if body is None else {"json": body}),
        )
        response.raise_for_status()
        return response

    async def _read(self, path: str) -> Any:
        """The JSON answer, or None from a server without this endpoint."""
        try:
            return (await self._send("GET", path, _STATE_TIMEOUT_S)).json()
        except (httpx.HTTPStatusError, httpx.RemoteProtocolError, ValueError):
            return None
        except httpx.ReadTimeout as exc:
            # Some servers never answer a path they do not know.
            self._timed_out = exc
            return None

    async def state(self) -> dict:
        self._timed_out = None
        if self._provider.provider_type == "ollama":
            running, installed = await asyncio.gather(
                self._read("/api/ps"), self._read("/api/tags")
            )
            found = _ollama(running, installed)
        else:
            swap, models, lm_studio, running, installed = await asyncio.gather(
                *(
                    self._read(path)
                    for path in ("/running", "/models", "/api/v1/models", "/api/ps", "/api/tags")
                )
            )
            self._lm_studio_rows = _rows(lm_studio, "models") or []
            # llama-swap first: it can sit in front of the others.
            found = (
                _llama_swap(swap)
                or _llama_router(models)
                or _lm_studio(lm_studio)
                or _ollama(running, installed)
            )
        if found is None and self._timed_out is not None:
            raise self._timed_out
        return found or {"server": None, "can_load": False, "models": []}

    async def load(self, model: str) -> dict:
        state = await self._listing(model)
        if not state["can_load"]:
            raise UnknownServerModel(model)
        path = {
            "llama_server": "/models/load",
            "lm_studio": "/api/v1/models/load",
            "ollama": "/api/generate",
        }[state["server"]]
        await self._send("POST", path, _LOAD_TIMEOUT_S, {"model": model})
        return await self.state()

    async def unload(self, model: str) -> dict:
        server = (await self._listing(model))["server"]
        if server == "llama_swap":
            await self._send(
                "POST", f"/api/models/unload/{quote(model, safe = '/')}", _UNLOAD_TIMEOUT_S
            )
        elif server == "llama_server":
            await self._send("POST", "/models/unload?wait=1", _UNLOAD_TIMEOUT_S, {"model": model})
        elif server == "ollama":
            await self._send(
                "POST", "/api/generate", _UNLOAD_TIMEOUT_S, {"model": model, "keep_alive": 0}
            )
        else:
            instances = [
                _text(instance.get("id"))
                for row in self._lm_studio_rows
                if row.get("key") == model
                for instance in row.get("loaded_instances") or []
                if isinstance(instance, dict)
            ]
            for instance in filter(None, instances):
                await self._send(
                    "POST",
                    "/api/v1/models/unload",
                    _UNLOAD_TIMEOUT_S,
                    {"instance_id": instance},
                )

        for _ in range(_UNLOADED_POLLS):
            state = await self.state()
            row = next((row for row in state["models"] if row["id"] == model), None)
            if row is None or row["state"] != "loaded":
                return state
            await asyncio.sleep(_UNLOADED_POLL_S)
        row["state"] = "unloading"
        return state

    async def _listing(self, model: str) -> dict:
        state = await self.state()
        if model not in {row["id"] for row in state["models"]}:
            raise UnknownServerModel(model)
        return state
