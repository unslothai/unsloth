# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``GET /v1/unsloth/capabilities`` - let a peer Unsloth identify this instance.

Backing for unslothai/unsloth#20442: a remote Studio is already reachable (LAN listener,
Cloudflare HTTPS) and authenticatable (``sk-unsloth-*`` keys), but a client had nothing to
ask it "what are you, and what can you do?". Without that answer the caller can only treat
it as a generic OpenAI server.

Flag sources, so an advertisement is always traceable:

| Flag | Signal |
|---|---|
| tools | ``core.inference.studio_tool_loop`` present (the host runs its own tool loop) |
| mcp | ``storage.mcp_servers_db`` present; live row count goes in ``details`` |
| sandbox | live cached OS-isolation probe for python + terminal |
| rag / deep_research | ``core.rag`` / ``core.research`` present |
| compaction | ``core.inference.compaction_transcript`` present |
| prompt_caching | ``core.inference.chat_swap_kv`` present (KV reuse across turns) |
| thinking_controls / structured_output | fields on ``ChatCompletionRequest`` |
| vision_input | ``core.inference.chat_media_swap`` present (image parts are accepted) |
| image_generation | ``core.inference.generate_image_tool`` present |
| audio_speech / audio_transcription / embeddings | the matching route is mounted |

A probe that raises reports False plus a note in ``probe_errors`` and must never fail the
request - same rule as ``/api/health``, because a half-answered capability list is still
worth more than no capability list.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import threading
import time
from typing import Any, Iterable, Optional

from fastapi import APIRouter, Depends, Request

from auth.authentication import get_current_subject

from core.inference.remote_unsloth import (
    CAPABILITIES_ROUTE_PATH,
    PROBED_ENDPOINTS,
    PROTOCOL_VERSION,
    capability_names,
    decorate_model_rows,
    normalize_capabilities,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _module_present(dotted: str) -> bool:
    """Importability without importing: find_spec never runs the module body."""
    return importlib.util.find_spec(dotted) is not None


def _request_has_field(model_ref: tuple[str, str], field: str) -> bool:
    """Whether a request model declares *field* - guarded, so an optional dep says no."""
    module_name, class_name = model_ref
    module = __import__(module_name, fromlist = [class_name])
    return field in getattr(getattr(module, class_name), "model_fields", {})


def _sandbox_verdict() -> dict[str, Any]:
    """Cached isolation verdict; ``unknown`` counts as not-sandboxed, never as a guess."""
    from routes.sandbox_capability import _capability

    capability = _capability()
    isolated = bool(capability.get("python_os_isolated")) and bool(
        capability.get("terminal_os_isolated")
    )
    return {"isolated": isolated, "backend": str(capability.get("backend") or "")}


def advertised_endpoints(route_paths: Iterable[str]) -> dict[str, bool]:
    """Which native endpoints this app actually mounted, read off its own routes."""
    present = {str(p) for p in route_paths}
    return {path: path in present for path in PROBED_ENDPOINTS}


def instance_capability_flags(
    *, probe_live: bool = True
) -> tuple[dict[str, bool], dict[str, str], dict[str, Any]]:
    """(flags, probe_errors, details). Each flag is independent and individually guarded."""
    errors: dict[str, str] = {}
    details: dict[str, Any] = {}

    def _probe(name: str, fn):
        """Runs *fn* and hands back its value; on failure records why and returns False."""
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - a failed probe must not fail the request
            errors[name] = f"{type(exc).__name__}: {exc}"[:200]
            logger.debug("capability probe %s failed: %s", name, exc)
            return False

    probed = {
        "tools": _probe("tools", lambda: _module_present("core.inference.studio_tool_loop")),
        "mcp": _probe("mcp", lambda: _module_present("storage.mcp_servers_db")),
        "rag": _probe("rag", lambda: _module_present("core.rag")),
        "deep_research": _probe("deep_research", lambda: _module_present("core.research")),
        "compaction": _probe(
            "compaction", lambda: _module_present("core.inference.compaction_transcript")
        ),
        "prompt_caching": _probe(
            "prompt_caching", lambda: _module_present("core.inference.chat_swap_kv")
        ),
        "vision_input": _probe(
            "vision_input", lambda: _module_present("core.inference.chat_media_swap")
        ),
        "image_generation": _probe(
            "image_generation", lambda: _module_present("core.inference.generate_image_tool")
        ),
        "thinking_controls": _probe(
            "thinking_controls",
            lambda: _request_has_field(
                ("models.inference", "ChatCompletionRequest"), "enable_thinking"
            ),
        ),
        "structured_output": _probe(
            "structured_output",
            lambda: _request_has_field(
                ("models.inference", "ChatCompletionRequest"), "response_format"
            ),
        ),
    }
    flags = {name: bool(value) for name, value in probed.items()}

    if probe_live:
        verdict = _probe("sandbox", _sandbox_verdict)
        if isinstance(verdict, dict):
            flags["sandbox"] = bool(verdict.get("isolated"))
            details["sandbox_backend"] = verdict.get("backend", "")
        else:
            flags["sandbox"] = False
        try:
            from storage import mcp_servers_db
            rows = mcp_servers_db.list_servers()
            details["mcp_server_count"] = len(rows) if isinstance(rows, list) else 0
        except Exception as exc:  # noqa: BLE001 - detail only
            errors.setdefault("mcp_server_count", f"{type(exc).__name__}: {exc}"[:200])

    details["platform"] = sys.platform
    return normalize_capabilities(flags), errors, details


def build_handshake(
    *,
    route_paths: Iterable[str] = (),
    studio_version: str = "",
    instance_id: str = "",
    probe_live: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """The response body; deterministic given its inputs so tests need no running server.

    ``probe_live=False`` skips the live sandbox/MCP reads for callers that only want the
    build-level surface (and for tests); ``force=True`` ignores the memo.
    """
    if probe_live:
        flags, errors, details = capability_state(force = force)
    else:
        flags, errors, details = instance_capability_flags(probe_live = False)
    body: dict[str, Any] = {
        "object": "unsloth.instance.capabilities",
        "protocol_version": PROTOCOL_VERSION,
        "instance_id": instance_id,
        "studio_version": studio_version,
        "auth": {
            "schemes": ["bearer", "x-api-key"],
            "api_key_prefix": _api_key_prefix(),
        },
        "endpoints": advertised_endpoints(route_paths),
        "capabilities": flags,
        "capability_names": capability_names(flags),
        "details": details,
    }
    if errors:
        body["probe_errors"] = errors
    return body


_FLAGS_TTL_S = 60.0
_flags_lock = threading.Lock()
_flags_cache: Optional[tuple[float, dict[str, bool], dict[str, str], dict[str, Any]]] = None


def capability_state(*, ttl: float = _FLAGS_TTL_S, force: bool = False):
    """(flags, probe_errors, details), memoised.

    ``/v1/models`` runs on every picker open, so it must not re-probe each time; the same
    memo keeps the model rows and the handshake route reporting one consistent verdict.
    """
    global _flags_cache
    now = time.monotonic()
    with _flags_lock:
        cached = _flags_cache
        if cached is not None and not force and (now - cached[0]) < ttl:
            return cached[1], cached[2], cached[3]
        state = instance_capability_flags(probe_live = True)
        _flags_cache = (now, *state)
        return state


def model_row_metadata() -> dict[str, Any]:
    """The ``unsloth`` block for this server's own ``/v1/models`` rows."""
    flags, _, _ = capability_state()
    block: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "capabilities": capability_names(flags),
    }
    instance_id = _instance_id()
    if instance_id:
        block["instance_id"] = instance_id
    return block


def decorate_catalog_rows(rows: Iterable[Any]) -> list[Any]:
    """Stamp this server's own ``/v1/models`` rows with the Unsloth metadata block."""
    flags, _, _ = capability_state()
    return decorate_model_rows(rows, capabilities = flags, instance_id = _instance_id())


def _api_key_prefix() -> str:
    try:
        from auth.storage import API_KEY_PREFIX
        return API_KEY_PREFIX
    except Exception:  # noqa: BLE001 - the prefix is a hint, never a gate
        return "sk-unsloth-"


@router.get(CAPABILITIES_ROUTE_PATH)
@router.get("")
async def read_instance_capabilities(
    request: Request, current_subject: str = Depends(get_current_subject)
):
    """Advertise this instance's identity and feature surface to a peer Unsloth."""
    from main import STUDIO_VERSION  # noqa: PLC0415 - keeps this module importable standalone
    return build_handshake(
        route_paths = [getattr(route, "path", "") for route in request.app.routes],
        studio_version = str(STUDIO_VERSION),
        instance_id = _instance_id(),
    )


_INSTALL_ID_DIGITS = frozenset("0123456789abcdef")


def _instance_id() -> str:
    """Opaque per-install id from the installer token, matching /api/health's studio_root_id.

    Empty is normal for source checkouts that never ran an installer; the field is a
    discriminator, never a credential.
    """
    try:
        from utils.paths import studio_root
        token = (studio_root() / "share" / "studio_install_id").read_text(encoding = "utf-8").strip()
    except Exception:  # noqa: BLE001 - no installer token is the common case
        return ""
    lower = token.lower()
    return token if len(token) == 64 and all(c in _INSTALL_ID_DIGITS for c in lower) else ""
