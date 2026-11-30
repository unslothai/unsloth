# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remote Unsloth instances used as Connections (unslothai/unsloth#20442).

A remote Studio already serves the native ``/v1`` surface with ``sk-unsloth-*`` keys, so
what makes it more than a generic llama.cpp shim is *knowing* it is Unsloth and knowing
which features that instance actually offers. This module is the single source of truth
for that handshake vocabulary: the server side (``routes/unsloth_instance.py``) advertises
from these names and the client side reads them back through the same helpers, so the two
cannot drift apart.

Every flag answers "does this instance expose it", never "is this model good at it";
model-level truth keeps living on the ``/v1/models`` row itself.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

# Provider type in PROVIDER_REGISTRY; the frontend surfaces it as "Remote Unsloth".
REMOTE_UNSLOTH_PROVIDER_TYPE = "unsloth_studio"

# Instance-level handshake route, mounted under /v1 and /api by main.py.
CAPABILITIES_ROUTE_PATH = "/capabilities"
CAPABILITIES_URL_PATH = "/v1/unsloth/capabilities"

# Bumped when a flag is added, renamed, or changes meaning. Readers accept any version
# they can parse and ignore the rest, so this is an advertisement, not a hard gate.
PROTOCOL_VERSION = 1

# Key on a /v1/models row carrying Unsloth-specific metadata.
MODEL_ROW_KEY = "unsloth"

# Stable, documented flag names. Order is the display order the Connections UI uses, so
# new flags go at the end and nothing here is ever reordered.
REMOTE_CAPABILITIES: tuple[str, ...] = (
    "tools",  # Studio's own tool loop runs on the remote host
    "mcp",  # MCP servers are configured on the remote instance
    "sandbox",  # python/terminal tools run OS-isolated there
    "rag",
    "deep_research",
    "compaction",
    "prompt_caching",
    "thinking_controls",
    "structured_output",
    "vision_input",
    "image_generation",
    "audio_speech",
    "audio_transcription",
    "embeddings",
)

REMOTE_CAPABILITY_LABELS: dict[str, str] = {
    "tools": "Studio tools",
    "mcp": "MCP servers",
    "sandbox": "Sandboxed code execution",
    "rag": "RAG",
    "deep_research": "Deep research",
    "compaction": "Auto-compaction",
    "prompt_caching": "Prompt caching",
    "thinking_controls": "Thinking controls",
    "structured_output": "Structured output",
    "vision_input": "Image input",
    "image_generation": "Image generation",
    "audio_speech": "Text to speech",
    "audio_transcription": "Transcription",
    "embeddings": "Embeddings",
}

# Endpoints a full-fidelity remote connection needs; reported back as availability bits.
PROBED_ENDPOINTS: tuple[str, ...] = (
    "/v1/models",
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
    "/props",
)

_ALL_FLAGS = frozenset(REMOTE_CAPABILITIES)


def normalize_capabilities(raw: Any) -> dict[str, bool]:
    """Coerce an advertised capability map into exactly the known flags as booleans.

    Unknown names are dropped here (and reported by :func:`normalize_handshake`), so a
    newer remote advertising flags this build has never seen cannot leak junk downstream.
    """
    source = raw if isinstance(raw, dict) else {}
    return {name: bool(source.get(name)) for name in REMOTE_CAPABILITIES}


def capability_names(flags: dict[str, bool]) -> list[str]:
    """Known-true flags in declaration order; the compact wire form for a model row."""
    normalized = normalize_capabilities(flags)
    return [name for name in REMOTE_CAPABILITIES if normalized[name]]


def normalize_endpoints(raw: Any) -> dict[str, bool]:
    source = raw if isinstance(raw, dict) else {}
    out: dict[str, bool] = {}
    for path in PROBED_ENDPOINTS:
        value = source.get(path)
        out[path] = True if value is None else bool(value)
    return out


def normalize_handshake(payload: Any) -> Optional[dict[str, Any]]:
    """Validate a handshake body into a stable shape; None when it is not one.

    Returning None (rather than raising) is what lets the caller fall back to plain
    OpenAI-compatible discovery against an older or non-Unsloth server.
    """
    if not isinstance(payload, dict):
        return None
    version = payload.get("protocol_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        return None
    # No object marker -> not our handshake, even if a gateway echoed something JSON-ish.
    marker = payload.get("object")
    if not isinstance(marker, str) or not marker.startswith("unsloth.instance"):
        return None
    capabilities = normalize_capabilities(payload.get("capabilities"))
    advertised = payload.get("capabilities")
    unknown: list[str] = []
    if isinstance(advertised, dict):
        unknown = sorted(k for k in advertised if isinstance(k, str) and k not in _ALL_FLAGS)
    instance_id = payload.get("instance_id")
    return {
        "object": marker,
        "protocol_version": version,
        "instance_id": instance_id.strip() if isinstance(instance_id, str) else "",
        "studio_version": (
            payload["studio_version"].strip()
            if isinstance(payload.get("studio_version"), str)
            else ""
        ),
        "capabilities": capabilities,
        "capability_names": capability_names(capabilities),
        "endpoints": normalize_endpoints(payload.get("endpoints")),
        "unknown_capabilities": unknown,
    }


def handshake_url(base_url: str) -> str:
    """Absolute handshake URL from a connection base URL (``.../v1`` or the host root)."""
    root = str(base_url or "").strip().rstrip("/")
    if root.lower().endswith("/v1"):
        root = root[: -len("/v1")]
    return root + CAPABILITIES_URL_PATH


def decorate_model_rows(
    rows: Iterable[Any],
    *,
    capabilities: dict[str, bool],
    instance_id: str = "",
) -> list[Any]:
    """Add the Unsloth metadata block to ``/v1/models`` rows so a peer can tell.

    Only ever called on this server's own catalog; a row that is not a dict passes
    through untouched rather than failing an otherwise healthy listing.
    """
    names = capability_names(capabilities)
    decorated: list[Any] = []
    for row in rows:
        if not isinstance(row, dict):
            decorated.append(row)
            continue
        block: dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "capabilities": names,
        }
        if instance_id:
            block["instance_id"] = instance_id
        out = dict(row)
        out[MODEL_ROW_KEY] = block
        decorated.append(out)
    return decorated


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if value > 0 else None


def remote_unsloth_model_capabilities(models: Iterable[Any]) -> list[dict[str, Any]]:
    """Map advertised model rows onto ProviderModelCapabilityInfo-shaped entries.

    Rows without the Unsloth block are skipped on purpose: a server that did not
    advertise must not be credited with capabilities it never claimed.
    """
    entries: list[dict[str, Any]] = []
    for row in models:
        if not isinstance(row, dict):
            continue
        block = row.get(MODEL_ROW_KEY)
        model_id = row.get("id")
        if not isinstance(block, dict) or not isinstance(model_id, str) or not model_id.strip():
            continue
        caps = block.get("capabilities")
        known = {c for c in (caps if isinstance(caps, list) else []) if isinstance(c, str)}
        entry: dict[str, Any] = {"id": model_id.strip()}
        modalities = row.get("input_modalities") or row.get("modalities_input")
        if isinstance(modalities, list):
            cleaned = [m for m in modalities if isinstance(m, str) and m.strip()]
            if cleaned:
                entry["input_modalities"] = cleaned
        tokens = _positive_int(row.get("max_output_tokens")) or _positive_int(
            row.get("context_window")
        )
        if tokens:
            entry["max_output_tokens"] = tokens
        entry["supported_parameters"] = sorted(known)
        entries.append(entry)
    return entries


# Why a probe did not produce a handshake. Kept distinct because the UI has to say different
# things: an older peer is fine to keep using, an offline one is not, and a key that does not
# work needs fixing before anything else does.
PROBE_ADVERTISED = "advertised"
PROBE_NO_HANDSHAKE = "no_handshake"
PROBE_UNAUTHORIZED = "unauthorized"
PROBE_UNREACHABLE = "unreachable"


async def probe_remote_instance_status(
    base_url: str,
    api_key: Optional[str] = None,
    *,
    timeout: float = 8.0,
    client: Any = None,
) -> tuple[str, Optional[dict[str, Any]]]:
    """``(status, handshake)`` from a peer; the status is why there is no handshake.

    ``base_url`` arrives already through ``validate_provider_base_url`` (SSRF/metadata
    guards), same as every other provider listing call. Nothing here raises: a missing route
    (pre-handshake build), an auth failure or a dead host all answer with a status, so the
    caller can still fall back to ``/v1/models`` discovery and simply advertise less.
    """
    url = handshake_url(base_url)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    owns_client = client is None
    try:
        http = client if client is not None else _new_async_client(timeout)
        try:
            response = await http.get(url, headers = headers)
        finally:
            # Only close what we opened; a caller's client stays usable for the listing too.
            if owns_client:
                aclose = getattr(http, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()
    except Exception as exc:  # noqa: BLE001 - any transport failure means "unknown"
        logger.debug("remote Unsloth handshake failed for %s: %s", url, exc)
        return PROBE_UNREACHABLE, None
    status_code = getattr(response, "status_code", 0)
    if status_code in (401, 403):
        return PROBE_UNAUTHORIZED, None
    if status_code != 200:
        return PROBE_NO_HANDSHAKE, None
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001 - a proxy's HTML page is not a handshake
        return PROBE_NO_HANDSHAKE, None
    handshake = normalize_handshake(payload)
    if handshake is None:
        return PROBE_NO_HANDSHAKE, None
    return PROBE_ADVERTISED, handshake


async def probe_remote_instance(
    base_url: str,
    api_key: Optional[str] = None,
    *,
    timeout: float = 8.0,
    client: Any = None,
) -> Optional[dict[str, Any]]:
    """Ask a remote instance what it is; None means "no usable handshake"."""
    _, handshake = await probe_remote_instance_status(
        base_url, api_key, timeout = timeout, client = client
    )
    return handshake


def _new_async_client(timeout: float):
    import httpx
    return httpx.AsyncClient(timeout = timeout, follow_redirects = False)
