# SPDX-License-Identifier: MIT-0

"""Build mesh node descriptors without owning or managing external servers."""

from __future__ import annotations

import platform
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

MESH_PROTOCOL_VERSION = 1

# These provider types describe servers the user operates. Hosted cloud providers
# are connections too, but they are not machines in the user's mesh.
EXTERNAL_PROVIDER_TYPES = frozenset(
    {"custom", "llama_cpp", "ollama", "sglang", "vllm"}
)

EXTERNAL_CAPABILITIES = ("models.list", "inference.chat")
STUDIO_CAPABILITIES = (
    "models.list",
    "inference.chat",
    "models.load",
    "models.unload",
)


def _model_ids(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return list(dict.fromkeys(item for raw in value if (item := str(raw).strip())))


def public_base_url(value: Any) -> str | None:
    """Return an endpoint without credentials, query parameters, or fragments.

    Provider rows may legitimately carry credentials in userinfo or a query
    string. Mesh inventory is a description of the machine, never a way to
    retrieve those connection secrets.
    """

    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parts = urlsplit(value.strip())
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            return None
        port = parts.port
    except ValueError:
        return None
    hostname = parts.hostname.rstrip(".")
    if ":" in hostname:
        hostname = f"[{hostname}]"
    scheme = parts.scheme.lower()
    default_port = 443 if scheme == "https" else 80
    netloc = hostname if port is None or port == default_port else f"{hostname}:{port}"
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, "", ""))


def external_node_from_provider(
    row: dict[str, Any], registration: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Map a saved self-hosted provider to its passive or managed mesh node."""

    provider_type = row.get("provider_type")
    provider_id = str(row.get("id") or "").strip()
    if provider_type not in EXTERNAL_PROVIDER_TYPES or not provider_id:
        return None
    enabled = bool(row.get("is_enabled"))
    managed = registration is not None
    node = {
        "id": f"studio-node:{provider_id}" if managed else f"external:{provider_id}",
        "kind": "studio" if managed else "external",
        "name": str(row.get("display_name") or provider_type).strip() or provider_type,
        "enabled": enabled,
        "health": "unknown" if enabled else "disabled",
        "managed": managed,
        "capabilities": list(STUDIO_CAPABILITIES if managed else EXTERNAL_CAPABILITIES),
        "source": {
            "provider_type": "unsloth_studio" if managed else provider_type,
            "base_url": public_base_url(row.get("base_url")),
        },
        "models": {
            "selected": _model_ids(row.get("models")),
            "available": _model_ids(row.get("available_models")),
        },
    }
    if managed:
        node["provider_id"] = provider_id
        if registration.get("remote_id"):
            node["remote_id"] = registration["remote_id"]
    return node


def external_nodes(
    rows: Iterable[dict[str, Any]],
    registrations: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    registered = registrations or {}
    return [
        node
        for row in rows
        if (
            node := external_node_from_provider(
                row, registered.get(str(row.get("id") or ""))
            )
        ) is not None
    ]


def local_studio_node(
    *,
    install_id: str = "",
    hostname: str | None = None,
    studio_version: str | None = None,
) -> dict[str, Any]:
    """Describe this Studio process without scanning its model catalog."""

    identity = install_id.strip() or "local"
    node = {
        "id": f"studio:{identity}",
        "kind": "studio",
        "name": (hostname or platform.node()).strip() or "This computer",
        "enabled": True,
        "health": "healthy",
        "managed": True,
        "capabilities": list(STUDIO_CAPABILITIES),
        "source": {"provider_type": "unsloth_studio", "base_url": None},
    }
    if studio_version:
        node["studio_version"] = studio_version
    return node


def current_studio_node() -> dict[str, Any]:
    """Resolve process-owned identity lazily, after main has finished importing."""

    from main import STUDIO_VERSION, _studio_root_id

    return local_studio_node(
        install_id=_studio_root_id(),
        studio_version=STUDIO_VERSION,
    )
