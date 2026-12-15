# SPDX-License-Identifier: MIT-0

"""Machine inventory and management for Studio's mesh surfaces."""

import asyncio
from datetime import datetime, timezone
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import structlog
from fastapi import APIRouter, Depends, HTTPException

from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)
from core.inference.external_provider import ExternalProviderClient
from core.inference.providers import validate_provider_base_url
from mesh import nodes_db
from mesh.registry import (
    MESH_PROTOCOL_VERSION,
    current_studio_node,
    external_node_from_provider,
    external_nodes,
)
from mesh.schemas import MeshModelAction, MeshNodeRegister
from models.providers import ProviderCreate, ProviderTestRequest
from routes.provider_credentials import require_ui_session, resolve_provider_api_key_or_400
from routes.providers import (
    _provider_error_detail,
    create_provider_config,
    delete_provider_config,
    test_provider,
)
from storage import providers_db

logger = structlog.get_logger(__name__)
router = APIRouter(dependencies = [Depends(get_current_subject)])


@router.get("/node/info")
def mesh_node_info():
    """Identify this Studio instance and the operations it can perform."""

    return current_studio_node()


@router.get("/nodes")
def mesh_nodes():
    """List this instance and external inference connections as distinct nodes.

    External rows are views of the existing provider registry, not a second
    connection store. Their health is deliberately unknown until a probe proves
    otherwise, and no load/unload capability is attributed to them.
    """

    nodes = [
        current_studio_node(),
        *external_nodes(providers_db.list_providers(), nodes_db.registrations()),
    ]
    return {"protocol_version": MESH_PROTOCOL_VERSION, "nodes": nodes}


def _external_provider(node_id: str) -> dict:
    provider_id = next(
        (
            node_id.removeprefix(prefix)
            for prefix in ("external:", "studio-node:")
            if node_id.startswith(prefix)
        ),
        node_id,
    )
    if provider_id == node_id:
        raise HTTPException(status_code = 404, detail = "Mesh node not found")
    row = providers_db.get_provider(provider_id)
    if row is None:
        raise HTTPException(status_code = 404, detail = "Mesh node not found")
    registration = nodes_db.get_registration(provider_id)
    if external_node_from_provider(row, registration) is None:
        raise HTTPException(status_code = 404, detail = "Mesh node not found")
    return row


@router.post("/nodes/{node_id}/probe")
async def probe_mesh_node(
    node_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Probe one node now; never turn a saved inventory row into a health claim."""

    local = current_studio_node()
    if node_id == local["id"]:
        return {
            "node_id": node_id,
            "health": "healthy",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    row = _external_provider(node_id)
    if not row["is_enabled"]:
        return {"node_id": node_id, "health": "disabled", "detail": "Connection is disabled."}
    result = await test_provider(
        ProviderTestRequest(
            provider_id = row["id"],
            provider_type = row["provider_type"],
        ),
        current_subject,
        via_api_key,
    )
    return {
        "node_id": node_id,
        "health": "healthy" if result.success else "unhealthy",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "detail": result.message,
        "error_kind": result.error_kind,
        "models_count": result.models_count,
    }


async def _studio_connection_base_url(raw: str) -> str:
    base = await asyncio.to_thread(validate_provider_base_url, raw)
    parts = urlsplit(base)
    path = parts.path.rstrip("/")
    if not path.lower().endswith("/v1"):
        path += "/v1"
    return urlunsplit(parts._replace(path = path))


@router.post("/nodes/register", status_code = 201)
async def register_mesh_node(
    payload: MeshNodeRegister,
    _current_subject: str = Depends(get_current_subject),
    credential: tuple = Depends(get_current_credential),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Verify and register a remote Studio instance through the provider store."""

    require_ui_session(via_api_key)
    if payload.shared:
        raise HTTPException(
            status_code = 400,
            detail = "Managed Studio nodes cannot be shared across accounts yet.",
        )
    try:
        base_url = await _studio_connection_base_url(payload.base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    api_key = resolve_provider_api_key_or_400(
        None, payload.encrypted_api_key, allow_saved_key = False
    )
    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = "custom",
        base_url = base_url,
        api_key = api_key,
        timeout = 15.0,
    )
    try:
        health = await client.studio_health()
        # Registration pins this identity and every lifecycle action rechecks
        # it; a hub with no install identity (a launcher-less backend) can
        # never be rechecked, so refuse it here — before list_models spends
        # the supplied credential any further on an unregistrable endpoint.
        identity_missing = not (health.get("studio_root_id") or "").strip()
        discovered = [] if identity_missing else await client.list_models()
    except Exception as exc:
        detail = (
            str(exc)
            if isinstance(exc, ValueError)
            else _provider_error_detail(exc, base_url, listing_models = True)
        )
        raise HTTPException(status_code = 400, detail = detail) from None
    finally:
        await client.close()

    if identity_missing:
        raise HTTPException(
            status_code = 400,
            detail = "The Studio node did not report an install identity, so it cannot be registered.",
        )

    available = list(
        dict.fromkeys(
            model_id
            for row in discovered
            if isinstance(row, dict) and isinstance((model_id := row.get("id")), str) and model_id
        )
    )
    selected = payload.models or available
    unknown = set(selected) - set(available)
    if unknown:
        raise HTTPException(
            status_code = 400,
            detail = f"Model is not advertised by this Studio node: {sorted(unknown)[0]}",
        )
    try:
        provider = await create_provider_config(
            ProviderCreate(
                provider_type = "custom",
                display_name = payload.display_name,
                base_url = base_url,
                models = selected,
                available_models = available,
                encrypted_api_key = payload.encrypted_api_key,
                shared = payload.shared,
            ),
            credential,
            via_api_key,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("mesh.node_provider_create_failed", error = type(exc).__name__)
        raise HTTPException(status_code = 400, detail = "Could not save the Studio node.") from None

    try:
        registration = nodes_db.register_node(
            provider.id,
            (health.get("studio_root_id") or "").strip() or None,
        )
    except Exception:
        logger.exception("mesh.node_registration_failed", provider_id = provider.id)
        try:
            await delete_provider_config(provider.id, credential, via_api_key)
        except Exception:
            logger.exception("mesh.node_registration_rollback_failed", provider_id = provider.id)
        raise HTTPException(status_code = 500, detail = "Could not register the Studio node.") from None

    row = providers_db.get_provider(provider.id)
    node = external_node_from_provider(row, registration) if row is not None else None
    if node is None:
        raise HTTPException(status_code = 500, detail = "Registered Studio node is unavailable.")
    node["health"] = "healthy"
    node["checked_at"] = datetime.now(timezone.utc).isoformat()
    return node


@router.post("/nodes/{node_id}/models/{action}")
async def manage_mesh_model(
    node_id: str,
    action: Literal["load", "unload"],
    payload: MeshModelAction,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Apply a lifecycle action only to a verified, registered Studio node."""

    # Same guards as registration: lifecycle control spends the connection's saved
    # credential, so it stays behind an interactive UI session, and a connection the
    # owner shared with this account is read-only here as everywhere else.
    require_ui_session(via_api_key)
    row = _external_provider(node_id)
    if providers_db.is_owner_shared_provider(row["id"]):
        raise HTTPException(
            status_code = 403,
            detail = "This connection is shared by the installation owner. Only they can change it.",
        )
    registration = nodes_db.get_registration(row["id"])
    if not node_id.startswith("studio-node:") or registration is None:
        raise HTTPException(
            status_code = 400,
            detail = "External connections do not provide Studio model lifecycle control.",
        )
    if not row["is_enabled"]:
        raise HTTPException(status_code = 409, detail = "The Studio node is disabled.")
    if payload.model not in (row.get("models") or []):
        raise HTTPException(status_code = 403, detail = "Model is not enabled on this Studio node.")
    api_key = resolve_provider_api_key_or_400(row["id"], None, allow_saved_key = not via_api_key)
    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = "custom",
        base_url = row["base_url"],
        api_key = api_key,
        extra_headers = row.get("extra_headers"),
        timeout = 120.0,
    )
    try:
        health = await client.studio_health()
        expected_id = registration.get("remote_id")
        if expected_id and health.get("studio_root_id") != expected_id:
            raise HTTPException(
                status_code = 409,
                detail = "The Studio node identity changed. Register the new node separately.",
            )
        if not expected_id:
            reported_id = (health.get("studio_root_id") or "").strip()
            if reported_id:
                # A registration created before identity pinning backfills its
                # pin from the first verified health it sees — the same
                # pin-on-first-verified-contact rule the desktop profiles
                # follow — so the recheck above governs it from the next call
                # on. Best effort: a failed pin write must not block the
                # lifecycle action the registration already authorizes.
                try:
                    nodes_db.register_node(row["id"], reported_id)
                except Exception:
                    logger.warning("mesh.registration_pin_failed", provider_id = row["id"])
        result = await client.manage_studio_model(action, payload.model)
    except HTTPException:
        raise
    except Exception as exc:
        detail = _provider_error_detail(exc, row["base_url"])
        raise HTTPException(status_code = 502, detail = detail) from None
    finally:
        await client.close()
    return {"node_id": node_id, **result}
