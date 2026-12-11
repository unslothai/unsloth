# SPDX-License-Identifier: MIT-0

import asyncio
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from routes import mesh as mesh_route


@pytest.fixture(autouse = True)
def _isolated_mesh_registrations(monkeypatch):
    monkeypatch.setattr(mesh_route.nodes_db, "registrations", lambda: {})
    monkeypatch.setattr(mesh_route.nodes_db, "get_registration", lambda _id: None)


def test_main_registers_the_mesh_router_without_changing_provider_registration():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text(encoding = "utf-8"))
    imported = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "routes.mesh"
        and any(alias.name == "router" and alias.asname == "mesh_router" for alias in node.names)
        for node in ast.walk(tree)
    )
    registered = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "include_router"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "app"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "mesh_router"
        and any(
            keyword.arg == "prefix"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == "/api/mesh"
            for keyword in node.keywords
        )
        for node in ast.walk(tree)
    )

    assert imported
    assert registered


def test_mesh_routes_require_authentication_and_expose_the_inventory():
    assert mesh_route.router.dependencies
    paths = {(route.path, tuple(sorted(route.methods))) for route in mesh_route.router.routes}
    assert paths == {
        ("/node/info", ("GET",)),
        ("/nodes", ("GET",)),
        ("/nodes/register", ("POST",)),
        ("/nodes/{node_id}/models/{action}", ("POST",)),
        ("/nodes/{node_id}/probe", ("POST",)),
    }


def test_node_info_returns_the_current_studio_descriptor(monkeypatch):
    local = {"id": "studio:test", "kind": "studio"}
    monkeypatch.setattr(mesh_route, "current_studio_node", lambda: local)

    assert mesh_route.mesh_node_info() is local


def test_nodes_combines_local_studio_with_existing_external_connections(monkeypatch):
    local = {"id": "studio:test", "kind": "studio"}
    monkeypatch.setattr(mesh_route, "current_studio_node", lambda: local)
    monkeypatch.setattr(
        mesh_route.providers_db,
        "list_providers",
        lambda: [
            {
                "id": "mac01",
                "provider_type": "custom",
                "display_name": "Mac mini",
                "base_url": "http://mac.tailnet.example:11234/v1",
                "is_enabled": True,
            },
            {
                "id": "cloud",
                "provider_type": "openai",
                "display_name": "OpenAI",
                "base_url": "https://api.openai.com/v1",
                "is_enabled": True,
            },
        ],
    )

    result = mesh_route.mesh_nodes()

    assert result["protocol_version"] == 1
    assert result["nodes"][0] is local
    assert len(result["nodes"]) == 2
    external = result["nodes"][1]
    assert external["id"] == "external:mac01"
    assert external["capabilities"] == ["models.list", "inference.chat"]


def _probe_row(**overrides):
    row = {
        "id": "mac01",
        "provider_type": "custom",
        "display_name": "Mac mini",
        "base_url": "http://mac.tailnet.example:11234/v1",
        "is_enabled": True,
        "models": ["qwen3"],
    }
    row.update(overrides)
    return row


def test_probe_local_node_does_not_touch_provider_storage(monkeypatch):
    monkeypatch.setattr(
        mesh_route,
        "current_studio_node",
        lambda: {"id": "studio:test", "kind": "studio"},
    )
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: pytest.fail("local probe must not read a provider"),
    )

    result = asyncio.run(mesh_route.probe_mesh_node("studio:test", "owner", False))

    assert result["health"] == "healthy"
    assert result["node_id"] == "studio:test"
    assert result["checked_at"].endswith("+00:00")


def test_probe_external_node_reuses_the_provider_connection_check(monkeypatch):
    monkeypatch.setattr(
        mesh_route,
        "current_studio_node",
        lambda: {"id": "studio:test", "kind": "studio"},
    )
    monkeypatch.setattr(mesh_route.providers_db, "get_provider", lambda _id: _probe_row())
    calls = []

    async def check(payload, subject, via_api_key):
        calls.append((payload, subject, via_api_key))
        return SimpleNamespace(
            success = True,
            message = "Connected successfully. Found 2 model(s).",
            error_kind = None,
            models_count = 2,
        )

    monkeypatch.setattr(mesh_route, "test_provider", check)

    result = asyncio.run(mesh_route.probe_mesh_node("external:mac01", "owner", False))

    assert result["health"] == "healthy"
    assert result["models_count"] == 2
    payload, subject, via_api_key = calls[0]
    assert payload.provider_id == "mac01"
    assert payload.provider_type == "custom"
    assert subject == "owner"
    assert via_api_key is False


def test_probe_failure_and_disabled_state_do_not_claim_health(monkeypatch):
    monkeypatch.setattr(
        mesh_route,
        "current_studio_node",
        lambda: {"id": "studio:test", "kind": "studio"},
    )
    monkeypatch.setattr(mesh_route.providers_db, "get_provider", lambda _id: _probe_row())

    async def unavailable(*_args):
        return SimpleNamespace(
            success = False,
            message = "Couldn't reach the server.",
            error_kind = "unreachable",
            models_count = None,
        )

    monkeypatch.setattr(mesh_route, "test_provider", unavailable)
    failed = asyncio.run(mesh_route.probe_mesh_node("external:mac01", "owner", False))
    assert failed["health"] == "unhealthy"
    assert failed["error_kind"] == "unreachable"

    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(is_enabled = False),
    )

    async def must_not_run(*_args):
        pytest.fail("disabled nodes must not be probed")

    monkeypatch.setattr(mesh_route, "test_provider", must_not_run)
    disabled = asyncio.run(mesh_route.probe_mesh_node("external:mac01", "owner", False))
    assert disabled["health"] == "disabled"


def test_probe_refuses_unknown_or_non_machine_providers(monkeypatch):
    monkeypatch.setattr(
        mesh_route,
        "current_studio_node",
        lambda: {"id": "studio:test", "kind": "studio"},
    )
    monkeypatch.setattr(mesh_route.providers_db, "get_provider", lambda _id: None)
    with pytest.raises(HTTPException) as caught:
        mesh_route._external_provider("external:missing")
    assert caught.value.status_code == 404

    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(provider_type = "openai"),
    )
    with pytest.raises(HTTPException) as caught:
        mesh_route._external_provider("external:cloud")
    assert caught.value.status_code == 404


def test_studio_registration_normalizes_root_and_prefixed_urls(monkeypatch):
    monkeypatch.setattr(
        mesh_route, "validate_provider_base_url", lambda value: value.strip().rstrip("/")
    )

    assert asyncio.run(mesh_route._studio_connection_base_url("http://studio.example")) == (
        "http://studio.example/v1"
    )
    assert asyncio.run(mesh_route._studio_connection_base_url("https://host.example/studio/")) == (
        "https://host.example/studio/v1"
    )
    assert asyncio.run(mesh_route._studio_connection_base_url("http://studio.example/v1")) == (
        "http://studio.example/v1"
    )


def test_register_managed_studio_node_verifies_and_imports_models(monkeypatch):
    monkeypatch.setattr(
        mesh_route, "validate_provider_base_url", lambda value: value.strip().rstrip("/")
    )
    monkeypatch.setattr(
        mesh_route,
        "resolve_provider_api_key_or_400",
        lambda provider_id, encrypted, allow_saved_key: "",
    )
    client = SimpleNamespace(
        studio_health = lambda: None,
        list_models = lambda: None,
        close = lambda: None,
    )

    async def health():
        return {"service": "Unsloth UI Backend", "studio_root_id": "c" * 64}

    async def models():
        return [{"id": "qwen3"}, {"id": "llama"}]

    async def close():
        client.closed = True

    client.studio_health = health
    client.list_models = models
    client.close = close
    monkeypatch.setattr(mesh_route, "ExternalProviderClient", lambda **_kwargs: client)
    saved = []

    async def create(payload, credential, via_api_key):
        saved.append((payload, credential, via_api_key))
        return SimpleNamespace(id = "newnode")

    monkeypatch.setattr(mesh_route, "create_provider_config", create)
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "register_node",
        lambda provider_id, remote_id: {
            "provider_id": provider_id,
            "remote_id": remote_id,
        },
    )
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(
            id = "newnode",
            base_url = "http://studio.example/v1",
            models = ["qwen3", "llama"],
            available_models = ["qwen3", "llama"],
        ),
    )

    result = asyncio.run(
        mesh_route.register_mesh_node(
            mesh_route.MeshNodeRegister(
                display_name = "Remote Studio", base_url = "http://studio.example"
            ),
            "owner",
            ("owner", None),
            False,
        )
    )

    assert result["id"] == "studio-node:newnode"
    assert result["managed"] is True
    assert result["health"] == "healthy"
    assert result["remote_id"] == "c" * 64
    assert client.closed is True
    payload, credential, via_api_key = saved[0]
    assert payload.provider_type == "custom"
    assert payload.models == ["qwen3", "llama"]
    assert payload.available_models == ["qwen3", "llama"]
    assert credential == ("owner", None)
    assert via_api_key is False


def test_register_managed_studio_rolls_back_provider_after_metadata_failure(monkeypatch):
    monkeypatch.setattr(
        mesh_route, "validate_provider_base_url", lambda value: value.strip().rstrip("/")
    )
    monkeypatch.setattr(mesh_route, "resolve_provider_api_key_or_400", lambda *_args, **_kwargs: "")

    class Client:
        async def studio_health(self):
            return {"service": "Unsloth UI Backend", "studio_root_id": "remote"}

        async def list_models(self):
            return [{"id": "m"}]

        async def close(self):
            return None

    monkeypatch.setattr(mesh_route, "ExternalProviderClient", lambda **_kwargs: Client())

    async def create(*_args):
        return SimpleNamespace(id = "newnode")

    monkeypatch.setattr(mesh_route, "create_provider_config", create)

    def fail_registration(*_args):
        raise RuntimeError("database full")

    monkeypatch.setattr(mesh_route.nodes_db, "register_node", fail_registration)
    deleted = []

    async def delete(provider_id, credential, via_api_key):
        deleted.append((provider_id, credential, via_api_key))

    monkeypatch.setattr(mesh_route, "delete_provider_config", delete)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            mesh_route.register_mesh_node(
                mesh_route.MeshNodeRegister(
                    display_name = "Remote Studio", base_url = "http://studio.example"
                ),
                "owner",
                ("owner", None),
                False,
            )
        )

    assert caught.value.status_code == 500
    assert deleted == [("newnode", ("owner", None), False)]


def test_managed_lifecycle_requires_registration_and_uses_saved_key_policy(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01"),
    )
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "get_registration",
        lambda provider_id: {"provider_id": provider_id, "remote_id": "remote"},
    )
    key_reads = []
    monkeypatch.setattr(
        mesh_route,
        "resolve_provider_api_key_or_400",
        lambda provider_id, encrypted, allow_saved_key: key_reads.append(
            (provider_id, allow_saved_key)
        )
        or "",
    )
    calls = []

    class Client:
        async def studio_health(self):
            return {"service": "Unsloth UI Backend", "studio_root_id": "remote"}

        async def manage_studio_model(self, action, model):
            calls.append((action, model))
            return {"success": True, "model": model}

        async def close(self):
            return None

    monkeypatch.setattr(mesh_route, "ExternalProviderClient", lambda **_kwargs: Client())

    result = asyncio.run(
        mesh_route.manage_mesh_model(
            "studio-node:mac01",
            "load",
            mesh_route.MeshModelAction(model = "qwen3"),
            False,
        )
    )

    assert result["success"] is True
    assert result["node_id"] == "studio-node:mac01"
    assert calls == [("load", "qwen3")]
    assert key_reads == [("mac01", True)]


def test_passive_external_node_cannot_call_managed_lifecycle(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01"),
    )

    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            mesh_route.manage_mesh_model(
                "external:mac01",
                "unload",
                mesh_route.MeshModelAction(model = "qwen3"),
                False,
            )
        )

    assert caught.value.status_code == 400
    assert "do not provide" in caught.value.detail


def test_managed_lifecycle_rechecks_remote_identity(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01"),
    )
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "get_registration",
        lambda provider_id: {"provider_id": provider_id, "remote_id": "original"},
    )
    monkeypatch.setattr(mesh_route, "resolve_provider_api_key_or_400", lambda *_args, **_kwargs: "")

    class DifferentNode:
        async def studio_health(self):
            return {"service": "Unsloth UI Backend", "studio_root_id": "different"}

        async def manage_studio_model(self, _action, _model):
            pytest.fail("a changed node identity must stop the lifecycle call")

        async def close(self):
            return None

    monkeypatch.setattr(mesh_route, "ExternalProviderClient", lambda **_kwargs: DifferentNode())

    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            mesh_route.manage_mesh_model(
                "studio-node:mac01",
                "load",
                mesh_route.MeshModelAction(model = "qwen3"),
                False,
            )
        )

    assert caught.value.status_code == 409
    assert "identity changed" in caught.value.detail


def test_managed_lifecycle_backfills_an_unpinned_registration(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01"),
    )
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "get_registration",
        lambda provider_id: {"provider_id": provider_id, "remote_id": None},
    )
    pinned = []
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "register_node",
        lambda provider_id, remote_id: pinned.append((provider_id, remote_id)),
    )
    monkeypatch.setattr(mesh_route, "resolve_provider_api_key_or_400", lambda *_args, **_kwargs: "")

    class Client:
        async def studio_health(self):
            return {"service": "Unsloth UI Backend", "studio_root_id": "install-1"}

        async def manage_studio_model(self, action, model):
            return {"success": True, "model": model}

        async def close(self):
            return None

    monkeypatch.setattr(mesh_route, "ExternalProviderClient", lambda **_kwargs: Client())

    result = asyncio.run(
        mesh_route.manage_mesh_model(
            "studio-node:mac01",
            "load",
            mesh_route.MeshModelAction(model = "qwen3"),
            False,
        )
    )

    assert result["success"] is True
    # A registration created before identity pinning gains its pin from the
    # first verified health, so the identity recheck governs it afterwards.
    assert pinned == [("mac01", "install-1")]


def test_managed_lifecycle_backfill_skips_a_blank_identity_and_survives_a_pin_failure(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01"),
    )
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "get_registration",
        lambda provider_id: {"provider_id": provider_id, "remote_id": None},
    )
    pinned = []
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "register_node",
        lambda provider_id, remote_id: pinned.append((provider_id, remote_id)),
    )
    monkeypatch.setattr(mesh_route, "resolve_provider_api_key_or_400", lambda *_args, **_kwargs: "")

    class Client:
        health_id = "   "

        async def studio_health(self):
            return {"service": "Unsloth UI Backend", "studio_root_id": self.health_id}

        async def manage_studio_model(self, action, model):
            return {"success": True, "model": model}

        async def close(self):
            return None

    client = Client()
    monkeypatch.setattr(mesh_route, "ExternalProviderClient", lambda **_kwargs: client)
    payload = mesh_route.MeshModelAction(model = "qwen3")

    # A whitespace-only identity is no identity: nothing is pinned (the same
    # hub would be refused at registration), and the action still runs.
    result = asyncio.run(mesh_route.manage_mesh_model("studio-node:mac01", "load", payload, False))
    assert result["success"] is True
    assert pinned == []

    # A pin write that raises must not block the lifecycle action either.
    def failing_register(provider_id, remote_id):
        raise RuntimeError("mesh store unavailable")

    monkeypatch.setattr(mesh_route.nodes_db, "register_node", failing_register)
    client.health_id = "install-1"
    result = asyncio.run(mesh_route.manage_mesh_model("studio-node:mac01", "load", payload, False))
    assert result["success"] is True


def test_managed_lifecycle_uses_the_connection_model_allowlist(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01", models = ["allowed"]),
    )
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "get_registration",
        lambda provider_id: {"provider_id": provider_id, "remote_id": "remote"},
    )

    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            mesh_route.manage_mesh_model(
                "studio-node:mac01",
                "load",
                mesh_route.MeshModelAction(model = "not-allowed"),
                False,
            )
        )

    assert caught.value.status_code == 403
    assert "not enabled" in caught.value.detail


def test_managed_lifecycle_requires_a_ui_session(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01"),
    )
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "get_registration",
        lambda provider_id: {"provider_id": provider_id, "remote_id": "remote"},
    )
    monkeypatch.setattr(
        mesh_route,
        "ExternalProviderClient",
        lambda **_kwargs: pytest.fail("an API-key caller must be refused before any node call"),
    )

    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            mesh_route.manage_mesh_model(
                "studio-node:mac01",
                "load",
                mesh_route.MeshModelAction(model = "qwen3"),
                True,
            )
        )

    assert caught.value.status_code == 403
    assert "UI session" in caught.value.detail


def test_managed_lifecycle_refuses_an_owner_shared_connection(monkeypatch):
    monkeypatch.setattr(
        mesh_route.providers_db,
        "get_provider",
        lambda _id: _probe_row(id = "mac01"),
    )
    monkeypatch.setattr(
        mesh_route.providers_db,
        "is_owner_shared_provider",
        lambda _id: True,
    )
    monkeypatch.setattr(
        mesh_route.nodes_db,
        "get_registration",
        lambda provider_id: {"provider_id": provider_id, "remote_id": "remote"},
    )
    monkeypatch.setattr(
        mesh_route,
        "ExternalProviderClient",
        lambda **_kwargs: pytest.fail("a shared connection must be refused before any node call"),
    )

    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            mesh_route.manage_mesh_model(
                "studio-node:mac01",
                "unload",
                mesh_route.MeshModelAction(model = "qwen3"),
                False,
            )
        )

    assert caught.value.status_code == 403
    assert "shared by the installation owner" in caught.value.detail


def test_register_managed_studio_node_refuses_a_hub_without_an_install_identity(monkeypatch):
    monkeypatch.setattr(
        mesh_route, "validate_provider_base_url", lambda value: value.strip().rstrip("/")
    )
    monkeypatch.setattr(mesh_route, "resolve_provider_api_key_or_400", lambda *_args, **_kwargs: "")

    class AnonymousClient:
        async def studio_health(self):
            # A launcher-less backend reports an empty install identity.
            return {"service": "Unsloth UI Backend", "studio_root_id": ""}

        async def list_models(self):
            return [{"id": "m"}]

        async def close(self):
            return None

    monkeypatch.setattr(mesh_route, "ExternalProviderClient", lambda **_kwargs: AnonymousClient())
    monkeypatch.setattr(
        mesh_route,
        "create_provider_config",
        lambda *_args: pytest.fail("an unidentifiable hub must not become a saved connection"),
    )

    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            mesh_route.register_mesh_node(
                mesh_route.MeshNodeRegister(
                    display_name = "Remote Studio", base_url = "http://studio.example"
                ),
                "owner",
                ("owner", None),
                False,
            )
        )

    assert caught.value.status_code == 400
    assert "install identity" in caught.value.detail
