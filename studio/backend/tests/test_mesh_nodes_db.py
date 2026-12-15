# SPDX-License-Identifier: MIT-0

from mesh import nodes_db
from storage import providers_db


def test_mesh_registration_persists_provider_link_and_remote_identity(monkeypatch, tmp_path):
    database = tmp_path / "studio.db"
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: database)
    providers_db.reset_schema_state_for_tests()
    nodes_db.reset_schema_state_for_tests()

    created = nodes_db.register_node("provider-1", "remote-1")

    assert created["provider_id"] == "provider-1"
    assert created["remote_id"] == "remote-1"
    assert created["created_at"] == created["updated_at"]
    assert nodes_db.get_registration("provider-1")["remote_id"] == "remote-1"
    assert list(nodes_db.registrations()) == ["provider-1"]


def test_mesh_registration_update_and_delete_are_idempotent(monkeypatch, tmp_path):
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    nodes_db.reset_schema_state_for_tests()

    original = nodes_db.register_node("provider-1")
    updated = nodes_db.register_node("provider-1", "remote-2")

    assert updated["created_at"] == original["created_at"]
    assert updated["remote_id"] == "remote-2"
    assert nodes_db.delete_registration("provider-1") is True
    assert nodes_db.delete_registration("provider-1") is False
    assert nodes_db.get_registration("provider-1") is None


def test_provider_response_exposes_managed_identity_not_passive_connections(monkeypatch, tmp_path):
    from routes import providers as providers_route

    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    nodes_db.reset_schema_state_for_tests()
    monkeypatch.setattr(
        providers_route.credential_secrets,
        "provider_api_key_saved",
        lambda _id: False,
    )
    row = {
        "id": "provider-1",
        "provider_type": "custom",
        "display_name": "Mac mini",
        "base_url": "http://mac.example/v1",
        "is_enabled": True,
        "created_at": "2026-11-26T00:00:00+00:00",
        "updated_at": "2026-11-26T00:00:00+00:00",
    }

    assert providers_route._provider_response(row).mesh_node_id is None
    nodes_db.register_node("provider-1", "remote")
    assert providers_route._provider_response(row).mesh_node_id == "studio-node:provider-1"
