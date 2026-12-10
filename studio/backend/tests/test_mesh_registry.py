# SPDX-License-Identifier: MIT-0

from mesh.registry import (
    EXTERNAL_CAPABILITIES,
    MESH_PROTOCOL_VERSION,
    external_node_from_provider,
    external_nodes,
    local_studio_node,
    public_base_url,
)


def _provider(**overrides):
    row = {
        "id": "mac01",
        "provider_type": "custom",
        "display_name": "Mac mini",
        "base_url": "http://mac.tailnet.example:11234/v1",
        "is_enabled": True,
        "models": ["qwen3", "qwen3", " llama "],
        "available_models": ["qwen3", "llama", "llama"],
    }
    row.update(overrides)
    return row


def test_external_node_is_read_only_and_keeps_model_identity_scoped():
    node = external_node_from_provider(_provider())

    assert MESH_PROTOCOL_VERSION == 1
    assert node["id"] == "external:mac01"
    assert node["kind"] == "external"
    assert node["managed"] is False
    assert node["capabilities"] == list(EXTERNAL_CAPABILITIES)
    assert "models.load" not in node["capabilities"]
    assert "models.unload" not in node["capabilities"]
    assert node["health"] == "unknown"
    assert node["models"] == {
        "selected": ["qwen3", "llama"],
        "available": ["qwen3", "llama"],
    }


def test_duplicate_model_ids_on_different_nodes_are_not_merged():
    rows = [
        _provider(),
        _provider(id = "yoga01", display_name = "Yoga", provider_type = "vllm"),
    ]

    nodes = external_nodes(rows)

    assert [node["id"] for node in nodes] == ["external:mac01", "external:yoga01"]
    assert [node["models"]["selected"] for node in nodes] == [["qwen3", "llama"]] * 2


def test_external_node_does_not_inherit_cloud_providers_or_lifecycle():
    assert external_node_from_provider(_provider(provider_type = "openai")) is None
    disabled = external_node_from_provider(_provider(is_enabled = False))
    assert disabled["enabled"] is False
    assert disabled["health"] == "disabled"


def test_inventory_never_reveals_url_credentials_or_query_secrets():
    row = _provider(
        base_url = "https://user:password@mac.tailnet.example:443/v1?api_key=secret#fragment"
    )

    node = external_node_from_provider(row)

    text = repr(node)
    assert "password" not in text
    assert "api_key" not in text
    assert "secret" not in text
    assert node["source"]["base_url"] == "https://mac.tailnet.example/v1"


def test_public_base_url_handles_ipv6_and_invalid_values_without_leaking_input():
    assert public_base_url("HTTP://[::1]:8000/v1/") == "http://[::1]:8000/v1"
    assert public_base_url("not a url") is None
    assert public_base_url("file:///etc/passwd") is None
    assert public_base_url(None) is None


def test_local_node_has_a_stable_identity_and_studio_lifecycle_capabilities():
    node = local_studio_node(
        install_id = "a" * 64,
        hostname = "harrisons-Mac-mini",
        studio_version = "1.2.3",
    )

    assert node["id"] == f"studio:{'a' * 64}"
    assert node["name"] == "harrisons-Mac-mini"
    assert node["kind"] == "studio"
    assert node["managed"] is True
    assert node["health"] == "healthy"
    assert node["capabilities"] == [
        "models.list",
        "inference.chat",
        "models.load",
        "models.unload",
    ]
    assert node["studio_version"] == "1.2.3"


def test_registered_remote_studio_is_managed_without_changing_passive_connections():
    passive = external_node_from_provider(_provider())
    managed = external_node_from_provider(
        _provider(),
        {"provider_id": "mac01", "remote_id": "b" * 64},
    )

    assert passive["id"] == "external:mac01"
    assert passive["managed"] is False
    assert managed["id"] == "studio-node:mac01"
    assert managed["kind"] == "studio"
    assert managed["managed"] is True
    assert managed["source"]["provider_type"] == "unsloth_studio"
    assert managed["provider_id"] == "mac01"
    assert managed["remote_id"] == "b" * 64
    assert managed["capabilities"] == [
        "models.list",
        "inference.chat",
        "models.load",
        "models.unload",
    ]


def test_external_nodes_apply_registration_only_to_the_matching_provider():
    rows = [_provider(), _provider(id = "other")]

    nodes = external_nodes(rows, {"mac01": {"remote_id": "remote"}})

    assert [node["id"] for node in nodes] == ["studio-node:mac01", "external:other"]
