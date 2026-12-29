# SPDX-License-Identifier: AGPL-3.0-only

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import llama_keepwarm, model_slots
from routes import inference


def test_owner_eject_rejects_a_replaced_resident(monkeypatch):
    monkeypatch.setattr(inference, "_owner_chat_residents", lambda: [])
    with pytest.raises(HTTPException) as error:
        asyncio.run(inference._eject_idle_owner_chat_resident("old-load", "owner"))
    assert error.value.status_code == 409


def test_owner_eject_checks_primary_requests_under_the_gate(monkeypatch):
    monkeypatch.setattr(
        inference, "_owner_chat_residents", lambda: [({"id": "load"}, None, "model")]
    )

    def in_flight(count_current, *, include_pending):
        assert not count_current
        return 1

    monkeypatch.setattr(llama_keepwarm, "other_inference_request_count", in_flight)
    with pytest.raises(HTTPException) as error:
        asyncio.run(inference._eject_idle_owner_chat_resident("load", "owner"))
    assert error.value.status_code == 409


def test_owner_eject_claims_only_the_named_idle_kept_slot(monkeypatch):
    slot = model_slots.ExtraSlot(SimpleNamespace(), SimpleNamespace(), "alice")
    sibling = model_slots.ExtraSlot(SimpleNamespace(), SimpleNamespace(), "bob")
    monkeypatch.setattr(model_slots, "slots", [slot, sibling])
    monkeypatch.setattr(model_slots, "stuck", [])
    monkeypatch.setattr(model_slots, "_claimed", [])
    monkeypatch.setattr(
        inference,
        "_owner_chat_residents",
        lambda: [({"id": "load", "model": "org/model", "variant": "Q4_K_M"}, slot, "org/model")],
    )

    def drop(target, _save):
        assert target is slot
        assert model_slots.slots == [sibling]
        return False

    monkeypatch.setattr(model_slots, "drop", drop)
    monkeypatch.setattr(inference, "release_chat_after_kept_models", lambda: None)
    monkeypatch.setattr(inference.api_monitor, "record_lifecycle", lambda **kwargs: None)
    slot.refs = 1
    with pytest.raises(HTTPException) as error:
        asyncio.run(inference._eject_idle_owner_chat_resident("load", "owner"))
    assert error.value.status_code == 409
    slot.refs = 0
    assert asyncio.run(inference._eject_idle_owner_chat_resident("load", "owner")) == {
        "ejected": True
    }


def test_owner_resident_ids_change_on_a_same_name_gguf_reload(monkeypatch):
    llama = SimpleNamespace(is_loaded = True, hf_variant = "Q4_K_M", _unload_epoch = 1)
    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(inference, "_loaded_slot_ident", lambda: "a/gguf")
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: llama)
    monkeypatch.setattr(inference, "_llama_public_model_id", lambda backend: "a/gguf")
    monkeypatch.setattr(
        inference.auth_storage,
        "list_accounts",
        lambda: [
            {"account_id": "alice", "username": "Alice"},
            {"account_id": "bob", "username": "Bob"},
        ],
    )
    monkeypatch.setattr(
        inference.account_access, "resident_accounts", lambda kind: ("alice", {"alice", "bob"})
    )
    first, _, _ = inference._owner_chat_residents()[0]
    assert first["loaded_by"] == "Alice"
    assert first["shared_with"] == ["Bob"]
    assert first["id"] == inference._owner_chat_residents()[0][0]["id"]
    llama._unload_epoch += 1
    assert first["id"] != inference._owner_chat_residents()[0][0]["id"]


def test_owner_inventory_lists_accounts_joined_to_a_kept_model(monkeypatch):
    llama = SimpleNamespace(is_loaded = True, hf_variant = "Q4_K_M", _unload_epoch = 2)
    slot = model_slots.ExtraSlot(llama, SimpleNamespace(), "alice")
    # Carol joined an earlier load, and Alice loaded it herself.
    slot.shared_epochs = {"alice": 2, "bob": 2, "carol": 1}
    monkeypatch.setattr(model_slots, "slots", [slot])
    monkeypatch.setattr(model_slots, "visible", lambda: [slot])
    monkeypatch.setattr(
        inference,
        "_loaded_slot_ident",
        lambda: "a/gguf" if model_slots.routed_slot.get() is slot else None,
    )
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: llama)
    monkeypatch.setattr(inference, "_llama_public_model_id", lambda backend: "a/gguf")
    monkeypatch.setattr(
        inference.auth_storage,
        "list_accounts",
        lambda: [
            {"account_id": name.lower(), "username": name} for name in ("Alice", "Bob", "Carol")
        ],
    )
    monkeypatch.setattr(inference.account_access, "resident_accounts", lambda kind: (None, set()))
    [(row, listed, _)] = inference._owner_chat_residents()
    assert listed is slot
    assert row["loaded_by"] == "Alice"
    assert row["shared_with"] == ["Bob"]


def test_owner_inventory_requires_the_owner_ui_session(accounts):
    from utils.account_context import AccountContext, bind_account, reset_account

    with pytest.raises(HTTPException) as error:
        asyncio.run(inference._require_owner_resident_session("owner", True))
    assert error.value.status_code == 403

    alice = accounts["alice"]
    token = bind_account(AccountContext(alice.account_id, alice.username, alice.role))
    try:
        with pytest.raises(HTTPException) as error:
            asyncio.run(inference._require_owner_resident_session(alice.username, False))
        assert error.value.status_code == 403
    finally:
        reset_account(token)


def test_owner_force_eject_rejects_a_replaced_resident(monkeypatch):
    monkeypatch.setattr(inference, "_owner_chat_residents", lambda: [])
    with pytest.raises(HTTPException) as error:
        asyncio.run(inference._eject_idle_owner_chat_resident("old-load", "owner", force = True))
    assert error.value.status_code == 409


def test_owner_force_eject_cancels_kept_slot_before_dropping(monkeypatch):
    slot = model_slots.ExtraSlot(SimpleNamespace(), SimpleNamespace(), "alice")
    slot.refs = 1
    cancelled = []

    def cancel_slot(target, *, force):
        assert target is slot
        assert force is True
        cancelled.append(target)
        target.refs = 0

    monkeypatch.setattr(inference, "_raise_or_cancel_slot_generations", cancel_slot)
    monkeypatch.setattr(
        inference,
        "_owner_chat_residents",
        lambda: [({"id": "load", "model": "org/model", "variant": "Q4_K_M"}, slot, "org/model")],
    )
    monkeypatch.setattr(model_slots, "claim_to_save", lambda targets: targets == [slot])
    monkeypatch.setattr(model_slots, "drop", lambda target, _save: False)
    monkeypatch.setattr(inference, "release_chat_after_kept_models", lambda: None)
    monkeypatch.setattr(inference.api_monitor, "record_lifecycle", lambda **kwargs: None)

    result = asyncio.run(inference._eject_idle_owner_chat_resident("load", "owner", force = True))
    assert result == {"ejected": True}
    assert cancelled == [slot]


def test_owner_force_eject_forwards_force_cancel_for_primary(monkeypatch):
    calls = []

    async def fake_unload(
        request,
        subject,
        *,
        owner_eject = False,
    ):
        calls.append((request.model_path, request.force_cancel_active, subject, owner_eject))

    monkeypatch.setattr(
        inference, "_owner_chat_residents", lambda: [({"id": "load"}, None, "primary-model")]
    )
    monkeypatch.setattr(llama_keepwarm, "other_inference_request_count", lambda *a, **k: 2)
    monkeypatch.setattr(inference, "_unload_model_impl", fake_unload)

    result = asyncio.run(inference._eject_idle_owner_chat_resident("load", "owner", force = True))
    assert result == {"ejected": True}
    assert calls == [("primary-model", True, "owner", True)]
