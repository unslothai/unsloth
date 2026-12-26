# SPDX-License-Identifier: AGPL-3.0-only

import asyncio
from types import SimpleNamespace

from core.inference import model_slots
from routes import inference
from models.inference import LoadRequest, UnloadRequest
from hub.services.models import account_access
from utils import multi_model_settings
from utils.account_context import AccountContext, bind_account, reset_account


def test_public_gguf_is_joinable_without_taking_lifecycle_control(monkeypatch, accounts):
    alice = accounts["alice"]
    token = bind_account(AccountContext(alice.account_id, alice.username, alice.role))
    repo = "org/stock-gguf"
    llama = SimpleNamespace(
        is_loaded = True,
        is_vision = False,
        hf_repo = repo,
        model_identifier = repo,
        hf_variant = "Q4_K_M",
        gguf_path = "/cache/model.gguf",
        requested_extra_args = [],
        effective_parallel_slots = 2,
        _unload_epoch = 1,
        components_match_intent = lambda intent: intent == "intent",
    )
    slot = model_slots.ExtraSlot(llama, SimpleNamespace(), "owner")
    monkeypatch.setattr(model_slots, "slots", [slot])
    monkeypatch.setattr(model_slots, "loading", None)
    monkeypatch.setattr(multi_model_settings, "get_multi_model_enabled", lambda: True)
    monkeypatch.setattr(
        account_access, "repo_is_public", lambda name, *args, **kwargs: name == repo
    )
    monkeypatch.setattr(account_access, "cached_model_repo", lambda path: repo)
    monkeypatch.setattr(account_access, "model_allowed", lambda name: name == repo)
    monkeypatch.setattr(
        inference,
        "_loaded_satisfies",
        lambda name: (name == f"{repo}:Q4_K_M" and model_slots.routed_slot.get() is slot),
    )
    monkeypatch.setattr(inference, "_serves_gguf_speech", lambda backend: False)
    monkeypatch.setattr(inference, "_active_gguf_intent", lambda *args, **kwargs: "intent")
    monkeypatch.setattr(inference, "_gguf_load_response", lambda *args, **kwargs: "already_loaded")

    async def reap():
        pass

    monkeypatch.setattr(inference, "_reap_exited_workers", reap)
    request = LoadRequest(model_path = repo, gguf_variant = "Q4_K_M")
    try:
        assert inference._join_kept_gguf(request) == (slot, 1, "already_loaded")
        assert model_slots.join(slot, 1)
        assert model_slots.visible() == []
        assert model_slots.servable() == [slot]

        async def check_routing():
            assert await model_slots.route(f"{repo}:Q4_K_M", inference._loaded_satisfies) is slot
            assert (
                await model_slots.route(f"{repo}:Q4_K_M", inference._loaded_satisfies, control = True)
                is None
            )
            response = await inference._unload_model_impl(
                UnloadRequest(model_path = f"{repo}:Q4_K_M"), alice.username
            )
            assert response.status == "unloaded"

        asyncio.run(check_routing())
        assert slot in model_slots.slots
        assert model_slots.servable() == []

        assert model_slots.join(slot, 1)
        llama._unload_epoch += 1
        assert model_slots.servable() == []
        llama.requested_extra_args = ["--lora", "private-adapter"]
        assert inference._join_kept_gguf(request) is None
        llama.requested_extra_args = []
        monkeypatch.setattr(account_access, "repo_is_public", lambda name: False)
        assert inference._join_kept_gguf(request) is None
    finally:
        reset_account(token)
