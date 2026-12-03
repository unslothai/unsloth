# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A gated upstream Studio serves from its public byte mirror is authorized as that mirror."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import policy
from auth.authentication import allow_ambient_hf_token, get_current_subject
from core.inference import gpu_arbiter, image_gallery
from core.inference.diffusion_families import DiffusionModelReplacedError, load_identity
from hub.services.models import account_access as access
from routes import inference, video
from state import active_generations
from utils.account_context import AccountContext, bind_account, reset_account, run_as

ALICE = AccountContext("a" * 32, "alice")
BOB = AccountContext("b" * 32, "bob")

PUBLIC = {"org/public-model", "org/other-public", "org/public-video"}


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    monkeypatch.setattr(access, "_resident_accounts", {})
    monkeypatch.setattr(access, "_resident_components", {}, raising = False)
    monkeypatch.setattr(access, "_generation_accounts", {})
    monkeypatch.setattr(access, "repo_is_public", lambda repo_id, *a, **k: repo_id in PUBLIC)
    monkeypatch.setattr(gpu_arbiter, "_owner", "diffusion")
    monkeypatch.setattr(gpu_arbiter, "_owner_account", BOB.account_id)
    active_generations.reset_for_tests()
    yield
    active_generations.reset_for_tests()


def client_for(account):
    app = FastAPI()

    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app.dependency_overrides[get_current_subject] = subject
    app.dependency_overrides[allow_ambient_hf_token] = lambda: False
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.include_router(video.router, prefix = "/api/inference")
    app.include_router(inference.router, prefix = "/v1")
    return TestClient(app)


def _result(repo_id):
    return {
        "images": [Image.new("RGB", (8, 8))],
        "seed": 1,
        "seeds": [1],
        "repo_id": repo_id,
        "workflow": "txt2img",
    }


def _install_backend(monkeypatch, status, generate):
    from core.inference import diffusion_engine_router

    backend = SimpleNamespace(
        is_loaded = True,
        status = status,
        generate = generate,
        generate_progress = lambda: {
            "active": False,
            "step": 0,
            "total_steps": 0,
            "fraction": 0.0,
            "eta_seconds": None,
        },
        cancel_generate = lambda **kwargs: False,
    )
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: backend)
    return backend


from core.inference import diffusion_families as fams


def test_a_gated_upstream_served_from_its_public_mirror_is_usable_by_every_account(monkeypatch):
    """The owner's load of a gated upstream Studio reads from its public byte mirror (or of a retired full copy that
    resolves to it) is labelled with the gated id; a managed account may use it as it may use the mirror."""
    up = "black-forest-labs/flux-3-image-klein"
    mirror = fams._GATED_MIRRORS[up]
    monkeypatch.setattr(
        access, "repo_is_public", lambda repo_id, *a, **k: repo_id in PUBLIC | {mirror}
    )
    status = {"loaded": True, "repo_id": up, "family": "flux.3-klein", "base_repo": up}
    used = []
    _install_backend(monkeypatch, lambda: status, lambda **kw: (used.append(1), _result(up))[1])
    with client_for(ALICE) as client:
        assert (
            client.post("/api/inference/images/generate", json = {"prompt": "a sloth"}).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/images/generations", json = {"prompt": "a sloth", "response_format": "b64_json"}
            ).status_code
            == 200
        )
    assert used == [1, 1]


def test_a_gated_upstream_without_a_public_mirror_stays_private(monkeypatch):
    up = "black-forest-labs/flux-3-image-klein"
    monkeypatch.setattr(access, "repo_is_public", lambda repo_id, *a, **k: repo_id in PUBLIC)
    status = {"loaded": True, "repo_id": up, "family": "flux.3-klein", "base_repo": up}
    used = []
    _install_backend(monkeypatch, lambda: status, lambda **kw: (used.append(1), _result(up))[1])
    with client_for(ALICE) as client:
        assert (
            client.post("/api/inference/images/generate", json = {"prompt": "a sloth"}).status_code
            == 404
        )
    assert used == []
