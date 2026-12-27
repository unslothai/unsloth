# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from core.inference import gpu_arbiter, media_load_ids
from hub.services.models import account_access as access
from studio.backend.tests.test_diffusion_routes import client  # noqa: F401
from studio.backend.tests.test_same_media_load import PICK, engine  # noqa: F401
from utils.account_context import run_as

from .test_media_unload_handoff import client_for

URL = "/api/inference/images/"
MODEL, BASE = PICK["model_path"], "Tongyi-MAI/Z-Image-Turbo"


@pytest.fixture
def clients(accounts, engine, monkeypatch):  # noqa: F811
    monkeypatch.setattr(access, "repo_is_public", lambda *_a, **_k: False)
    for repo in (MODEL, BASE):
        run_as(accounts["alice"], access.record_model_grant, repo)
    return {name: client_for(account) for name, account in accounts.items()}


def _loader():
    return access._resident_accounts["diffusion"][0]


def test_the_second_account_takes_over_without_a_reload(clients, accounts, engine):  # noqa: F811
    assert clients["alice"].post(URL + "load", json = PICK).json()["loaded"] is True
    for repo in (MODEL, BASE):
        run_as(accounts["bob"], access.record_model_grant, repo)
    assert run_as(accounts["bob"], access.resident_hidden, "diffusion", MODEL)
    answer = clients["bob"].post(URL + "load", json = {**PICK, "load_token": "bob"})
    assert answer.status_code == 200 and answer.json()["loaded"] is True
    assert engine._load_token == 1
    assert not run_as(accounts["bob"], access.resident_hidden, "diffusion", MODEL)
    assert _loader() == accounts["bob"].account_id
    assert media_load_ids.current_id("diffusion", engine) == "bob"
    if gpu_arbiter.holds(gpu_arbiter.DIFFUSION):
        assert gpu_arbiter.owner_account(gpu_arbiter.DIFFUSION) == accounts["bob"].account_id


def test_a_gated_model_is_not_joined_without_access(clients, accounts, engine):  # noqa: F811
    assert clients["alice"].post(URL + "load", json = PICK).status_code == 200
    answer = clients["bob"].post(URL + "load", json = PICK)
    assert answer.status_code == 404, answer.text
    assert engine._load_token == 1 and _loader() == accounts["alice"].account_id
    assert run_as(accounts["bob"], access.resident_hidden, "diffusion", MODEL)
    assert clients["bob"].post(URL + "generate", json = {"prompt": "a cat"}).status_code != 200


def test_a_gated_base_the_request_does_not_name_is_not_joined(clients, accounts, engine):  # noqa: F811
    engine.base = "org/gated-base"
    assert clients["alice"].post(URL + "load", json = PICK).status_code == 200
    for repo in (MODEL, BASE):
        run_as(accounts["bob"], access.record_model_grant, repo)
    clients["bob"].post(URL + "load", json = PICK)
    assert engine._load_token == 2


def test_a_private_folder_is_not_joined(clients, accounts, engine, tmp_path):  # noqa: F811
    folder = tmp_path / "z-image"
    folder.mkdir()
    (folder / "z-image-q4.gguf").write_bytes(b"GGUF")
    pick = {"model_path": str(folder), "gguf_filename": "z-image-q4.gguf"}
    first = clients["unsloth"].post(URL + "load", json = pick)
    assert first.status_code == 200, first.text
    assert clients["bob"].post(URL + "load", json = pick).status_code == 404
    assert engine._load_token == 1 and _loader() == accounts["unsloth"].account_id
    assert clients["unsloth"].post(URL + "load", json = pick).status_code == 200
    assert engine._load_token == 1
