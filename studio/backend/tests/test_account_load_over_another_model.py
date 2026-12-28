# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""While an account loads its model, the engine still holds, and describes, the one that another account loaded."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_device as devices
import core.inference.diffusion_engine_router as router
import core.inference.gpu_arbiter as gpu_arbiter
import core.inference.media_keepwarm as keepwarm
import core.inference.video as video_module
from auth import policy
from core.inference import media_load_ids
from hub.services.models import account_access as access
from routes import inference
from state import active_generations
from test_account_inference_isolation import ALICE, BOB, OWNER, client_for
from test_diffusion_routes import _FakeBackend as _ImageFake
from test_diffusion_routes import _unloaded_status as _no_image
from test_video_routes import _FakeBackend as _VideoFake
from test_video_routes import _unloaded_status as _no_video
from utils.account_context import run_as

HIDDEN = {"loaded": True, "yours": False}


class _Slow:
    """As the real engines do it: the old model stays, and is in the answer, until the new one is in."""

    _state = None
    _load_token = 0
    loading: tuple = ()

    def begin_load(self, model_path, **_kwargs):
        self._load_token += 1
        self.loading = (model_path,)
        return self.status()

    def finish(self, failed = False):
        if not failed:
            self._state = types.SimpleNamespace(repo_id = self.loading[0], engine = "diffusers")
        self.loading = ()

    def status(self):
        if self._state is None:
            return dict(self.nothing)
        return {**self.nothing, "loaded": True, "repo_id": self._state.repo_id, "family": "f"}

    def load_progress(self):
        phase = "downloading" if self.loading else "ready" if self._state else None
        return {"phase": phase, "fraction": 0.25 if self.loading else 0.0, "error": None}


class _Image(_Slow, _ImageFake):
    nothing = {**_no_image()}

    @property
    def is_loaded(self):
        return self._state is not None


class _Video(_Slow, _VideoFake):
    nothing = {**_no_video()}


@pytest.fixture(params = ["images", "video"])
def studio(request, monkeypatch, tmp_path):
    kind = request.param
    slot = "diffusion" if kind == "images" else "video"
    backend = _Image() if kind == "images" else _Video()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    for name in (
        "_resident_accounts",
        "_resident_components",
        "_prior_resident_accounts",
        "_uncommitted_resident",
        "_uncommitted_components",
        "_resident_sharers",
    ):
        monkeypatch.setattr(access, name, {})
    monkeypatch.setattr(access, "require_model_access", lambda *_a, **_k: None)
    monkeypatch.setattr(access, "repo_is_public", lambda *_a, **_k: False)
    for name in ("_residents", "_accounts"):
        monkeypatch.setattr(gpu_arbiter, name, {})
    for name in ("_owner", "_owner_account", "_prior_account"):
        monkeypatch.setattr(gpu_arbiter, name, None)
    monkeypatch.setattr(router, "select_and_activate_engine", lambda *_a, **_k: backend)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: backend)
    monkeypatch.setattr(router, "predict_engine", lambda *_a, **_k: "diffusers")
    monkeypatch.setattr(router, "active_engine_name", lambda: "diffusers")
    monkeypatch.setattr(video_module, "get_video_backend", lambda: backend)
    monkeypatch.setattr(keepwarm, "engine_if_imported", lambda _slot: backend)
    cuda = types.SimpleNamespace(device = "cuda")
    monkeypatch.setattr(devices, "resolve_diffusion_device_target", lambda **_k: cuda)
    media_load_ids._reset_for_tests()
    active_generations.reset_for_tests()
    names = ("x/z-image", "unsloth/z-image") if slot == "diffusion" else ("a/ltx-2", "b/ltx-2")

    def ask(
        account,
        path,
        model = None,
    ):
        with client_for(account) as c:
            url = f"/api/inference/{kind}/{path}"
            body = {"model_path": model, "gguf_filename": "q.gguf"}
            r = c.post(url, json = body) if model else c.get(url)
        assert r.status_code == 200, r.text
        return r.json()

    yield types.SimpleNamespace(ask = ask, backend = backend, slot = slot, names = names)
    media_load_ids._reset_for_tests()


def _identity(answer):
    return {k: answer.get(k) for k in ("loaded", "yours", "repo_id", "phase")}


def _shown(model):
    return {"loaded": True, "yours": None, "repo_id": model, "phase": None}


def test_a_load_does_not_name_the_model_it_replaces(studio):
    ask, (old, new) = studio.ask, studio.names
    ask(ALICE, "load", old)
    studio.backend.finish()
    assert ask(BOB, "status") == HIDDEN
    answer = ask(BOB, "load", new)
    # what the load unloads is told without a name, as before
    kind = "image" if studio.slot == "diffusion" else "video"
    assert answer == {**HIDDEN, "evicted": [], "evicted_slots": [{"kind": kind, "model": ""}]}
    assert ask(BOB, "status") == HIDDEN
    task = "text-to-image" if studio.slot == "diffusion" else "text-to-video"
    assert run_as(BOB, inference._resident_media_status, task) is None
    # his progress stays, and nothing changes for the others
    assert ask(BOB, "load-progress")["phase"] == "downloading"
    assert ask(ALICE, "status") == ask(ALICE, "load-progress") == HIDDEN
    assert _identity(ask(OWNER, "status")) == _shown(old)
    studio.backend.finish()
    assert ask(BOB, "load-progress")["phase"] == "ready"
    assert _identity(ask(BOB, "status")) == _shown(new)
    assert run_as(BOB, inference._resident_media_status, task)["repo_id"] == new
    # over a model of his own he sees that one until the next is in
    assert _identity(ask(BOB, "load", old)) == _shown(new)
    assert _identity(ask(BOB, "status")) == _shown(new)


def test_a_failed_load_gives_the_model_back_to_its_account(studio):
    ask, (old, new) = studio.ask, studio.names
    ask(ALICE, "load", old)
    studio.backend.finish()
    ask(BOB, "load", new)
    studio.backend.finish(failed = True)
    # as the engines do it after a failed load
    assert run_as(BOB, gpu_arbiter.restore_owner_account, studio.slot) is True
    assert run_as(BOB, access.restore_resident_metadata, studio.slot) is True
    assert ask(BOB, "status") == HIDDEN
    assert _identity(ask(ALICE, "status")) == _shown(old)
    # and her next load is again one over her own model
    assert _identity(ask(ALICE, "load", new)) == _shown(old)


def test_the_owner_and_a_single_account_see_what_is_loaded(studio, monkeypatch):
    ask, (old, new) = studio.ask, studio.names
    ask(ALICE, "load", old)
    studio.backend.finish()
    assert _identity(ask(OWNER, "load", new)) == _shown(old)
    assert _identity(ask(OWNER, "status")) == _shown(old)
    studio.backend.finish()
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: False)
    assert _identity(ask(OWNER, "load", old)) == _shown(new)
    assert _identity(ask(OWNER, "status")) == _shown(new)
