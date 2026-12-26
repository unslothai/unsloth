# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""model.save_pretrained(push_to_hub = True, private = True) must not publish into an existing public repo."""

from types import SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub.utils import RepositoryNotFoundError

import unsloth.save as S

PUBLIC, PRIVATE, MISSING = "me/public", "me/private", "me/missing"


@pytest.fixture
def hub(monkeypatch):
    def repo_info(self, repo_id, **kwargs):
        if repo_id == MISSING:
            raise RepositoryNotFoundError("404", response = SimpleNamespace(headers = {}, request = None))
        return SimpleNamespace(private = repo_id == PRIVATE)

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(huggingface_hub, "whoami", lambda token = None: {"name": "me"})


class _Pushes:
    def __init__(self):
        self.uploads = []

    def push_to_hub(
        self,
        repo_id,
        *,
        private = None,
        token = None,
        tags = None,
    ):
        """Push."""
        self.uploads.append(repo_id)


class _Model(_Pushes):
    """The signature and Hub destination of transformers' PreTrainedModel.save_pretrained."""

    config = SimpleNamespace(_name_or_path = "base/model", model_type = "llama")

    def save_pretrained(
        self,
        save_directory,
        is_main_process = True,
        state_dict = None,
        push_to_hub = False,
        **kwargs,
    ):
        if push_to_hub:
            self.uploads.append(kwargs.get("repo_id") or save_directory.split("/")[-1])


class _Adapter(_Pushes):
    """PEFT: push_to_hub lands in **kwargs and nothing is uploaded."""

    config = _Model.config

    def save_pretrained(
        self,
        save_directory,
        safe_serialization = True,
        **kwargs,
    ):
        self.saved = save_directory


def _patched(cls):
    model = cls()
    S.patch_saving_functions(model)
    return model


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (("public",), dict(push_to_hub = True)),
        (("out/public/",), dict(push_to_hub = True)),
        (("out",), dict(push_to_hub = True, repo_id = PUBLIC)),
        (("public", True, None, True), {}),
        ((), dict(save_directory = "public", push_to_hub = True)),
    ],
)
def test_a_private_save_into_a_public_repo_is_refused(hub, args, kwargs):
    model = _patched(_Model)
    with pytest.raises(RuntimeError, match = "already exists and is public"):
        model.save_pretrained(*args, private = True, **kwargs)
    assert model.uploads == []


@pytest.mark.parametrize(
    "repo, private",
    [(PUBLIC, None), (PUBLIC, False), (PRIVATE, True), (MISSING, True), (MISSING, None)],
)
def test_other_saves_still_upload(hub, capsys, repo, private):
    model = _patched(_Model)
    model.save_pretrained("out", push_to_hub = True, repo_id = repo, private = private)
    assert model.uploads == [repo]
    assert "Could not confirm" not in capsys.readouterr().out


def test_a_local_save_never_asks_the_hub(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("a local save must not reach the Hub")

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", offline)
    monkeypatch.setattr(huggingface_hub, "whoami", offline)
    _patched(_Model).save_pretrained("public", private = True)
    adapter = _patched(_Adapter)
    adapter.save_pretrained("public", push_to_hub = True, private = True)
    assert adapter.saved == "public"


@pytest.mark.parametrize("repo", ["public", PUBLIC])
def test_a_private_tokenizer_push_into_a_public_repo_is_refused(hub, repo):
    tokenizer = _patched(_Pushes)
    with pytest.raises(RuntimeError, match = "already exists and is public"):
        tokenizer.push_to_hub(repo, private = True)
    assert tokenizer.uploads == []


@pytest.mark.parametrize("repo, private", [(PUBLIC, None), (PUBLIC, False), (PRIVATE, True)])
def test_other_tokenizer_pushes_still_upload(hub, repo, private):
    tokenizer = _patched(_Pushes)
    tokenizer.push_to_hub(repo, private = private)
    assert tokenizer.uploads == [repo]
