# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A cached GGUF's size check reads the listing its request already has for that commit, and asks
the Hub in every other case."""

from __future__ import annotations

from types import SimpleNamespace

import huggingface_hub
import pytest

from core.inference.llama_cpp import _cached_candidate_matches_revision_size
from utils.models import model_config

REPO, COMMIT = "org/model-GGUF", "a" * 40
SHARDS = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    snap = tmp_path / COMMIT
    snap.mkdir()
    for name in SHARDS:
        (snap / name).write_bytes(b"x" * 10)
    state = SimpleNamespace(
        snap = snap, listed = {name: 10 for name in SHARDS}, sha = COMMIT, size = 10, asked = []
    )

    def model_info(_repo, **_kwargs):
        return SimpleNamespace(
            sha = state.sha,
            siblings = [SimpleNamespace(rfilename = n, size = s) for n, s in state.listed.items()],
        )

    def get_paths_info(
        _repo,
        paths,
        *,
        revision = None,
        token = None,
    ):
        state.asked.append((revision, token))
        return [SimpleNamespace(path = path, size = state.size) for path in paths]

    monkeypatch.setattr(huggingface_hub, "model_info", model_info)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", get_paths_info)
    return state


def _matches(
    hub,
    token = None,
    listing_token = None,
):
    candidate = (str(hub.snap / SHARDS[0]), SHARDS[0], SHARDS[1:], hub.snap)
    with model_config.shared_hub_model_info():
        model_config._hub_model_info(REPO, listing_token)
        return _cached_candidate_matches_revision_size(REPO, candidate, token)


def test_the_listing_of_the_same_commit_answers(hub):
    assert _matches(hub) is True
    assert hub.asked == []


@pytest.mark.parametrize("name", SHARDS)
def test_a_truncated_file_is_still_refused(hub, name):
    (hub.snap / name).write_bytes(b"x" * 9)
    assert _matches(hub) is False


def test_another_commits_listing_is_not_used(hub):
    hub.sha = "b" * 40
    hub.listed = {name: 99 for name in SHARDS}
    assert _matches(hub) is True
    assert hub.asked == [(COMMIT, None)]


def test_another_tokens_listing_is_not_used(hub):
    assert _matches(hub, token = "hf_a", listing_token = "hf_b") is True
    assert hub.asked == [(COMMIT, "hf_a")]


@pytest.mark.parametrize("listed", [{SHARDS[0]: 10}, {SHARDS[0]: 10, SHARDS[1]: None}, {}])
def test_an_incomplete_listing_asks_the_hub(hub, listed):
    hub.listed = listed
    assert _matches(hub) is True
    assert hub.asked == [(COMMIT, None)]
