# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Under the ModelScope source the update check reads Hugging Face's hashes, since the mirror lags."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from hub.services.models import gguf_variants as GV
from hub.utils.download_manifest import ExpectedFile
from hub.utils.gguf_plan import GgufVariantPlan

NAME = "Model-UD-Q4_K_XL.gguf"
OLD, NEW = "a" * 64, "b" * 64


def _requirement(sha):
    files = (ExpectedFile(path = NAME, size = 4096, sha256 = sha),)
    return GgufVariantPlan(
        main_filenames = frozenset({NAME}),
        target_filenames = (NAME,),
        main_hashes = frozenset({sha}),
        required_hashes = frozenset({sha}),
        companion_hashes = frozenset(),
        mmproj_filenames = frozenset(),
        mmproj_hashes = frozenset(),
        expected_files = files,
        main_size_bytes = 4096,
        download_size_bytes = 4096,
    )


@pytest.fixture(autouse = True)
def _fresh_cache():
    GV._HF_UPDATE_REQUIREMENTS.clear()
    yield
    GV._HF_UPDATE_REQUIREMENTS.clear()


def _source(monkeypatch, name):
    import utils.hub_settings as hs
    monkeypatch.setattr(hs, "active_source", lambda: name)
    monkeypatch.setattr(hs, "hugging_face_endpoint", lambda: "https://hf.example")


def _hub(monkeypatch, *, fail = False):
    calls = []

    class FakeApi:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def model_info(self, repo_id, **kwargs):
            calls.append(("info", repo_id, kwargs))
            if fail:
                raise OSError("offline")
            return SimpleNamespace(siblings = ["sibling"])

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    monkeypatch.setattr(
        GV, "_build_gguf_variant_requirements", lambda siblings: {"ud-q4_k_xl": _requirement(NEW)}
    )
    return calls


def test_hugging_face_source_keeps_the_normal_requirements(monkeypatch):
    _source(monkeypatch, "huggingface")
    calls = _hub(monkeypatch)
    assert GV._hf_update_requirements("org/repo") is None
    assert calls == []


def test_modelscope_source_reads_hugging_face_anonymously_with_a_short_timeout(monkeypatch):
    _source(monkeypatch, "modelscope")
    calls = _hub(monkeypatch)
    found = GV._hf_update_requirements("org/repo")
    assert set(found) == {"ud-q4_k_xl"}
    assert calls[0] == ("init", {"endpoint": "https://hf.example", "token": False})
    assert calls[1][2]["files_metadata"] is True
    assert calls[1][2]["timeout"] == GV._HF_UPDATE_TIMEOUT_SECONDS


def test_the_answer_is_kept_so_repeat_listings_cost_no_request(monkeypatch):
    _source(monkeypatch, "modelscope")
    calls = _hub(monkeypatch)
    GV._hf_update_requirements("org/repo")
    GV._hf_update_requirements("ORG/repo")
    assert [c[0] for c in calls].count("info") == 1


def test_a_failed_lookup_claims_no_update_and_is_not_retried_at_once(monkeypatch):
    _source(monkeypatch, "modelscope")
    calls = _hub(monkeypatch, fail = True)
    assert GV._hf_update_requirements("org/repo") == {}
    assert GV._hf_update_requirements("org/repo") == {}
    assert [c[0] for c in calls].count("info") == 1
    local = {NAME: {OLD}}
    assert GV._variant_update_available_from_requirement(local, None, "UD-Q4_K_XL") is False


def test_a_failed_lookup_is_retried_after_its_ttl(monkeypatch):
    _source(monkeypatch, "modelscope")
    calls = _hub(monkeypatch, fail = True)
    GV._hf_update_requirements("org/repo")
    key = "org/repo"
    known, stamp = GV._HF_UPDATE_REQUIREMENTS[key]
    GV._HF_UPDATE_REQUIREMENTS[key] = (known, stamp - GV._HF_UPDATE_NEG_TTL - 1)
    GV._hf_update_requirements("org/repo")
    assert [c[0] for c in calls].count("info") == 2


def test_a_newer_hugging_face_hash_flags_the_old_download(monkeypatch):
    _source(monkeypatch, "modelscope")
    _hub(monkeypatch)
    requirement = GV._hf_update_requirements("org/repo")["ud-q4_k_xl"]
    assert (
        GV._variant_update_available_from_requirement({NAME: {OLD}}, requirement, "UD-Q4_K_XL")
        is True
    )
    assert (
        GV._variant_update_available_from_requirement({NAME: {NEW}}, requirement, "UD-Q4_K_XL")
        is False
    )
