# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cached model tags must serialize as a list, never null."""

from hub.schemas.inventory import CachedModelRepo


def test_missing_tags_serialize_as_empty_list():
    assert CachedModelRepo(repo_id = "microsoft/wavlm-base-plus-sv").model_dump()["tags"] == []


def test_null_tags_serialize_as_empty_list():
    row = CachedModelRepo(repo_id = "microsoft/wavlm-base-plus-sv", tags = None)
    assert row.model_dump()["tags"] == []


def test_populated_tags_are_kept():
    row = CachedModelRepo(repo_id = "org/model", tags = ["gguf", "chat"])
    assert row.model_dump()["tags"] == ["gguf", "chat"]
