# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A hosted editor's tools run only for the owner signed in to the UI, on a set up host, with tools on."""

from __future__ import annotations

import importlib

import pytest

from utils.account_context import ROLE_OWNER, ROLE_USER, AccountContext, run_as

_SIGNED_IN_OWNER = AccountContext("owner", "owner", ROLE_OWNER, credential_gen = "g")


@pytest.mark.parametrize("editor", ["blender", "godot", "unity", "unreal"])
def test_only_a_signed_in_owner_may_use_the_tools(monkeypatch, editor):
    hosted = importlib.import_module(f"integrations.{editor}.hosted")
    monkeypatch.setattr(hosted, "configured", lambda: True)
    monkeypatch.setattr(hosted, "get_tool_policy", lambda: None)
    assert run_as(_SIGNED_IN_OWNER, hosted.authorized) is True
    for account in [
        AccountContext("owner", "owner", ROLE_OWNER),
        AccountContext("owner", "owner", ROLE_OWNER, credential_gen = "g", via_api_key = True),
        AccountContext("u", "u", ROLE_USER, credential_gen = "g"),
    ]:
        assert run_as(account, hosted.authorized) is False

    monkeypatch.setattr(hosted, "get_tool_policy", lambda: False)
    assert run_as(_SIGNED_IN_OWNER, hosted.authorized) is False
    monkeypatch.setattr(hosted, "get_tool_policy", lambda: True)
    monkeypatch.setattr(hosted, "configured", lambda: False)
    assert run_as(_SIGNED_IN_OWNER, hosted.authorized) is False
