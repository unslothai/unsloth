# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import time

from utils.account_context import (
    OWNER,
    AccountContext,
    bind_account,
    current_account,
    reset_account,
)

from routes.data_recipe import jobs

ALICE = AccountContext("a1b2c3d4e5f6a7b8", "alice", "user")

PARTS = dict(
    job_id = "job-42",
    export_format = "jsonl",
    artifact_path = "recipe_my_run",
    filename = None,
)


def _mint_as(account):
    marker = bind_account(account)
    try:
        return jobs._sign_download_link(**PARTS)
    finally:
        reset_account(marker)


def _redeem(
    token,
    account_lookup = None,
    monkeypatch = None,
):
    if account_lookup is not None:
        import auth.storage
        monkeypatch.setattr(auth.storage, "get_account_by_id", account_lookup)

    async def drive():
        generator = jobs._authorize_dataset_download(request = None, token = token, **PARTS)
        seen = None
        async for _ in generator:
            seen = current_account()
            break
        await generator.aclose()
        return seen

    return asyncio.run(drive())


def test_a_managed_account_link_is_redeemed_as_that_account(monkeypatch):
    token = _mint_as(ALICE)
    seen = _redeem(
        token, lambda account_id: ALICE if account_id == ALICE.account_id else None, monkeypatch
    )
    assert seen == ALICE, "the link was redeemed under a different account than it was minted by"


def test_an_owner_link_is_redeemed_as_the_owner(monkeypatch):
    token = _mint_as(OWNER)
    seen = _redeem(token, lambda account_id: None, monkeypatch)
    assert seen == OWNER


def test_a_managed_link_dies_with_its_account(monkeypatch):
    token = _mint_as(ALICE)
    import auth.storage

    monkeypatch.setattr(auth.storage, "get_account_by_id", lambda account_id: None)
    assert jobs._download_link_account(token, **PARTS) is None


def test_one_accounts_link_does_not_verify_for_another(monkeypatch):
    token = _mint_as(ALICE)
    expiry, _account_id, signature = token.split(".", 2)
    forged = f"{expiry}.{'f' * 16}.{signature}"
    assert jobs._download_link_account(forged, **PARTS) is None


def test_the_owner_token_shape_is_not_accepted_for_a_managed_payload():
    owner_token = _mint_as(OWNER)
    expiry, _empty, signature = owner_token.split(".", 2)
    forged = f"{expiry}.{ALICE.account_id}.{signature}"
    assert jobs._download_link_account(forged, **PARTS) is None


def test_a_tampered_artifact_path_still_fails_the_mac():
    token = _mint_as(OWNER)
    other = dict(PARTS, artifact_path = "recipe_someone_elses_run")
    assert jobs._download_link_account(token, **other) is None


def test_the_account_lookup_is_offloaded_to_the_threadpool():
    import inspect

    source = inspect.getsource(jobs._authorize_dataset_download)
    assert "run_in_threadpool(" in source
    assert "_download_link_account(\n" not in source


def test_a_non_ascii_signature_is_rejected_rather_than_raising():
    """compare_digest raises TypeError on non-ASCII, which would become a 500."""
    for token in (f"{int(time.time()) + 60}.acct.ééé", "notanumber.acct.ééé"):
        assert jobs._download_link_account(token, **PARTS) is None


def test_the_signed_payload_is_injective_across_field_boundaries():
    """A plain separator join is ambiguous: the separator is legal inside the fields."""
    shifted_left = jobs._download_link_payload(
        account_id = ALICE.account_id,
        job_id = "j",
        export_format = "jsonl",
        artifact_path = "a",
        filename = "b\x1fc",
    )
    shifted_right = jobs._download_link_payload(
        account_id = ALICE.account_id,
        job_id = "j",
        export_format = "jsonl",
        artifact_path = "a\x1fb",
        filename = "c",
    )
    assert shifted_left != shifted_right
