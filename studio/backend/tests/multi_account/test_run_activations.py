# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GET /runs/{id}/activations reads the caller's own studio.db."""

import routes.training_history as history
from storage.studio_db import create_run, delete_run, insert_activation_snapshot
from utils.account_context import AccountContext, run_as

ALICE = AccountContext("a" * 32, "alice")
BOB = AccountContext("b" * 32, "bob")
RUN = "job_alice_capture"


def _read(account, since_step = -1):
    records = run_as(
        account, history.get_training_run_activations, RUN, since_step, account.username
    )
    return records["records"]


def test_snapshots_belong_to_the_run_and_its_account(isolated_auth):
    run_as(ALICE, create_run, RUN, "unsloth/test", "data", "{}", "2026-01-01T00:00:00Z", 1)
    snapshot = {"channels": [0, 7], "pinned": [7], "layers": {"0": [0.5, None]}}
    for step in (0, 2, 4):
        run_as(ALICE, insert_activation_snapshot, RUN, step, snapshot)

    assert _read(BOB) == []
    assert _read(ALICE) == [{"step": step, **snapshot} for step in (0, 2, 4)]
    assert [r["step"] for r in _read(ALICE, 2)] == [4]

    run_as(ALICE, delete_run, RUN)
    assert _read(ALICE) == []
