# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os


def test_a_keeper_left_while_faking_windows_is_still_closed(monkeypatch, tmp_path):
    from storage import rag_db
    monkeypatch.setattr(os, "name", "nt")
    rag_db._wal_keepers[(tmp_path / "rag.db").resolve()] = None
