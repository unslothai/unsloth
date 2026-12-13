# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Memory-manager factories: records, conflicts and persona profiles."""

from __future__ import annotations

from utils.account_context import run_as

from .factory_base import Factory, seeder
from .seed import SENTINEL

PROFILE_ID = "matrix-profile"


def _memory_connection():
    from core.memory import store
    from storage import studio_db

    conn = studio_db.get_connection()
    store.ensure_schema(conn)
    return store, conn


@seeder("memory-record")
def seed_memory_record(account) -> dict[str, str]:
    def create() -> str:
        store, conn = _memory_connection()
        try:
            record, _ = store.add(
                conn,
                scope = "personal",
                fact = SENTINEL,
                key = "matrix_fact",
                provenance = "user",
            )
            conn.commit()
            return record["id"]
        finally:
            conn.close()

    return {"record_id": run_as(account, create)}


@seeder("memory-conflict")
def seed_memory_conflict(account) -> dict[str, str]:
    def create() -> str:
        store, conn = _memory_connection()
        try:
            store.add(
                conn,
                scope = "personal",
                fact = SENTINEL,
                key = "matrix_conflict",
                pinned = True,
                provenance = "user",
            )
            store.add(
                conn,
                scope = "personal",
                fact = "Matrix conflict proposal.",
                key = "matrix_conflict",
            )
            conn.commit()
            conflicts = store.list_conflicts(conn)
            return str(conflicts[0]["id"])
        finally:
            conn.close()

    return {"conflict_id": run_as(account, create)}


@seeder("memory-profile")
def seed_memory_profile(account) -> dict[str, str]:
    def create() -> str:
        store, conn = _memory_connection()
        try:
            store.upsert_profile(conn, PROFILE_ID, "Matrix profile")
            conn.commit()
            return PROFILE_ID
        finally:
            conn.close()

    return {"profile_id": run_as(account, create)}


FACTORIES = {
    "routes.settings:DELETE:/memory/records/{record_id}": Factory(
        "memory-record", query = {"profile": "default", "revision": "1"}
    ),
    "routes.settings:POST:/memory/records/{record_id}/action": Factory(
        "memory-record",
        {"action": "pin", "revision": 1},
        fragment = SENTINEL,
        query = {"profile": "default"},
    ),
    "routes.settings:POST:/memory/conflicts/{conflict_id}/resolve": Factory(
        "memory-conflict", query = {"accept": "false", "profile": "default"}
    ),
    # A profile id is a per-account namespace: each account may own a profile
    # with the same id, so a non-owner request succeeds in its own database.
    "routes.settings:PUT:/memory/profiles/{profile_id}": Factory(
        "memory-profile",
        query = {"name": "Matrix profile edited"},
        owner = (200,),
        wrong = (200,),
        self_expected = (200,),
        reason = "profile ids are per-account namespaces, not cross-account object references",
    ),
}

SKIPPED: dict[str, str] = {}
