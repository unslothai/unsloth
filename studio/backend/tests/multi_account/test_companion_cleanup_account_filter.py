# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

from hub.services.models import account_access as access
from hub.services.models import cache_inventory, companion_cleanup
from utils.account_context import AccountContext, OWNER, run_as

ALICE = AccountContext("a" * 32, "alice")


@dataclass(frozen = True)
class Scan:
    repos: frozenset


@dataclass(frozen = True)
class Repo:
    repo_id: str
    repo_type: str = "model"
    revisions: tuple = ()


def _repo(repo_id):
    return Repo(repo_id)


def test_managed_previews_see_only_visible_repos(monkeypatch):
    mine, theirs = _repo("alice/base"), _repo("bob/private-base")
    scans = [Scan(repos = frozenset({mine, theirs}))]
    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: scans)
    monkeypatch.setattr(
        access,
        "filter_model_rows",
        lambda rows, **_: [row for row in rows if row.repo_id.startswith("alice/")],
    )
    assert run_as(OWNER, companion_cleanup._account_scans) is scans
    filtered = run_as(ALICE, companion_cleanup._account_scans)
    assert [scan.repos for scan in filtered] == [frozenset({mine})]
    assert set(companion_cleanup._repos_by_id(filtered)) == {"alice/base"}


class Cached(SimpleNamespace):
    __hash__ = object.__hash__


def _cached(repo_id, name):
    file = SimpleNamespace(file_name = name, file_path = f"/{repo_id}/{name}", size_on_disk = 9)
    return Cached(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = f"/{repo_id}",
        revisions = [SimpleNamespace(snapshot_path = f"/{repo_id}", files = [file])],
    )


def test_parts_of_a_model_that_another_account_has_are_not_offered(monkeypatch, tmp_path):
    monkeypatch.setattr("utils.paths.storage_roots.cache_root", lambda: tmp_path)
    base = _cached("Tongyi-MAI/Z-Image-Turbo", "vae/diffusion_pytorch_model.safetensors")
    model = _cached("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf")
    monkeypatch.setattr(
        access, "filter_model_rows", lambda rows, **_: [r for r in rows if r is not model]
    )
    monkeypatch.setattr(
        companion_cleanup, "own_model_files", lambda *_a, **_k: companion_cleanup.OwnFiles()
    )

    def offered(*repos):
        scans = [Scan(repos = frozenset(repos))]
        monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: scans)
        found = run_as(ALICE, lambda: asyncio.run(companion_cleanup.orphan_companions_response()))
        return [row["repo_id"] for row in found["companions"]]

    assert offered(base) == [base.repo_id]
    assert offered(base, model) == []
