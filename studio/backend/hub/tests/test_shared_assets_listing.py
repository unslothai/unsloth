# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared-assets rows carry the installed models that use them, matching the delete guard."""

from hub.services.models import cache_inventory, companion_cleanup
from hub.tests.test_companion_assets import _install, _isolated_state_root, _repo  # noqa: F401

GGUF = "unsloth/Qwen-Image-2.1-Turbo-GGUF"
TURBO_FP8 = "unsloth/Qwen-Image-2.1-Turbo-FP8"
FP8 = "unsloth/Qwen-Image-2.1-FP8"
# The Turbo base's folders as unsloth/Qwen-Image-2.1-Turbo-FP8 caches them, without its FP8 checkpoint.
TURBO_FOLDERS = [
    ("model_index.json", 578),
    ("processor/tokenizer.json", 11_422_650),
    ("scheduler/scheduler_config.json", 486),
    ("text_encoder/model.safetensors", 17_534_340_584),
    ("vae/diffusion_pytorch_model.safetensors", 675_508_656),
]


def _mikes_cache(monkeypatch):
    _install(
        monkeypatch,
        _repo(GGUF, [("qwen-image-2.1-turbo-Q4_K_M.gguf", 4_200_000_000)]),
        _repo(TURBO_FP8, TURBO_FOLDERS),
        _repo(FP8, [("vae/qwen_image_2.1_vae_bf16.safetensors", 680_000_000)]),
    )


def test_shared_assets_rows_name_the_model_that_uses_them(monkeypatch):
    _mikes_cache(monkeypatch)
    rows = cache_inventory._with_shared_by(
        [
            {"repo_id": TURBO_FP8, "companion_prefetch": True},
            {"repo_id": FP8, "companion_prefetch": True},
            {"repo_id": GGUF, "companion_prefetch": False},
        ]
    )
    assert rows[0]["shared_by"] == [GGUF]
    assert rows[1]["shared_by"] == [GGUF]
    assert "shared_by" not in rows[2]


def test_shared_by_matches_the_delete_guard(monkeypatch):
    _mikes_cache(monkeypatch)
    index = companion_cleanup.shared_by_index()
    for repo in (TURBO_FP8, FP8):
        assert companion_cleanup.shared_by_for(
            index, repo
        ) == companion_cleanup.companion_dependents(repo, ignore_repo_ids = [repo])


def test_no_shared_by_once_the_model_is_gone(monkeypatch):
    _install(monkeypatch, _repo(TURBO_FP8, TURBO_FOLDERS))
    rows = cache_inventory._with_shared_by([{"repo_id": TURBO_FP8, "companion_prefetch": True}])
    assert rows[0]["shared_by"] == []


def test_shared_assets_delete_lists_every_copy_of_the_model_using_them(monkeypatch):
    import asyncio

    _mikes_cache(monkeypatch)
    impact = asyncio.run(companion_cleanup.delete_impact_response(TURBO_FP8, None))
    assert impact["blocked_by"] == [GGUF]
    assert [row["repo_id"] for row in impact["delete_with"]] == [GGUF]

    # The same GGUF in a second cache folder also needs the assets, so both copies go.
    _install(
        monkeypatch,
        _repo(GGUF, [("qwen-image-2.1-turbo-Q4_K_M.gguf", 4_200_000_000)]),
        _repo(GGUF, [("qwen-image-2.1-turbo-Q2_K.gguf", 2_470_000_000)], cache = "/other"),
        _repo(TURBO_FP8, TURBO_FOLDERS),
    )
    impact = asyncio.run(companion_cleanup.delete_impact_response(TURBO_FP8, None))
    assert impact["blocked_by"] == [GGUF]
    assert [row["repo_id"] for row in impact["delete_with"]] == [GGUF, GGUF]


def test_local_listing_names_only_models_the_caller_can_see(monkeypatch):
    import asyncio
    from dataclasses import make_dataclass
    from types import SimpleNamespace

    from hub.schemas.inventory import LocalModelInfo, LocalModelListResponse
    from hub.services.models import local_inventory

    other = "someone/Qwen-Image-2.1-Turbo-GGUF"
    quant = [("qwen-image-2.1-turbo-Q4_K_M.gguf", 4_200_000_000)]
    Repo = type("Repo", (SimpleNamespace,), {"__hash__": object.__hash__})
    repos = [
        Repo(**vars(repo))
        for repo in (_repo(GGUF, quant), _repo(other, quant), _repo(TURBO_FP8, TURBO_FOLDERS))
    ]
    # The account filter copies each scan with dataclasses.replace and a frozenset of its repos.
    scans = [make_dataclass("Scan", ["repos"])(repos)]
    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: scans)
    row = LocalModelInfo(
        id = TURBO_FP8,
        model_id = TURBO_FP8,
        display_name = TURBO_FP8,
        path = "/hub/turbo-fp8",
        source = "hf_cache",
        companion_prefetch = True,
    )
    scanned = LocalModelListResponse(models_dir = "/models", models = [row])

    def listed(managed: bool) -> list[str]:
        def visible(rows, **_kwargs):
            return [r for r in rows if getattr(r, "repo_id", None) != other]

        access = SimpleNamespace(managed_account = lambda: managed, filter_model_rows = visible)
        monkeypatch.setattr(local_inventory, "_account_access", lambda: access)
        monkeypatch.setattr(cache_inventory, "_account_access", lambda: access)
        response = asyncio.run(local_inventory._account_local_response(scanned))
        return response.models[0].shared_by

    assert listed(managed = False) == sorted([GGUF, other])
    assert listed(managed = True) == [GGUF]
    # The scan result is shared between accounts, so it never carries names.
    assert scanned.models[0].shared_by == []


def test_cached_models_listing_runs_in_a_scan_memo(monkeypatch):
    import asyncio

    from utils.scan_memo import scan_memo_active

    active = []

    async def scan(*_args):
        active.append(scan_memo_active())
        return cache_inventory._CachedInventoryScan([], True)

    monkeypatch.setattr(cache_inventory, "_shared_cached_inventory_scan", scan)
    asyncio.run(cache_inventory.list_cached_models_response())
    assert active == [True]


def test_artifact_mirror_root_checkpoint_detection():
    from hub.services.models.cache_inventory import _holds_root_checkpoint

    folders_only = _repo(TURBO_FP8, TURBO_FOLDERS)
    with_fp8 = _repo(
        TURBO_FP8, TURBO_FOLDERS + [("Qwen-Image-2.1-Turbo-FP8.safetensors", 7_122_899_992)]
    )
    assert _holds_root_checkpoint(folders_only) is False
    assert _holds_root_checkpoint(with_fp8) is True


def test_both_listings_reuse_one_index_until_the_cache_changes(monkeypatch):
    calls = []
    real = companion_cleanup.companion_assets.required_companion_bases
    monkeypatch.setattr(
        companion_cleanup.companion_assets,
        "required_companion_bases",
        lambda *a, **k: calls.append(1) or real(*a, **k),
    )
    _mikes_cache(monkeypatch)
    first = companion_cleanup.shared_by_index()
    assert companion_cleanup.shared_by_index() == first
    assert len(calls) == 1

    # A finished delete or download is a new scan, so the index is worked out again.
    _install(monkeypatch, _repo(TURBO_FP8, TURBO_FOLDERS))
    assert companion_cleanup.shared_by_for(companion_cleanup.shared_by_index(), TURBO_FP8) == []
    assert len(calls) == 2
