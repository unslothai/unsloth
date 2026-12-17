# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared-assets rows carry the installed models that use them, matching the delete guard."""

from hub.services.models import cache_inventory, companion_cleanup
from hub.tests.test_companion_assets import _install, _isolated_state_root, _repo  # noqa: F401

GGUF = "unsloth/Qwen-Image-2.1-Turbo-GGUF"
TURBO_FP8 = "unsloth/Qwen-Image-2.1-Turbo-FP8"
FP8 = "unsloth/Qwen-Image-2.1-FP8"
# The Turbo base's folders as cached from unsloth/Qwen-Image-2.1-Turbo-FP8, without its FP8 checkpoint.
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


def test_combined_delete_is_offered_only_for_single_copies(monkeypatch):
    import asyncio

    _mikes_cache(monkeypatch)
    impact = asyncio.run(companion_cleanup.delete_impact_response(TURBO_FP8, None))
    assert impact["blocked_by"] == [GGUF]
    assert impact["blocked_by_single_copy"] is True

    # The same GGUF in a second cache folder: an unscoped delete could hit either copy.
    _install(
        monkeypatch,
        _repo(GGUF, [("qwen-image-2.1-turbo-Q4_K_M.gguf", 4_200_000_000)]),
        _repo(GGUF, [("qwen-image-2.1-turbo-Q2_K.gguf", 2_470_000_000)], cache = "/other"),
        _repo(TURBO_FP8, TURBO_FOLDERS),
    )
    impact = asyncio.run(companion_cleanup.delete_impact_response(TURBO_FP8, None))
    assert impact["blocked_by"] == [GGUF]
    assert impact["blocked_by_single_copy"] is False


def test_companion_entries_report_their_copies(monkeypatch):
    import asyncio

    _install(
        monkeypatch,
        _repo(GGUF, [("qwen-image-2.1-turbo-Q4_K_M.gguf", 4_200_000_000)]),
        _repo(TURBO_FP8, TURBO_FOLDERS),
        _repo(TURBO_FP8, TURBO_FOLDERS, cache = "/other"),
    )
    impact = asyncio.run(companion_cleanup.delete_impact_response(GGUF, None))
    assert TURBO_FP8 in [c["repo_id"] for c in impact["freeable_companions"]]
    assert impact["multi_copy_companions"] == [TURBO_FP8]


def test_artifact_mirror_root_checkpoint_detection():
    from hub.services.models.cache_inventory import _holds_root_checkpoint

    folders_only = _repo(TURBO_FP8, TURBO_FOLDERS)
    with_fp8 = _repo(
        TURBO_FP8, TURBO_FOLDERS + [("Qwen-Image-2.1-Turbo-FP8.safetensors", 7_122_899_992)]
    )
    assert _holds_root_checkpoint(folders_only) is False
    assert _holds_root_checkpoint(with_fp8) is True
