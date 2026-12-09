# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Update-available cue reads already-fetched sibling metadata, with no second Hub call."""

import asyncio
import hashlib
import os
import sys
import types
from types import SimpleNamespace

if "structlog" not in sys.modules:

    class _DummyLogger:
        def __getattr__(self, _name):
            return lambda *a, **k: None

    sys.modules["structlog"] = types.SimpleNamespace(
        BoundLogger = _DummyLogger, get_logger = lambda *a, **k: _DummyLogger()
    )

import pytest
from hub.services.models import cache_inventory as CI
from hub.services.models import deletion as D
from hub.services.models import gguf_variants as GV


def _variants():
    return [
        SimpleNamespace(
            filename = "model-Q4_K_M.gguf",
            quant = "Q4_K_M",
            display_label = None,
            size_bytes = 1000,
        ),
        SimpleNamespace(
            filename = "model-Q8_0.gguf",
            quant = "Q8_0",
            display_label = None,
            size_bytes = 2000,
        ),
    ]


def _seed_cache(tmp_path, repo_id, blob_ids, gguf_files):
    repo = tmp_path / f"models--{repo_id.replace('/', '--')}"
    snap = repo / "snapshots" / ("a" * 40)
    snap.mkdir(parents = True, exist_ok = True)
    for name, size in gguf_files.items():
        (snap / name).write_bytes(b"\0" * size)
    blobs = repo / "blobs"
    blobs.mkdir(exist_ok = True)
    for b in blob_ids:
        (blobs / b).write_bytes(b"x")
    return repo, snap, blobs


@pytest.fixture
def patch_hub_gguf(monkeypatch):
    """Patch GGUF listing and cache scans for sibling-derived update checks."""

    def _sibling(
        path: str,
        size: int,
        sha = None,
        *,
        lfs_dict = False,
        blob_id = None,
    ):
        if lfs_dict:
            lfs = {"sha256": sha} if sha else {}
        else:
            lfs = SimpleNamespace(sha256 = sha) if sha else None
        return SimpleNamespace(rfilename = path, size = size, lfs = lfs, blob_id = blob_id)

    def _repo_info(repo_id: str, repo_path, files: list[tuple[str, str]]):
        return SimpleNamespace(
            repo_id = repo_id,
            repo_type = "model",
            repo_path = repo_path,
            revisions = [
                SimpleNamespace(
                    files = [
                        SimpleNamespace(
                            file_name = name,
                            blob_path = str(repo_path / "blobs" / blob),
                        )
                        for name, blob in files
                    ]
                )
            ],
        )

    def _apply(tmp_path, repo_id: str, *, local_blob: str, remote_sibling):
        with GV._VARIANT_HASH_LOCK:
            GV._VARIANT_HASH_CACHE.clear()
            GV._VARIANT_REQUIREMENT_CACHE.clear()
            GV._VARIANT_REQUIREMENT_NEG_CACHE.clear()
        repo, snap, _blobs = _seed_cache(
            tmp_path,
            repo_id,
            blob_ids = [local_blob],
            gguf_files = {"model-Q4_K_M.gguf": 1000},
        )
        monkeypatch.setattr(
            "utils.hf_cache_settings.get_hf_cache_paths",
            lambda: SimpleNamespace(hub_cache = tmp_path),
        )
        monkeypatch.setattr(
            GV,
            "list_gguf_variants",
            lambda r, hf_token = None: (_variants(), False, [remote_sibling]),
            raising = True,
        )
        monkeypatch.setattr(
            GV,
            "iter_hf_cache_snapshots",
            lambda _repo_id, root = None: [snap],
        )
        monkeypatch.setattr(
            CI,
            "all_hf_cache_scans",
            lambda: [
                SimpleNamespace(
                    repos = [
                        _repo_info(
                            repo_id,
                            repo,
                            [("model-Q4_K_M.gguf", local_blob)],
                        )
                    ]
                )
            ],
        )

    return SimpleNamespace(apply = _apply, sibling = _sibling)


def _call(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def test_variant_update_check_missing_remote_blob_id_is_not_phantom_update(
    tmp_path, patch_hub_gguf
):
    """Missing sha/blob metadata is unknown, not update_available=True."""
    repo = "unsloth/gemma-3-4b-it-GGUF"
    patch_hub_gguf.apply(
        tmp_path,
        repo,
        local_blob = "oldsha",
        remote_sibling = patch_hub_gguf.sibling("model-Q4_K_M.gguf", 1000, None),
    )
    resp = _call(GV.get_gguf_variants_response(repo))
    assert len(resp.variants) == 2
    q4 = next(v for v in resp.variants if v.quant == "Q4_K_M")
    assert q4.downloaded is True
    assert q4.update_available is False


def test_variant_update_check_detects_update_from_existing_siblings(tmp_path, patch_hub_gguf):
    repo = "unsloth/gemma-3-4b-it-GGUF"
    patch_hub_gguf.apply(
        tmp_path,
        repo,
        local_blob = "oldsha",
        remote_sibling = patch_hub_gguf.sibling("model-Q4_K_M.gguf", 1000, "NEWsha"),
    )
    resp = _call(GV.get_gguf_variants_response(repo))
    q4 = next(v for v in resp.variants if v.quant == "Q4_K_M")
    assert q4.update_available is True


def test_variant_update_check_no_update_when_blob_matches(tmp_path, patch_hub_gguf):
    repo = "unsloth/gemma-3-4b-it-GGUF"
    patch_hub_gguf.apply(
        tmp_path,
        repo,
        local_blob = "samesha",
        remote_sibling = patch_hub_gguf.sibling("model-Q4_K_M.gguf", 1000, "samesha"),
    )
    resp = _call(GV.get_gguf_variants_response(repo))
    q4 = next(v for v in resp.variants if v.quant == "Q4_K_M")
    assert q4.update_available is False


@pytest.mark.parametrize(
    ("companion_path", "has_vision"),
    [
        ("mmproj-F16.gguf", True),
        ("mtp-drafter-Q8_0.gguf", False),
    ],
)
def test_variant_update_check_detects_companion_only_update(
    monkeypatch, tmp_path, patch_hub_gguf, companion_path, has_vision
):
    repo_id = "unsloth/gemma-4-GGUF"
    with GV._VARIANT_HASH_LOCK:
        GV._VARIANT_HASH_CACHE.clear()
        GV._VARIANT_REQUIREMENT_CACHE.clear()
        GV._VARIANT_REQUIREMENT_NEG_CACHE.clear()
    repo, snap, _blobs = _seed_cache(
        tmp_path,
        repo_id,
        blob_ids = ["mainsha", "old-companion"],
        gguf_files = {
            "model-Q4_K_M.gguf": 1000,
            companion_path: 100,
        },
    )
    monkeypatch.setattr(
        "utils.hf_cache_settings.get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = tmp_path),
    )
    siblings = [
        patch_hub_gguf.sibling("model-Q4_K_M.gguf", 1000, "mainsha"),
        patch_hub_gguf.sibling(companion_path, 100, "new-companion"),
    ]
    monkeypatch.setattr(
        GV,
        "list_gguf_variants",
        lambda r, hf_token = None: (_variants(), has_vision, siblings),
        raising = True,
    )
    monkeypatch.setattr(
        GV,
        "iter_hf_cache_snapshots",
        lambda _repo_id, root = None: [snap],
    )
    monkeypatch.setattr(
        CI,
        "all_hf_cache_scans",
        lambda: [
            SimpleNamespace(
                repos = [
                    SimpleNamespace(
                        repo_id = repo_id,
                        repo_type = "model",
                        repo_path = repo,
                        revisions = [
                            SimpleNamespace(
                                files = [
                                    SimpleNamespace(
                                        file_name = "model-Q4_K_M.gguf",
                                        blob_path = str(repo / "blobs" / "mainsha"),
                                    ),
                                    SimpleNamespace(
                                        file_name = companion_path,
                                        blob_path = str(repo / "blobs" / "old-companion"),
                                    ),
                                ]
                            )
                        ],
                    )
                ]
            )
        ],
    )

    resp = _call(GV.get_gguf_variants_response(repo_id))
    q4 = next(v for v in resp.variants if v.quant == "Q4_K_M")

    assert q4.downloaded is True
    assert q4.update_available is True


def test_variant_update_check_accepts_lfs_dict_and_blob_id_fallback(tmp_path, patch_hub_gguf):
    repo = "unsloth/gemma-3-4b-it-GGUF"
    patch_hub_gguf.apply(
        tmp_path,
        repo,
        local_blob = "dictsha",
        remote_sibling = patch_hub_gguf.sibling(
            "model-Q4_K_M.gguf",
            1000,
            "dictsha",
            lfs_dict = True,
        ),
    )
    resp = _call(GV.get_gguf_variants_response(repo))
    assert next(v for v in resp.variants if v.quant == "Q4_K_M").update_available is False

    patch_hub_gguf.apply(
        tmp_path,
        repo,
        local_blob = "blobid",
        remote_sibling = patch_hub_gguf.sibling(
            "model-Q4_K_M.gguf",
            1000,
            None,
            blob_id = "blobid",
        ),
    )
    resp = _call(GV.get_gguf_variants_response(repo))
    assert next(v for v in resp.variants if v.quant == "Q4_K_M").update_available is False


def test_cached_model_scan_keeps_local_safetensors_repo(monkeypatch, tmp_path):
    repo_path = tmp_path / "models--Org--SafeTensorRepo"
    repo = SimpleNamespace(
        repo_id = "Org/SafeTensorRepo",
        repo_type = "model",
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                files = [
                    SimpleNamespace(
                        file_name = "config.json",
                        size_on_disk = 10,
                        blob_path = None,
                    ),
                    SimpleNamespace(
                        file_name = "model.safetensors",
                        size_on_disk = 100,
                        blob_path = str(repo_path / "blobs" / "modelsha"),
                        blob_last_modified = 3_000.0,
                    ),
                ]
            )
        ],
    )
    monkeypatch.setattr(
        CI,
        "all_hf_cache_scans",
        lambda: [SimpleNamespace(repos = [repo])],
    )
    monkeypatch.setattr(
        CI.hf_cache_scan,
        "is_snapshot_partial",
        lambda *args, **kwargs: False,
    )

    rows = CI._scan_cached_models()

    assert len(rows) == 1
    assert rows[0]["repo_id"] == "Org/SafeTensorRepo"
    assert rows[0]["model_format"] == "safetensors"
    assert rows[0]["size_bytes"] == 100
    assert rows[0]["last_modified"] == 3_000.0


def test_cached_gguf_scan_keeps_download_timestamp(monkeypatch, tmp_path):
    repo_path = tmp_path / "models--Org--GgufRepo"
    repo = SimpleNamespace(
        repo_id = "Org/GgufRepo",
        repo_type = "model",
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                files = [
                    SimpleNamespace(
                        file_name = "model-Q4_K_M.gguf",
                        size_on_disk = 100,
                        blob_path = None,
                        blob_last_modified = 5_000.0,
                    ),
                ]
            )
        ],
    )
    monkeypatch.setattr(
        CI,
        "all_hf_cache_scans",
        lambda: [SimpleNamespace(repos = [repo])],
    )
    monkeypatch.setattr(
        CI.hf_cache_scan,
        "is_gguf_repo_partial",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        CI,
        "_gguf_variant_state_summary",
        lambda _repo_id, **_kwargs: (False, 0),
    )

    rows = CI._scan_cached_gguf()

    assert len(rows) == 1
    assert rows[0]["repo_id"] == "Org/GgufRepo"
    assert rows[0]["model_format"] == "gguf"
    assert rows[0]["size_bytes"] == 100
    assert rows[0]["last_modified"] == 5_000.0


def test_cached_model_scan_surfaces_custom_whisper_repo_as_asr(monkeypatch, tmp_path):
    """The Audio page manages STT downloads off the same inventory, so a cached Whisper repo
    is emitted as an ASR row. Chat never offers it: the row carries can_chat False."""
    repo_path = tmp_path / "models--Org--CustomWhisper"
    snapshot = repo_path / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    (snapshot / "config.json").write_text(
        '{"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]}'
    )
    repo = SimpleNamespace(
        repo_id = "Org/CustomWhisper",
        repo_type = "model",
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                files = [
                    SimpleNamespace(
                        file_name = "config.json",
                        size_on_disk = 10,
                        blob_path = None,
                    ),
                    SimpleNamespace(
                        file_name = "model.safetensors",
                        size_on_disk = 100,
                        blob_path = str(repo_path / "blobs" / "modelsha"),
                    ),
                ]
            )
        ],
    )
    monkeypatch.setattr(
        CI,
        "all_hf_cache_scans",
        lambda: [SimpleNamespace(repos = [repo])],
    )
    monkeypatch.setattr(
        CI,
        "_cached_model_snapshot_path",
        lambda _repo_path: snapshot,
    )
    monkeypatch.setattr(
        CI.hf_cache_scan,
        "is_snapshot_partial",
        lambda *args, **kwargs: False,
    )

    rows = CI._scan_cached_models()
    assert [row["repo_id"] for row in rows] == ["Org/CustomWhisper"]
    assert rows[0]["task"] == "automatic-speech-recognition"
    assert rows[0]["capabilities"]["can_chat"] is False


def test_force_download_is_forwarded_through_the_shim(monkeypatch):
    """The shim's contract is to forward force_download unchanged to the shared helper (which owns the
    cache-first early-return and bypass). Verify both False and True reach it (X2/F2)."""
    import utils.hf_xet_fallback as X

    seen = []

    def fake_shared(repo_id, filename, token, **kwargs):
        seen.append(kwargs.get("force_download"))
        return "/downloaded/path"

    monkeypatch.setattr(X, "_shared_hf_hub_download_with_xet_fallback", fake_shared, raising = True)

    X.hf_hub_download_with_xet_fallback(
        "unsloth/repo", "model.gguf", token = None, force_download = False
    )
    X.hf_hub_download_with_xet_fallback(
        "unsloth/repo", "model.gguf", token = None, force_download = True
    )
    assert seen == [False, True]


# A re-download leaves old and new snapshots, so one gguf resolves to several blobs.


def _rev(*files):
    return SimpleNamespace(
        files = [SimpleNamespace(file_name = name, blob_path = f"/blobs/{blob}") for name, blob in files]
    )


def test_repo_gguf_blob_map_collects_all_revision_blobs():
    """Every cached revision's blob for a GGUF is kept, not collapsed to one arbitrary blob."""
    repo_info = SimpleNamespace(
        repo_path = "/",
        revisions = [
            _rev(("lfm2-350m-q4_k_m.gguf", "OLDsha")),
            _rev(("lfm2-350m-q4_k_m.gguf", "NEWsha")),
        ],
    )
    assert CI._repo_gguf_blob_map(repo_info) == {"lfm2-350m-q4_k_m.gguf": {"OLDsha", "NEWsha"}}


# No symlink privilege (Windows): blob is moved into snapshots/, so blob_path is the snapshot file.


def _rev_no_symlink(*files):
    """A revision whose GGUFs were MOVED into snapshots/ (no blobs/ entry)."""
    return SimpleNamespace(
        files = [
            SimpleNamespace(
                file_name = name,
                blob_path = f"/hf/models--org--repo/snapshots/{'a' * 40}/{name}",
                size_on_disk = size,
            )
            for name, size in files
        ]
    )


def _requirement(*expected):
    from hub.utils.download_manifest import ExpectedFile
    from hub.utils.gguf_plan import GgufVariantPlan

    expected_files = tuple(
        ExpectedFile(path = path, size = size, sha256 = sha) for path, size, sha in expected
    )
    return GgufVariantPlan(
        main_filenames = frozenset(e.path for e in expected_files),
        target_filenames = tuple(e.path for e in expected_files),
        main_hashes = frozenset(e.sha256 for e in expected_files if e.sha256),
        required_hashes = frozenset(e.sha256 for e in expected_files if e.sha256),
        companion_hashes = frozenset(),
        mmproj_filenames = frozenset(),
        mmproj_hashes = frozenset(),
        expected_files = expected_files,
        main_size_bytes = sum(e.size for e in expected_files),
        download_size_bytes = sum(e.size for e in expected_files),
    )


def test_repo_gguf_blob_map_uses_size_identity_when_cache_has_no_blob():
    """A snapshot-resident GGUF gets a size identity, never its filename recorded as a hash."""
    repo_info = SimpleNamespace(
        repo_path = "/hf/models--org--repo",
        revisions = [_rev_no_symlink(("model-Q4_K_M.gguf", 4096))],
    )

    assert CI._repo_gguf_blob_map(repo_info) == {
        "model-Q4_K_M.gguf": {CI.local_size_identity(4096)}
    }


def test_repo_gguf_blob_map_skips_snapshot_file_with_unknown_size():
    """No blob and no readable size means no identity, not a filename masquerading as a hash."""
    repo_info = SimpleNamespace(
        repo_path = "/hf/models--org--repo",
        revisions = [_rev_no_symlink(("model-Q4_K_M.gguf", 0))],
    )

    assert CI._repo_gguf_blob_map(repo_info) == {}


def test_repo_gguf_blob_map_ignores_repo_blobs_subdir_on_no_symlink():
    """A repo's own blobs/ folder is not the cache blob store, so its GGUF gets a size identity."""
    repo_path = "/hf/models--org--repo"
    repo_info = SimpleNamespace(
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                files = [
                    SimpleNamespace(
                        file_name = "model-Q4_K_M.gguf",
                        blob_path = f"{repo_path}/snapshots/{'a' * 40}/blobs/model-Q4_K_M.gguf",
                        size_on_disk = 4096,
                    )
                ]
            )
        ],
    )

    assert CI._repo_gguf_blob_map(repo_info) == {
        "model-Q4_K_M.gguf": {CI.local_size_identity(4096)}
    }


def test_no_symlink_cache_matching_remote_size_reports_no_update():
    """The #7060 repro: a GGUF stored directly in snapshots/ whose size matches the
    remote is CURRENT, and must not show a phantom 'update available'."""
    local_blobs = {"model-Q4_K_M.gguf": {CI.local_size_identity(4096)}}
    requirement = _requirement(("model-Q4_K_M.gguf", 4096, "REMOTEsha256"))

    assert (
        GV._variant_update_available_from_requirement(local_blobs, requirement, "Q4_K_M") is False
    )


def test_no_symlink_cache_with_different_remote_size_still_reports_update():
    """A genuine upstream change is still detected in the no-symlink layout."""
    local_blobs = {"model-Q4_K_M.gguf": {CI.local_size_identity(4096)}}
    requirement = _requirement(("model-Q4_K_M.gguf", 8192, "REMOTEsha256"))

    assert GV._variant_update_available_from_requirement(local_blobs, requirement, "Q4_K_M") is True


def test_symlinked_cache_with_stale_blob_still_reports_update():
    """A blob that mismatches the remote sha256 is stale; size identity must not rescue it."""
    local_blobs = {"model-Q4_K_M.gguf": {"OLDsha"}}
    requirement = _requirement(("model-Q4_K_M.gguf", 4096, "NEWsha"))

    assert GV._variant_update_available_from_requirement(local_blobs, requirement, "Q4_K_M") is True


def test_symlinked_cache_with_current_blob_reports_no_update():
    """The blob-hash path is untouched: a matching blob is current."""
    local_blobs = {"model-Q4_K_M.gguf": {"OLDsha", "NEWsha"}}
    requirement = _requirement(("model-Q4_K_M.gguf", 4096, "NEWsha"))

    assert (
        GV._variant_update_available_from_requirement(local_blobs, requirement, "Q4_K_M") is False
    )


@pytest.mark.parametrize(
    ("layout", "local_sha", "remote_size", "update_available"),
    [
        ("snapshot-file", "OLDsha", 1000, True),
        ("snapshot-file", "NEWsha", 1000, False),
        ("blob", "OLDsha", 1000, True),
        ("blob", "NEWsha", 1000, False),
        ("snapshot-file", "OLDsha", 2000, False),
    ],
)
def test_no_symlink_cache_offers_same_size_update(
    monkeypatch, tmp_path, layout, local_sha, remote_size, update_available
):
    repo_id = "unsloth/repo-GGUF"
    name = "model-Q4_K_M.gguf"
    commit = hashlib.sha1(str(tmp_path).encode()).hexdigest()
    repo_path = tmp_path / "models--unsloth--repo-GGUF"
    snap = repo_path / "snapshots" / commit
    snap.mkdir(parents = True)
    (repo_path / "blobs").mkdir()
    payload = b"GGUF" + b"\0" * 996
    if layout == "blob":
        blob_path = repo_path / "blobs" / local_sha
        blob_path.write_bytes(payload)
        (snap / name).symlink_to(blob_path)
    else:
        blob_path = snap / name
        blob_path.write_bytes(payload)
    with GV._VARIANT_HASH_LOCK:
        GV._VARIANT_HASH_CACHE.clear()
        GV._VARIANT_REQUIREMENT_CACHE.clear()
        GV._VARIANT_REQUIREMENT_NEG_CACHE.clear()
    repo_info = SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                commit_hash = commit,
                files = [
                    SimpleNamespace(
                        file_name = name,
                        file_path = str(snap / name),
                        blob_path = str(blob_path),
                        size_on_disk = len(payload),
                    )
                ],
            )
        ],
    )
    variant = SimpleNamespace(
        filename = name, quant = "Q4_K_M", display_label = None, size_bytes = remote_size
    )
    remote = SimpleNamespace(rfilename = name, size = remote_size, lfs = {"sha256": "NEWsha"})
    monkeypatch.setattr(
        "utils.hf_cache_settings.get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = tmp_path),
    )
    monkeypatch.setattr(
        GV, "list_gguf_variants", lambda r, hf_token = None: ([variant], False, [remote])
    )
    monkeypatch.setattr(GV, "iter_hf_cache_snapshots", lambda _repo_id, root = None: [snap])
    monkeypatch.setattr(CI, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo_info])])
    revisions = []

    def model_info(
        _self,
        repo,
        revision = None,
        **_kwargs,
    ):
        revisions.append(revision)
        sibling = SimpleNamespace(rfilename = name, size = len(payload), lfs = {"sha256": local_sha})
        return SimpleNamespace(sha = revision, siblings = [sibling])

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", model_info)

    _call(GV.get_gguf_variants_response(repo_id, offline = True))
    _call(GV.get_gguf_variants_response(repo_id, prefer_local_cache = True))
    assert revisions == []
    for _ in range(2):
        q4 = _call(GV.get_gguf_variants_response(repo_id)).variants[0]
        assert q4.update_available is update_available
    assert len(revisions) == (0 if layout == "blob" else 1)


def test_reclaim_replaced_gguf_variant_prunes_old_revision_only(monkeypatch, tmp_path):
    """A verified update prunes old same-variant files; new hash and siblings stay cached."""
    repo_id = "org/repo-GGUF"
    repo_path = tmp_path / "models--org--repo-GGUF"
    old_snap = repo_path / "snapshots" / ("a" * 40) / "model-Q4_K_M.gguf"
    new_snap = repo_path / "snapshots" / ("b" * 40) / "model-Q4_K_M.gguf"
    sibling_snap = repo_path / "snapshots" / ("b" * 40) / "model-Q8_0.gguf"
    old_blob = repo_path / "blobs" / "OLDsha"
    new_blob = repo_path / "blobs" / "NEWsha"
    sibling_blob = repo_path / "blobs" / "Q8sha"
    for path, payload in (
        (old_snap, b"old"),
        (new_snap, b"new"),
        (sibling_snap, b"sibling"),
        (old_blob, b"old-blob"),
        (new_blob, b"new-blob"),
        (sibling_blob, b"sibling-blob"),
    ):
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(payload)

    repo_info = SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                files = [
                    SimpleNamespace(
                        file_name = "model-Q4_K_M.gguf",
                        file_path = str(old_snap),
                        blob_path = str(old_blob),
                    )
                ]
            ),
            SimpleNamespace(
                files = [
                    SimpleNamespace(
                        file_name = "model-Q4_K_M.gguf",
                        file_path = str(new_snap),
                        blob_path = str(new_blob),
                    ),
                    SimpleNamespace(
                        file_name = "model-Q8_0.gguf",
                        file_path = str(sibling_snap),
                        blob_path = str(sibling_blob),
                    ),
                ]
            ),
        ],
    )
    monkeypatch.setattr(
        CI,
        "all_hf_cache_scans",
        lambda: [SimpleNamespace(repos = [repo_info])],
    )
    invalidated = []
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: invalidated.append(True))

    result = D.reclaim_replaced_gguf_variant(
        repo_id,
        "Q4_K_M",
        frozenset({"NEWsha"}),
        hub_cache = tmp_path,
    )

    assert result["removed_snapshots"] == 1
    assert result["deleted_blobs"] == 1
    assert result["removed_dirs"] == 1
    assert old_snap.exists() is False
    assert old_snap.parent.exists() is False
    assert old_blob.exists() is False
    assert new_snap.exists() is True
    assert new_blob.exists() is True
    assert sibling_snap.exists() is True
    assert sibling_blob.exists() is True
    assert invalidated == [True]


def test_reclaim_replaced_gguf_variant_keeps_no_symlink_current_file(monkeypatch, tmp_path):
    """On a no-symlink cache the blob path is the snapshot file itself, so its name is not a stale hash."""
    repo_id = "org/repo-GGUF"
    repo_path = tmp_path / "models--org--repo-GGUF"
    snap = repo_path / "snapshots" / ("a" * 40) / "model-Q4_K_M.gguf"
    snap.parent.mkdir(parents = True, exist_ok = True)
    snap.write_bytes(b"current-download")
    (repo_path / "blobs").mkdir(parents = True, exist_ok = True)

    repo_info = SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                files = [
                    SimpleNamespace(
                        file_name = "model-Q4_K_M.gguf",
                        file_path = str(snap),
                        blob_path = str(snap),
                    )
                ]
            )
        ],
    )
    monkeypatch.setattr(CI, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo_info])])
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: None)

    result = D.reclaim_replaced_gguf_variant(
        repo_id,
        "Q4_K_M",
        frozenset({"REMOTEsha256"}),
        hub_cache = tmp_path,
    )

    assert snap.exists() is True
    assert result["removed_snapshots"] == 0
    assert result["deleted_blobs"] == 0


def test_reclaim_replaced_gguf_variant_prunes_superseded_no_symlink_file(monkeypatch, tmp_path):
    repo_id = "org/repo-GGUF"
    repo_path = tmp_path / "models--org--repo-GGUF"
    old, same_size, in_flight, new = ("a" * 40, "c" * 40, "d" * 40, "b" * 40)
    payloads = {
        (old, "model-Q4_K_M.gguf"): b"old-q4",
        (old, "model-Q8_0.gguf"): b"q8",
        (old, "mmproj-F16.gguf"): b"projector",
        (same_size, "model-Q4_K_M.gguf"): b"other-q4-conte",
        (in_flight, "model-Q4_K_M.gguf"): b"partial",
        (new, "model-Q4_K_M.gguf"): b"new-q4-content",
    }
    paths = {}
    for (rev, name), payload in payloads.items():
        path = repo_path / "snapshots" / rev / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(payload)
        paths[rev, name] = path
    paths[new, "mmproj-F16.gguf"] = repo_path / "snapshots" / new / "mmproj-F16.gguf"
    os.link(paths[old, "mmproj-F16.gguf"], paths[new, "mmproj-F16.gguf"])
    (repo_path / "blobs").mkdir()

    revisions = {}
    for (rev, name), path in paths.items():
        revisions.setdefault(rev, []).append(
            SimpleNamespace(file_name = name, file_path = str(path), blob_path = str(path))
        )
    repo_info = SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = repo_path,
        revisions = [SimpleNamespace(files = files) for files in revisions.values()],
    )
    monkeypatch.setattr(CI, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo_info])])
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: None)
    monkeypatch.setattr("hub.utils.snapshot_reuse._digest_cache_path", lambda: None)

    result = D.reclaim_replaced_gguf_variant(
        repo_id,
        "Q4_K_M",
        frozenset({hashlib.sha256(b"new-q4-content").hexdigest()}),
        hub_cache = tmp_path,
        protected_revisions = frozenset({new, in_flight}),
        published_revision = new,
    )

    assert result["removed_snapshots"] == 2
    assert not paths[old, "model-Q4_K_M.gguf"].exists()
    assert not paths[same_size, "model-Q4_K_M.gguf"].exists()
    for kept in (
        (old, "model-Q8_0.gguf"),
        (old, "mmproj-F16.gguf"),
        (in_flight, "model-Q4_K_M.gguf"),
        (new, "model-Q4_K_M.gguf"),
        (new, "mmproj-F16.gguf"),
    ):
        assert paths[kept].read_bytes() == payloads.get(kept, b"projector"), kept


@pytest.mark.parametrize(
    "digest",
    (
        hashlib.sha256(b"current").hexdigest(),
        hashlib.sha1(b"blob 7\0current").hexdigest(),
    ),
    ids = ("lfs", "git"),
)
def test_reclaim_replaced_gguf_variant_keeps_no_symlink_copy_of_current_build(
    monkeypatch, tmp_path, digest
):
    repo_id = "org/repo-GGUF"
    repo_path = tmp_path / "models--org--repo-GGUF"
    old, new = "a" * 40, "b" * 40
    files = []
    for rev in (old, new):
        snap = repo_path / "snapshots" / rev / "model-Q4_K_M.gguf"
        snap.parent.mkdir(parents = True, exist_ok = True)
        snap.write_bytes(b"current")
        files.append(snap)
    repo_info = SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = repo_path,
        revisions = [
            SimpleNamespace(
                files = [
                    SimpleNamespace(file_name = snap.name, file_path = str(snap), blob_path = str(snap))
                ]
            )
            for snap in files
        ],
    )
    monkeypatch.setattr(CI, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo_info])])
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: None)
    monkeypatch.setattr("hub.utils.snapshot_reuse._digest_cache_path", lambda: None)

    for published in (None, new):
        D.reclaim_replaced_gguf_variant(
            repo_id,
            "Q4_K_M",
            frozenset({digest}),
            hub_cache = tmp_path,
            protected_revisions = frozenset({new}),
            published_revision = published,
        )

    assert all(snap.read_bytes() == b"current" for snap in files)


def test_reclaim_replaced_gguf_variant_only_mutates_worker_cache(monkeypatch, tmp_path):
    repo_id = "org/repo-GGUF"
    cache_a = tmp_path / "cache-a"
    cache_b = tmp_path / "cache-b"

    def cached_repo(cache_dir, revision):
        repo_path = cache_dir / "models--org--repo-GGUF"
        snap = repo_path / "snapshots" / revision / "model-Q4_K_M.gguf"
        blob = repo_path / "blobs" / "OLDsha"
        snap.parent.mkdir(parents = True, exist_ok = True)
        blob.parent.mkdir(parents = True, exist_ok = True)
        blob.write_bytes(b"old")
        snap.symlink_to(blob)
        return (
            SimpleNamespace(
                repo_id = repo_id,
                repo_type = "model",
                repo_path = repo_path,
                revisions = [
                    SimpleNamespace(
                        files = [
                            SimpleNamespace(
                                file_name = snap.name,
                                file_path = str(snap),
                                blob_path = str(blob),
                            )
                        ]
                    )
                ],
            ),
            snap,
            blob,
        )

    repo_a, snap_a, blob_a = cached_repo(cache_a, "a" * 40)
    repo_b, snap_b, blob_b = cached_repo(cache_b, "b" * 40)
    monkeypatch.setattr(
        CI,
        "all_hf_cache_scans",
        lambda: [SimpleNamespace(repos = [repo_a]), SimpleNamespace(repos = [repo_b])],
    )
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: None)

    result = D.reclaim_replaced_gguf_variant(
        repo_id,
        "Q4_K_M",
        frozenset({"NEWsha"}),
        hub_cache = cache_b,
    )

    assert result["removed_snapshots"] == 1
    assert snap_b.exists() is False
    assert blob_b.exists() is False
    assert snap_a.exists() is True
    assert blob_a.exists() is True


def _mmproj_repo(*file_names: str):
    return SimpleNamespace(
        revisions = [SimpleNamespace(files = [SimpleNamespace(file_name = n) for n in file_names])]
    )


def test_repo_has_mmproj_requires_gguf_projector():
    # A non-GGUF sidecar named mmproj must not mark the repo vision-capable.
    assert CI._repo_has_mmproj(_mmproj_repo("model-Q4_K_M.gguf", "mmproj_config.json")) is False
    assert CI._repo_has_mmproj(_mmproj_repo("model-Q4_K_M.gguf", "README-mmproj.md")) is False
    assert CI._repo_has_mmproj(_mmproj_repo("model-Q4_K_M.gguf", "mmproj-F16.gguf")) is True
