# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from ._sparse_file import extend_sparse

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import test_llama_cpp_placement  # noqa: E402,F401 -- stubs jwt for routes.inference

from core.inference import engram_tables as et  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.engram_tables import EngramTable, cached_table_path  # noqa: E402
from hub.utils.gguf_plan import build_gguf_variant_plans  # noqa: E402
from test_engram_tables import F16, IQ4_NL, PLE, Q8_0, _gguf  # noqa: E402

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REAL = {"IQ4_NL": 11_520_258_240, "Q8_0": 21_760_487_616}


def _shard(quant: str, index: int) -> str:
    return f"{quant}/Qwen4-35B-A3B-{quant}-{index:05d}-of-00002.gguf"


def _table(precision: str) -> str:
    return f"engram/Qwen4-35B-A3B-engram-{precision}.gguf_file"


def _sparse(path: Path, header: bytes, size: int) -> str:
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("wb") as f:
        f.write(header)
        extend_sparse(f, size)
    return str(path)


@pytest.fixture(autouse = True)
def no_machine_cache(monkeypatch):
    monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [])


class TestTableFromAnotherQuant:
    def _snapshot(self, tmp_path: Path) -> Path:
        snap = tmp_path / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots" / "abc"
        backbone = _gguf([("token_embd.weight", [8, 8], 1)], "qwen4", split_tensors = 2)
        for quant, precision, ggml in (
            ("UD-Q4_K_XL", "IQ4_NL", IQ4_NL),
            ("UD-Q8_K_XL", "Q8_0", Q8_0),
        ):
            _sparse(snap / _shard(quant, 1), backbone, 4096)
            _sparse(snap / _shard(quant, 2), _gguf([(PLE, [160, 1024], ggml)]), REAL[precision])
        return snap

    def test_a_cached_quant_shard_holding_the_table_is_the_table(self, tmp_path, monkeypatch):
        snap = self._snapshot(tmp_path)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        q8 = EngramTable("Q8_0", _table("Q8_0"), REAL["Q8_0"])
        assert cached_table_path(REPO, q8) == str(snap / _shard("UD-Q8_K_XL", 2))
        iq4 = EngramTable("IQ4_NL", _table("IQ4_NL"), REAL["IQ4_NL"])
        assert cached_table_path(REPO, iq4) == str(snap / _shard("UD-Q4_K_XL", 2))
        q5 = EngramTable("Q5_1", _table("Q5_1"), 15_360_344_256)
        assert cached_table_path(REPO, q5) is None

    def test_a_same_size_shard_with_more_than_the_table_is_not_it(self, tmp_path, monkeypatch):
        snap = tmp_path / "snap"
        two = _gguf([(PLE, [160, 1024], Q8_0), ("output.weight", [8, 8], 1)])
        _sparse(snap / _shard("UD-Q8_K_XL", 2), two, REAL["Q8_0"])
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        assert cached_table_path(REPO, EngramTable("Q8_0", _table("Q8_0"), REAL["Q8_0"])) is None

    def test_the_load_reuses_the_shard_instead_of_downloading(self, tmp_path, monkeypatch):
        snap = self._snapshot(tmp_path)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])

        def download(*a, **k):
            raise AssertionError("the Q8_0 table was downloaded though UD-Q8_K_XL holds it")

        monkeypatch.setattr(lc, "hf_hub_download_with_xet_fallback", download)
        backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
        backend._cancel_event = threading.Event()
        table = EngramTable("Q8_0", _table("Q8_0"), REAL["Q8_0"])
        path = backend._download_engram_table(
            hf_repo = REPO, table = table, near_path = str(snap / _shard("UD-Q4_K_XL", 1))
        )
        assert path == str(snap / _shard("UD-Q8_K_XL", 2))
        assert lc._engram_table_unfetchable_reason(REPO, table) is None

    def test_a_same_size_shard_of_another_type_is_not_it(self, tmp_path, monkeypatch):
        snap = tmp_path / "snap"
        _sparse(snap / _shard("UD-F16", 2), _gguf([(PLE, [160, 1024], F16)]), 40_960_917_696)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        bf16 = EngramTable("BF16", _table("BF16"), 40_960_917_696)
        assert cached_table_path(REPO, bf16) is None
        f16 = EngramTable("F16", _table("F16"), 40_960_917_696)
        assert cached_table_path(REPO, f16) == str(snap / _shard("UD-F16", 2))

    def test_offline_the_shard_still_counts_as_the_table(self, tmp_path, monkeypatch):
        import huggingface_hub

        snap = self._snapshot(tmp_path)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        q4 = [_shard("UD-Q4_K_XL", 1), _shard("UD-Q4_K_XL", 2)]
        monkeypatch.setattr(lc, "_resolve_variant_gguf_files", lambda *a, **k: (q4[0], q4[1:]))

        class _Offline:
            def __init__(self, token = None):
                pass

            def model_info(self, *a, **k):
                raise OSError("no route to host")

        monkeypatch.setattr(huggingface_hub, "HfApi", _Offline)
        swap = lc._resolve_engram_swap(REPO, "UD-Q4_K_XL", None, "Q8_0")
        assert swap.table.precision == "Q8_0" and swap.table.size_bytes == REAL["Q8_0"]
        assert swap.bundled_shard == q4[1]
        assert cached_table_path(REPO, swap.table) == str(snap / _shard("UD-Q8_K_XL", 2))
        assert lc._resolve_engram_swap(REPO, "UD-Q4_K_XL", None, "IQ4_NL") is None
        with pytest.raises(ValueError, match = "has no cached Q5_1 Engram table"):
            lc._resolve_engram_swap(REPO, "UD-Q4_K_XL", None, "Q5_1")

    def test_a_split_set_short_its_table_shard_resolves_offline(self, tmp_path, monkeypatch):
        snap = self._snapshot(tmp_path)
        (snap / _shard("UD-Q4_K_XL", 2)).unlink()
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        monkeypatch.setattr(lc, "_cached_gguf_snapshots", lambda repo_id: iter([snap]))
        assert lc._cached_engram_split_resolution(REPO, "UD-Q4_K_XL") == (
            _shard("UD-Q4_K_XL", 1),
            [_shard("UD-Q4_K_XL", 2)],
        )
        tagged = tmp_path / "tagged" / "UD-Q4_K_XL-X" / "m-UD-Q4_K_XL-X-00001-of-00002.gguf"
        tagged.parent.mkdir(parents = True)
        tagged.write_bytes((snap / _shard("UD-Q4_K_XL", 1)).read_bytes())
        with monkeypatch.context() as patch:
            both = [tmp_path / "tagged", snap]
            patch.setattr(lc, "_cached_gguf_snapshots", lambda repo_id: iter(both))
            patch.setattr("core.inference.engram_tables.table_shard_skipped", lambda *a: True)
            main, _shards = lc._cached_engram_split_resolution(REPO, "UD-Q4_K_XL")
            assert main == _shard("UD-Q4_K_XL", 1)
        (snap / _shard("UD-Q8_K_XL", 2)).unlink()
        assert lc._cached_engram_split_resolution(REPO, "UD-Q4_K_XL") == (None, [])


SIZES = {"Q8_0": 5000, "IQ4_NL": 3000}
FILES = {
    _shard("UD-Q4_K_XL", 1): 700,
    _shard("UD-Q4_K_XL", 2): SIZES["IQ4_NL"],
    _shard("UD-Q8_K_XL", 1): 900,
    _shard("UD-Q8_K_XL", 2): SIZES["Q8_0"],
    _table("Q8_0"): SIZES["Q8_0"],
    _table("IQ4_NL"): SIZES["IQ4_NL"],
}
SHA = {name: f"{i + 1:064x}" for i, name in enumerate(FILES)}


def _siblings():
    return [SimpleNamespace(rfilename = n, size = s, lfs = {"sha256": SHA[n]}) for n, s in FILES.items()]


def _plan(quant: str = "UD-Q4_K_XL"):
    return build_gguf_variant_plans(_siblings())[quant.lower()]


def _content(name: str) -> bytes:
    if name in (_shard("UD-Q8_K_XL", 2), _table("Q8_0")):
        head = _gguf([(PLE, [160, 1024], Q8_0)])
    elif name in (_shard("UD-Q4_K_XL", 2), _table("IQ4_NL")):
        head = _gguf([(PLE, [160, 1024], IQ4_NL)])
    else:
        head = _gguf([("token_embd.weight", [8, 8], 1)], "qwen4", split_tensors = 2)
    return head + b"\0" * (FILES[name] - len(head))


class TestLoadProgress:
    @pytest.fixture
    def cache(self, tmp_path, monkeypatch):
        from hub.services import snapshot_progress
        from hub.services.models import downloads
        from hub.utils import state_dir

        entry = tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF"
        snap = entry / "snapshots" / ("a" * 40)
        (entry / "blobs").mkdir(parents = True)
        snap.mkdir(parents = True)
        (entry / "refs").mkdir()
        (entry / "refs" / "main").write_text("a" * 40)

        async def inline(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        monkeypatch.setattr(downloads.asyncio, "to_thread", inline)
        monkeypatch.setattr(state_dir, "cache_root", lambda: tmp_path / "state")
        monkeypatch.setattr(
            downloads.gguf_variants, "gguf_variant_requirements", lambda *a, **k: _plan()
        )
        monkeypatch.setattr(snapshot_progress, "preferred_repo_cache_dirs", lambda *a, **k: [entry])
        monkeypatch.setattr(
            downloads,
            "_registry",
            SimpleNamespace(get_job = lambda _key: SimpleNamespace(state = "idle")),
        )
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])

        def put(*names):
            for name in names:
                blob = entry / "blobs" / SHA[name]
                if not blob.exists():
                    blob.write_bytes(_content(name))
                link = snap / name
                link.parent.mkdir(parents = True, exist_ok = True)
                os.symlink(os.path.relpath(blob, link.parent), link)

        def manifest(*names):
            from hub.utils import download_manifest
            from hub.utils.download_manifest import ExpectedFile
            assert download_manifest.write_manifest(
                "model",
                REPO,
                "UD-Q4_K_XL",
                [ExpectedFile(path = n, size = FILES[n], sha256 = SHA[n]) for n in names],
                "http",
                hub_cache = entry.parent,
            )

        return SimpleNamespace(put = put, manifest = manifest)

    def _progress(self, engram_precision: str = ""):
        from hub.services.models import downloads
        return asyncio.run(
            downloads.get_gguf_download_progress_response(
                REPO,
                variant = "UD-Q4_K_XL",
                expected_bytes = 1,
                engram_precision = engram_precision,
            )
        )

    def test_a_table_another_quant_ships_reads_complete(self, cache):
        q4 = [_shard("UD-Q4_K_XL", 1), _shard("UD-Q4_K_XL", 2)]
        cache.put(*q4, _shard("UD-Q8_K_XL", 1), _shard("UD-Q8_K_XL", 2))
        cache.manifest(*q4)
        result = self._progress("Q8_0")
        assert result["complete_on_disk"] is True
        assert result["progress"] == 1.0
        assert result["expected_bytes"] == FILES[q4[0]]

    def test_a_downloaded_standalone_table_reads_complete_past_the_quants_own_manifest(self, cache):
        q4 = [_shard("UD-Q4_K_XL", 1), _shard("UD-Q4_K_XL", 2)]
        cache.put(*q4, _table("Q8_0"))
        cache.manifest(*q4)
        result = self._progress("Q8_0")
        assert result["complete_on_disk"] is True
        assert result["progress"] == 1.0

    def test_switching_back_to_the_built_in_table_reads_complete(self, cache):
        q4_swapped = [_shard("UD-Q4_K_XL", 1), _table("Q8_0")]
        cache.put(*q4_swapped, _shard("UD-Q4_K_XL", 2))
        cache.manifest(*q4_swapped)
        result = self._progress()
        assert result["complete_on_disk"] is True
        assert result["progress"] == 1.0

    def test_the_built_in_table_still_missing_is_not_complete(self, cache):
        q4_swapped = [_shard("UD-Q4_K_XL", 1), _table("Q8_0")]
        cache.put(*q4_swapped)
        cache.manifest(*q4_swapped)
        result = self._progress()
        assert result["complete_on_disk"] is False
        assert result["progress"] < 1

    def test_a_running_download_job_still_counts_the_standalone_table(self, cache, monkeypatch):
        from hub.services.models import downloads

        cache.put(_shard("UD-Q4_K_XL", 1), _shard("UD-Q8_K_XL", 2))
        monkeypatch.setattr(
            downloads,
            "_registry",
            SimpleNamespace(
                get_job = lambda _key: SimpleNamespace(state = "running"),
                get_job_metadata = lambda _key: None,
            ),
        )
        monkeypatch.setattr(downloads.load_downloads, "is_load_owned", lambda *a, **k: False)
        result = self._progress("Q8_0")
        assert result["complete_on_disk"] is False
        assert result["expected_bytes"] == FILES[_shard("UD-Q4_K_XL", 1)] + SIZES["Q8_0"]


class TestListing:
    @pytest.fixture
    def repo(self, monkeypatch, tmp_path):
        from hub.services.models import gguf_variants as gv
        from hub.utils import inventory_scan
        from hub.utils.gguf import GgufVariantInfo
        from utils import hf_cache_settings

        store = {}
        monkeypatch.setattr(hf_cache_settings, "_EXPLICIT_CACHE_ENV", {})
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
        monkeypatch.setattr(
            "storage.studio_db.get_app_setting",
            lambda key, fallback = None: store.get(key, fallback),
        )
        monkeypatch.setattr("storage.studio_db.upsert_app_settings", store.update)
        monkeypatch.setattr("hub.utils.paths.legacy_hf_cache_dir", lambda: tmp_path / "legacy")
        monkeypatch.setattr("hub.utils.paths.hf_default_cache_dir", lambda: tmp_path / "unused")
        root = hf_cache_settings.get_hf_cache_paths().hub_cache
        cache = root / "models--unsloth--Qwen4-35B-A3B-GGUF"
        snapshot = cache / "snapshots" / ("e" * 40)
        snapshot.mkdir(parents = True)
        (cache / "refs").mkdir()
        (cache / "refs" / "main").write_text("e" * 40)
        variants = [
            GgufVariantInfo(
                filename = _shard(quant, 1),
                quant = quant,
                size_bytes = FILES[_shard(quant, 1)] + FILES[_shard(quant, 2)],
            )
            for quant in ("UD-Q4_K_XL", "UD-Q8_K_XL")
        ]
        monkeypatch.setattr(
            gv, "list_gguf_variants", lambda *a, **k: (variants, False, _siblings())
        )
        monkeypatch.setattr(gv, "_llama_loads_engram_tables", lambda: True)

        def cache_files(*names):
            for name in names:
                path = snapshot / name
                path.parent.mkdir(parents = True, exist_ok = True)
                path.write_bytes(_content(name))
            inventory_scan.invalidate_hf_cache_scans()

        return cache_files

    def test_both_quants_on_disk_make_both_tables_ready(self, repo):
        from hub.services.models import gguf_variants as gv

        repo(*(_shard(q, i) for q in ("UD-Q4_K_XL", "UD-Q8_K_XL") for i in (1, 2)))
        response = asyncio.run(gv.get_gguf_variants_response(REPO))
        rows = {v.quant: v for v in response.variants}
        assert rows["UD-Q4_K_XL"].engram_ready == ["IQ4_NL", "Q8_0"]
        assert rows["UD-Q8_K_XL"].engram_ready == ["Q8_0", "IQ4_NL"]
        assert {t.precision: t.downloaded for t in response.engram_tables} == {
            "Q8_0": True,
            "IQ4_NL": True,
        }

    @pytest.mark.parametrize("refused", [False, True])
    def test_deletable_honours_the_cache_read_boundary(self, repo, monkeypatch, refused):
        from hub.services.models import gguf_variants as gv

        repo(_table("Q8_0"))
        from utils import hf_cache_settings

        root = hf_cache_settings.get_hf_cache_paths().hub_cache
        snap = next((root / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots").iterdir())
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        monkeypatch.setattr(gv, "hub_cached_read_refused", lambda *a, **k: refused)
        response = asyncio.run(gv.get_gguf_variants_response(REPO))
        deletable = {t.precision: t.deletable for t in response.engram_tables}
        assert deletable == {"Q8_0": not refused, "IQ4_NL": False}

    def test_the_size_shown_leaves_out_a_table_that_is_copied(self, repo, monkeypatch):
        from hub.services.models import gguf_variants as gv
        from hub.utils import gguf_header_delta

        def remaining():
            response = asyncio.run(gv.get_gguf_variants_response(REPO))
            row = next(v for v in response.variants if v.quant == "UD-Q8_K_XL")
            assert not row.downloaded
            return row.download_remaining_bytes, row.download_size_bytes

        left, whole = remaining()
        assert left is None
        repo(_shard("UD-Q4_K_XL", 1), _table("Q8_0"))
        assert remaining() == (whole - SIZES["Q8_0"], whole)
        with monkeypatch.context() as patch:
            patch.setenv(gguf_header_delta.DELTA_ENV, "0")
            assert remaining() == (None, whole)
        header = _gguf([(PLE, [160, 1024], F16)])
        monkeypatch.setitem(globals(), "_content", lambda _name: header.ljust(SIZES["Q8_0"], b"\0"))
        repo(_table("Q8_0"))
        assert remaining() == (None, whole)

    def test_a_quant_only_half_on_disk_lends_no_table(self, repo):
        from hub.services.models import gguf_variants as gv

        repo(_shard("UD-Q4_K_XL", 1), _shard("UD-Q4_K_XL", 2), _shard("UD-Q8_K_XL", 1))
        response = asyncio.run(gv.get_gguf_variants_response(REPO))
        rows = {v.quant: v for v in response.variants}
        assert rows["UD-Q4_K_XL"].engram_ready == ["IQ4_NL"]
        assert {t.precision: t.downloaded for t in response.engram_tables}["Q8_0"] is False
