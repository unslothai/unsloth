# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Standalone tables published as ngram/<model>-ngram-<PRECISION>.gguf, with no table shard
(ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF, unslothai/unsloth#22460)."""

from __future__ import annotations

import asyncio
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from test_engram_tables import (  # noqa: E402
    F16,
    PLE,
    Q8_0,
    _gguf,
    _write,
    real_repo_snapshots,  # noqa: F401 -- autouse: no lookup reaches this machine's Hub cache
)
from test_openai_auto_download import _Info, hub  # noqa: E402,F401 -- hub is a fixture

from core.inference import engram_tables as et  # noqa: E402
from core.inference.engram_tables import (  # noqa: E402
    cached_engram_tables,
    cached_sizes,
    engram_table_precision,
    engram_tables,
)
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend  # noqa: E402
from hub.utils.gguf import pick_best_gguf  # noqa: E402
from hub.utils.gguf_plan import build_gguf_variant_plans  # noqa: E402

REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
BF16_TABLE = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
Q8_TABLE = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
BF16 = 30

# The repo's GGUFs as the Hub lists them (2026-12-09): no quant publishes its second shard.
ISTA_LISTING = {
    "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf": 13386391840,
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf": 16613949728,
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": 15537914144,
    "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf": 14462927136,
    "mmproj-Qwen4-35B-A3B-BF16.gguf": 902822048,
    BF16_TABLE: 40960917696,
    Q8_TABLE: 21760487616,
}
IQ3_XXS = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"


def _siblings(listing = ISTA_LISTING):
    return [
        SimpleNamespace(rfilename = name, size = size, lfs = {"sha256": f"{i:064x}"})
        for i, (name, size) in enumerate(listing.items())
    ]


class TestNames:
    @pytest.mark.parametrize(
        "path, precision",
        [
            (BF16_TABLE, "BF16"),
            (Q8_TABLE, "Q8_0"),
            ("ngram\\Qwen4-35B-A3B-ngram-q8_0.gguf", "q8_0"),
            ("engram/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file", "IQ4_NL"),
            ("sub/ngram/M-ngram-Q5_1.gguf_file", "Q5_1"),
        ],
    )
    def test_ngram_tables_are_tables_like_engram_ones(self, path, precision):
        assert engram_table_precision(path) == precision

    @pytest.mark.parametrize(
        "path",
        [
            IQ3_XXS,
            "M-ngram-Q8_0.gguf",
            "ngram/M-Q8_0.gguf",
            "ngram/README.md",
            "engram/M-ngram-Q8_0.gguf",
            "ngram/M-engram-Q8_0.gguf_file",
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
        ],
    )
    def test_other_files_are_not_tables(self, path):
        assert engram_table_precision(path) is None

    def test_both_tables_are_listed_most_precise_first(self):
        tables = engram_tables(ISTA_LISTING.items())
        assert [(t.precision, t.filename) for t in tables] == [
            ("BF16", BF16_TABLE),
            ("Q8_0", Q8_TABLE),
        ]


class TestRows:
    def test_a_table_is_never_listed_as_a_quant_row(self, monkeypatch):
        from hub.utils import gguf

        info = SimpleNamespace(siblings = _siblings())
        monkeypatch.setattr(gguf, "hf_env_offline", lambda: False)
        monkeypatch.setattr(gguf, "_hub_model_info", lambda *a, **k: info)
        variants, has_vision, _ = gguf.list_gguf_variants(REPO)
        assert sorted(v.quant for v in variants) == ["IQ2_S", "IQ3_S", "IQ3_XXS", "Q2_K_XL"]
        assert has_vision is True

    def test_direct_hub_load_discovers_the_default(self, monkeypatch, listing_store):
        from utils.models import model_config

        monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)
        monkeypatch.setattr(model_config, "_hub_was_silent", lambda repo: False)
        monkeypatch.setattr(
            model_config,
            "_hub_model_info_slow_link",
            lambda *a, **kw: SimpleNamespace(siblings = _siblings()),
        )
        variants, _ = model_config.list_gguf_variants(REPO)
        assert len(variants) == 4
        assert et.external_table_precision(REPO, "IQ3_XXS") == "BF16"

    def test_only_a_fresh_listing_can_clear_the_default(self, monkeypatch, listing_store):
        from utils.models import model_config

        et.remember_plans(REPO, build_gguf_variant_plans(_siblings(), REPO))
        monkeypatch.setattr(model_config, "hf_env_offline", lambda: True)
        monkeypatch.setattr(model_config, "_list_gguf_variants_from_hf_cache", lambda repo: None)
        model_config.list_gguf_variants(REPO)
        assert et.external_table_precision(REPO, "IQ3_XXS") == "BF16"
        monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)
        monkeypatch.setattr(model_config, "_hub_was_silent", lambda repo: False)
        complete = _siblings({IQ3_XXS: 100, IQ3_XXS.replace("00001", "00002"): 200})
        monkeypatch.setattr(
            model_config,
            "_hub_model_info_slow_link",
            lambda *a, **kw: SimpleNamespace(siblings = complete),
        )
        model_config.list_gguf_variants(REPO)
        assert et.external_table_precision(REPO, "IQ3_XXS") is None
        assert et.remembered_listing(REPO) is None

    def test_a_table_is_never_picked_as_the_best_quant(self):
        assert pick_best_gguf([BF16_TABLE, Q8_TABLE, IQ3_XXS]) == IQ3_XXS
        assert pick_best_gguf([BF16_TABLE, Q8_TABLE]) is None

    def test_a_cached_table_is_not_a_local_variant(self, tmp_path):
        from hub.utils.gguf import list_local_gguf_variants
        from utils.models import model_config

        _write(tmp_path / IQ3_XXS, _gguf([("token_embd.weight", [8, 8], F16)], "qwen4"))
        _write(tmp_path / BF16_TABLE, _gguf([(PLE, [160, 1024], BF16)]))
        variants, _ = list_local_gguf_variants(str(tmp_path), model_root = str(tmp_path))
        assert [v.quant for v in variants] == ["IQ3_XXS"]
        variants, _ = model_config.list_local_gguf_variants(str(tmp_path), model_root = str(tmp_path))
        assert [v.quant for v in variants] == ["IQ3_XXS"]

    def test_a_local_folder_of_the_repo_lists_no_table_row(self, tmp_path):
        from hub.services.models import local_inventory

        _write(tmp_path / IQ3_XXS, _gguf([("token_embd.weight", [8, 8], F16)], "qwen4"))
        _write(tmp_path / BF16_TABLE, _gguf([(PLE, [160, 1024], BF16)]))
        rows = local_inventory._scan_models_dir(tmp_path)
        assert [Path(r.path).name for r in rows] == [IQ3_XXS]

    def test_a_table_is_not_a_local_load_target(self, tmp_path):
        from utils.models.model_config import detect_gguf_model

        table = _write(tmp_path / BF16_TABLE, _gguf([(PLE, [160, 1024], BF16)]))
        assert detect_gguf_model(table, model_root = str(tmp_path)) is None
        assert detect_gguf_model(str(tmp_path / "ngram"), model_root = str(tmp_path)) is None


class TestPlan:
    def test_remembered_tables_keep_all_checkpoint_sizes(self, listing_store):
        files = {
            "base/" + IQ3_XXS: 100,
            "base/" + BF16_TABLE: 400,
            "finetuned/" + IQ3_XXS: 105,
            "finetuned/" + Q8_TABLE: 200,
            "finetuned/" + BF16_TABLE: 420,
        }
        plans = build_gguf_variant_plans(_siblings(files), REPO)
        et.remember_plans(REPO, plans)
        tables, _ = et.remembered_listing(REPO)
        assert {t.filename for t in tables} == {f for f in files if engram_table_precision(f)}
        assert et.estimate_table_bytes(REPO, "Q8_0") == 200
        for key, plan in plans.items():
            assert et.estimate_table_bytes(REPO, "BF16", key) == plan.engram_shard.size

    def test_tables_belong_to_the_selected_checkpoint(self, monkeypatch):
        from core.inference import llama_cpp as lc

        siblings = _siblings(
            {
                f"{scope}/{name}": size
                for scope in ("base", "finetuned")
                for name, size in ((IQ3_XXS, 100), (BF16_TABLE, 400), (Q8_TABLE, 200))
            }
        )
        monkeypatch.setattr(lc, "_engram_model_info", lambda *a: SimpleNamespace(siblings = siblings))
        plans = build_gguf_variant_plans(siblings, repo_id = REPO)
        assert len(plans) == 2
        for key, plan in plans.items():
            scope = next(p for p in plan.main_filenames if p.endswith(IQ3_XXS)).split("/")[0]
            assert plan.engram_shard.path == f"{scope}/{BF16_TABLE}"
            assert plan.engram_table("Q8_0").path == f"{scope}/{Q8_TABLE}"
            swap = lc._resolve_engram_swap(REPO, key, None, "BF16")
            assert swap.table.filename == f"{scope}/{BF16_TABLE}"

    def test_the_most_precise_table_stands_in_for_the_unpublished_shard(self):
        plans = build_gguf_variant_plans(_siblings(), repo_id = REPO)
        assert sorted(plans) == ["iq2_s", "iq3_s", "iq3_xxs", "q2_k_xl"]
        plan = plans["iq3_xxs"]
        assert plan.engram_precision == "BF16"
        assert plan.engram_shard.path == BF16_TABLE
        assert BF16_TABLE in plan.target_filenames
        assert Q8_TABLE not in plan.target_filenames
        assert plan.main_filenames == {IQ3_XXS, BF16_TABLE}
        assert plan.main_size_bytes == ISTA_LISTING[IQ3_XXS] + ISTA_LISTING[BF16_TABLE]

    def test_the_other_table_swaps_in_and_the_own_one_keeps_the_plan(self):
        plan = build_gguf_variant_plans(_siblings(), repo_id = REPO)["iq3_xxs"]
        assert plan.with_engram("bf16") is plan
        swapped = plan.with_engram("Q8_0")
        tables = [f.path for f in swapped.expected_files if engram_table_precision(f.path)]
        assert tables == [Q8_TABLE]
        assert IQ3_XXS in swapped.target_filenames
        assert swapped.download_size_bytes == (
            plan.download_size_bytes - ISTA_LISTING[BF16_TABLE] + ISTA_LISTING[Q8_TABLE]
        )

    @pytest.mark.parametrize(
        "shards",
        [
            ["M-Q4_K_M-00001-of-00002.gguf", "M-Q4_K_M-00002-of-00002.gguf"],
            ["M-Q4_K_M-00001-of-00003.gguf"],
            ["M-Q4_K_M-00002-of-00002.gguf"],
            ["M-Q4_K_M.gguf"],
        ],
    )
    def test_only_a_quant_one_shard_short_gets_a_standalone_own_table(self, shards):
        listing = {name: 1000 + i for i, name in enumerate(shards)}
        listing.update({"ngram/M-ngram-BF16.gguf": 400, "ngram/M-ngram-Q8_0.gguf": 200})
        plan = build_gguf_variant_plans(_siblings(listing))["q4_k_m"]
        assert plan.engram_shard is None
        assert plan.engram_precision is None
        assert not any(engram_table_precision(p) for p in plan.target_filenames)


def _ista_snapshot(
    root: Path,
    *,
    table: bool = True,
    missing_tensors: int = 1,
) -> Path:
    snap = root / "models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF" / "snapshots" / "abc"
    tensors = [(f"blk.{i}.attn_q.weight", [8, 8], F16) for i in range(3)]
    _write(snap / IQ3_XXS, _gguf(tensors, "qwen4", split_tensors = 3 + missing_tensors))
    if table:
        _write(snap / BF16_TABLE, _gguf([(PLE, [160, 1024], BF16)]))
    return snap


class TestCache:
    def test_reuse_only_the_selected_checkpoints_shard(self, tmp_path, monkeypatch):
        snap = _ista_snapshot(tmp_path, table = False)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        data = _gguf([(PLE, [160, 1024], Q8_0)])
        shard = "Q8_0/M-Q8_0-00002-of-00002.gguf"
        _write(snap / "base" / shard, data)
        table = et.EngramTable("Q8_0", "finetuned/" + Q8_TABLE, len(data))
        assert et.cached_table_path(REPO, table) is None
        path = _write(snap / "finetuned" / shard, data)
        assert et.cached_table_path(REPO, table) == path

    def test_offline_load_uses_the_nearest_table(self, monkeypatch, tmp_path, listing_store):
        from core.inference import llama_cpp as lc

        snap = _ista_snapshot(tmp_path)
        model = snap / "finetuned" / IQ3_XXS
        _write(model, (snap / IQ3_XXS).read_bytes())
        _write(snap / "finetuned" / Q8_TABLE, _gguf([(PLE, [160, 1024], Q8_0)]))
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        assert lc._default_engram_precision(None, None, str(model)) == "Q8_0"
        assert (
            et.estimate_table_bytes(REPO, "Q8_0", "finetuned/" + IQ3_XXS)
            == (snap / "finetuned" / Q8_TABLE).stat().st_size
        )
        assert et.estimate_table_bytes(REPO, "BF16", "finetuned/" + IQ3_XXS) is None
        assert set(cached_sizes(REPO, ["finetuned/" + IQ3_XXS])) == {
            "finetuned/" + IQ3_XXS,
            "finetuned/" + Q8_TABLE,
        }

    def test_cached_ngram_tables_are_found_and_sized_under_their_own_path(
        self, monkeypatch, tmp_path
    ):
        snap = _ista_snapshot(tmp_path)
        _write(snap / Q8_TABLE, _gguf([(PLE, [160, 1024], Q8_0)]))
        _write(snap / "ngram" / "README.md", b"tables")
        assert [p.relative_to(snap).as_posix() for p in cached_engram_tables(snap)] == [
            BF16_TABLE,
            Q8_TABLE,
        ]
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        sizes = cached_sizes(REPO, [IQ3_XXS])
        assert set(sizes) == {IQ3_XXS, BF16_TABLE, Q8_TABLE}
        assert sizes[BF16_TABLE] == (snap / BF16_TABLE).stat().st_size

    def test_the_quant_with_its_table_is_complete_not_partial(
        self, monkeypatch, tmp_path, real_repo_snapshots
    ):
        from hub.utils.inventory_scan import _completed_gguf_variants

        snap = _ista_snapshot(tmp_path)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        assert _completed_gguf_variants(snap) == {"IQ3_XXS"}

    @pytest.mark.parametrize("table, missing_tensors", [(False, 1), (True, 2)])
    def test_a_quant_short_of_more_than_the_table_stays_partial(
        self, monkeypatch, tmp_path, table, missing_tensors
    ):
        from hub.utils.inventory_scan import _completed_gguf_variants

        snap = _ista_snapshot(tmp_path, table = table, missing_tensors = missing_tensors)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        assert _completed_gguf_variants(snap) == set()

    @pytest.mark.parametrize("last", [True, False])
    def test_deleting_the_last_quant_reclaims_the_ngram_table(self, tmp_path, last):
        from hub.services.models.deletion import _delete_gguf_variant_from_repos
        from test_mtp_drafter_companion import _cache_repo

        iq2 = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
        names = [iq2, BF16_TABLE] + ([] if last else [IQ3_XXS])
        repo, snap = _cache_repo(tmp_path, REPO, names)
        _delete_gguf_variant_from_repos(REPO, "IQ2_S", [repo], None, root = tmp_path)
        assert not (snap / iq2).is_symlink()
        assert (snap / BF16_TABLE).is_symlink() is not last


@pytest.fixture
def listing_store(monkeypatch, tmp_path):
    monkeypatch.setattr(et, "_listing_path", lambda create = False: tmp_path / "engram-tables.json")


@pytest.mark.parametrize("other", [False, True])
def test_qualified_default_requires_an_unambiguous_alias(listing_store, other):
    from hub.utils.gguf_plan import plan_for_variant

    files = {"weights/" + IQ3_XXS: 100, BF16_TABLE: 400}
    if other:
        files["other/M-IQ3_XXS.gguf"] = 300
    plans = build_gguf_variant_plans(_siblings(files), REPO)
    et.remember_plans(REPO, plans)
    assert (plan_for_variant(plans, "IQ3_XXS") is None) is other
    assert et.external_table_precision(REPO, "IQ3_XXS") == (None if other else "BF16")


def test_default_table_survives_manifest_resume(monkeypatch):
    from hub.utils import download_manifest as dm
    from hub.workers import hf_download as worker

    class BeforeTransfer(Exception):
        pass

    def stop(*args, **kwargs):
        raise BeforeTransfer

    def unavailable(*args, **kwargs):
        raise RuntimeError("metadata unavailable")

    monkeypatch.setattr(
        worker, "_model_info_with_retry", lambda *a: SimpleNamespace(siblings = _siblings())
    )
    monkeypatch.setattr(dm, "clear_cancel_marker", stop)
    with pytest.raises(BeforeTransfer):
        worker._download_gguf_variant(REPO, "IQ3_XXS", None, "xet")
    monkeypatch.setattr(worker, "_gguf_variant_target_plan", unavailable)
    with pytest.raises(BeforeTransfer):
        worker._download_gguf_variant(REPO, "IQ3_XXS", None, "http")
    with pytest.raises(SystemExit):
        worker._download_gguf_variant(REPO, "IQ3_XXS", None, "http", engram_precision = "Q8_0")


class TestRememberedDefault:
    TABLES = engram_tables([(BF16_TABLE, 400), (Q8_TABLE, 200)])

    def test_a_quant_with_no_table_shard_loads_its_table_by_default(self, listing_store):
        et.remember_listing(REPO, self.TABLES, {"iq3_xxs": "BF16"}, external = ["IQ3_XXS"])
        assert et.external_table_precision(REPO, "IQ3_XXS") == "BF16"
        assert et.external_table_precision(REPO.lower(), "iq3_xxs") == "BF16"
        assert et.external_table_precision(REPO, "IQ2_S") is None
        assert et.external_table_precision("Org/Other-GGUF", "IQ3_XXS") is None
        assert et.external_table_precision(None, "IQ3_XXS") is None

    def test_a_quant_shipping_its_table_shard_has_no_default_swap(self, listing_store):
        et.remember_listing(REPO, self.TABLES, {"ud-iq1_s": "Q8_0"}, external = [])
        assert et.external_table_precision(REPO, "UD-IQ1_S") is None

    def test_a_later_listing_without_the_set_keeps_it(self, listing_store):
        et.remember_listing(REPO, self.TABLES, {"iq3_xxs": "BF16"}, external = ["iq3_xxs"])
        et.remember_listing(REPO, self.TABLES, {"iq3_xxs": "BF16", "q4": "Q8_0"})
        assert et.external_table_precision(REPO, "IQ3_XXS") == "BF16"
        assert et.remembered_listing(REPO)[1] == {"iq3_xxs": "BF16", "q4": "Q8_0"}

    @pytest.mark.parametrize(
        "resident, asked, matches",
        [("BF16", None, True), ("BF16", "bf16", True), ("Q8_0", None, False), (None, None, False)],
    )
    def test_the_default_table_is_part_of_the_resident_weights(
        self, monkeypatch, listing_store, resident, asked, matches
    ):
        et.remember_listing(REPO, self.TABLES, {"iq3_xxs": "BF16"}, external = ["iq3_xxs"])
        monkeypatch.setattr(LlamaCppBackend, "is_loaded", property(lambda self: True))
        backend = LlamaCppBackend.__new__(LlamaCppBackend)
        backend._process = SimpleNamespace(poll = lambda: None)
        backend._retired_process = None
        backend._model_identifier = REPO
        backend._gguf_path = None
        backend._hf_variant = "IQ3_XXS"
        backend._engram_precision = resident
        intent = GgufLoadIntent(
            model_identifier = REPO, hf_repo = REPO, hf_variant = "IQ3_XXS", engram_precision = asked
        )
        assert backend.matches_load_source(intent) is matches


class TestVariantsListing:
    @pytest.fixture
    def repo(self, monkeypatch, tmp_path, listing_store):
        from hub.services.models import gguf_variants as gv
        from hub.utils import inventory_scan
        from hub.utils.gguf import GgufVariantInfo
        from utils import hf_cache_settings

        store = {}
        monkeypatch.setattr(gv, "_VARIANT_REQUIREMENT_CACHE", OrderedDict())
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
        snap = _ista_snapshot(root)
        _write(snap / Q8_TABLE, _gguf([(PLE, [160, 1024], Q8_0)]))
        cache = snap.parent.parent
        (cache / "refs").mkdir()
        (cache / "refs" / "main").write_text("abc", encoding = "utf-8")
        sizes = {name: (snap / name).stat().st_size for name in (IQ3_XXS, BF16_TABLE, Q8_TABLE)}
        siblings = _siblings(sizes)
        monkeypatch.setattr(
            "huggingface_hub.HfApi.model_info", lambda *a, **k: SimpleNamespace(siblings = siblings)
        )
        variant = GgufVariantInfo(filename = IQ3_XXS, quant = "IQ3_XXS", size_bytes = sizes[IQ3_XXS])
        monkeypatch.setattr(gv, "list_gguf_variants", lambda *a, **k: ([variant], False, siblings))
        monkeypatch.setattr(gv, "_llama_loads_engram_tables", lambda: True)
        monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
        inventory_scan.invalidate_hf_cache_scans()
        return snap

    def test_manifest_accepts_a_swapped_table_but_not_a_missing_backbone(self, repo):
        from hub.services.models import gguf_variants as gv
        from hub.utils import download_manifest as dm, inventory_scan

        files = [dm.ExpectedFile(p, (repo / p).stat().st_size) for p in (IQ3_XXS, BF16_TABLE)]
        assert dm.write_manifest(
            "model",
            REPO,
            "IQ3_XXS",
            files,
            hub_cache = repo.parents[2],
            default_engram_precision = "BF16",
        )
        (repo / BF16_TABLE).unlink()
        assert inventory_scan.is_variant_partial(
            REPO, "IQ3_XXS", repo, repo_cache_dir = repo.parents[1]
        )
        row = asyncio.run(gv.get_gguf_variants_response(REPO)).variants[0]
        assert row.downloaded and not row.partial
        (repo / Q8_TABLE).write_bytes(b"bad")
        assert inventory_scan.is_variant_partial(
            REPO, "IQ3_XXS", repo, repo_cache_dir = repo.parents[1]
        )
        _write(repo / Q8_TABLE, _gguf([(PLE, [160, 1024], Q8_0)]))
        (repo / IQ3_XXS).unlink()
        assert inventory_scan.is_variant_partial(
            REPO, "IQ3_XXS", repo, repo_cache_dir = repo.parents[1]
        )

    def test_table_only_update(self, repo, monkeypatch):
        from hub.services.models import gguf_variants as gv, cache_inventory

        paths = [IQ3_XXS, BF16_TABLE, Q8_TABLE]
        sizes = {p: (repo / p).stat().st_size for p in paths}
        plan = build_gguf_variant_plans(_siblings(sizes), REPO)["iq3_xxs"]
        monkeypatch.setattr(cache_inventory, "cached_model_repo_infos", lambda *a: [object()])
        identities = {p: {f"{i:064x}"} for i, p in enumerate(paths)}
        monkeypatch.setattr(cache_inventory, "_repo_gguf_blob_map", lambda *a, **k: identities)

        def updated():
            local = gv._local_main_gguf_blobs_by_quant(REPO)
            assert set(local) == {"iq3_xxs"}
            return gv._variant_update_available_from_requirement(local["iq3_xxs"], plan, "IQ3_XXS")

        assert not updated()
        identities[BF16_TABLE] = {"a" * 64}
        assert updated()
        del identities[BF16_TABLE]
        assert not updated()

    def test_partial_default_does_not_hide_complete_alternate(self, repo, monkeypatch):
        from hub.services.models import gguf_variants as gv

        (repo / BF16_TABLE).unlink()
        monkeypatch.setattr(
            gv.download_registry, "incomplete_blob_hashes", lambda *a, **kw: {f"{1:064x}"}
        )
        row = asyncio.run(gv.get_gguf_variants_response(REPO)).variants[0]
        assert row.engram_ready == ["Q8_0"]
        assert row.downloaded and not row.partial

    def test_the_downloaded_quant_offers_both_tables(self, repo):
        from hub.services.models import gguf_variants as gv

        response = asyncio.run(gv.get_gguf_variants_response(REPO))
        row = response.variants[0]
        assert row.partial is False
        assert row.downloaded is True
        assert row.engram_precision == "BF16"
        assert row.engram_ready == ["BF16", "Q8_0"]
        assert set(row.engram_table_files) == {BF16_TABLE, Q8_TABLE}
        assert [(t.precision, t.downloaded) for t in response.engram_tables] == [
            ("BF16", True),
            ("Q8_0", True),
        ]
        assert all(t.deletable for t in response.engram_tables)
        assert et.external_table_precision(REPO, "IQ3_XXS") == "BF16"

    @pytest.mark.parametrize("alternate", [False, True])
    def test_backbone_alone_does_not_make_the_default_ready(self, repo, alternate):
        from hub.services.models import gguf_variants as gv

        (repo / BF16_TABLE).unlink()
        if not alternate:
            (repo / Q8_TABLE).unlink()
        row = asyncio.run(gv.get_gguf_variants_response(REPO)).variants[0]
        assert row.engram_ready == (["Q8_0"] if alternate else [])
        assert row.downloaded is alternate
        assert row.partial is not alternate


class TestLoadWithoutAListing:
    def test_cached_path_without_a_listing(self, tmp_path, listing_store):
        from core.inference.llama_cpp import _default_engram_precision
        snap = _ista_snapshot(tmp_path)
        assert _default_engram_precision(None, None, str(snap / IQ3_XXS)) == "BF16"

    def test_a_v1_auto_download_remembers_the_default_table(self, listing_store, hub):
        from core.inference import openai_auto_download as auto_dl

        hub["info"] = _Info(_siblings())
        assert et.external_table_precision(REPO, "IQ3_XXS") is None
        refusal = asyncio.run(auto_dl.maybe_auto_download(f"{REPO}:IQ3_XXS"))
        assert refusal.code == "model_downloading"
        assert hub["started"][0][:2] == (REPO, "IQ3_XXS")
        assert et.external_table_precision(REPO, "IQ3_XXS") == "BF16"
        assert et.external_table_precision(REPO, "IQ2_S") == "BF16"

    def test_v1_never_offers_a_table_as_a_quant(self):
        from core.inference import openai_auto_download as auto_dl
        assert sorted(auto_dl._gguf_variants(_siblings(), REPO)) == [
            "IQ2_S",
            "IQ3_S",
            "IQ3_XXS",
            "Q2_K_XL",
        ]

    @pytest.fixture
    def cached_quant(self, monkeypatch, tmp_path, listing_store):
        from test_llama_cpp_placement import _backend

        backend, _ = _backend(tmp_path, vulkan = False, memory = [(0, 24_000, 24_000)])
        snap = tmp_path / "models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF" / "snapshots" / "abc"
        gguf = _write(snap / IQ3_XXS, (tmp_path / "model.gguf").read_bytes())
        table = _write(snap / BF16_TABLE, _gguf([(PLE, [160, 1024], BF16)]))
        et.remember_listing(
            REPO, engram_tables([(BF16_TABLE, 400)]), {"iq3_xxs": "BF16"}, external = ["iq3_xxs"]
        )
        return backend, gguf, table

    @pytest.mark.parametrize(
        "variant, manual",
        [
            (None, None),
            ("IQ3_XXS", None),
            (None, "--ple"),
            ("IQ3_XXS", "--shard"),
            (None, "LLAMA_ARG_SHARD"),
        ],
    )
    def test_a_cached_quant_respects_manual_shards_before_defaulting(
        self, monkeypatch, cached_quant, variant, manual
    ):
        from core.inference import llama_cpp as lc
        from core.inference.engram_tables import EngramTable
        from test_llama_cpp_placement import _launch

        backend, gguf, table = cached_quant
        seen = {}

        def resolve(
            repo,
            quant,
            token,
            precision,
            load_path = None,
            cancel_event = None,
        ):
            seen.update(repo = repo, precision = precision, load_path = load_path)
            return lc.EngramSwap(
                EngramTable(precision, BF16_TABLE, Path(table).stat().st_size), None
            )

        monkeypatch.setattr(lc, "_resolve_engram_swap", resolve)
        monkeypatch.setattr(lc, "_engram_table_unfetchable_reason", lambda *a: None)
        probe = backend.probe_server_capabilities
        backend.probe_server_capabilities = lambda b: {**probe(b), "supports_ple": True}
        if manual == "LLAMA_ARG_SHARD":
            monkeypatch.setenv(manual, table)
            launch = _launch(backend, gguf)
            assert launch["env"][manual] == table
            assert not seen and "--ple" not in launch["cmd"]
            return
        args = (manual, table) if manual else None
        cmd = _launch(backend, gguf, hf_variant = variant, extra_args = args)["cmd"]
        if manual:
            assert not seen
            assert cmd[cmd.index(manual) + 1] == table
            assert backend._engram_precision is None
            return
        assert seen == {"repo": REPO, "precision": "BF16", "load_path": gguf}
        assert cmd[cmd.index("--ple") + 1] == table
        assert backend._engram_precision == "BF16"

    @pytest.mark.parametrize("resident, matches", [("BF16", True), ("Q8_0", False), (None, False)])
    def test_a_path_load_matches_the_resident_default_table(
        self, monkeypatch, cached_quant, resident, matches
    ):
        backend, gguf, _ = cached_quant
        monkeypatch.setattr(LlamaCppBackend, "is_loaded", property(lambda self: True))
        backend._process = SimpleNamespace(poll = lambda: None)
        backend._retired_process = None
        backend._model_identifier = REPO
        backend._gguf_path = gguf
        backend._hf_variant = "IQ3_XXS"
        backend._engram_precision = resident
        intent = GgufLoadIntent(model_identifier = REPO, gguf_path = gguf)
        assert backend.matches_load_source(intent) is matches
