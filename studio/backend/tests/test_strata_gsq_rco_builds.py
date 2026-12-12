# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Strata and Qwen4 builds published as file 1 of 2 without their n-gram table (#23137):
ISTA-DASLab's GSQ-RCO builds go through Strata's catalog, and a custom copy gets a cached
table linked beside it as file 2."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import engine_install, engine_specs, engine_strata  # noqa: E402
from core.inference.engine_specs import Launch  # noqa: E402

ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
HUIHUI = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF"
UNSLOTH = "unsloth/Qwen4-35B-A3B-GGUF"
PLE = "per_layer_token_embd.weight"
# A small Qwen4 layout: 3 tensors in the set, the table is 4 x (3 + 5) rows padded to 512,
# as Qwen4-35B-A3B's 160,003,086 head rows are stored as 160,003,584.
WIDTH, VOCAB, TOTAL = 4, [3, 5], 3
ROWS = 512


def _value(value) -> bytes:
    if isinstance(value, str):
        data = value.encode()
        return struct.pack("<IQ", 8, len(data)) + data
    if isinstance(value, list):
        return struct.pack("<IIQ", 9, 4, len(value)) + struct.pack(f"<{len(value)}I", *value)
    return struct.pack("<II", 4, value)


def _gguf(path: Path, kv: dict, tensors: list[tuple[str, tuple[int, ...]]]) -> Path:
    buf = io.BytesIO()
    buf.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for key, value in kv.items():
        buf.write(struct.pack("<Q", len(key)) + key.encode() + _value(value))
    for offset, (name, dims) in enumerate(tensors):
        buf.write(struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims)))
        buf.write(struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", 8, offset * 64))
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(buf.getvalue() + b"\0" * 64)
    return path


def _first(path: Path, tensors: int = TOTAL - 1) -> Path:
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.embedding_length_per_layer_input": WIDTH,
        "qwen4exp.ple.head_vocab_sizes": VOCAB,
        "split.no": 0,
        "split.count": 2,
        "split.tensors.count": TOTAL,
    }
    return _gguf(path, kv, [(f"blk.{i}.weight", (4, 4)) for i in range(tensors)])


def _table(
    path: Path,
    shape = (WIDTH, ROWS),
    total = TOTAL,
    pad = 0,
) -> Path:
    _gguf(path, {"split.no": 1, "split.count": 2, "split.tensors.count": total}, [(PLE, shape)])
    with path.open("ab") as f:
        f.write(b"\0" * pad)
    return path


def _snapshot(cache: Path, repo: str) -> Path:
    return cache / f"models--{repo.replace('/', '--')}" / "snapshots" / ("a" * 40)


def _launch(tmp_path, cache, **overrides) -> Launch:
    work = tmp_path / "work"
    work.mkdir(exist_ok = True)
    fields = dict(
        env_path = tmp_path / "env",
        model_path = "",
        served_name = ISTA,
        port = 40123,
        key = "studio-secret",
        context = 8192,
        gpu_ids = [0],
        workdir = work,
        options = {},
        hub_cache = cache,
        model_data_dir = cache / engine_strata.STRATA_CACHE_DIR if cache else None,
    )
    return Launch(**{**fields, **overrides})


STRATA = engine_specs.SERVER_ENGINES["strata"]


def test_strata_is_pinned_to_the_release_with_the_gsq_rco_builds(tmp_path):
    assert STRATA.version == "0.2.29"
    argv = STRATA.command(_launch(tmp_path, tmp_path / "hub", model_path = "x.gguf")).argv
    assert argv[argv.index("--feed") + 1].endswith("/v0.2.29/strata-feed.json")


@pytest.mark.parametrize("build", ["GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S"])
def test_an_ista_gsq_rco_pick_launches_strata_s_catalog_build(tmp_path, build):
    name = f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    assert engine_strata.qwen4_catalog_build(ISTA, name) == build
    argv = [
        str(a) for a in STRATA.command(_launch(tmp_path, None, options = {"gguf_file": name})).argv
    ]
    assert argv[argv.index("--family") + 1] == "qwen4-35b-a3b"
    assert argv[argv.index("--model") + 1] == build
    assert "--model-path" not in argv


@pytest.mark.parametrize(
    "model, name",
    [
        # ISTA's Q2_K_XL is not one of Strata's builds.
        (ISTA, "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"),
        # huihui-ai's copies hold other bytes than ISTA's files.
        (HUIHUI, "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
        (UNSLOTH, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
        (ISTA, "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"),
    ],
)
def test_other_selections_are_not_catalog_builds(model, name):
    assert engine_strata.qwen4_catalog_build(model, name) is None


@pytest.mark.parametrize("table_from", ["ista-ngram", "unsloth-shard", "none", "wrong-hash"])
def test_a_cached_gsq_rco_file_and_q8_table_are_reused(tmp_path, monkeypatch, table_from):
    from core.inference import managed_engine
    from core.inference.managed_engine import ManagedEngine
    from utils import hf_cache_settings

    build = "GSQ-RCO-IQ3_XXS"
    name = f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
    cache = tmp_path / "hub"
    first = _snapshot(cache, ISTA) / name
    first.parent.mkdir(parents = True)
    first.write_bytes(b"gsq-part1")
    sha = lambda data: hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(engine_strata._QWEN4_SHARDS, build, (9, sha(b"gsq-part1")))
    table_name = engine_strata._GSQ_TABLE[0]
    monkeypatch.setattr(engine_strata, "_GSQ_TABLE", (table_name, 5, sha(b"table")))
    source = None
    if table_from == "ista-ngram":
        source = _snapshot(cache, ISTA) / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    elif table_from in ("unsloth-shard", "wrong-hash"):
        source = (
            _snapshot(cache, UNSLOTH)
            / "UD-Q8_K_XL"
            / "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf"
        )
    if source is not None:
        source.parent.mkdir(parents = True)
        source.write_bytes(b"tabl!" if table_from == "wrong-hash" else b"table")
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = cache, source = "studio"),
    )
    install = tmp_path / "engines"
    monkeypatch.setattr(engine_install, "engine_root", lambda: install)
    manager = ManagedEngine("strata")
    monkeypatch.setattr(manager, "_local_snapshot", lambda *a: pytest.fail("unexpected download"))
    monkeypatch.setattr(managed_engine, "_card_numbers", lambda name, platform, ids: list(ids))
    argv, _, _ = manager._server_command(
        {"path": str(install / "strata"), "platform": "cuda"},
        {"HF_HUB_CACHE": str(cache)},
        [0],
        {"gguf_file": name},
        ISTA,
        None,
        8000,
        None,
    )
    data = cache / engine_strata.STRATA_CACHE_DIR
    folder = data / "models" / "qwen4-35b-a3b"
    assert argv[argv.index("--model") + 1] == build
    assert argv[argv.index("--data-dir") + 1] == str(data)
    assert (folder / name).samefile(first)
    if table_from in ("none", "wrong-hash"):
        # Strata fetches the table itself.
        assert not (folder / table_name).exists()
    else:
        assert (folder / table_name).samefile(source)


def _own_set(tmp_path):
    """huihui-ai's IQ3_XXS copy as Studio downloads it: file 1 and the root mmproj only."""
    cache = tmp_path / "hub"
    snap = _snapshot(cache, HUIHUI)
    first = _first(snap / "ISTA-DASLab" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
    (snap / "unsloth").mkdir()
    (snap / "unsloth" / "mmproj-BF16.gguf").write_bytes(b"reader")
    return cache, first


def test_a_custom_build_without_its_table_gets_a_cached_one_as_file_2(tmp_path):
    cache, first = _own_set(tmp_path)
    # Not a table of this model: a wrong shape, a table of another split, and a bigger
    # table that ships with a model beside it.
    _table(_snapshot(cache, UNSLOTH) / "x" / "wrong-shape.gguf", shape = (WIDTH + 1, ROWS), pad = 4096)
    _table(_snapshot(cache, UNSLOTH) / "x" / "too-few-rows.gguf", shape = (WIDTH, 7), pad = 4096)
    _table(
        _snapshot(cache, UNSLOTH) / "x" / "too-many-rows.gguf", shape = (WIDTH, 8 + 4096), pad = 4096
    )
    _table(_snapshot(cache, UNSLOTH) / "x" / "other-split.gguf", total = TOTAL + 1, pad = 4096)
    small = _table(_snapshot(cache, UNSLOTH) / "UD-Q4_K_XL" / "q4-00002-of-00002.gguf")
    big = _table(_snapshot(cache, ISTA) / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf", pad = 64)
    launch = _launch(tmp_path, cache, served_name = HUIHUI, model_path = str(first))

    argv = [str(a) for a in STRATA.command(launch).argv]

    picked = Path(argv[argv.index("--model-path") + 1])
    assert picked.name == first.name and picked.parent.parent.name == "own"
    assert picked.is_relative_to(cache / engine_strata.STRATA_CACHE_DIR)
    assert picked.samefile(first)
    second = picked.with_name("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")
    # The most precise table that fits.
    assert second.samefile(big) and not second.samefile(small)
    assert sorted(p.name for p in picked.parent.iterdir()) == sorted([first.name, second.name])
    # The Hugging Face snapshot is left as it was.
    assert not first.with_name(second.name).exists()
    # A second load reuses the same folder.
    assert STRATA.command(launch).argv[argv.index("--model-path") + 1] == str(picked)


def test_a_table_strata_downloaded_for_its_catalog_serves_too(tmp_path):
    cache, first = _own_set(tmp_path)
    mmproj = _gguf(first.with_name("mmproj-Qwen4-35B-A3B-BF16.gguf"), {}, [])
    strata_table = _table(
        cache
        / engine_strata.STRATA_CACHE_DIR
        / "models"
        / "qwen4-35b-a3b"
        / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    )
    launch = _launch(tmp_path, cache, served_name = HUIHUI, model_path = str(first))

    argv = [str(a) for a in STRATA.command(launch).argv]

    picked = Path(argv[argv.index("--model-path") + 1])
    assert picked.with_name(first.name.replace("-00001-", "-00002-")).samefile(strata_table)
    # A picture reader beside file 1 stays beside it.
    assert (picked.parent / mmproj.name).samefile(mmproj)


def test_with_no_table_the_load_says_which_file_is_missing(tmp_path):
    cache, first = _own_set(tmp_path)
    launch = _launch(tmp_path, cache, served_name = HUIHUI, model_path = str(first))

    with pytest.raises(ValueError) as error:
        STRATA.command(launch)

    message = str(error.value)
    assert first.name in message and "n-gram table" in message
    assert "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" in message
    assert str(tmp_path) not in message


@pytest.mark.parametrize("case", ["complete", "two-short", "single-file", "not-qwen4"])
def test_other_file_sets_go_to_strata_unchanged(tmp_path, case):
    cache, first = _own_set(tmp_path)
    _table(_snapshot(cache, ISTA) / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf")
    if case == "complete":
        _table(first.with_name(first.name.replace("-00001-", "-00002-")))
    elif case == "two-short":
        _first(first, tensors = TOTAL - 2)
    elif case == "single-file":
        first = _first(first.with_name("Qwen4-own-IQ3_XXS.gguf"))
    else:
        _gguf(
            first,
            {"general.architecture": "llama", "split.tensors.count": TOTAL},
            [("a", (1,))] * 2,
        )
    launch = _launch(tmp_path, cache, served_name = HUIHUI, model_path = str(first))

    argv = [str(a) for a in STRATA.command(launch).argv]

    assert argv[argv.index("--model-path") + 1] == str(first)
    assert not (cache / engine_strata.STRATA_CACHE_DIR / "own").exists()


def test_a_set_whose_build_left_the_cache_is_dropped(tmp_path):
    cache, first = _own_set(tmp_path)
    _table(_snapshot(cache, ISTA) / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf")
    gone = _first(tmp_path / "elsewhere" / "Gone-IQ2_S-00001-of-00002.gguf")
    old = Path(engine_strata.with_own_table(str(gone), cache, [])).parent
    assert old.is_dir()
    gone.unlink()  # deleted from the Hub cache: the link is now its only copy

    picked = Path(engine_strata.with_own_table(str(first), cache, []))

    assert picked.is_file() and not old.exists()


def test_strata_s_file_check_sees_the_set_the_launch_reads(tmp_path, monkeypatch):
    from utils import hf_cache_settings

    cache, first = _own_set(tmp_path)
    table = _table(_snapshot(cache, ISTA) / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf")
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = cache, source = "studio"),
    )
    env_path = tmp_path / "env"
    monkeypatch.setattr(engine_install, "installed", lambda engine: {"path": str(env_path)})
    checked = []

    def run(argv, **kwargs):
        checked.append(Path(argv[-1]))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(engine_strata.subprocess, "run", run)
    config = SimpleNamespace(gguf_file = str(first))

    STRATA.check_model(first.parent, config)

    assert checked[0] != first and checked[0].samefile(first)
    assert checked[0].with_name(first.name.replace("-00001-", "-00002-")).samefile(table)
    if os.name == "nt":
        assert checked[0].is_relative_to(cache)
