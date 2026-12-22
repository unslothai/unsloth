# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF LoRA record whose base came from the Hugging Face cache keeps the repo id, file name and revision, so
chat finds the base again after the cache moves; records written before that still load by path."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

import utils.models.model_config as model_config
from utils.models import gguf_training
from utils.models.gguf_lora import GGUF_LORA_MANIFEST, resolve_gguf_lora
from utils.models.gguf_training import (
    gguf_training_base,
    read_gguf_lora_record,
    write_gguf_lora_record,
)

REPO = "unsloth/Qwen3-0.6B-GGUF"
NAME = "Qwen3-0.6B-Q4_K_M.gguf"


def _write(
    path: Path,
    kind: str,
    stamp: dict | None = None,
    elements: int = 64,
) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    writer = gguf.GGUFWriter(str(path), arch = "qwen3")
    writer.add_type(kind)
    for key, value in (stamp or {}).items():
        (writer.add_uint64 if isinstance(value, int) else writer.add_string)(key, value)
    name = "blk.0.attn_q.weight.lora_a" if kind == "adapter" else "token_embd.weight"
    writer.add_tensor(name, np.zeros(elements, dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _hub(root: Path) -> Path:
    """A hub cache with REPO's base as a snapshot symlink into blobs/, like huggingface_hub lays it out."""
    repo_dir = root / f"models--{REPO.replace('/', '--')}"
    blob = _write(repo_dir / "blobs" / ("a" * 64), "model", elements = 4096)
    snap = repo_dir / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    # Relative, as huggingface_hub writes it, so the cache can move.
    (snap / NAME).symlink_to(Path("..") / ".." / "blobs" / blob.name)
    return snap / NAME


@pytest.fixture
def hub(tmp_path, monkeypatch):
    state = {"root": tmp_path / "hub_old"}
    real = model_config._iter_hf_cache_snapshots

    def snapshots(repo_id, cache_dir = None):
        return real(repo_id, cache_dir if cache_dir is not None else state["root"])

    monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", snapshots)
    monkeypatch.setattr(model_config, "is_vision_model", lambda *a, **k: False)
    return state


def _run(tmp_path, base: Path) -> tuple[Path, Path]:
    run = tmp_path / "outputs" / "run1"
    # The training converter stamps name + size + sha256 but no repo: the record carries it.
    stamp = {
        "adapter.unsloth.base_gguf": NAME,
        "adapter.unsloth.base_gguf.size": base.stat().st_size,
        "adapter.unsloth.base_gguf.sha256": "a" * 64,
    }
    lora = _write(run / "Qwen3-0.6B-Q4_K_M-lora-q8_0.gguf", "adapter", stamp)
    return run, lora


def test_modules_under_test(capsys):
    print("gguf_training:", gguf_training.__file__)
    print("model_config:", model_config.__file__)


def test_hf_cache_base_record_keeps_repo_and_survives_the_cache_moving(tmp_path, hub):
    base = _hub(hub["root"])
    run, lora = _run(tmp_path, base)
    write_gguf_lora_record(run, base_gguf = str(base), lora_gguf = str(lora), outtype = "q8_0")
    record = read_gguf_lora_record(run)
    assert record["base_repo"] == REPO
    assert record["base_filename"] == NAME
    assert record["base_revision"] == "rev1"

    # Move the whole cache: the stored absolute path is gone.
    new_root = tmp_path / "hub_new"
    shutil.move(str(hub["root"]), str(new_root))
    hub["root"] = new_root
    assert not Path(record["base_gguf"]).exists()

    target = resolve_gguf_lora(run)
    assert target is not None
    assert target.base_gguf == str(
        new_root / f"models--{REPO.replace('/', '--')}" / "snapshots" / "rev1" / NAME
    )
    assert target.lora_gguf == str(lora)
    assert gguf_training_base(run) == target.base_gguf


def test_old_format_record_still_loads_by_path(tmp_path, hub):
    base = _write(tmp_path / "bases" / NAME, "model", elements = 4096)
    run, lora = _run(tmp_path, base)
    (run / GGUF_LORA_MANIFEST).write_text(
        json.dumps(
            {
                "base_gguf": str(base),
                "lora_gguf": lora.name,
                "outtype": "q8_0",
                "architecture": "qwen3",
                "base_repo": None,
                "base_variant": None,
            }
        )
    )
    target = resolve_gguf_lora(run)
    assert target.base_gguf == str(base)
    assert gguf_training_base(run) == str(base.absolute())


def test_a_record_for_a_local_base_records_no_repo(tmp_path, hub):
    base = _write(tmp_path / "bases" / NAME, "model", elements = 4096)
    run, lora = _run(tmp_path, base)
    write_gguf_lora_record(run, base_gguf = str(base), lora_gguf = str(lora), outtype = "q8_0")
    record = read_gguf_lora_record(run)
    assert (
        record["base_repo"] is None
        and record["base_filename"] is None
        and record["base_revision"] is None
    )
    assert resolve_gguf_lora(run).base_gguf == str(base.absolute())


def test_a_cached_file_of_another_size_is_not_taken_by_repo(tmp_path, hub):
    base = _hub(hub["root"])
    run, lora = _run(tmp_path, base)
    write_gguf_lora_record(run, base_gguf = str(base), lora_gguf = str(lora), outtype = "q8_0")
    new_root = tmp_path / "hub_new"
    shutil.move(str(hub["root"]), str(new_root))
    hub["root"] = new_root
    snap = new_root / f"models--{REPO.replace('/', '--')}" / "snapshots" / "rev1" / NAME
    snap.unlink()
    snap.write_bytes(b"x" * 10)
    target = resolve_gguf_lora(run)
    assert target is not None and target.base_gguf is None and target.base_name == NAME


def test_an_existing_stored_path_wins_over_another_cached_revision(tmp_path, hub):
    base = _hub(hub["root"])
    run, lora = _run(tmp_path, base)
    write_gguf_lora_record(run, base_gguf = str(base), lora_gguf = str(lora), outtype = "q8_0")
    # Cache setting changed, old cache kept: the new one holds a newer revision of the same size.
    new_root = tmp_path / "hub_new"
    other = new_root / f"models--{REPO.replace('/', '--')}" / "snapshots" / "rev2" / NAME
    other.parent.mkdir(parents = True)
    shutil.copyfile(base, other)
    hub["root"] = new_root
    assert resolve_gguf_lora(run).base_gguf == str(base.absolute())
    assert gguf_training_base(run) == str(base.absolute())


def test_export_never_takes_another_revision_of_a_moved_base(tmp_path, hub):
    base = _hub(hub["root"])
    run, lora = _run(tmp_path, base)
    write_gguf_lora_record(run, base_gguf = str(base), lora_gguf = str(lora), outtype = "q8_0")
    new_root = tmp_path / "hub_new"
    shutil.move(str(hub["root"]), str(new_root))
    hub["root"] = new_root
    snaps = new_root / f"models--{REPO.replace('/', '--')}" / "snapshots"
    # Only a newer revision of the same size is left: not the stamped blob, not the recorded revision.
    (snaps / "rev1").rename(snaps / "rev2")
    (snaps / "rev2" / NAME).unlink()
    shutil.copyfile(
        new_root / f"models--{REPO.replace('/', '--')}" / "blobs" / ("a" * 64),
        snaps / "rev2" / NAME,
    )
    assert gguf_training_base(run) is None
