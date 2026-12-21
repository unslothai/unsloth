# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import json
from pathlib import Path

import pytest
import torch

_BACKEND = Path(__file__).resolve().parents[1]


def _load_resume_module():
    spec = importlib.util.spec_from_file_location(
        "training_resume_dcp_optimizer_under_test",
        _BACKEND / "core" / "training" / "resume.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


resume = _load_resume_module()


def _checkpoint(tmp_path, step = 4):
    checkpoint = tmp_path / f"checkpoint-{step}"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    torch.save({"w": torch.ones(2)}, checkpoint / "pytorch_model.bin")
    torch.save({"last_epoch": step}, checkpoint / "scheduler.pt")
    return checkpoint


def _dcp_save(directory: Path):
    import torch.distributed.checkpoint as dcp

    state = {"optim": {"state": {"w": {"exp_avg": torch.ones(2), "step": torch.tensor(4.0)}}}}
    dcp.save(state, checkpoint_id = str(directory))
    assert (directory / ".metadata").is_file()
    assert list(directory.glob("*.distcp"))


def test_dcp_optimizer_without_optimizer_pt_is_resumable(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _dcp_save(checkpoint / "optimizer_dcp")
    assert resume.is_resume_checkpoint_valid(checkpoint, expected_step = 4)


@pytest.mark.parametrize("sibling", ["optimizer_dcp.tmp-4", "optimizer_dcp.old"])
def test_dcp_optimizer_stopped_mid_swap_is_resumable(tmp_path, sibling):
    checkpoint = _checkpoint(tmp_path)
    _dcp_save(checkpoint / sibling)
    assert resume.is_resume_checkpoint_valid(checkpoint)


def test_dcp_optimizer_without_metadata_is_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _dcp_save(checkpoint / "optimizer_dcp")
    (checkpoint / "optimizer_dcp" / ".metadata").unlink()
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def test_empty_dcp_metadata_is_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _dcp_save(checkpoint / "optimizer_dcp")
    (checkpoint / "optimizer_dcp" / ".metadata").write_bytes(b"")
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def test_incomplete_dcp_dir_hides_a_temp_copy(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    (checkpoint / "optimizer_dcp").mkdir()
    _dcp_save(checkpoint / "optimizer_dcp.tmp-4")
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def test_dcp_optimizer_still_needs_model_and_scheduler(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _dcp_save(checkpoint / "optimizer_dcp")
    (checkpoint / "scheduler.pt").unlink()
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def _write_inventory(directory: Path):
    files = {p.name: p.stat().st_size for p in directory.iterdir() if p.name != ".metadata"}
    (directory / "unsloth_dcp_files.json").write_text(json.dumps({"files": files}))
    return files


def test_dcp_optimizer_that_lost_a_shard_is_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _dcp_save(checkpoint / "optimizer_dcp")
    files = _write_inventory(checkpoint / "optimizer_dcp")
    assert resume.is_resume_checkpoint_valid(checkpoint)
    (checkpoint / "optimizer_dcp" / next(n for n in files if n.endswith(".distcp"))).unlink()
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def test_dcp_optimizer_with_a_truncated_shard_is_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _dcp_save(checkpoint / "optimizer_dcp")
    files = _write_inventory(checkpoint / "optimizer_dcp")
    shard = checkpoint / "optimizer_dcp" / next(n for n in files if n.endswith(".distcp"))
    shard.write_bytes(shard.read_bytes()[:-1])
    assert not resume.is_resume_checkpoint_valid(checkpoint)
