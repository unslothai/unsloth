# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tensor / pipeline / expert parallel checkpoint without the 1-GPU optimizer.pt still resumes."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

_BACKEND = Path(__file__).resolve().parents[1]


def _load_resume_module():
    spec = importlib.util.spec_from_file_location(
        "training_resume_rank_state_under_test",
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


def _rank_files(checkpoint, directory, ranks):
    (checkpoint / directory).mkdir()
    for rank in ranks:
        payload = {"layout": {"world": 2}, "trainables": {"w": torch.ones(2)}, "optimizer": {}}
        torch.save(payload, checkpoint / directory / f"rank{rank:05d}.pt")


@pytest.mark.parametrize("directory", ["unsloth_tp", "unsloth_ep"])
def test_rank_state_without_portable_optimizer_is_resumable(tmp_path, directory):
    checkpoint = _checkpoint(tmp_path)
    _rank_files(checkpoint, directory, [0, 1])
    assert resume.is_resume_checkpoint_valid(checkpoint, expected_step = 4)


def test_plain_checkpoint_without_optimizer_is_still_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    assert not resume.is_resume_checkpoint_valid(checkpoint)


@pytest.mark.parametrize("ranks", [[1], [0, 2]])
def test_rank_state_with_a_missing_rank_is_refused(tmp_path, ranks):
    checkpoint = _checkpoint(tmp_path)
    _rank_files(checkpoint, "unsloth_tp", ranks)
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def test_truncated_rank_state_is_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _rank_files(checkpoint, "unsloth_ep", [0, 1])
    (checkpoint / "unsloth_ep" / "rank00001.pt").write_bytes(b"not a torch archive")
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def test_rank_state_still_needs_model_and_scheduler(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    _rank_files(checkpoint, "unsloth_tp", [0, 1])
    (checkpoint / "scheduler.pt").unlink()
    assert not resume.is_resume_checkpoint_valid(checkpoint)


def _inventory(checkpoint, directory, world):
    (checkpoint / directory / "ranks.json").write_text(
        json.dumps({"world": world, "files": [f"rank{r:05d}.pt" for r in range(world)]})
    )


@pytest.mark.parametrize("directory", ["unsloth_tp", "unsloth_ep"])
def test_a_lost_last_rank_is_refused_once_the_rank_set_is_recorded(tmp_path, directory):
    checkpoint = _checkpoint(tmp_path)
    _rank_files(checkpoint, directory, [0, 1])
    _inventory(checkpoint, directory, 3)
    assert not resume.is_resume_checkpoint_valid(checkpoint)
    _rank_files_more = checkpoint / directory / "rank00002.pt"
    torch.save(
        {"layout": {"world": 3}, "trainables": {"w": torch.ones(2)}, "optimizer": {}},
        _rank_files_more,
    )
    assert resume.is_resume_checkpoint_valid(checkpoint)


@pytest.mark.parametrize("content", [b"{not json", b"\xff\xfe\x00garbage"])
def test_an_unreadable_rank_set_is_refused(tmp_path, content):
    checkpoint = _checkpoint(tmp_path)
    _rank_files(checkpoint, "unsloth_tp", [0, 1])
    (checkpoint / "unsloth_tp" / "ranks.json").write_bytes(content)
    assert not resume.is_resume_checkpoint_valid(checkpoint)
