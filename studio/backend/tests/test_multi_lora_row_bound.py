# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Each batched member draws the single job's max_steps row subset, before formatting and tokenizing."""

from __future__ import annotations

import json
import math
import os
import types

import pytest

from core.training.dataset_bounds import (
    ROW_BOUND_MARKER_FILE,
    max_train_rows_for_config,
    row_bound_for_resume,
)
from .test_multi_lora_trainer import MEMBERS, _member_events, _run, mlt


def _config(**extra):
    return {
        "max_steps": 8,
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "packing": False,
        "random_seed": 3407,
        **extra,
    }


def test_member_bound_is_the_single_jobs_bound():
    text = types.SimpleNamespace(is_vlm = False)
    # max(1024, 8 steps x 2 rows x 4 accumulation x 4 slack)
    assert mlt._member_row_bound(text, _config()) == 1024
    assert mlt._member_row_bound(text, _config(max_steps = 100)) == 3200
    assert mlt._member_row_bound(text, _config(max_steps = 100)) == max_train_rows_for_config(
        _config(max_steps = 100), world_size = 1
    )
    # Epoch runs and packed runs read every row, as alone.
    assert mlt._member_row_bound(text, _config(max_steps = 0)) is None
    assert mlt._member_row_bound(text, _config(packing = True)) is None
    # A vision model never packs text, so the single job bounds it even with packing asked for.
    vision = types.SimpleNamespace(is_vlm = True)
    assert mlt._member_row_bound(vision, _config(packing = True)) == 1024


def test_the_bound_reaches_the_dataset_loader(monkeypatch):
    seen = {}

    class Trainer:
        dataset_snapshot_path = None

        def load_and_format_dataset(self, **kwargs):
            seen.update(kwargs)
            return {"dataset": [], "final_format": ""}

    mlt._format_dataset(Trainer(), _config(local_datasets = ["x"]), None, 1024)
    assert seen["max_train_rows"] == 1024 and seen["max_train_rows_seed"] == 3407


def test_a_max_steps_member_is_bounded_and_records_its_bound(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    bounds = {}
    derive = mlt._member_row_bound

    def spy(trainer, config):
        bounds[config["local_datasets"][0]] = derive(trainer, config)
        return bounds[config["local_datasets"][0]]

    monkeypatch.setattr(mlt, "_member_row_bound", spy)
    events, _model, _pristine = _run(monkeypatch, MEMBERS)
    for m in MEMBERS:
        out = _member_events(events, m["run_id"])[0]["output_dir"]
        expected = 1024 if m.get("max_steps") else None
        assert bounds[m["run_id"]] == expected
        marker = os.path.join(out, ROW_BOUND_MARKER_FILE)
        if expected is None:
            assert not os.path.exists(marker)
        else:
            with open(marker, encoding = "utf-8") as handle:
                assert json.load(handle) == {"max_train_rows": expected, "seed": m["seed"]}
        # A single-job resume of this run reads the same subset back.
        assert row_bound_for_resume(os.path.join(out, "checkpoint-2"), None, m["seed"]) == (
            expected,
            m["seed"],
        )


def test_epoch_counts_passes_over_the_whole_dataset(monkeypatch):
    events, _model, _pristine = _run(
        monkeypatch, MEMBERS, trainer_attrs = {"_kept_row_fraction": 0.5}
    )
    for m in MEMBERS:
        progress = [e for e in _member_events(events, m["run_id"]) if e["type"] == "progress"]
        assert progress
        steps_per_epoch = math.ceil(math.ceil(m["rows"] / m["batch_size"]) / 2)
        for event in progress:
            assert event["epoch"] == round(event["step"] / steps_per_epoch * 0.5, 2)
