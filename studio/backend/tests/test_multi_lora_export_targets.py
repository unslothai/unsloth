# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A batched adapter's saved target_modules reload onto exactly the layers it trained."""

from __future__ import annotations

import copy
import json
import os

import pytest

from .test_multi_lora_trainer import MEMBERS, _base, _member_events, _run, mlt


def _reloaded_lora_layers(pristine, out):
    from peft import PeftModel
    model = PeftModel.from_pretrained(copy.deepcopy(pristine), out, is_trainable = True)
    return sorted(
        name.removeprefix("base_model.model.")
        for name, module in model.named_modules()
        if hasattr(module, "lora_A") and "default" in getattr(module, "lora_A", {})
    )


@pytest.mark.parametrize(
    "target, trained",
    [
        ("layers.0.self_attn.q_proj", ["model.layers.0.self_attn.q_proj"]),
        ("model.layers.1.mlp.down_proj", ["model.layers.1.mlp.down_proj"]),
    ],
)
def test_a_qualified_target_reloads_onto_that_layer_only(monkeypatch, tmp_path, target, trained):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    events, _model, pristine = _run(monkeypatch, MEMBERS[:2], target_modules = [target])
    for m in MEMBERS[:2]:
        out = _member_events(events, m["run_id"])[0]["output_dir"]
        # Saved as the leaf q_proj, PEFT reloads it onto every layer's q_proj.
        assert _reloaded_lora_layers(pristine, out) == trained
        config = json.load(open(os.path.join(out, "adapter_config.json")))
        assert sorted(config["target_modules"]) == trained


def test_leaf_targets_stay_leaf_names(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    events, _model, pristine = _run(monkeypatch, MEMBERS[:1], target_modules = ["q_proj", "v_proj"])
    out = _member_events(events, MEMBERS[0]["run_id"])[0]["output_dir"]
    config = json.load(open(os.path.join(out, "adapter_config.json")))
    assert sorted(config["target_modules"]) == ["q_proj", "v_proj"]
    assert len(_reloaded_lora_layers(pristine, out)) == 4


def test_export_targets_fall_back_to_paths_only_when_a_leaf_would_widen():
    model = _base()
    every_q = [f"model.layers.{i}.self_attn.q_proj" for i in range(2)]
    assert mlt._export_targets(model, every_q) == ["q_proj"]
    assert mlt._export_targets(model, every_q[:1]) == every_q[:1]
