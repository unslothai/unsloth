# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Core training options Studio reaches: the keep-layers decision on the status line, the VRAM budget that bounds it,
DoRA and Muon passed through as requested, and no Core opt-in forced on or off by Studio."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from core.training.startup_progress import ACTIVE, active_status, checkpoint_keep_note
from core.training.training import _build_training_worker_config

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parents[1]
CORE_UTILS = REPO / "unsloth" / "models" / "_utils.py"


class _Config:
    num_hidden_layers = 6

    def get_text_config(self):
        return self


class _Model(torch.nn.Module):
    def __init__(self, layers = 6):
        super().__init__()
        self.config = _Config()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(layers))


def _keep(model, *indices):
    # The marker Core's _mark_layer_kept sets on a decoder layer it keeps un-checkpointed.
    for i in indices:
        model.layers[i].__dict__["_unsloth_skip_checkpoint"] = True
    return model


def test_kept_layers_reach_the_status_line():
    note = checkpoint_keep_note(_keep(_Model(), 1, 3, 5))
    assert note.startswith("Gradient checkpointing keeps 3 of 6 decoder layers'")
    assert active_status(_keep(_Model(), 0)).startswith(
        ACTIVE + " Gradient checkpointing keeps 1 of 6"
    )


@pytest.mark.parametrize("model", [None, object(), _Model()])
def test_nothing_kept_leaves_the_status_unchanged(model):
    assert checkpoint_keep_note(model) is None
    assert active_status(model) == ACTIVE


def test_unknown_layer_count_omits_the_total():
    model = _keep(_Model(), 2)
    model.config = None
    assert checkpoint_keep_note(model).startswith("Gradient checkpointing keeps 1 decoder layers'")


def test_core_still_sets_the_marker_and_bounds_auto_by_the_vram_budget():
    # Drift guard: the status line reads this marker, and Studio's VRAM budget (set_per_process_memory_fraction)
    # bounds "auto" through usable_cuda_bytes, so no separate UNSLOTH_GC_KEEP_MAX_GB wiring is needed for LoRA runs.
    if not CORE_UTILS.is_file():
        pytest.skip("Core source not next to Studio")
    source = CORE_UTILS.read_text(encoding = "utf-8")
    assert 'layer.__dict__["_unsloth_skip_checkpoint"] = True' in source
    usable = source[source.index("def usable_cuda_bytes") :][:1200]
    assert "get_per_process_memory_fraction" in usable
    assert "usable = usable_cuda_bytes(device)" in source
    assert 'os.environ.get("UNSLOTH_GC_KEEP_MAX_GB"' in source


def test_dora_and_muon_pass_through_to_the_worker():
    cfg = _build_training_worker_config(
        {"model_name": "org/model", "use_dora": True, "lora_dropout": 0.0, "optim": "muon"}
    )
    assert cfg["use_dora"] is True and cfg["lora_dropout"] == 0.0 and cfg["optim"] == "muon"


def test_default_lora_dropout_keeps_the_fused_lora_and_dora_kernels():
    # Core's fused LoRA (and DoRA) kernels need lora_dropout == 0; Studio's shipped default must stay there.
    default = (BACKEND / "assets" / "configs" / "model_defaults" / "default.yaml").read_text()
    assert re.search(r"^\s*lora_dropout:\s*0\.0\s*$", default, re.M)
    assert re.search(r"^\s*use_dora:\s*false\s*$", default, re.M)


@pytest.mark.parametrize(
    "env",
    [
        "UNSLOTH_FUSED_DORA",
        "UNSLOTH_FUSED_DORA_LOWP",
        "UNSLOTH_CPU_MUON_BF16_NS",
        "UNSLOTH_GC_KEEP_LAYERS",
        "UNSLOTH_GC_KEEP_MAX_GB",
    ],
)
def test_studio_never_overrides_core_opt_ins(env):
    # Core's default applies, and a value in the environment Studio was started with reaches the worker unchanged.
    offenders = [
        str(path.relative_to(BACKEND))
        for path in BACKEND.rglob("*.py")
        if "tests" not in path.parts and env in path.read_text(encoding = "utf-8", errors = "ignore")
    ]
    assert offenders == []
