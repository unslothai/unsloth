# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from core.training.startup_progress import ACTIVE, active_status, checkpoint_keep_note
from core.training.training import _build_training_worker_config
from utils.datasets import vision_rows

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parents[1]


def _en_catalog():
    """The shared English catalog reader, so the test does not depend on which part holds a key."""
    path = REPO / "tests" / "studio" / "_en_catalog.py"
    spec = importlib.util.spec_from_file_location("_en_catalog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_pipeline_stand_ins_are_not_counted_as_kept():
    model = _keep(_Model(), 0, 1, 2, 3)
    for i in (2, 3):
        model.layers[i]._unsloth_pipeline_stand_in = True
    assert checkpoint_keep_note(model).startswith("Gradient checkpointing keeps 2 of 6")
    for i in (0, 1):
        model.layers[i].__dict__.pop("_unsloth_skip_checkpoint")
    assert checkpoint_keep_note(model) is None


def test_unknown_layer_count_omits_the_total():
    model = _keep(_Model(), 2)
    model.config = None
    assert checkpoint_keep_note(model).startswith("Gradient checkpointing keeps 1 decoder layers'")


def _function_source(source, name):
    tree = ast.parse(source)
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    assert node is not None, f"unsloth/models/_utils.py no longer defines {name}"
    return ast.get_source_segment(source, node)


def test_core_still_sets_the_marker_and_bounds_auto_by_the_vram_budget():
    source = CORE_UTILS.read_text(encoding = "utf-8")
    assert 'layer.__dict__["_unsloth_skip_checkpoint"] = True' in source
    pp = (REPO / "unsloth" / "models" / "pp_native.py").read_text(encoding = "utf-8")
    assert "_unsloth_pipeline_stand_in = True" in pp
    # Read the function bodies, not a window after the def: #22778 put new helpers between the two.
    usable = _function_source(source, "usable_cuda_bytes")
    cap = usable if "get_per_process_memory_fraction" in usable else ""
    if "_memory_fraction(device)" in usable:
        cap = _function_source(source, "_memory_fraction")
    assert "get_per_process_memory_fraction" in cap, usable
    assert "usable = usable_cuda_bytes(device)" in source
    assert 'os.environ.get("UNSLOTH_GC_KEEP_MAX_GB"' in source


def test_core_marks_the_models_of_a_trainer_once_and_reads_no_picture(monkeypatch):
    marked = []
    scope = {"torch": torch, "_mark_unsloth_model": marked.append}
    exec(_function_source(CORE_UTILS.read_text(encoding = "utf-8"), "_mark_trainer_models"), scope)
    monkeypatch.setattr(vision_rows, "_decoded", None)
    rows, model = vision_rows.VisionRows([{"messages": []}]), _Model()
    scope["_mark_trainer_models"](SimpleNamespace(train_dataset = rows, model = model, models = [model]))
    assert marked == [model]


def test_dora_and_muon_pass_through_to_the_worker():
    cfg = _build_training_worker_config(
        {"model_name": "org/model", "use_dora": True, "lora_dropout": 0.0, "optim": "muon"}
    )
    assert cfg["use_dora"] is True and cfg["lora_dropout"] == 0.0 and cfg["optim"] == "muon"


def test_default_lora_dropout_keeps_the_fused_lora_and_dora_kernels():
    default = (BACKEND / "assets" / "configs" / "model_defaults" / "default.yaml").read_text(
        encoding = "utf-8"
    )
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
        "UNSLOTH_FSDP2_REDUCE_SR",
        "UNSLOTH_FSDP2_REDUCE_TRANSPORT",
        "UNSLOTH_MUON_HALF_GRAM",
        "UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS",
        "UNSLOTH_GGUF_LORA_INT8_OFFLOAD",
        "UNSLOTH_BNB_GEMM_4BIT",
        "UNSLOTH_ASYNC_GRPO_PREFIX_CACHE_SYNCS",
    ],
)
def test_studio_never_overrides_core_opt_ins(env):
    offenders = [
        str(path.relative_to(BACKEND))
        for path in BACKEND.rglob("*.py")
        if "tests" not in path.parts and env in path.read_text(encoding = "utf-8", errors = "ignore")
    ]
    assert offenders == []


def test_core_opt_ins_reach_every_rank_of_a_multi_process_run():
    from core.training.parallel_launch import _LAYOUT_ENV, _PLAN_ENV
    dropped = set(_LAYOUT_ENV) | set(_PLAN_ENV)
    for env in (
        "UNSLOTH_FSDP2_REDUCE_SR",
        "UNSLOTH_FSDP2_REDUCE_TRANSPORT",
        "UNSLOTH_MUON_HALF_GRAM",
        "UNSLOTH_GC_KEEP_MAX_GB",
    ):
        assert env not in dropped


def test_gguf_int8_tooltip_follows_cores_host_ram_move():
    source = (REPO / "unsloth" / "models" / "gguf_packed.py").read_text(encoding = "utf-8")
    wanted = source[source.index("def _gguf_offload_wanted") :][:900]
    assert 'os.environ.get("UNSLOTH_GGUF_LORA_INT8_OFFLOAD", "1")' in wanted
    assert 'os.environ.get("WORLD_SIZE", "1")' in wanted
    line = _en_catalog().en_string("studio.params.ggufInt8BaseTooltip")
    assert "system RAM" in line and "with several GPUs" in line
    assert "Uses about 1 extra byte of VRAM per weight." not in line


def test_gguf_int8_choice_leaves_the_offload_and_world_size_alone(monkeypatch):
    from core.training import worker

    for env in ("UNSLOTH_GGUF_LORA_INT8", "UNSLOTH_GGUF_LORA_INT8_OFFLOAD", "WORLD_SIZE"):
        monkeypatch.delenv(env, raising = False)
    worker._apply_gguf_int8_base({"gguf_int8_base": "on"})
    import os

    assert os.environ.get("UNSLOTH_GGUF_LORA_INT8") == "1"
    assert "UNSLOTH_GGUF_LORA_INT8_OFFLOAD" not in os.environ and "WORLD_SIZE" not in os.environ
