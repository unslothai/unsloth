# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An Adafactor checkpoint of cut weights resumes on the layout it was saved on only; the refusal names that layout."""

import types

import pytest
import torch
from transformers.optimization import Adafactor

from unsloth.optimizers import adafactor_sharded


def _checkpoint(path, saved):
    path.mkdir()
    if "tp" in saved or "ep" in saved:
        kind = "tp" if "tp" in saved else "ep"
        (path / f"unsloth_{kind}").mkdir()
        torch.save({"layout": saved}, path / f"unsloth_{kind}" / "rank00000.pt")
        return str(path)
    params = ["weight"] if saved.get("fsdp2") else [0]
    torch.save({"state": {}, "param_groups": [{"params": params}]}, path / "optimizer.pt")
    for rank in range(saved.get("fsdp2", 0)):
        torch.save({}, path / f"rng_state_{rank}.pth")
    return str(path)


SAVED = {
    "tp": ({"world": 4, "tp": 2, "dp": 2, "dp_kind": "ddp"}, 'UNSLOTH_PARALLEL="dp=2,tp=2"'),
    "tp_fsdp2": (
        {"world": 4, "tp": 2, "dp": 2, "dp_kind": "fsdp2"},
        'UNSLOTH_PARALLEL="dp=2,tp=2,fsdp=1"',
    ),
    "ep": ({"world": 2, "ep": 2}, 'UNSLOTH_PARALLEL="ep=2"'),
    "ep_groups": ({"world": 4, "ep": 2}, 'UNSLOTH_PARALLEL="dp=4,ep=2"'),
    "fsdp2": ({"fsdp2": 2}, 'UNSLOTH_PARALLEL="dp=2,fsdp=1"'),
    "whole": ({}, "one GPU or DDP"),
}
LIVE = {
    "whole": ("whole", "one GPU or DDP"),
    "tp": ("tp", 'UNSLOTH_PARALLEL="tp=4"'),
    "ep": ("ep", 'UNSLOTH_PARALLEL="ep=4"'),
    "fsdp2": ("fsdp2", 'UNSLOTH_PARALLEL="dp=4,fsdp=1"'),
}
RUNS = {("whole", "whole"), ("whole", "fsdp2"), ("fsdp2", "fsdp2")}


def _trainer(optimizer = None, optim = "adafactor"):
    return types.SimpleNamespace(
        optimizer = optimizer, args = types.SimpleNamespace(optim = optim), model = None
    )


@pytest.mark.parametrize("live", LIVE)
@pytest.mark.parametrize("saved", SAVED)
def test_another_layout_is_refused_by_name(monkeypatch, tmp_path, saved, live):
    layout, words = SAVED[saved]
    checkpoint = _checkpoint(tmp_path / "checkpoint-2", layout)
    monkeypatch.setattr(adafactor_sharded, "_live_layout", lambda trainer: LIVE[live])
    if (saved, live) in RUNS:
        adafactor_sharded.refuse_adafactor_on_another_layout(_trainer(), checkpoint)
        return
    with pytest.raises(RuntimeError) as error:
        adafactor_sharded.refuse_adafactor_on_another_layout(_trainer(), checkpoint)
    assert f"was saved on {words}, and this run is on {LIVE[live][1]}" in str(error.value)


def test_the_saved_layout_and_other_optimizers_pass(monkeypatch, tmp_path):
    layout, words = SAVED["tp"]
    checkpoint = _checkpoint(tmp_path / "checkpoint-2", layout)
    monkeypatch.setattr(adafactor_sharded, "_live_layout", lambda trainer: ("tp", words))
    adafactor_sharded.refuse_adafactor_on_another_layout(_trainer(), checkpoint)
    monkeypatch.setattr(adafactor_sharded, "_live_layout", lambda trainer: LIVE["whole"])
    p = [torch.nn.Parameter(torch.zeros(2, 2))]
    refuse = adafactor_sharded.refuse_adafactor_on_another_layout
    refuse(_trainer(torch.optim.AdamW(p)), checkpoint)
    refuse(_trainer(optim = "adamw_torch"), checkpoint)
    refuse(_trainer(), None)
    with pytest.raises(
        RuntimeError, match = "saved on"
    ):  # the optimizer decides, not the name in the arguments
        refuse(_trainer(Adafactor(p), optim = "adamw_torch"), checkpoint)
