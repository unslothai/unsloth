# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers = "auto" on a card where no layer count fits with two layers fetched ahead: plan with one."""

from types import SimpleNamespace

import pytest
import torch
from unsloth_zoo.device_map_planner import DeviceMapInfeasible

from unsloth.models import _utils as utils_mod
from unsloth.models import loader_utils as lu


@pytest.fixture
def one_card(monkeypatch):
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(lu, "is_distributed", lambda: False)
    monkeypatch.setattr(utils_mod, "usable_cuda_bytes", lambda device: 5 * 2**30)


def _resolve(monkeypatch, fits_at, **kwargs):
    """The planner's calls and the result, for a card where a plan exists only up to `fits_at` layers ahead."""
    import unsloth_zoo.device_map_planner as planner

    asked = []

    def plan_block_swap(
        name,
        *,
        max_memory,
        seq_len,
        prefetch_depth = 2,
        offload_embedding = False,
        placement = "tail",
    ):
        asked.append(prefetch_depth)
        if prefetch_depth > fits_at:
            raise DeviceMapInfeasible(f"no count fits {prefetch_depth} ahead")
        return SimpleNamespace(
            layers = 39,
            offload_embedding = True,
            device_plan = None,
            notes = [],
            describe = lambda: "block swap: 39 of 42 decoder layers stay in host RAM",
        )

    monkeypatch.setattr(planner, "plan_block_swap", plan_block_swap)
    result = lu.resolve_auto_block_swap(
        "sequential", "some/model", max_seq_length = 1024, offload_embedding = True, **kwargs
    )
    return asked, result


def test_a_load_that_would_be_refused_is_planned_one_layer_ahead(one_card, monkeypatch, capsys):
    asked, result = _resolve(monkeypatch, fits_at = 1)
    assert asked == [2, 1] and result == (39, {"": 0}, True)
    # The swapper must be built with the pool the plan paid for.
    assert utils_mod.planned_prefetch_depth(None, True) == 1
    assert "one layer is fetched ahead instead of two" in capsys.readouterr().out


def test_a_card_with_room_keeps_two_layers_ahead(one_card, monkeypatch, capsys):
    _resolve(monkeypatch, fits_at = 1)
    capsys.readouterr()
    asked, _ = _resolve(monkeypatch, fits_at = 2)
    assert asked == [2] and utils_mod.planned_prefetch_depth(None, True) == 2
    assert "fetched ahead" not in capsys.readouterr().out


def test_a_count_of_the_caller_does_not_take_over_the_depth_of_an_earlier_plan(
    one_card, monkeypatch
):
    _resolve(monkeypatch, fits_at = 1)
    assert utils_mod.planned_prefetch_depth(None) == 2
    assert utils_mod.planned_prefetch_depth({"prefetch_depth": 3}, True) == 3


def test_a_depth_of_the_caller_is_not_changed(one_card, monkeypatch):
    with pytest.raises(DeviceMapInfeasible, match = "2 ahead"):
        _resolve(monkeypatch, fits_at = 1, planner_kwargs = {"prefetch_depth": 2})


def test_the_first_error_is_kept_when_one_layer_ahead_does_not_fit_either(one_card, monkeypatch):
    with pytest.raises(DeviceMapInfeasible, match = "2 ahead"):
        _resolve(monkeypatch, fits_at = 0)
