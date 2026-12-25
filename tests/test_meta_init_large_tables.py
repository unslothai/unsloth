# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A lookup table larger than the RAM must not be allocated while a model is built on meta."""

import pytest
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from unsloth.models import _meta_init, loader_utils

ROWS, DIM = 1 << 24, 64  # 4 GiB in float32


class _NoLargeHostTensors(TorchFunctionMode):
    """Stands in for a PC with little RAM: a large tensor on the CPU is refused, as its OS would."""

    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs = dict(kwargs or {})
        if func is torch.empty and str(kwargs.get("device") or "cpu") == "cpu":
            size = args[0] if args and not isinstance(args[0], int) else args
            if len(size) and torch.Size(size).numel() >= ROWS * DIM:
                raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return func(*args, **kwargs)


class _Model(nn.Module):
    _no_placement_params = ["table.weight"]

    def __init__(self, config = None):
        super().__init__()
        self.table = nn.Embedding(ROWS, DIM)
        self.layer = nn.Linear(8, 8)
        self.register_buffer("steps", torch.arange(8.0), persistent = False)
        self.scratch = nn.Buffer(torch.empty(4).fill_(2.0))

    @classmethod
    def _from_config(cls, config):
        return cls(config)


def test_accelerate_alone_allocates_the_table():
    from accelerate import init_empty_weights
    with pytest.raises(RuntimeError, match = "allocate"), _NoLargeHostTensors(), init_empty_weights():
        _Model()


def _helpers():
    yield _meta_init.init_empty_weights_no_alloc
    try:
        from unsloth_zoo.meta_init import init_empty_weights_no_alloc
    except ImportError:
        return
    yield init_empty_weights_no_alloc


@pytest.mark.parametrize("helper", list(_helpers()), ids = lambda h: h.__module__)
def test_large_tables_go_straight_to_meta(helper):
    with _NoLargeHostTensors(), helper():
        model = _Model()
    assert all(p.is_meta for p in model.parameters())
    assert model.table.weight.shape == (ROWS, DIM) and model.table.weight.dtype == torch.float32
    assert model.steps.tolist() == list(range(8)) and model.scratch.tolist() == [2.0] * 4
    assert not torch.empty(4).is_meta


def test_the_table_stays_off_the_device_map_on_a_small_pc():
    with _NoLargeHostTensors():
        device_map = loader_utils.exclude_no_placement_params({"": 0}, _Model, None)
    assert (
        "table" not in device_map and "" not in device_map and device_map["layer"] == 0
    ), device_map


def test_the_fp8_block_width_check_does_not_allocate_the_table():
    class Auto:
        @staticmethod
        def from_config(config, trust_remote_code):
            model = _Model()
            model.layer = nn.Linear(128, 128)
            return model

    with _NoLargeHostTensors():
        assert loader_utils._fp8_block_skips(Auto, None, "m", False) is None
