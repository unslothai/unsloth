# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
from types import SimpleNamespace

import pytest
import torch

for package in ("unsloth_zoo", "trl", "transformers"):
    pytest.importorskip(package)

import unsloth  # noqa: E402, F401
from transformers import Trainer  # noqa: E402
from unsloth.models._utils import counted_processes  # noqa: E402


class _ByModel:
    def _get_num_items_in_batch(self):
        return self.get_tp_size()


class _ByConfig:
    def _get_num_items_in_batch(self):
        return self.accelerator.parallelism_config.non_data_parallel_size


class _PerRank:
    def _get_num_items_in_batch(self):
        return None


def _calls_super(base):
    class Override(base):
        def _get_num_items_in_batch(self, *args):
            return super()._get_num_items_in_batch(*args)

    return Override


def _wrapped(base):
    @functools.wraps(base._get_num_items_in_batch)
    def patched(self, *args):
        return original(self, *args)

    original = base._get_num_items_in_batch
    return type("Wrapped", (base,), {"_get_num_items_in_batch": patched})


@pytest.mark.parametrize("change", [lambda base: base, _calls_super, _wrapped])
@pytest.mark.parametrize(
    "base, config, factor",
    [(_ByModel, None, 2), (_ByConfig, 2, 2), (_ByConfig, None, 4), (_PerRank, 2, 4)],
)
def test_only_ranks_left_out_of_the_count_are_dropped(base, config, factor, change):
    trainer = change(base)()
    trainer.get_tp_size = lambda: 2
    config = config and SimpleNamespace(tp_size = config)
    trainer.accelerator = SimpleNamespace(num_processes = 4, parallelism_config = config)
    assert counted_processes(trainer) == factor


def test_a_trainer_without_a_count_is_plain_data_parallel():
    assert counted_processes(SimpleNamespace(accelerator = SimpleNamespace(num_processes = 4))) == 4
    assert counted_processes(SimpleNamespace()) == 1


@pytest.mark.parametrize("change", [lambda base: base, _calls_super, _wrapped])
@pytest.mark.parametrize(
    "config", [None, SimpleNamespace(tp_size = 2, cp_size = 1, sp_size = 1, non_data_parallel_size = 2)]
)
def test_factor_matches_the_installed_trainer(config, change):
    trainer = object.__new__(change(Trainer))
    trainer.model = SimpleNamespace(_tp_size = 2)
    trainer.model_accepts_loss_kwargs, trainer.compute_loss_func = True, None
    trainer._loss_shifts_labels = trainer.is_deepspeed_enabled = False
    trainer.args = SimpleNamespace(average_tokens_across_devices = True, world_size = 4, n_gpu = 1)
    trainer.accelerator = SimpleNamespace(
        num_processes = 4, gather = lambda count: count.repeat(4), parallelism_config = config
    )
    labels = torch.tensor([[1, 2, -100], [3, -100, -100]])
    count = trainer._get_num_items_in_batch([{"labels": labels}], torch.device("cpu"))
    assert float(count) == 3 * counted_processes(trainer)
