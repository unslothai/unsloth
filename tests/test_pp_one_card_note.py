# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A pipeline over a model that fits one card says so once: it is slower there than one card or DDP."""

import types

import pytest
import torch

from unsloth.models import pp_env

GIB = 1 << 30


class _Stage(torch.nn.Module):
    num_stages, group = 2, None

    def __init__(self, tp = 1):
        super().__init__()
        self.lora = torch.nn.Parameter(torch.zeros(1024, 1024))
        self.frozen = torch.nn.Parameter(torch.zeros(8), requires_grad = False)
        self.env_layout = types.SimpleNamespace(tp = tp, env_vars = "UNSLOTH_PP_SIZE=2")


def _note(
    monkeypatch,
    weights,
    other,
    card = 24 * GIB,
    device = "cuda",
    tp = 1,
    optim = "adamw_8bit",
):
    """This stage holds `weights` bytes, the other one needs `other` bytes on a smaller card."""

    def all_gather_object(
        parts,
        mine,
        group = None,
    ):
        parts[:] = [mine, (other, card)]

    monkeypatch.setattr(pp_env, "_comm_device", lambda stage: torch.device(device))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_: weights)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *_: types.SimpleNamespace(total_memory = 2 * card)
    )
    monkeypatch.setattr(
        pp_env, "_dist", lambda: types.SimpleNamespace(all_gather_object = all_gather_object)
    )
    return pp_env._one_card_note(_Stage(tp), types.SimpleNamespace(optim = optim))


def test_a_model_that_fits_one_card_is_told(monkeypatch):
    note = _note(monkeypatch, GIB, 2 * GIB)
    # 3 GiB plus 1M trained float32 values: 4 bytes of gradient and 2 of 8-bit moments each
    assert "3.01 GiB" in note and "24.00 GiB" in note, note
    assert "without UNSLOTH_PP_SIZE=2" in note and "faster" in note


@pytest.mark.parametrize(
    "case",
    [
        dict(weights = 7 * GIB, other = 7 * GIB),  # over half of the smaller card
        dict(weights = GIB, other = GIB, device = "cpu"),
        dict(weights = GIB, other = GIB, tp = 2),  # a stage's shards are not counted
    ],
    ids = ["too_large", "cpu", "tensor_parallel"],
)
def test_no_note(monkeypatch, case):
    assert _note(monkeypatch, **case) is None


def test_the_optimizer_state_counts(monkeypatch):
    just = 12 * GIB - 7 * (
        1 << 20
    )  # room for the 6 MiB of 8-bit AdamW, not for the 12 MiB of AdamW
    assert _note(monkeypatch, just, 0) is not None
    assert _note(monkeypatch, just, 0, optim = "adamw_torch") is None
