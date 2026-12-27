# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import torch

from unsloth.models import tp_native


class _Wrapper(torch.nn.Module):
    def __init__(
        self,
        shape,
        num_experts = 1,
    ):
        super().__init__()
        self._p = torch.zeros(shape)
        self.num_experts = num_experts
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 8, bias = False)})

    def get_param(self):
        return self._p


def test_resume_layout_guard_sees_a_one_expert_shard(monkeypatch):
    monkeypatch.setattr(tp_native, "_lora_b_layout", lambda *a, **k: "grouped_by_expert")
    one = torch.nn.Sequential(_Wrapper((1, 8, 16)))
    assert tp_native._expert_lora_b_layout(one) == "grouped_by_expert"
    full = torch.nn.Sequential(_Wrapper((2, 8, 16), num_experts = 2))
    assert tp_native._expert_lora_b_layout(full) == "grouped_by_expert"
    flat = torch.nn.Sequential(_Wrapper((16, 8)))
    assert tp_native._expert_lora_b_layout(flat) is None
