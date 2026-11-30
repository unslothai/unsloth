# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A per-layer NVFP4 policy sees the plain model when LoRAs are baked: adapter Linears stay bf16, base Linears
are matched without PEFT's ``base_layer`` hop."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from core.inference.diffusion_lora import lora_unavailable_reason  # noqa: E402
from core.inference.diffusion_nvfp4_policy import (  # noqa: E402
    NVFP4_POLICIES,
    NVFP4Policy,
    PolicyMismatch,
    Rule,
    assign_precisions,
)


@pytest.mark.parametrize("policy", NVFP4_POLICIES, ids = lambda p: p.policy_id)
def test_a_policy_nvfp4_base_takes_loras(policy):
    for base in (*policy.base_repos, None):
        assert (
            lora_unavailable_reason(
                engine = "diffusers",
                family = policy.family,
                model_kind = "pipeline",
                transformer_quant = "nvfp4",
                compiled = True,
                base_repo = base,
            )
            is None
        ), (policy.policy_id, base)


class _Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.to_q = nn.Linear(width, width)
        self.to_k = nn.Linear(width, width)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(width, width))


class _Tiny(nn.Module):
    def __init__(
        self,
        width: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block(width) for _ in range(blocks)])
        self.proj_out = nn.Linear(width, 8)


_POLICY = NVFP4Policy(
    policy_id = "test_lora_v1",
    version = 1,
    family = "test",
    base_repos = ("test/tiny",),
    rules = (Rule(suffix = "mod.1", precision = "nvfp4", expect = 2),),
    expected_counts = {"nvfp4": 2, "fp8": 4, "bf16": 1},
)


def _model() -> nn.Module:
    torch.manual_seed(0)
    return _Tiny().to(torch.bfloat16)


def _with_lora(model: nn.Module) -> nn.Module:
    from peft import LoraConfig, inject_adapter_in_model
    config = LoraConfig(r = 4, lora_alpha = 4, target_modules = ["to_q", "to_k", "mod.1"])
    return inject_adapter_in_model(config, model, adapter_name = "style")


def test_policy_assignment_is_unchanged_by_attached_adapters():
    plain = assign_precisions(_model(), _POLICY, min_features = 16)
    model = _with_lora(_model())
    assert any(".lora_A." in n for n, _ in model.named_modules())
    baked = assign_precisions(model, _POLICY, min_features = 16)
    # Same precisions on the same layers, addressed through the adapter's base_layer.
    unwrapped = {k.replace(".base_layer", ""): v for k, v in baked.items()}
    assert unwrapped == plain
    assert all(".lora_" not in k for k in baked)
    assert baked["blocks.0.mod.1.base_layer"] == "nvfp4"
    assert baked["blocks.1.to_q.base_layer"] == "fp8"


def test_policy_still_refuses_a_model_it_was_not_written_for():
    model = _with_lora(_Tiny(blocks = 3).to(torch.bfloat16))
    with pytest.raises(PolicyMismatch):
        assign_precisions(model, _POLICY, min_features = 16)
