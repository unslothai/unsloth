# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

pytest.importorskip("transformers.modeling_layers")
import unsloth  # noqa: E402,F401


@pytest.mark.parametrize("family", ["nemochonk", "nemochonk_mxfp4", "deepseek_v41_mxfp4"])
def test_planning_does_not_materialize_expert_stacks(family):
    from torch.utils._python_dispatch import TorchDispatchMode
    from unsloth_zoo.meta_init import init_empty_weights_no_alloc

    packed = family.endswith("_mxfp4")
    if family == "deepseek_v41_mxfp4":
        from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig
        from unsloth.models.deepseek_v41.modeling import _DeepseekV41Experts

        cfg = DeepseekV41TextConfig(unsloth_experts_format = "mxfp4")

        def build():
            return _DeepseekV41Experts(cfg, cfg.n_routed_experts)

    else:
        from unsloth.models.nemochonk.configuration import NemoChonkConfig
        from unsloth.models.nemochonk.modeling import NemoChonkExperts

        cfg = NemoChonkConfig(unsloth_experts_format = "mxfp4" if packed else None)

        def build():
            return NemoChonkExperts(cfg, 0)

    class CheckStorage(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            kwargs = kwargs or {}
            if func in (torch.ops.aten.zeros.default, torch.ops.aten.empty.memory_format):
                # Small scale tensors stay on CPU; only the expert stacks are checked.
                if len(args[0]) == (4 if packed else 3) and args[0][0] == cfg.n_routed_experts:
                    assert torch.device(kwargs.get("device") or "cpu").type == "meta", args[0]
            return func(*args, **kwargs)

    with CheckStorage(), init_empty_weights_no_alloc():
        experts = build()
    assert len(list(experts.parameters())) == (4 if packed else 2)
    assert all(p.is_meta for p in experts.parameters())

    cfg.n_routed_experts, cfg.moe_intermediate_size = 2, 64
    cfg.hidden_size = cfg.moe_latent_size = 32
    for p in build().parameters():
        assert p.requires_grad == (not packed)
        assert torch.count_nonzero(p).item() == 0


def test_planning_does_not_materialize_parameter_backed_engram_scales():
    from torch.utils._python_dispatch import TorchDispatchMode
    from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig
    from unsloth.models.deepseek_v41.modeling import DeepseekV41EngramEmbedding
    from unsloth_zoo.meta_init import init_empty_weights_no_alloc

    class CheckStorage(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            kwargs = kwargs or {}
            if func in (torch.ops.aten.ones.default, torch.ops.aten.empty.memory_format):
                if torch.Size(args[0]).numel() >= 1 << 28:
                    assert torch.device(kwargs.get("device") or "cpu").type == "meta", args[0]
            return func(*args, **kwargs)

    cfg = DeepseekV41TextConfig()
    rows, dim, block = cfg.engram_num_embeddings[0], cfg.engram_head_dim, cfg.engram_block_size
    with CheckStorage(), init_empty_weights_no_alloc():
        table = DeepseekV41EngramEmbedding(rows, dim, block)
    assert table.weight.is_meta and table.weight_scale_inv.is_meta
    assert table.weight_scale_inv.shape == (rows, dim // block)

    scales = DeepseekV41EngramEmbedding(8, dim, block).weight_scale_inv
    assert not scales.requires_grad and torch.equal(scales, torch.ones(8, dim // block))
