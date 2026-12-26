# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""NemoChonk's cache holds only what it needs: no tensor in it keeps the storage of the whole prompt alive."""

import pytest
import torch

pytest.importorskip("transformers.modeling_layers")


def _model():
    from unsloth.models.nemochonk.configuration import NemoChonkConfig
    from unsloth.models.nemochonk.modeling import NemoChonkForCausalLM

    torch.manual_seed(0)
    config = NemoChonkConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        moe_intermediate_size = 64,
        moe_latent_size = 32,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        n_shared_experts = 1,
        layer_pattern = "M-*E",
        num_attention_heads = 4,
        head_dim = 16,
        index_n_heads = 2,
        index_head_dim = 16,
        index_topk = 16,
        linear_num_heads = 4,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
    )
    return NemoChonkForCausalLM(config).float().eval()


@pytest.mark.parametrize("prompt", (1, 2, 200))
def test_cached_tensors_own_no_more_than_they_show(prompt):
    model = _model()
    ids = torch.randint(0, 128, (2, prompt + 3), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(input_ids = ids, use_cache = False).logits
        out = model(input_ids = ids[:, :prompt], use_cache = True)
        for step in range(3):
            cache = getattr(out, "cache", None) or out.past_key_values
            for layer in cache.layers_state:
                for t in layer:
                    assert t.untyped_storage().nbytes() == t.numel() * t.element_size(), tuple(
                        t.shape
                    )
            kwargs = {"cache" if hasattr(out, "cache") else "past_key_values": cache}
            out = model(
                input_ids = ids[:, prompt + step : prompt + step + 1], use_cache = True, **kwargs
            )
            torch.testing.assert_close(
                out.logits[:, -1], want[:, prompt + step], rtol = 1e-4, atol = 1e-4
            )
