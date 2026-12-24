# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Not in test_flex_decode_gemma4.py: that module skips on transformers without Gemma 4, this test needs no Gemma 4."""

import torch


def test_a_compiled_mask_call_takes_the_config_proxy_of_31b_and_26b():
    from transformers import LlamaConfig
    from unsloth_zoo.temporary_patches.gemma4 import _Gemma4KVSharedSafeProxy

    import unsloth.models._flex_decode as FD

    config = LlamaConfig(hidden_size = 32, num_attention_heads = 2, num_hidden_layers = 1)

    def build(x, config):
        FD._note(config, "full", "not a one-token step")
        return x + len(FD._LAYERS.get(config, {}))

    FD._LAYERS.set(config, {"full": {(16, 2, 2)}})
    out = torch.compile(build, backend = "eager")(torch.zeros(2), _Gemma4KVSharedSafeProxy(config))
    assert out.tolist() == [1, 1]  # the layers recorded for the config behind the proxy
    assert FD._MASK_REASONS.get(config) == {"full": "not a one-token step"}
