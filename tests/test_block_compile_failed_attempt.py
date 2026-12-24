# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A decoder layer that torch.compile cannot build runs again without it. The failed attempt may already have run a part
of the layer: what it recorded (router logits of the auxiliary loss) and the random numbers it drew must not count."""

import copy

import pytest
import torch


def _model(dropout):
    transformers = pytest.importorskip("transformers")
    config = transformers.MixtralConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        num_local_experts = 4,
        num_experts_per_tok = 2,
        attention_dropout = dropout,
        router_aux_loss_coef = 0.5,
        output_router_logits = True,
        use_cache = False,
    )
    torch.manual_seed(3407)
    model = transformers.MixtralForCausalLM(config).train()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("gate.weight"):
                param.normal_(
                    0.0, 0.5
                )  # uneven routing: one entry too many changes the auxiliary loss
    return model


@pytest.mark.parametrize("dropout", [0.0, 0.2])
@pytest.mark.parametrize("graphs_that_work", [1, 2, 3])
def test_a_failed_attempt_does_not_change_the_loss(graphs_that_work, dropout, monkeypatch):
    from unsloth.models import _block_compile as bc

    plain = _model(dropout)
    model = copy.deepcopy(plain)
    ids = torch.randint(4, 128, (2, 24), generator = torch.Generator().manual_seed(0))
    real, ran, built = torch.compile, [], []

    def refuses(graph, inputs):
        built.append(1)
        if len(built) > graphs_that_work:
            raise RuntimeError("no kernel for this layer")

        def run(*args):
            ran.append(1)
            return graph(*args)

        return run

    def compile_with_it(fn = None, **kwargs):
        kwargs.pop("options", None)
        return real(fn, **{**kwargs, "backend": refuses})

    monkeypatch.setattr(torch, "compile", compile_with_it)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    bc.reset_block_compile_stats()
    layer = type(model.model.layers[0])
    stock = layer.forward
    torch.manual_seed(1)
    want = plain(input_ids = ids, labels = ids)
    try:
        assert bc.patch_block_compile(model)
        monkeypatch.undo()
        torch.manual_seed(1)
        got = model(input_ids = ids, labels = ids)
    finally:
        layer.forward = stock
        torch._dynamo.reset()
    [stats] = bc.get_block_compile_stats().values()
    assert stats["fallback"] == 3 and ran, stats  # a part of the layer did run before the failure
    assert len(got.router_logits) == len(want.router_logits) == 3
    assert float(got.loss) == pytest.approx(float(want.loss), abs = 1e-6)
