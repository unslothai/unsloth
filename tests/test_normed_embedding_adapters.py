# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Muse and Inkling normalize inside their embedding: trainable token rows must pass that norm too."""

import importlib

import pytest
import torch
import unsloth  # noqa: F401  (patches PEFT)
from peft import LoraConfig, get_peft_model
from torch.func import functional_call

V, H = 64, 16
CLASSES = {
    "muse_glimmer": "MuseGlimmerTextNormedEmbedding",
    "muse_spark": "MuseSparkTextNormedEmbedding",
    "inkling": "InklingNormedEmbedding",
    "inkling2": "Inkling2NormedEmbedding",
    "inkling2_loop": "Inkling2LoopNormedEmbedding",
}
KINDS = {
    "tokens": dict(target_modules = ["proj"], trainable_token_indices = {"embed_tokens": [12, 3, 0]}),
    "copy": dict(target_modules = ["proj"], modules_to_save = ["embed_tokens"]),
}


class _Model(torch.nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embed_tokens, self.proj = embedding, torch.nn.Linear(H, H, bias = False)

    def forward(self, ids):
        return self.embed_tokens(ids)


def _embedding(family = None):
    cls, kwargs = torch.nn.Embedding, {}
    if family is not None:
        try:
            module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        except ImportError:
            pytest.skip(f"this transformers has no {family}")
        cls, kwargs = getattr(module, CLASSES[family], None), dict(norm_eps = 1e-6)
        if cls is None:
            pytest.skip(f"this transformers normalizes {family} outside the embedding")
    torch.manual_seed(0)
    out = cls(V, H, padding_idx = 0, **kwargs)
    with torch.no_grad():
        out.weight.normal_().mul_(0.02)
        for p in getattr(out, "embed_norm", torch.nn.Identity()).parameters():
            p.uniform_(0.5, 2.0)  # a norm applied twice then shows
    return out


def _train(model):
    """Any change of the trainable tensors."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, generator = generator) * 0.05)


IDS = torch.tensor([[3, 5, 12, 3], [0, 11, 3, 7]])


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("family", sorted(CLASSES))
def test_the_norm_is_applied_once_before_and_after_a_merge(family, kind):
    base = _embedding(family)
    want = base(IDS).detach().clone()
    model = get_peft_model(_Model(base), LoraConfig(r = 4, lora_alpha = 8, **KINDS[kind]))
    torch.testing.assert_close(model(IDS).detach(), want)
    _train(model)
    out = model(IDS)
    assert not torch.allclose(out.detach(), want)
    grad = torch.randn(out.shape, generator = torch.Generator().manual_seed(2))
    out.backward(grad)
    grads = [p.grad for n, p in model.named_parameters() if p.requires_grad and "embed_tokens" in n]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    with model.disable_adapter():
        torch.testing.assert_close(model(IDS).detach(), want)
    merged = model.merge_and_unload()
    assert type(merged.embed_tokens).__name__ == CLASSES[family]
    torch.testing.assert_close(out.detach(), merged(IDS).detach(), rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("family", sorted(CLASSES))
def test_the_token_rows_get_the_gradient_of_the_table(family):
    base = _embedding(family)
    model = get_peft_model(_Model(base), LoraConfig(r = 4, **KINDS["tokens"]))
    _train(model)
    layer = model.base_model.model.embed_tokens.token_adapter
    rows = layer.trainable_tokens_delta["default"]
    out = model(IDS)
    want = functional_call(
        layer.base_layer, {"weight": layer.get_merged_weights(["default"])}, (IDS,)
    )
    grad = torch.randn(out.shape, generator = torch.Generator().manual_seed(2))
    torch.testing.assert_close(*(torch.autograd.grad(o, rows, grad)[0] for o in (out, want)))


@pytest.mark.parametrize("family", sorted(CLASSES))
def test_a_mixed_batch_keeps_the_rows_of_an_adapter_without_token_rows(family):
    base = _embedding(family)
    want = base(IDS).detach().clone()
    model = get_peft_model(_Model(base), LoraConfig(r = 4, **KINDS["tokens"]))
    _train(model)
    model.add_adapter("plain", LoraConfig(r = 4, target_modules = ["proj"]))
    layer = model.base_model.model.embed_tokens.token_adapter
    torch.testing.assert_close(layer.forward_adapters(IDS, ["plain"]).detach(), want)
    assert not torch.allclose(layer.forward_adapters(IDS, ["default"]).detach(), want)
    model.set_adapter("plain")
    torch.testing.assert_close(model(IDS).detach(), want)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_plain_embedding_is_left_alone(kind):
    base = _embedding()
    model = get_peft_model(_Model(base), LoraConfig(r = 4, lora_alpha = 8, **KINDS[kind]))
    _train(model)
    out = model(IDS).detach()
    torch.testing.assert_close(out, model.merge_and_unload()(IDS).detach(), rtol = 1e-5, atol = 1e-5)
