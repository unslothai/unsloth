# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The backward pass of a check must not train: layerwise optimizers step from hooks on the weights."""

import os

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

import pytest

torch = pytest.importorskip("torch")
import unsloth  # noqa: F401,E402
from transformers import BertConfig, BertModel, Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from unsloth.models import _decision_fast  # noqa: E402
from unsloth.optimizers.auto_fit import InBackwardOptimizer  # noqa: E402
from unsloth.utils.packing import packed_texts_stay_apart  # noqa: E402

SIZES = dict(
    vocab_size = 200,
    hidden_size = 32,
    intermediate_size = 64,
    num_hidden_layers = 2,
    num_attention_heads = 4,
)


def _layerwise(model):
    """GaLore and APOLLO, as Transformers hooks them."""
    optimizers = {p: torch.optim.AdamW([p], lr = 0.1) for p in model.parameters()}

    def hook(p):
        if p.grad is not None:
            optimizers[p].step()
            optimizers[p].zero_grad()

    for p in optimizers:
        p.register_post_accumulate_grad_hook(hook)
    return lambda: None


def _lomo(model):
    """LOMO: the hook on one gradient steps the weights that already have theirs."""
    params = list(model.parameters())

    def step(grad = None):
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.sub_(p.grad.sign(), alpha = 0.1)
                    p.grad = None

    for p in params:
        p.register_hook(step)
    return step


def _auto_fit(model):
    optimizer = InBackwardOptimizer(torch.optim.AdamW(model.parameters(), lr = 0.1))
    optimizer._armed = True  # as inside a training step
    return optimizer.step


def _adamw(model):
    return torch.optim.AdamW(model.parameters(), lr = 0.1).step


def _packing_check():
    model = Qwen3ForCausalLM(Qwen3Config(num_key_value_heads = 2, head_dim = 8, **SIZES)).train()
    ids = torch.randint(3, 200, (1, 40))

    def check():
        # A plain attention mask: the texts do see each other, which is not the point here.
        assert packed_texts_stay_apart(model, ids, [25, 15]) in (True, False)

    def loss():
        return model(input_ids = ids, labels = ids).loss

    return model, check, loss


def _decision_warm_up():
    model = torch.nn.Module()
    model.encoder = BertModel(BertConfig(**SIZES), add_pooling_layer = False)
    ids = torch.randint(5, 200, (2, 20))

    def loss():
        return model.encoder(input_ids = ids).last_hidden_state.square().sum()

    return model.train(), lambda: _decision_fast._warm_up(model, None), loss


@pytest.mark.parametrize("make", [_packing_check, _decision_warm_up])
@pytest.mark.parametrize("optimizer", [_layerwise, _lomo, _auto_fit, _adamw])
def test_a_check_leaves_the_weights_and_the_next_step_trains(optimizer, make):
    torch.manual_seed(0)
    model, check, loss = make()
    step = optimizer(model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    check()
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]), n
        assert p.grad is None, n
    loss().backward()
    step()
    assert all(not torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_a_check_keeps_no_gradients_of_a_layerwise_optimizer():
    """Such an optimizer is chosen when the gradients of all weights do not fit together."""
    model, check, _ = _packing_check()
    _layerwise(model)
    live = []

    def count(p):
        live.append(sum(q.grad is not None for q in model.parameters()))

    count._unsloth_only_looks = True
    for p in model.parameters():
        p.register_post_accumulate_grad_hook(count)
    check()
    # A hook that only looks still runs; the check starts behind the embedding.
    assert len(live) == len(list(model.parameters())) - 1 and max(live) <= 1
