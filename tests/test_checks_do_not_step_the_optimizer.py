# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

import pytest

torch = pytest.importorskip("torch")
import unsloth  # noqa: F401,E402
from transformers import BertConfig, BertModel, Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from unsloth.models import _decision_fast  # noqa: E402
from unsloth.optimizers.auto_fit import InBackwardOptimizer  # noqa: E402
from unsloth.utils.packing import hooks_that_step_wait, packed_texts_stay_apart  # noqa: E402

SIZES = dict(
    vocab_size = 200,
    hidden_size = 32,
    intermediate_size = 64,
    num_hidden_layers = 2,
    num_attention_heads = 4,
)


def _layerwise(model):
    optimizers = {p: torch.optim.AdamW([p], lr = 0.1) for p in model.parameters()}

    def hook(p):
        if p.grad is not None:
            optimizers[p].step()
            optimizers[p].zero_grad()

    for p in optimizers:
        p.register_post_accumulate_grad_hook(hook)
    return lambda: None


def _lomo(model):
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
    optimizer._armed = True
    return optimizer.step


def _adamw(model):
    return torch.optim.AdamW(model.parameters(), lr = 0.1).step


def _packing_check():
    model = Qwen3ForCausalLM(Qwen3Config(num_key_value_heads = 2, head_dim = 8, **SIZES)).train()
    ids = torch.randint(3, 200, (1, 40))

    def check():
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


@pytest.mark.parametrize("reentrant", [None, True, False])
@pytest.mark.parametrize("raises", [False, True])
def test_a_check_inside_the_step_is_not_a_reuse(reentrant, raises):
    model, check, loss = _packing_check()
    if reentrant is not None:
        model.gradient_checkpointing_enable({"use_reentrant": reentrant})
        model.enable_input_require_grads()
    optimizer = InBackwardOptimizer(torch.optim.AdamW(model.parameters(), lr = 0.1), model = model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    def stop(*_):
        raise ValueError("stopped")

    with optimizer.armed():
        if raises:
            handle = model.lm_head.register_forward_hook(stop)
            with pytest.raises(ValueError, match = "stopped"):
                check()
            handle.remove()
        else:
            check()
        loss().backward()
        held = [n for n, p in model.named_parameters() if p.grad is not None]
    optimizer.step()
    assert held == []
    assert all(not torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_a_check_keeps_no_gradients_of_a_layerwise_optimizer():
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


@pytest.mark.parametrize("reentrant", [None, True, False])
def test_accumulated_gradients_and_hooks_come_back(reentrant):
    model, check, loss = _packing_check()
    if reentrant is not None:
        model.gradient_checkpointing_enable({"use_reentrant": reentrant})
    ran = []
    weight = model.model.layers[0].self_attn.q_proj.weight
    weight.register_hook(lambda grad: ran.append("tensor") or grad * 2)
    weight.register_post_accumulate_grad_hook(lambda p: ran.append("post"))
    loss().backward()
    grads = {n: (p.grad, p.grad.clone()) for n, p in model.named_parameters()}
    check()
    assert ran == ["tensor", "post"]
    for n, p in model.named_parameters():
        assert p.grad is grads[n][0] and torch.equal(p.grad, grads[n][1]), n
    loss().backward()
    assert ran == ["tensor", "post"] * 2
    for n, p in model.named_parameters():
        torch.testing.assert_close(p.grad, 2 * grads[n][1])


def test_hooks_keep_their_order_when_the_check_raises_and_hooks_change():
    weight, ran = torch.nn.Parameter(torch.ones(3)), []
    tensor = [lambda grad, i = i: ran.append(i) for i in range(4)]
    post = [lambda p, i = i: ran.append(-i) for i in range(1, 4)]
    handles = [weight.register_hook(hook) for hook in tensor[:3]]
    post_handles = [weight.register_post_accumulate_grad_hook(hook) for hook in post]
    with pytest.raises(RuntimeError, match = "check failed"):
        with hooks_that_step_wait([weight]):
            weight.sum().backward()
            assert ran == [] and weight.grad is None
            handles[1].remove()
            post_handles[0].remove()
            weight.register_hook(tensor[3])
            raise RuntimeError("check failed")
    assert list(weight._backward_hooks.values()) == [tensor[0], tensor[2], tensor[3]]
    assert list(weight._post_accumulate_grad_hooks.values()) == post[1:]
    weight.sum().backward()
    assert ran == [0, 2, 3, -2, -3]
