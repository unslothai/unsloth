# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy

import pytest
import torch


class _Experts(torch.nn.Module):
    """Some transformers 5 experts backends build the layer as one graph."""

    def __init__(self, size):
        super().__init__()
        self.proj = torch.nn.Linear(size, size)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        torch._dynamo.graph_break()
        return self.proj(hidden_states) * top_k_weights.sum(-1, keepdim = True)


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
    for block in [m for m in model.modules() if hasattr(m, "experts")]:
        if not isinstance(block.experts, torch.nn.ModuleList):
            block.experts = _Experts(config.hidden_size)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("gate.weight"):
                param.normal_(0.0, 0.5)
    return model


@pytest.fixture
def compile_enabled():
    """Not `monkeypatch`, which the test undoes halfway."""
    with pytest.MonkeyPatch.context() as env:
        env.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
        env.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
        yield


@pytest.mark.usefixtures("compile_enabled")
@pytest.mark.parametrize("dropout", [0.0, 0.2])
@pytest.mark.parametrize("graphs_that_work", [1, 2, 3, 4])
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
    if graphs_that_work == 4 == len(built):
        pytest.skip("only Transformers 4 builds a fifth graph for this layer")
    assert stats["fallback"] == 3 and ran, stats
    assert len(got.router_logits) == len(want.router_logits) == 3
    assert float(got.loss) == pytest.approx(float(want.loss), abs = 1e-6)


@pytest.mark.usefixtures("compile_enabled")
@pytest.mark.parametrize("graphs_that_work", [0, 1])
def test_a_layer_that_cannot_compile_trains_on_under_checkpointing(graphs_that_work, monkeypatch):
    """A batch without padding: the attempt runs on a made-up mask, which the recompute of the plain layer lacks."""
    pytest.importorskip("transformers.models.qwen4_moe")
    from tests import _tiny_mm
    from unsloth.models import _block_compile as bc

    plain = _tiny_mm.build("qwen4_moe", 4, lora = False).train()
    model = copy.deepcopy(plain)
    for m in (plain, model):
        m.gradient_checkpointing_enable({"use_reentrant": False})
    ids = torch.randint(4, 128, (2, 24), generator = torch.Generator().manual_seed(0))
    real, built = torch.compile, []

    def refuses(graph, inputs):
        built.append(1)
        if len(built) > graphs_that_work:
            raise RuntimeError("no kernel for this layer")
        return graph

    def compile_with_it(fn = None, **kwargs):
        kwargs.pop("options", None)
        return real(fn, **{**kwargs, "backend": refuses})

    plain(input_ids = ids, labels = ids).loss.backward()
    monkeypatch.setattr(torch, "compile", compile_with_it)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    bc.reset_block_compile_stats()
    layer = type(model.model.language_model.layers[0])
    stock = layer.forward
    try:
        assert bc.patch_block_compile(model)
        monkeypatch.undo()
        model(input_ids = ids, labels = ids).loss.backward()
    finally:
        layer.forward = stock
        torch._dynamo.reset()
    [stats] = bc.get_block_compile_stats().values()
    assert stats["fallback"], stats
    for (name, got), want in zip(model.named_parameters(), plain.parameters()):
        if want.grad is None:
            continue
        torch.testing.assert_close(got.grad, want.grad, msg = lambda text: f"{name}: {text}")


@pytest.mark.usefixtures("compile_enabled")
def test_4bit_dora_layer_that_cannot_compile_matches_the_uncompiled_model(monkeypatch):
    """The compiled layer gets its float32 input cast to 16-bit, which the recompute of the plain layer does not do."""
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from unsloth.models import _block_compile as bc

    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        use_cache = False,
    )
    torch.manual_seed(0)
    lora = peft.LoraConfig(r = 4, use_dora = True, target_modules = ["q_proj", "down_proj"])
    plain = peft.get_peft_model(transformers.LlamaForCausalLM(config), lora).train()
    for module in list(plain.modules()):
        if "lora_magnitude_vector" in module._modules:
            module.__class__ = type("Linear4bit", (type(module),), {})
    plain.enable_input_require_grads()
    plain.gradient_checkpointing_enable({"use_reentrant": False})
    model = copy.deepcopy(plain)
    ids = torch.randint(4, 128, (2, 24), generator = torch.Generator().manual_seed(0))
    real, casts, cast = torch.compile, [], bc._dora_block_input

    def refuses(graph, inputs):
        raise RuntimeError("no kernel for this layer")

    def compile_with_it(fn = None, **kwargs):
        kwargs.pop("options", None)
        return real(fn, **{**kwargs, "backend": refuses})

    def counted(layer, hidden_states):
        out = cast(layer, hidden_states)
        casts.append(out is not hidden_states)
        return out

    def loss_of(m):
        with torch.autocast("cpu", torch.bfloat16):
            loss = m(input_ids = ids, labels = ids).loss
        loss.backward()
        return loss.detach()

    want_loss = loss_of(plain)
    monkeypatch.setattr(torch, "compile", compile_with_it)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    layer = type(model.base_model.model.model.layers[0])
    stock = layer.forward
    try:
        assert bc.patch_block_compile(model)
        monkeypatch.undo()
        monkeypatch.setattr(bc, "_dora_block_input", counted)
        got_loss = loss_of(model)
    finally:
        layer.forward = stock
        torch._dynamo.reset()
    assert any(casts)
    assert torch.equal(got_loss, want_loss)
    for (name, got), want in zip(model.named_parameters(), plain.parameters()):
        if want.grad is not None:
            assert torch.equal(got.grad, want.grad), name
