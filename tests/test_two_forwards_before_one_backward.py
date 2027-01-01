# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import gc
import importlib.util
import os
import pickle

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")
_SPEC = importlib.util.spec_from_file_location("_u_block_compile_two_forwards", _PATH)
M = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(M)

if not M._torch_supported():
    pytest.skip("blocks are not compiled on this torch", allow_module_level = True)

VOCAB = 64


def _model(kind, layers = 2):
    shared = dict(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        attn_implementation = "sdpa",
        use_cache = False,
        pad_token_id = 0,
    )
    torch.manual_seed(0)
    if kind == "qwen3":
        from transformers.models.qwen3 import modeling_qwen3 as modeling
        config = transformers.Qwen3Config(**shared)
        return modeling.Qwen3ForCausalLM(config), modeling.Qwen3DecoderLayer
    from transformers.models.gemma3 import modeling_gemma3 as modeling

    config = transformers.Gemma3TextConfig(
        **shared,
        sliding_window = 64,
        layer_types = ["sliding_attention", "full_attention"] * (layers // 2),
        query_pre_attn_scalar = 8,
    )
    return modeling.Gemma3ForCausalLM(config), modeling.Gemma3DecoderLayer


def _batch(lengths, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, VOCAB, (len(lengths), max(lengths)), generator = g)
    mask = (torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]).long()
    return dict(input_ids = ids * mask, attention_mask = mask)


def _loss(model, batch):
    logits = model(**batch).logits.float()
    weight = torch.arange(1, VOCAB + 1) / VOCAB
    return ((logits * weight).tanh() * batch["attention_mask"][..., None]).pow(2).sum()


FULL, PADDED = [16, 16], [16, 11]
SHORT_FULL, SHORT_PADDED = [12, 12], [12, 7]


@pytest.mark.parametrize(
    "pair",
    [
        (FULL, PADDED),
        (PADDED, FULL),
        (FULL, SHORT_PADDED),
        (SHORT_PADDED, FULL),
        (PADDED, SHORT_FULL),
        (FULL, SHORT_FULL),
        (PADDED, FULL, SHORT_FULL),
    ],
    ids = lambda batches: "-then-".join(
        ("full" if a == b else "padded") + str(a) for a, b in batches
    ),
)
@pytest.mark.parametrize(
    "warm", [[], [FULL], [PADDED], [PADDED, FULL], [FULL, SHORT_PADDED]], ids = str
)
@pytest.mark.parametrize("kind", ["qwen3", "gemma3"])
def test_gradients_match_the_uncompiled_model(kind, warm, pair, monkeypatch):
    model, layer_class = _model(kind)
    reference = copy.deepcopy(model)
    original, compile_ = layer_class.forward, torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kw: compile_(fn, backend = "aot_eager_decomp_partition", dynamic = None),
    )

    def run(net, steps):
        net.train()
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        for i, lengths in enumerate(steps[:-1]):
            _loss(net, _batch(lengths, i)).backward()
            net.zero_grad(set_to_none = True)
        losses = [_loss(net, _batch(lengths, 10 + i)) for i, lengths in enumerate(steps[-1])]
        sum(losses).backward()
        return [x.detach() for x in losses], {n: p.grad for n, p in net.named_parameters()}

    steps = [*warm, pair]
    with torch.compiler.set_stance("force_eager"):
        want_loss, want = run(reference, steps)
    torch._dynamo.reset()
    try:
        M._wrap(layer_class, {})
        got_loss, got = run(model, steps)
    finally:
        layer_class.forward = original
        torch._dynamo.reset()
    torch.testing.assert_close(got_loss, want_loss, rtol = 1e-4, atol = 1e-4)
    for name, grad in want.items():
        torch.testing.assert_close(
            got[name], grad, rtol = 1e-3, atol = 1e-4, msg = f"WRONG GRADIENT {name}"
        )


@pytest.mark.parametrize("forwards", [1, 2])
def test_only_a_second_forward_runs_uncompiled(forwards, monkeypatch, capsys):
    model, layer_class = _model("qwen3")
    original, compile_ = layer_class.forward, torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compile_(fn, backend = "aot_eager"))
    monkeypatch.setattr(M, "_WARNED_CAUSES", set())
    traced = []
    monkeypatch.setattr(
        M, "_second_forward_runs_stock", _recorded(M._second_forward_runs_stock, traced)
    )
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    try:
        M._wrap(layer_class, {})
        for step in range(3):
            outputs = [model(**_batch(FULL, step + i)) for i in range(forwards)]
            sum(out.logits.sum() for out in outputs).backward()
    finally:
        layer_class.forward = original
        torch._dynamo.reset()
    old_torch = M._set_lru_cache is None
    assert bool(traced) == old_torch
    assert any(traced) == (old_torch and forwards == 2)
    assert ("more than once" in capsys.readouterr().out) == any(traced)
    for layer in model.model.layers:
        pickle.dumps(layer)


@pytest.mark.parametrize(
    "between, stock",
    [("backward", False), ("nothing", True), ("retain_graph", True)],
)
@pytest.mark.parametrize("unused", [False, True], ids = ["", "unused_branch"])
def test_a_forward_is_pending_only_while_its_graph_can_still_run(
    unused, between, stock, monkeypatch, capsys
):
    if M._set_lru_cache is not None:
        pytest.skip("this torch tells the graphs of two forwards apart")
    model, layer_class = _model("qwen3", layers = 6)
    if unused:
        mlp_class = type(model.model.layers[0].mlp)
        mlp = mlp_class.forward

        def forward(self, x):
            unused = x.sin().exp()  # its saved tensors are gone before any backward
            torch._dynamo.graph_break()
            del unused
            return mlp(self, x)

        monkeypatch.setattr(mlp_class, "forward", forward)
    original, compile_ = layer_class.forward, torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compile_(fn, backend = "aot_eager"))
    monkeypatch.setattr(M, "_WARNED_CAUSES", set())
    traced = []
    monkeypatch.setattr(
        M, "_second_forward_runs_stock", _recorded(M._second_forward_runs_stock, traced)
    )
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    if between == "retain_graph":
        monkeypatch.setattr(torch._functorch.config, "donated_buffer", False)
    # Hold the records: nothing may depend on when Python collects them.
    records = []
    gc.disable()
    try:
        M._wrap(layer_class, {})
        loss = model(**_batch(FULL, 0)).logits.sum()
        records += [M._PENDING_FORWARD[layer]() for layer in model.model.layers]
        if between != "nothing":
            loss.backward(retain_graph = between == "retain_graph")
        traced.clear()
        model(**_batch(FULL, 1)).logits.sum().backward()
    finally:
        gc.enable()
        layer_class.forward = original
        torch._dynamo.reset()
    assert len(records) == 6 and all(record is not None for record in records)
    assert len(traced) >= 6 and all(x is stock for x in traced), traced
    assert ("more than once" in capsys.readouterr().out) == stock


def _recorded(function, results):
    def call(*args):
        results.append(function(*args))
        return results[-1]

    return call


@pytest.fixture
def plain_hook_classes():
    from torch.utils import checkpoint

    base = torch.autograd.graph.saved_tensors_hooks
    classes = [base, checkpoint._checkpoint_hook, checkpoint._recomputation_hook]
    names = ("__enter__", "__exit__", "_unsloth_top")
    before = [{n: c.__dict__[n] for n in names if n in c.__dict__} for c in classes]
    for cls in classes[1:]:
        for name in names:
            if name in cls.__dict__:
                delattr(cls, name)
    yield classes[1:]
    for cls, own in zip(classes, before):
        for name in names:
            if name in own:
                setattr(cls, name, own[name])
            elif name in cls.__dict__:
                delattr(cls, name)


@pytest.mark.parametrize("zoo", ["none", "first", "last"])
def test_the_running_checkpoint_is_known_without_the_torch_function(
    zoo, monkeypatch, plain_hook_classes
):
    from torch.utils import checkpoint

    def wrap_like_the_zoo():
        for cls in plain_hook_classes:

            def __enter__(self, _enter = cls.__enter__):
                return _enter(self)

            def __exit__(
                self,
                *args,
                _exit = cls.__exit__,
            ):
                return _exit(self, *args)

            cls.__enter__, cls.__exit__ = __enter__, __exit__

    if zoo == "first":
        wrap_like_the_zoo()
    monkeypatch.setattr(M, "_top_saved_tensor_hooks", M._track_saved_tensor_hooks())
    if zoo == "last":
        wrap_like_the_zoo()
    calls = []

    def run(x):
        calls.append(M._checkpoint_call())
        return x.sin().exp()

    x = torch.ones(2, requires_grad = True)
    first = checkpoint.checkpoint(run, x, use_reentrant = False)
    second = checkpoint.checkpoint(run, x * 2, use_reentrant = False)
    (first + second).sum().backward()
    assert [recompute for _, recompute in calls] == [False, False, True, True]
    assert calls[0][0] is not None and calls[0][0] is not calls[1][0]
    assert calls[3][0] is calls[0][0] and calls[2][0] is calls[1][0]
    assert M._checkpoint_call() == (None, False)
