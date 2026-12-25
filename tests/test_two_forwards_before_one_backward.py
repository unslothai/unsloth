# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Two forward passes before one backward (pipelines, contrastive losses) with non-reentrant checkpointing: a compiled
block's recompute must follow its own forward, whatever batch ran in between."""

import copy
import importlib.util
import os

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


def _model(kind):
    shared = dict(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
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
        layer_types = ["sliding_attention", "full_attention"],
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
    ],
    ids = lambda pair: "-then-".join("full" if a == b else "padded" for a, b in pair)
    + str(pair[0][0])
    + str(pair[1][0]),
)
@pytest.mark.parametrize(
    "warm", [[], [FULL], [PADDED], [PADDED, FULL], [FULL, SHORT_PADDED]], ids = str
)
@pytest.mark.parametrize("kind", ["qwen3", "gemma3"])
def test_gradients_match_the_uncompiled_model(kind, warm, pair, monkeypatch):
    model, layer_class = _model(kind)
    reference = copy.deepcopy(model)
    original, compile_ = layer_class.forward, torch.compile
    # The partitioner of real training decides what is saved, without building kernels.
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
