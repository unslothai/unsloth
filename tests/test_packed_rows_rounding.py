# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rounding that differs between row shapes must not read as packed documents that see each other, and learned positions
must not hide documents that do."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
rl = pytest.importorskip("unsloth.models.rl")


class _Layer(torch.nn.Module):
    """Mean attention over the row, then one of eight experts. The rounding depends on the row's shape."""

    def __init__(self, generator, rounding, documents, causal):
        super().__init__()
        self.router = torch.randn(32, 8, generator = generator)
        self.experts = torch.randn(8, 32, 32, generator = generator) / 32**0.5
        self.rounding, self.documents, self.causal = rounding, documents, causal

    def forward(self, hidden_states, position_ids):
        x, size = hidden_states[0], hidden_states.shape[1]
        keep = torch.ones(size, size)
        if self.causal:
            keep = keep.tril()
        if self.documents == "apart":
            document = (position_ids[0] == 0).cumsum(0)
            keep = keep * (document[:, None] == document[None])
        x = x + 2 * (keep / keep.sum(1, keepdim = True)) @ x
        x = x + self.rounding * torch.randn(x.shape, generator = torch.Generator().manual_seed(size))
        x = (self.experts[(x @ self.router).argmax(-1)] @ x[..., None])[..., 0]
        return (x / x.norm(dim = -1, keepdim = True))[None]


class _Toy(torch.nn.Module):
    def __init__(
        self,
        rounding = 0.0,
        documents = "apart",
        positions = None,
        causal = True,
        blind = None,
        outside = None,
    ):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Parameter(torch.randn(160, 32, generator = generator) / 32**0.5)
        self.place = torch.randn(64, 32, generator = generator) / 32**0.5
        self.layers = torch.nn.ModuleList(
            _Layer(generator, rounding, "mixed" if index == blind else documents, causal)
            for index in range(48)
        )
        self.positions, self.outside = positions, outside
        self.config = transformers.LlamaConfig(vocab_size = 160)

    def forward(
        self,
        input_ids,
        position_ids,
        use_cache = False,
        packed_seq_lengths = None,
    ):
        hidden_states = self.embed[input_ids]
        if self.positions == "read":
            hidden_states = hidden_states + self.place[position_ids]
        elif self.positions == "ignored":
            hidden_states = hidden_states + self.place[: input_ids.shape[1]]
        for index, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, position_ids = position_ids)
            if index == self.outside:
                hidden_states = hidden_states + 2 * hidden_states.mean(1, keepdim = True)
        return hidden_states


def _honored(**kwargs):
    return rl._packing_honored(_Toy(**kwargs), packed_lengths = True, compiled_blocks = False)


@pytest.mark.parametrize("rounding", [0.0, 0.001])
@pytest.mark.parametrize("positions", [None, "read"])
@pytest.mark.parametrize("causal", [True, False])
def test_rounding_that_adds_up_over_the_layers_keeps_packed_rows(rounding, positions, causal):
    assert _honored(rounding = rounding, positions = positions, causal = causal)


@pytest.mark.parametrize("rounding", [0.0, 0.001])
@pytest.mark.parametrize(
    "fault",
    [
        dict(documents = "mixed"),
        dict(documents = "mixed", causal = False),
        dict(documents = "mixed", positions = "read"),
        dict(blind = 0),
        dict(blind = 47),
        dict(positions = "ignored"),
        dict(outside = 23),
        dict(outside = 47),
        dict(outside = 47, positions = "read"),
    ],
)
def test_documents_that_mix_or_positions_that_go_on_are_still_refused(rounding, fault):
    assert _honored(rounding = rounding, **fault) is False


@pytest.mark.parametrize("documents", ["apart", "mixed"])
def test_the_layers_are_asked_while_the_check_of_the_compiled_blocks_waits(monkeypatch, documents):
    """On a card Unsloth compiles the blocks: that check keeps its hooks on them during the layer check."""
    import contextlib
    import sys
    from types import SimpleNamespace

    block_compile = SimpleNamespace(
        graphs_quiet = lambda stock = False: contextlib.nullcontext(),
        compiled_block_kinds = lambda model: [model.layers[0]],
    )
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", block_compile)
    model = _Toy(rounding = 0.001, positions = "read", documents = documents)
    honored = rl._packing_honored(model, packed_lengths = True)
    assert honored is (documents == "apart")
    assert not any(layer._forward_hooks for layer in model.layers)


@pytest.mark.parametrize(
    "name", ["GPT2", "OpenAIGPT", "BigBird", "RemBert", "XLM", "Bloom", "Llama"]
)
def test_learned_positions_do_not_hide_a_leak(name):
    """The verdict must agree with what counts: does the second text move when only the first one changes?"""
    from unsloth._packed_rows import _packed_rows_verdict

    size = dict(vocab_size = 200)
    config, model = {
        "GPT2": ("GPT2Config", "GPT2LMHeadModel"),
        "OpenAIGPT": ("OpenAIGPTConfig", "OpenAIGPTLMHeadModel"),
        "BigBird": ("BigBirdConfig", "BigBirdForCausalLM"),
        "RemBert": ("RemBertConfig", "RemBertForCausalLM"),
        "XLM": ("XLMConfig", "XLMWithLMHeadModel"),
        "Bloom": ("BloomConfig", "BloomForCausalLM"),
        "Llama": ("LlamaConfig", "LlamaForCausalLM"),
    }[name]
    size |= {
        "GPT2": dict(n_embd = 32, n_layer = 2, n_head = 4, n_positions = 128),
        "OpenAIGPT": dict(n_embd = 32, n_layer = 2, n_head = 4, n_positions = 128),
        "XLM": dict(
            emb_dim = 32, n_layers = 2, n_heads = 4, max_position_embeddings = 128, causal = True, n_langs = 1
        ),
        "Bloom": dict(hidden_size = 32, n_layer = 2, n_head = 4),
    }.get(
        name,
        dict(
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            max_position_embeddings = 128,
        ),
    )
    if name in ("BigBird", "RemBert"):
        size |= dict(is_decoder = True)
    if name == "BigBird":
        size |= dict(attention_type = "original_full")
    if name == "RemBert":
        size |= dict(input_embedding_size = 16, output_embedding_size = 16)
    torch.manual_seed(0)
    config = getattr(transformers, config)(**size)
    config._attn_implementation = "eager"
    model = getattr(transformers, model)(config).float()
    config.use_cache = False
    try:
        verdict = _packed_rows_verdict(model, config)
    except (
        ValueError
    ):  # no packed_seq_lengths (Bloom on Transformers 4): the trainer keeps padded rows
        verdict = "mixes"
    positions = torch.cat([torch.arange(12), torch.arange(9)])[None]
    ids = torch.randint(10, 200, (2, 21))
    ids[1, 12:] = ids[0, 12:]
    with torch.no_grad():
        first, second = (
            model.eval()(input_ids = row[None], position_ids = positions).logits[0, 12:] for row in ids
        )
    mixes = float((first - second).abs().max()) > 1e-5
    assert mixes or name in ("GPT2", "Bloom", "Llama")
    assert verdict == ("mixes" if mixes else "as_is")


def test_an_error_in_the_layer_check_refuses_and_is_logged(monkeypatch):
    lines = []
    monkeypatch.setattr(rl.logger, "info", lines.append)

    def broken(self):
        raise RuntimeError("no such argument")

    monkeypatch.setattr(rl._LayerCheck, "apart", broken)
    assert _honored(documents = "mixed") is False
    assert [line for line in lines if "RuntimeError: no such argument" in line]


@pytest.mark.skipif(not hasattr(transformers, "Gemma4TextConfig"), reason = "needs Gemma 4")
@pytest.mark.parametrize("rounding", [0.0, 0.03])
def test_a_deep_gemma4_mixture_of_experts_in_bf16_keeps_packed_rows(monkeypatch, rounding):
    from unsloth._packed_rows import _packed_rows_verdict

    torch.manual_seed(0)
    config = transformers.Gemma4TextConfig(
        vocab_size = 2048,
        vocab_size_per_layer_input = 2048,
        hidden_size_per_layer_input = 0,
        hidden_size = 256,
        intermediate_size = 512,
        moe_intermediate_size = 64,
        num_hidden_layers = 30,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 64,
        enable_moe_block = True,
        num_experts = 128,
        top_k_experts = 8,
        num_kv_shared_layers = 0,
        attn_implementation = "sdpa",
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
    )
    model = transformers.Gemma4ForCausalLM(config).to(torch.bfloat16)
    checks, layer_check = [], rl._LayerCheck

    def counted(*args):
        checks.append(layer_check(*args))
        return checks[-1]

    monkeypatch.setattr(rl, "_LayerCheck", counted)

    def round_by_shape(module, args, out):
        noise = torch.randn(out.shape, generator = torch.Generator().manual_seed(out.shape[-2]))
        return out * (1 + rounding * noise).to(out.dtype)

    if rounding:
        for layer in model.model.layers:
            layer.mlp.register_forward_hook(round_by_shape)
    assert _packed_rows_verdict(model, config) == "as_is"
    if rounding:
        assert [len(check.leaks) for check in checks] == [30]
