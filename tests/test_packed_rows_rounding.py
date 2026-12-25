# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rounding that differs between row shapes must not read as packed documents that see each other."""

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
    ):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Parameter(torch.randn(160, 32, generator = generator) / 32**0.5)
        self.place = torch.randn(64, 32, generator = generator) / 32**0.5
        self.layers = torch.nn.ModuleList(
            _Layer(generator, rounding, "mixed" if index == blind else documents, causal)
            for index in range(48)
        )
        self.positions = positions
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
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_ids = position_ids)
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
    ],
)
def test_documents_that_mix_or_positions_that_go_on_are_still_refused(rounding, fault):
    assert _honored(rounding = rounding, **fault) is False


@pytest.mark.skipif(not hasattr(transformers, "Gemma4TextConfig"), reason = "needs Gemma 4")
def test_a_deep_gemma4_mixture_of_experts_in_bf16_keeps_packed_rows():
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
    assert _packed_rows_verdict(model, config) == "as_is"
