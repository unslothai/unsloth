# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An input embedding kept in host RAM (`offload_embedding`, `offload_layers = "auto"`) must not switch off the
CUDA-graph decode of Llama / Qwen / Mistral or the shared DPO prompts."""

from types import SimpleNamespace

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import torch

import unsloth.models._decode_graphs as G
from unsloth.models import dpo_prefix_share as dps

CARD = torch.device("cuda", 0)


class _OnCard(torch.nn.Module):
    """A model whose decoder parameters report a GPU while its input embedding is on the CPU."""

    def __init__(self, offloaded = True):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(8, 4)
        self.model.layers = torch.nn.ModuleList()
        self.lm_head = torch.nn.Linear(4, 8, bias = False)
        self.base_model_prefix = "model"
        if offloaded:
            self.model.embed_tokens._unsloth_offload_hooks_installed = True

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def parameters(self, recurse = True):
        yield self.model.embed_tokens.weight
        yield SimpleNamespace(device = CARD, dtype = torch.float16, shape = (4, 8), data_ptr = lambda: 1)


def _fingerprint(model):
    return G._fingerprint(model, model.model.layers, 16)


def test_decode_step_is_graphable_with_the_embedding_in_host_ram(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DECODE_HOST_EMBEDDING_GRAPHS", raising = False)
    assert _fingerprint(_OnCard()) is not None
    # Any other weight on the host still decodes eagerly.
    assert _fingerprint(_OnCard(offloaded = False)) is None
    monkeypatch.setenv("UNSLOTH_DECODE_HOST_EMBEDDING_GRAPHS", "0")
    assert _fingerprint(_OnCard()) is None


def test_dpo_sharing_asks_for_the_decoders_card(monkeypatch):
    seen = []
    monkeypatch.setattr(
        dps, "_model_eligible", lambda causal_lm, device: seen.append(device) or False
    )
    trainer = SimpleNamespace(model = _OnCard(), ref_model = None, args = None)
    with dps.preference_prefix_share(trainer):
        pass
    assert seen == [CARD]


def _tiny(name, load_in_4bit):
    """A tiny model with its own output head and the input embedding in host RAM."""
    from unsloth import FastLanguageModel
    from unsloth.models.vision import _install_offload_embedding_hooks

    model, tok = FastLanguageModel.from_pretrained(
        name, max_seq_length = 512, load_in_4bit = load_in_4bit
    )
    head, embed = model.get_output_embeddings(), model.get_input_embeddings()
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad = False)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token

    def to_host():
        embed.weight = torch.nn.Parameter(embed.weight.detach().cpu(), requires_grad = False)
        assert _install_offload_embedding_hooks(embed, head, CARD)

    return model, tok, to_host


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA only")
@pytest.mark.parametrize(
    "name",
    [
        "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
        "trl-internal-testing/tiny-Qwen3ForCausalLM",
    ],
)
@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_graph_decode_with_a_host_embedding_is_bitwise_eager(name, load_in_4bit, monkeypatch):
    model, tok, to_host = _tiny(name, load_in_4bit)
    prompts = ["Once upon a time there was", "def f(x):", "1, 2, 3,"]
    enc = tok(prompts, return_tensors = "pt", padding = True).to("cuda")

    def generate(enabled):
        monkeypatch.setattr(G, "ENABLED", enabled)
        out = model.generate(
            **enc, max_new_tokens = 40, min_new_tokens = 40, do_sample = False, use_cache = True,
            pad_token_id = tok.pad_token_id, output_logits = True, return_dict_in_generate = True,
        )  # fmt: skip
        return out.sequences.cpu(), torch.stack(out.logits).cpu()

    replays = lambda: G.stats(model).get("replays", 0)
    on_card = generate(True)
    to_host()
    for expected, enabled in ((0, False), (40 - 2, True), (40 - 2, True)):
        before = replays()
        seq, logits = generate(enabled)
        assert replays() - before == expected, G.stats(model)
        assert torch.equal(on_card[0], seq) and torch.equal(on_card[1], logits)
