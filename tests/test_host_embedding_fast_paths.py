# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import torch
from real_accelerator import has_real_cuda

import unsloth.models._decode_graphs as G
from unsloth.models import dpo_prefix_share as dps

CARD = torch.device("cuda", 0)


class _OnCard(torch.nn.Module):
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
    """A tiny model whose output head is a separate copy, so `to_host` moves only the input embedding."""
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


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA only")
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


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA only")
@pytest.mark.parametrize(
    "name",
    [
        "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
        "trl-internal-testing/tiny-Qwen3ForCausalLM",
    ],
)
@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_graph_decode_with_lifted_layers_is_bitwise_streamed(name, load_in_4bit, monkeypatch):
    """offload_layers: a generate with every layer on the card gives the logits of one that streams them."""
    from unsloth import FastLanguageModel
    from unsloth.models._decode_promote import demote_for_training
    from unsloth_zoo.block_swap import find_decoder_layers

    model, tok = FastLanguageModel.from_pretrained(
        name, max_seq_length = 512, load_in_4bit = load_in_4bit, offload_layers = 1
    )
    FastLanguageModel.for_inference(model)
    swap = find_decoder_layers(model)._unsloth_block_swap
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    prompts = ["Once upon a time there was", "def f(x):", "1, 2, 3,"]
    enc = tok(prompts, return_tensors = "pt", padding = True).to("cuda")

    def generate(promote):
        monkeypatch.setenv("UNSLOTH_DECODE_PROMOTE", promote)
        before = G.stats(model).get("replays", 0)
        out = model.generate(
            **enc, max_new_tokens = 40, min_new_tokens = 40, do_sample = False, use_cache = True,
            pad_token_id = tok.pad_token_id, output_logits = True, return_dict_in_generate = True,
        )  # fmt: skip
        replays = G.stats(model).get("replays", 0) - before
        return swap.lifted, replays, out.sequences.cpu(), torch.stack(out.logits).cpu()

    streamed = generate("0")
    assert streamed[:2] == (False, 0)
    for _ in range(2):  # a training step in between moves the weights: the step is recorded again
        lifted = generate("1")
        assert lifted[:2] == (True, 40 - 2)
        assert torch.equal(streamed[2], lifted[2]) and torch.equal(streamed[3], lifted[3])
        demote_for_training(model)
        assert not swap.lifted
    again = generate("0")
    assert again[:2] == (False, 0) and torch.equal(streamed[3], again[3])


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA only")
@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_lifted_layers_given_back_while_decoding_change_no_token(load_in_4bit, monkeypatch):
    """The KV cache grows and does not fit beside the lifted layers: they stream for the rest of the generate."""
    from unsloth import FastLanguageModel
    from unsloth.models import _decode_promote as P
    from unsloth_zoo.block_swap import find_decoder_layers

    model, tok = FastLanguageModel.from_pretrained(
        "trl-internal-testing/tiny-Qwen3ForCausalLM", max_seq_length = 2048,
        load_in_4bit = load_in_4bit, offload_layers = 1,
    )  # fmt: skip
    FastLanguageModel.for_inference(model)
    swap = find_decoder_layers(model)._unsloth_block_swap
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    enc = tok(["Once upon a time", "1, 2, 3,"], return_tensors = "pt", padding = True).to("cuda")
    grown, usable = [], P._usable_bytes
    resize = G.resize_decode_buffers

    def grow(attn, *args, **kwargs):
        grown.append(swap.lifted)
        if fail and len(grown) == 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return resize(attn, *args, **kwargs)

    monkeypatch.setattr(G, "resize_decode_buffers", grow)

    def generate(promote, room = None):
        monkeypatch.setenv("UNSLOTH_DECODE_PROMOTE", promote)
        grown.clear()
        lifted = []

        def usable_bytes(model, device):
            # No room once the layers are on the card, so the growth past 768 rows takes their memory for good.
            lifted.append(swap.lifted)
            return usable(model, device) if room is None or not any(lifted) else room

        monkeypatch.setattr(P, "_usable_bytes", usable_bytes)
        before = G.stats(model).get("replays", 0)
        out = model.generate(
            **enc, max_new_tokens = 900, min_new_tokens = 900, do_sample = False, use_cache = True,
            pad_token_id = tok.pad_token_id, output_logits = True, return_dict_in_generate = True,
        )  # fmt: skip
        replays = G.stats(model).get("replays", 0) - before
        return replays, swap.lifted, out.sequences.cpu(), torch.stack(out.logits).cpu()

    fail, redos = False, G.EAGER_REDOS
    streamed = generate("0")
    assert streamed[:2] == (0, False)
    layers = len(find_decoder_layers(model))
    # Room for the larger cache, none, and an out-of-memory error at the second layer that grows.
    for room, fail in ((None, False), (0, False), (None, True)):
        result = generate("1", room)
        stays = room is None and not fail
        assert result[1] is stays and len(grown) == layers + fail
        assert (850 if stays else 700) < result[0] < (900 if stays else 770)
        assert torch.equal(streamed[2], result[2]) and torch.equal(streamed[3], result[3])
        P.demote_for_training(model)
    assert G.EAGER_REDOS == redos
