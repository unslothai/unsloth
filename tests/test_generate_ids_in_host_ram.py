# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate() with the tokenizer's output left in host RAM: the inputs go to the model's card, as in transformers."""

from types import SimpleNamespace

import pytest
import torch
from real_accelerator import has_real_cuda

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models.falcon_h1 as falcon_h1
import unsloth.models.llama as llama


def _record_moves(monkeypatch):
    moves, to = [], torch.Tensor.to

    def record(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            moves.append(tuple(self.shape))
            return self.clone()
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", record)
    return moves


def _prepared(monkeypatch, module, device):
    moves = _record_moves(monkeypatch)
    model = SimpleNamespace(device = device, config = SimpleNamespace(num_logits_to_keep = 1))
    ids = torch.tensor([[5, 6, 7], [8, 9, 3]])
    out = module._fast_prepare_inputs_for_generation(
        model,
        ids,
        attention_mask = torch.tensor([[0, 1, 1], [1, 1, 1]]),
        cache_position = torch.arange(3),
        use_cache = True,
    )
    assert torch.equal(out["input_ids"], ids)
    assert out["position_ids"].tolist() == [[1, 0, 1], [0, 1, 2]]
    return moves


@pytest.mark.parametrize("module", (llama, falcon_h1))
def test_inputs_in_host_ram_go_to_the_card(monkeypatch, module):
    moves = _prepared(monkeypatch, module, torch.device("cuda", 0))
    assert sorted(moves) == [(2, 3), (2, 3), (3,)]


@pytest.mark.parametrize("module", (llama, falcon_h1))
@pytest.mark.parametrize("device", ("cpu", "meta"))
def test_inputs_stay_when_the_model_names_no_card(monkeypatch, module, device):
    assert _prepared(monkeypatch, module, torch.device(device)) == []


def _native_prepare(name):
    if name == "nemochonk":
        from unsloth.models.nemochonk.modeling import NemoChonkForCausalLM as cls
    else:
        from unsloth.models.deepseek_v41.modeling import DeepseekV41ForCausalLM as cls
    return cls.prepare_inputs_for_generation


@pytest.mark.parametrize("name", ("nemochonk", "deepseek_v41"))
@pytest.mark.parametrize("device, count", (("cuda", 2), ("cpu", 0)))
def test_native_models_move_inputs_in_host_ram(monkeypatch, name, device, count):
    prepare, moves = _native_prepare(name), _record_moves(monkeypatch)
    ids = torch.tensor([[5, 6, 7]])
    out = prepare(
        SimpleNamespace(device = torch.device(device)), ids, attention_mask = torch.ones_like(ids)
    )
    assert out["input_ids"][0, -1] == 7
    assert len(moves) == count


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
@pytest.mark.parametrize(
    "name, offload_embedding",
    (
        ("trl-internal-testing/tiny-LlamaForCausalLM-3.2", False),
        ("trl-internal-testing/tiny-Qwen3ForCausalLM", False),
        # Only an embedding of its own can wait in RAM; the tiny Llama's is also its output head.
        ("trl-internal-testing/tiny-Qwen3ForCausalLM", True),
    ),
)
def test_cuda_ids_in_host_ram_write_the_same_tokens(name, offload_embedding):
    from unsloth import FastLanguageModel
    from unsloth.models import _decode_graphs as G

    model, _ = FastLanguageModel.from_pretrained(
        name, max_seq_length = 512, load_in_4bit = False, dtype = torch.float16
    )
    if offload_embedding:
        from unsloth.models.vision import offload_input_embedding
        offload_input_embedding(model)
    FastLanguageModel.for_inference(model)
    ids = torch.randint(10, 100, (2, 7), generator = torch.Generator().manual_seed(0))
    outs, replays = [], []
    for x in (ids.cuda(), ids):
        before = G.stats(model).get("replays", 0)
        out = model.generate(
            input_ids = x,
            attention_mask = torch.ones_like(x),
            max_new_tokens = 48,
            min_new_tokens = 48,
            do_sample = False,
        )
        outs.append(out.cpu())
        replays.append(G.stats(model).get("replays", 0) - before)
    assert torch.equal(*outs)
    assert replays[1] == replays[0] > 0, replays
