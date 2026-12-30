# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

OPTIONS = dict(
    do_sample = False,
    max_new_tokens = 4,
    min_new_tokens = 4,
    return_dict_in_generate = True,
    output_logits = True,
)


@functools.lru_cache(maxsize = None)
def _folder(repo):
    """One download for all tests: a request that the Hub refuses would fail one of 16 loads."""
    from huggingface_hub import snapshot_download
    return snapshot_download(repo)


@pytest.fixture(params = ["tiny-Gemma3ForConditionalGeneration", "tiny-LlamaForCausalLM-3.2"])
def model(request):
    from unsloth import FastModel

    model, _ = FastModel.from_pretrained(
        _folder(f"trl-internal-testing/{request.param}"),
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 2048,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
    )
    model.generation_config.pad_token_id = 0
    return FastModel.for_inference(model) or model


# 1,100 tokens exceed this Gemma 3's sliding window.
@pytest.mark.parametrize("length", [20, 1100])
@pytest.mark.parametrize("name", ["past_key_values", "cache"])
def test_the_returned_cache_can_be_continued(model, length, name):
    from unsloth.models._cache_kwarg import output_cache

    if name == "cache" and "cache" not in type(model).forward.__code__.co_varnames:
        import transformers
        if tuple(map(int, transformers.__version__.split(".")[:2])) < (5, 24):
            pytest.skip(reason = "this transformers has no cache argument")
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 200, (2, length), generator = generator)
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    cache = None
    for _ in range(3):
        given = {} if cache is None else {name: cache}
        out = model.generate(input_ids = ids, attention_mask = mask, **given, **OPTIONS)
        fresh = model.generate(input_ids = ids, attention_mask = mask, **OPTIONS)
        assert torch.equal(out.sequences, fresh.sequences)
        for a, b in zip(out.logits, fresh.logits):
            torch.testing.assert_close(a, b, atol = 1e-3, rtol = 1e-3)
        cache = output_cache(out)
        other = torch.randint(5, 200, ids.shape, generator = generator)
        model.generate(input_ids = other, **OPTIONS)
        question = torch.randint(5, 200, (2, 5), generator = generator)
        ids = torch.cat((out.sequences, question), dim = 1)
        mask = torch.cat((mask, mask.new_ones((2, ids.shape[1] - mask.shape[1]))), dim = 1)


def test_a_static_cache_the_caller_asked_for_is_left_alone(model):
    from unsloth.models._cache_kwarg import output_cache

    ids = torch.randint(5, 200, (1, 10))
    out = model.generate(input_ids = ids, cache_implementation = "static", **OPTIONS)
    assert not hasattr(output_cache(out), "_unsloth_auto_static")


@pytest.mark.parametrize("where", ["model", "call"])
def test_a_config_that_asks_for_a_growing_cache_can_be_continued(model, where):
    from transformers import GenerationConfig
    from unsloth.models._cache_kwarg import output_cache

    given = {}
    if where == "model":
        model.generation_config.cache_implementation = "dynamic"
    else:
        given["generation_config"] = GenerationConfig(
            cache_implementation = "dynamic", pad_token_id = 0
        )
    ids = torch.randint(5, 200, (1, 10))
    out = model.generate(input_ids = ids, **given, **OPTIONS)
    ids = torch.cat((out.sequences, ids[:, :5]), dim = 1)
    more = model.generate(input_ids = ids, past_key_values = output_cache(out), **OPTIONS)
    assert torch.equal(more.sequences, model.generate(input_ids = ids, **OPTIONS).sequences)


def test_other_prompts_leave_the_returned_rows_alone(model):
    from unsloth.models._cache_kwarg import output_cache

    def rows(cache):
        return [t for layer in cache.layers for t in (layer.keys, layer.values)]

    first, other = torch.randint(5, 200, (2, 1, 20)).unbind()
    out = model.generate(input_ids = first, **OPTIONS)
    held = [output_cache(out)]
    ids = torch.cat((out.sequences, first[:, :5]), dim = 1)
    held.append(output_cache(model.generate(input_ids = ids, past_key_values = held[0], **OPTIONS)))
    saved = [[t.clone() for t in rows(cache)] for cache in held]
    for prompt in (other, other[:, :10]):
        model.generate(input_ids = prompt, max_new_tokens = 8, do_sample = False)
        model.generate(input_ids = prompt, **OPTIONS)
    model.generate(input_ids = ids, past_key_values = held[0], **OPTIONS)
    for cache, before in zip(held, saved):
        assert all(torch.equal(a, b) for a, b in zip(rows(cache), before))
