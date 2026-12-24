# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Z-Image LoRA training reads captions over 512 tokens to the end; shorter ones keep their embeddings and cache."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from core.inference.diffusion_text_length import ZIMAGE_LONG_PROMPTS_ENV  # noqa: E402
from core.training import diffusion_dit_trainer as dit  # noqa: E402
from core.training.diffusion_train_extras import PersistentConditioningCache  # noqa: E402

SPEC = dit._SPECS["z-image"]


@pytest.fixture(autouse = True)
def _default_switch(monkeypatch):
    monkeypatch.delenv(ZIMAGE_LONG_PROMPTS_ENV, raising = False)


class _Encoder(torch.nn.Module):
    """hidden_states[-2] = the token id per row, so an embedding shows which words were read."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.windows = []

    def forward(self, input_ids, attention_mask, output_hidden_states):
        self.windows.append(int(input_ids.shape[1]))
        rows = input_ids[..., None].float()
        return SimpleNamespace(hidden_states = [rows, rows])


def _pipe(positions = 1536):
    from diffusers import ZImagePipeline
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(
        models.WordLevel({"pad": 0, "unknown": 1, "blue": 2, "red": 3}, unk_token = "unknown")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = raw,
        pad_token = "pad",
        unk_token = "unknown",
        chat_template = "{{ 'user ' + messages[0]['content'] + ' assistant' }}",
    )
    pipe = ZImagePipeline(
        scheduler = None, vae = None, text_encoder = None, tokenizer = tokenizer, transformer = None
    )
    pipe.text_encoder = _Encoder()
    pipe._unsloth_text_positions = positions
    return pipe


def _caption(tokens, last = "blue"):
    return "blue " * (tokens - 3) + last  # the template adds two


def _cut(pipe, caption):
    """What a version without long captions stored."""
    embeds, _ = pipe.encode_prompt(
        prompt = caption, device = "cpu", do_classifier_free_guidance = False, max_sequence_length = 512
    )
    return (embeds[0],)


def _cache(tmp_path):
    return PersistentConditioningCache(str(tmp_path), "z-image_base_rev", 512)


def test_two_captions_that_differ_after_512_tokens_train_on_different_embeddings():
    pipe = _pipe()
    (a,), (b,) = SPEC.encode_prompts(pipe, [_caption(600), _caption(600, "red")], "cpu")
    assert a.shape[0] == b.shape[0] == 600
    assert not torch.equal(a, b)


@pytest.mark.parametrize(
    "tokens, positions, rows",
    [(40, 1536, 40), (512, 1536, 512), (513, 1536, 513), (1500, 1536, 1024), (1500, 1024, 992)],
)
def test_window_follows_the_caption_and_the_model(tokens, positions, rows):
    pipe = _pipe(positions)
    ((emb,),) = SPEC.encode_prompts(pipe, [_caption(tokens)], "cpu")
    assert emb.shape[0] == rows
    if tokens <= 512:
        assert pipe.text_encoder.windows == [512]
        assert torch.equal(emb, _cut(pipe, _caption(tokens))[0])


def test_an_old_cache_serves_short_captions_and_only_long_ones_are_encoded_again(tmp_path):
    pipe, cache = _pipe(), _cache(tmp_path)
    captions = [_caption(40), _caption(511), _caption(600)]
    for cap in captions:
        cache.put(cache.text_key(cap), _cut(pipe, cap))
    assert dit._load_warm_conditioning(cache, [], [], captions, "cpu", spec = SPEC) == (None, None)
    pipe.text_encoder.windows.clear()
    encoded = dit._encode_prompts_cached(SPEC, pipe, captions, "cpu", cache)
    assert [e[0].shape[0] for e in encoded] == [40, 511, 600]
    assert pipe.text_encoder.windows == [608]
    # the next run reads everything from the cache
    warm, _ = dit._load_warm_conditioning(cache, [], [], captions, "cpu", spec = SPEC)
    assert all(torch.equal(warm[c][0], e[0]) for c, e in zip(captions, encoded))


def test_a_caption_of_exactly_512_tokens_is_checked_once(tmp_path):
    pipe, cache, cap = _pipe(), _cache(tmp_path), _caption(512)
    cache.put(cache.text_key(cap), _cut(pipe, cap))
    pipe.text_encoder.windows.clear()
    for _ in range(2):
        ((emb,),) = dit._encode_prompts_cached(SPEC, pipe, [cap], "cpu", cache)
        assert torch.equal(emb, _cut(_pipe(), cap)[0])
    assert pipe.text_encoder.windows == [512]


def test_switch_off_keeps_the_old_window_and_entries(monkeypatch, tmp_path):
    monkeypatch.setenv(ZIMAGE_LONG_PROMPTS_ENV, "0")
    pipe, cache, cap = _pipe(), _cache(tmp_path), _caption(600)
    ((emb,),) = dit._encode_prompts_cached(SPEC, pipe, [cap], "cpu", cache)
    assert emb.shape[0] == 512
    assert cache.get(cache.text_key(cap)) is not None


def test_switch_off_does_not_read_a_whole_caption_from_the_cache(monkeypatch, tmp_path):
    pipe, cache, cap = _pipe(), _cache(tmp_path), _caption(600)

    def rows():
        ((emb,),) = dit._encode_prompts_cached(SPEC, pipe, [cap], "cpu", cache)
        return emb.shape[0]

    assert rows() == 600
    monkeypatch.setenv(ZIMAGE_LONG_PROMPTS_ENV, "0")
    assert dit._load_warm_conditioning(cache, [], [], [cap], "cpu", spec = SPEC) == (None, None)
    assert rows() == 512
    monkeypatch.delenv(ZIMAGE_LONG_PROMPTS_ENV)
    assert rows() == 600


def test_other_families_keep_one_key(tmp_path):
    cache = _cache(tmp_path)
    spec = SimpleNamespace(encode_prompts = lambda pipe, caps, device: [(torch.ones(700, 2),)])
    dit._encode_prompts_cached(spec, None, ["a"], "cpu", cache)
    assert cache.get(cache.text_key("a")) is not None


def test_block_swap_counts_the_long_part_of_a_caption():
    embeds = {"a": (torch.zeros(40, 2),), "b": (torch.zeros(700, 2),)}
    assert dit._long_caption_tokens(SPEC, embeds) == 188
    assert dit._long_caption_tokens(SPEC, {"a": embeds["a"]}) == 0
    assert dit._long_caption_tokens(dit._SPECS["qwen-image"], embeds) == 0


def test_the_loader_reads_the_text_limit_from_the_model(monkeypatch):
    from diffusers import ZImageTransformer2DModel

    pipe = SimpleNamespace(vae = None)
    monkeypatch.setattr(dit, "_load_pipe_without_transformer", lambda *a: (pipe, None))
    monkeypatch.setattr(
        ZImageTransformer2DModel, "load_config", lambda *a, **k: {"axes_lens": [1536, 512, 512]}
    )
    SPEC.load_conditioners(SimpleNamespace(base_model = "x", hf_token = None), "cpu", None)
    assert pipe._unsloth_text_positions == 1536
