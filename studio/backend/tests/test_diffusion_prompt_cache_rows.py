# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Mixed-prompt batches: the prompt cache looks up and encodes each distinct row once, and every row equals its solo
encode bit for bit. Tiny random text encoders run the real diffusers ``encode_prompt`` of each family."""

from __future__ import annotations

import time

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_prompt_cache as prompt_cache  # noqa: E402

VOCAB = 97
PROMPTS = ["a red fox", "a castle at night under the stars", "a red fox", "tea"]


class _Tokenizer:
    """Word-hash tokenizer with the two padding modes the families use (max_length, longest)."""

    pad_token_id = 0

    def apply_chat_template(
        self,
        messages,
        tokenize = False,
        add_generation_prompt = True,
        **_,
    ):
        return "<u> " + messages[0]["content"] + " <a>"

    def _ids(self, text):
        return [1 + (sum(map(ord, w)) * 31 + i) % (VOCAB - 1) for i, w in enumerate(text.split())]

    def __call__(
        self,
        text,
        padding = False,
        max_length = None,
        truncation = False,
        return_tensors = None,
    ):
        texts = [text] if isinstance(text, str) else list(text)
        ids = [
            self._ids(t)[:max_length] if truncation and max_length else self._ids(t) for t in texts
        ]
        width = max_length if padding == "max_length" else max(len(i) for i in ids)
        mask = [[1] * len(i) + [0] * (width - len(i)) for i in ids]
        ids = [i + [0] * (width - len(i)) for i in ids]
        return transformers.BatchEncoding(
            {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
        )


def _qwen3(layers = 4, causal = True):
    cfg = transformers.Qwen3Config(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
    )
    torch.manual_seed(0)
    cls = transformers.Qwen3ForCausalLM if causal else transformers.Qwen3Model
    return cls(cfg).eval()


class _Counting:
    """Counts text-encoder forwards and the rows they carry."""

    def __init__(self, module):
        self.calls = 0
        self.rows = 0

        def hook(_m, _a, kwargs):
            self.calls += 1
            self.rows += int(kwargs["input_ids"].shape[0])

        module.register_forward_pre_hook(hook, with_kwargs = True)


def _klein():
    from diffusers import Flux2KleinPipeline

    class KleinLike(Flux2KleinPipeline):
        def __init__(self):
            object.__setattr__(self, "text_encoder", _qwen3())
            object.__setattr__(self, "tokenizer", _Tokenizer())

    pipe = KleinLike()

    def run(prompt, **kw):
        return pipe.encode_prompt(
            prompt = prompt,
            device = torch.device("cpu"),
            max_sequence_length = 16,
            text_encoder_out_layers = (1, 2, 3),
            **kw,
        )

    return pipe, run


def _qwen_image():
    from diffusers import QwenImagePipeline

    class QwenLike(QwenImagePipeline):
        def __init__(self):
            object.__setattr__(self, "text_encoder", _qwen3())
            object.__setattr__(self, "tokenizer", _Tokenizer())
            object.__setattr__(self, "prompt_template_encode", "<s> {} </s>")
            object.__setattr__(self, "prompt_template_encode_start_idx", 1)
            object.__setattr__(self, "tokenizer_max_length", 64)

    pipe = QwenLike()

    def run(prompt, **kw):
        return pipe.encode_prompt(prompt = prompt, device = torch.device("cpu"), **kw)

    return pipe, run


def _z_image():
    from diffusers import ZImagePipeline

    class ZImageLike(ZImagePipeline):
        def __init__(self):
            object.__setattr__(self, "text_encoder", _qwen3(causal = False))
            object.__setattr__(self, "tokenizer", _Tokenizer())

    pipe = ZImageLike()

    def run(
        prompt,
        negative_prompt = None,
        cfg = True,
        **kw,
    ):
        return pipe.encode_prompt(
            prompt = prompt,
            negative_prompt = negative_prompt,
            device = torch.device("cpu"),
            do_classifier_free_guidance = cfg,
            max_sequence_length = 16,
            **kw,
        )

    return pipe, run


FAMILIES = {"klein": _klein, "qwen-image": _qwen_image, "z-image": _z_image}


def _install(pipe):
    assert prompt_cache.install(pipe, identity = {"family": "t"})
    return prompt_cache.cache_for(pipe)


def _rows(out, family):
    """Per-row tensors of one encode_prompt result, padding stripped (Qwen-Image pads to the longest row)."""
    if family == "z-image":
        pos, neg = out
        return [(p, n) for p, n in zip(pos, neg)]
    embeds, second = out
    if family == "qwen-image":
        mask = second if second is not None else torch.ones(embeds.shape[:2], dtype = torch.long)
        return [(embeds[i][mask[i].bool()],) for i in range(embeds.shape[0])]
    return [(embeds[i], second[i]) for i in range(embeds.shape[0])]


def _encode_batch(
    run,
    family,
    prompts,
    negative = None,
):
    if family == "z-image":
        return run(list(prompts), negative_prompt = negative)
    return run(list(prompts))


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for var in (
        "UNSLOTH_DIFFUSION_PROMPT_CACHE",
        "UNSLOTH_DIFFUSION_PROMPT_CACHE_MB",
        "UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS",
        "UNSLOTH_DIFFUSION_PROMPT_CACHE_PER_TEXT",
    ):
        monkeypatch.delenv(var, raising = False)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_row_equals_its_solo_encode(family):
    solo_pipe, solo_run = FAMILIES[family]()
    solos = {p: _rows(solo_run(p), family)[0] for p in set(PROMPTS)}
    pipe, run = FAMILIES[family]()
    _install(pipe)
    with torch.no_grad():
        out = _encode_batch(run, family, PROMPTS)
    rows = _rows(out, family)
    assert len(rows) == len(PROMPTS)
    for prompt, row in zip(PROMPTS, rows):
        for got, want in zip(row, solos[prompt]):
            assert torch.equal(got, want), (family, prompt)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_batch_layout_matches_the_uncached_batch(family):
    """Same shapes, dtypes, padding and mask as the pipeline's own batched encode (values per row: solo)."""
    _, plain_run = FAMILIES[family]()
    pipe, run = FAMILIES[family]()
    _install(pipe)
    with torch.no_grad():
        want = _encode_batch(plain_run, family, PROMPTS)
        got = _encode_batch(run, family, PROMPTS)

    def layout(obj):
        if torch.is_tensor(obj):
            return (tuple(obj.shape), obj.dtype)
        if isinstance(obj, (list, tuple)):
            return [layout(o) for o in obj]
        return obj

    assert layout(got) == layout(want)
    if family == "qwen-image":
        assert torch.equal(got[1], want[1])  # same mask, zero padding beyond it
        assert not got[0][got[1] == 0].any()
    if family == "klein":
        assert torch.equal(got[1], want[1])  # text ids
    for g, w in zip(_rows(got, family), _rows(want, family)):
        for a, b in zip(g, w):
            torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_distinct_rows_encode_once_and_hit_per_row(family):
    pipe, run = FAMILIES[family]()
    counter = _Counting(pipe.text_encoder)
    cache = _install(pipe)
    with torch.no_grad():
        _encode_batch(run, family, PROMPTS)
    distinct = len(set(PROMPTS))
    # Z-Image encodes the negative inside encode_prompt: once for the batch, through the per-text cache.
    expected = distinct + (1 if family == "z-image" else 0)
    assert counter.rows == expected
    # Z-Image: rows after the first find the negative in the per-text cache
    assert cache.stats["hits"] == (distinct - 1 if family == "z-image" else 0)
    with torch.no_grad():
        run(PROMPTS[1])  # a solo render of a row already encoded in the batch
    assert counter.rows == expected
    assert cache.stats["hits"] >= 1
    hits = cache.stats["hits"]
    with torch.no_grad():
        _encode_batch(run, family, ["tea", "a lighthouse", "a red fox"])
    assert counter.rows == expected + 1  # only the new row runs the encoder
    assert cache.stats["hits"] > hits


def test_broadcast_negative_encodes_once_klein():
    """FLUX.2 klein encodes [""] * B for CFG: one encode, then B - 1 copies."""
    pipe, run = _klein()
    counter = _Counting(pipe.text_encoder)
    cache = _install(pipe)
    with torch.no_grad():
        neg = run([""] * 4)
    assert counter.rows == 1
    assert cache.stats["misses"] == 1
    assert neg[0].shape[0] == 4
    assert all(torch.equal(neg[0][0], neg[0][i]) for i in range(4))
    # each row is its own tensor, so an in-place edit of one cannot reach another
    assert neg[0][0].data_ptr() != neg[0][1].data_ptr()


def test_broadcast_negative_encodes_once_z_image():
    pipe, run = _z_image()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    with torch.no_grad():
        pos, neg = run(list(PROMPTS), negative_prompt = ["blurry"] * 4)
    assert counter.rows == len(set(PROMPTS)) + 1
    assert len(neg) == 4 and all(torch.equal(neg[0], n) for n in neg)
    assert len({n.data_ptr() for n in neg}) == 4


def test_kill_switch_keeps_the_whole_batch_key(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS", "0")
    pipe, run = _klein()
    counter = _Counting(pipe.text_encoder)
    cache = _install(pipe)
    with torch.no_grad():
        run(list(PROMPTS))
        run(list(PROMPTS))
    assert counter.rows == len(PROMPTS)
    assert (cache.stats["hits"], cache.stats["misses"]) == (1, 1)


def test_unknown_encode_prompt_keeps_the_whole_batch_key():
    """A family not proven row-separable (here: a subclass overriding encode_prompt) keys the batch as one."""
    from diffusers import Flux2KleinPipeline

    class Own(Flux2KleinPipeline):
        def __init__(self):
            self.calls = []

        def encode_prompt(
            self,
            prompt,
            device = None,
            num_images_per_prompt = 1,
        ):
            self.calls.append(prompt)
            n = len(prompt) if isinstance(prompt, list) else 1
            return torch.zeros(n, 2), None

    pipe = Own()
    _install(pipe)
    pipe.encode_prompt(["a", "b", "a"])
    assert pipe.calls == [["a", "b", "a"]]


def test_qwen_mask_is_none_when_rows_share_a_length():
    pipe, run = _qwen_image()
    _install(pipe)
    with torch.no_grad():
        embeds, mask = run(["one two", "three four"])
    assert mask is None and embeds.shape[0] == 2


def test_precomputed_embeds_bypass_the_row_split():
    pipe, run = _klein()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    embeds = torch.ones(2, 16, 96)
    out = run(["a", "b"], prompt_embeds = embeds)
    assert counter.calls == 0
    assert torch.equal(out[0], embeds)


DISTINCT = ["a red fox", "a castle at night", "tea"]


@pytest.mark.parametrize("family", ["klein", "qwen-image"])
def test_all_distinct_uncached_rows_keep_the_one_batched_call(family):
    """Nothing to save: today's single batched call and whole-batch key; its rows are never stored per row."""
    pipe, run = FAMILIES[family]()
    counter = _Counting(pipe.text_encoder)
    cache = _install(pipe)
    with torch.no_grad():
        run(list(DISTINCT))
    assert (counter.calls, counter.rows) == (1, 3)
    assert len(cache) == 1 and cache.stats["misses"] == 1
    with torch.no_grad():
        run(DISTINCT[0])  # a solo render still encodes: batched rows are not solo-exact
    assert counter.calls == 2
    with torch.no_grad():
        run(
            list(DISTINCT)
        )  # the same batch again: its whole-batch entry, after "a red fox" turned warm
    assert counter.calls == 2


def test_z_image_all_distinct_without_cfg_keeps_the_batched_call():
    pipe, run = _z_image()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    with torch.no_grad():
        run(list(DISTINCT), cfg = False)
    assert (counter.calls, counter.rows) == (1, 3)


def test_z_image_cfg_negative_triggers_the_split():
    pipe, run = _z_image()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    with torch.no_grad():
        run(list(DISTINCT))  # negative None -> "" for every row
    assert counter.rows == len(DISTINCT) + 1


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_one_duplicate_triggers_the_split(family):
    pipe, run = FAMILIES[family]()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    with torch.no_grad():
        _encode_batch(run, family, ["tea", "a red fox", "tea"])
    assert counter.rows == 2 + (1 if family == "z-image" else 0)


@pytest.mark.parametrize("family", ["klein", "qwen-image"])
def test_a_warm_row_triggers_the_split(family):
    pipe, run = FAMILIES[family]()
    counter = _Counting(pipe.text_encoder)
    cache = _install(pipe)
    with torch.no_grad():
        run("tea")
        out = run(list(DISTINCT))
    assert counter.rows == 3  # "tea" solo, then only the two new rows
    assert cache.stats["hits"] == 1
    _, solo_run = FAMILIES[family]()
    with torch.no_grad():
        for prompt, row in zip(DISTINCT, _rows(out, family)):
            assert torch.equal(row[0], _rows(solo_run(prompt), family)[0][0])


def _hit_seconds(
    pipe,
    kwargs,
    n = 300,
):
    with torch.no_grad():
        pipe.encode_prompt(**kwargs)  # warm: every later call is a hit
        samples = []
        for _ in range(n):
            t0 = time.perf_counter()
            pipe.encode_prompt(**kwargs)
            samples.append(time.perf_counter() - t0)
    samples.sort()
    return samples[len(samples) // 2]


def test_single_prompt_overhead_is_under_half_a_millisecond(monkeypatch):
    """B=1 (a str prompt) keeps the whole-call path: versus the row split switched off, under 0.5 ms per call."""
    kwargs = {
        "prompt": "a red fox",
        "device": torch.device("cpu"),
        "max_sequence_length": 16,
        "text_encoder_out_layers": (1, 2, 3),
    }
    pipe, _ = _klein()
    _install(pipe)
    rows = prompt_cache._row_plan(type(pipe), "encode_prompt")
    assert rows is not None and prompt_cache._row_calls(rows, (), kwargs) is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS", "0")
    plain, _ = _klein()
    _install(plain)
    with_rows = _hit_seconds(pipe, kwargs)
    without = _hit_seconds(plain, kwargs)
    assert with_rows - without < 0.5e-3, (with_rows, without)
