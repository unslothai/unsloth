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


def _scenario(family, steps, rows_on, monkeypatch):
    """Encoder (calls, rows) for a sequence of encodes, with the row split on or off (off = main's whole-batch key)."""
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS", "1" if rows_on else "0")
    pipe, run = FAMILIES[family]()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    outs = []
    with torch.no_grad():
        for prompts in steps:
            outs.append(
                run(prompts) if isinstance(prompts, str) else _encode_batch(run, family, prompts)
            )
    return (counter.calls, counter.rows), outs


SCENARIOS = {
    "distinct": [["a red fox", "a castle at night", "tea"]],
    "duplicate": [["tea", "a red fox", "tea", "a lighthouse"]],
    "warm_row": ["tea", ["a red fox", "tea", "a lighthouse"]],
    "all_warm": ["tea", "a red fox", ["a red fox", "tea", "tea"]],
    "broadcast": [[""] * 4],
    "same_batch_twice": [["tea", "a red fox", "tea"], ["tea", "a red fox", "tea"]],
    "solo_after_batch": [["tea", "a red fox", "tea"], "tea", "a red fox"],
}


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_never_more_encoder_work_than_main(family, scenario, monkeypatch):
    """Per scenario: no more encoder calls and no more rows than the whole-batch key, and the same layout."""
    steps = SCENARIOS[scenario]
    (base_calls, base_rows), base = _scenario(family, steps, False, monkeypatch)
    (head_calls, head_rows), head = _scenario(family, steps, True, monkeypatch)
    assert head_calls <= base_calls and head_rows <= base_rows, (
        head_calls,
        head_rows,
        base_calls,
        base_rows,
    )
    for b, h in zip(base, head):
        for rb, rh in zip(_rows(b, family), _rows(h, family)):
            for x, y in zip(rb, rh):
                torch.testing.assert_close(y, x, rtol = 1e-5, atol = 1e-5)


EXPECTED_ROWS = {  # (calls, rows) on the split path; Z-Image adds its CFG negative ("" for every row)
    "duplicate": (1, 3),
    "warm_row": (2, 3),
    "all_warm": (2, 2),
    "broadcast": (1, 1),
    "same_batch_twice": (1, 2),
}


@pytest.mark.parametrize("scenario", sorted(EXPECTED_ROWS))
@pytest.mark.parametrize("family", ["klein", "qwen-image"])
def test_split_encodes_each_distinct_uncached_row_once(family, scenario, monkeypatch):
    (calls, rows), _ = _scenario(family, SCENARIOS[scenario], True, monkeypatch)
    assert (calls, rows) == EXPECTED_ROWS[scenario]


def test_z_image_cfg_negative_encodes_once(monkeypatch):
    (calls, rows), outs = _scenario("z-image", SCENARIOS["duplicate"], True, monkeypatch)
    assert (calls, rows) == (2, 4)  # 3 distinct prompts together, then the "" negative alone
    pos, neg = outs[0]
    assert len(pos) == len(neg) == 4
    assert all(torch.equal(neg[0], n) for n in neg)
    assert len({n.data_ptr() for n in neg}) == 4  # each row owns its tensors


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_rows_equal_solo_or_batched_encode(family):
    """A row reused from a solo render or encoded alone equals that solo encode; rows encoded together equal the
    pipeline's batched encode of exactly those rows."""
    _, plain = FAMILIES[family]()
    pipe, run = FAMILIES[family]()
    _install(pipe)
    with torch.no_grad():
        run("tea")
        out = _encode_batch(run, family, ["a red fox", "tea", "a castle at night", "a red fox"])
        solo = _rows(plain("tea"), family)[0]
        together = _rows(_encode_batch(plain, family, ["a red fox", "a castle at night"]), family)
    rows = _rows(out, family)
    for got, want in zip(rows[1], solo):
        assert torch.equal(got, want)
    for i, j in ((0, 0), (2, 1), (3, 0)):
        for got, want in zip(rows[i], together[j]):
            assert torch.equal(got, want), (family, i)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_lone_row_is_stored_for_solo_renders(family):
    pipe, run = FAMILIES[family]()
    counter = _Counting(pipe.text_encoder)
    cache = _install(pipe)
    with torch.no_grad():
        _encode_batch(run, family, ["tea", "tea", "tea"])
        rows = counter.rows
        hits = cache.stats["hits"]
        run("tea")
    assert counter.rows == rows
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
        run("one two")
        embeds, mask = run(["one two", "three four", "one two"])
    assert mask is None and embeds.shape[0] == 3


@pytest.mark.parametrize("prompts", [["a", "b"], ["a", "a"]])
def test_precomputed_embeds_bypass_the_row_split(prompts):
    pipe, run = _klein()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    embeds = torch.ones(2, 16, 96)
    out = run(list(prompts), prompt_embeds = embeds)
    assert counter.calls == 0
    assert torch.equal(out[0], embeds)


def test_encoder_failure_is_not_retried():
    pipe, run = _klein()
    _install(pipe)
    calls = []

    def boom(*_a, **_k):
        calls.append(1)
        raise RuntimeError("encoder failed")

    pipe.text_encoder.forward = boom
    with pytest.raises(RuntimeError, match = "encoder failed"):
        run(["tea", "tea", "a red fox"])
    assert len(calls) == 1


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
    assert rows is not None and prompt_cache._row_prompts(rows, (), kwargs) is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS", "0")
    plain, _ = _klein()
    _install(plain)
    with_rows = _hit_seconds(pipe, kwargs)
    without = _hit_seconds(plain, kwargs)
    assert with_rows - without < 0.5e-3, (with_rows, without)
