# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import random
import threading

import pytest

pytest.importorskip("transformers")
from tokenizers import (
    AddedToken,
    Tokenizer,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from core.inference.prompt_count import PromptCounter

_WORDS = [
    "the",
    "boats",
    "count",
    "\u2581step",
    " 42",
    "\n\n",
    "  ",
    "{'a': 1}",
    "\u6c34\u8f66",
    "<|im",
    "end|>",
    "|>",
]


def _tokenizer(
    *added,
    prepend = False,
    bos = None,
):
    raw = Tokenizer(models.BPE(unk_token = "<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    if prepend:
        raw.normalizer = normalizers.Prepend("\u2581")
        raw.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme = "first")
    trainer = trainers.BpeTrainer(vocab_size = 400, special_tokens = ["<unk>"], show_progress = False)
    raw.train_from_iterator([" ".join(_WORDS) * 3] * 4, trainer)
    raw.add_tokens([t for t in added if not t.special])
    raw.add_special_tokens([t for t in added if t.special])
    if bos:
        raw.post_processor = processors.TemplateProcessing(
            single = f"{bos} $A", special_tokens = [(bos, raw.token_to_id(bos))]
        )
    return PreTrainedTokenizerFast(tokenizer_object = raw, bos_token = bos, unk_token = "<unk>")


def _mark(text, **flags):
    return AddedToken(text, special = True, normalized = False, **flags)


_START, _END = _mark("<|im_start|>"), _mark("<|im_end|>")
_TOKENIZERS = {
    "plain": lambda: _tokenizer(_START, _END),
    "bos": lambda: _tokenizer(_START, _END, _mark("<s>"), bos = "<s>"),
    "prepended space": lambda: _tokenizer(_START, _END, prepend = True),
    "one token inside another": lambda: _tokenizer(_START, _END, _mark("\n<|im_start|>x")),
    "one token overlaps another": lambda: _tokenizer(_START, _END, AddedToken("step<|im")),
    "takes the space beside it": lambda: _tokenizer(_START, _mark("<|im_end|>", rstrip = True)),
    "added words": lambda: _tokenizer(_START, _END, AddedToken("boats", single_word = True)),
}


@pytest.mark.parametrize("name", _TOKENIZERS)
def test_counts_are_those_of_the_whole_prompt(name):
    rng = random.Random(name)
    tokenizer = _TOKENIZERS[name]()
    counter = PromptCounter(tokenizer)
    pieces = [*_WORDS, "<|im_start|>", "<|im_end|>", "<s>", "<|im_start|>user\n", "<|im_end|>\n"]

    def whole(text):
        return len(tokenizer(text, add_special_tokens = not text.startswith("<s>"))["input_ids"])

    prompt = ""
    for _ in range(60):
        prompt += "".join(rng.choices(pieces, k = 300))
        assert counter.count(prompt, whole) == whole(prompt)


def test_a_grown_prompt_is_not_read_again():
    tokenizer = _TOKENIZERS["plain"]()
    counter, read = PromptCounter(tokenizer), []
    whole = lambda text: len(tokenizer(text, add_special_tokens = False)["input_ids"])
    counter._read = lambda text: read.append(len(text)) or whole(text)
    prompt = "".join(
        f"<|im_start|>user\nturn {n} " + "the boats " * 50 + "<|im_end|>\n" for n in range(100)
    )
    counter.count(prompt, whole)
    read.clear()
    grown = prompt + "<|im_start|>assistant\none more"
    assert counter.count(grown, whole) == whole(grown)
    assert sum(read) < 100


def test_a_tokenizer_that_cuts_otherwise_is_counted_whole():
    tokenizer = _TOKENIZERS["plain"]()
    counter = PromptCounter(tokenizer)
    counter._read = lambda text: 1
    whole = lambda text: len(tokenizer(text, add_special_tokens = False)["input_ids"])
    prompt = "<|im_start|>user\nthe boats<|im_end|>\n" * 200
    assert [counter.count(prompt, whole) for _ in range(2)] == [whole(prompt)] * 2


def test_no_thread_gets_a_count_before_the_comparison_is_done():
    tokenizer = _TOKENIZERS["plain"]()
    counter = PromptCounter(tokenizer)
    counter._read = lambda text: 1
    prompt = "<|im_start|>user\nthe boats<|im_end|>\n" * 200
    comparing, go_on = threading.Event(), threading.Event()

    def whole(text):
        if text == prompt and threading.current_thread() is not threading.main_thread():
            comparing.set()
            go_on.wait(10)
        return len(tokenizer(text, add_special_tokens = False)["input_ids"])

    first = threading.Thread(target = counter.count, args = (prompt, whole))
    first.start()
    try:
        assert comparing.wait(10)
        assert counter.count(prompt, whole) == whole(prompt)
    finally:
        go_on.set()
        first.join()


def test_a_short_prompt_does_not_look_at_the_special_tokens():
    tokenizer = _TOKENIZERS["plain"]()
    counter = PromptCounter(tokenizer)
    whole = lambda text: len(tokenizer(text, add_special_tokens = False)["input_ids"])
    counter.count("<|im_start|>user\nhi<|im_end|>\n", whole)
    assert not counter._looked
    counter.count("<|im_start|>user\nhi<|im_end|>\n" * 200, whole)
    assert counter._looked and counter._marks


class _Wrapper:
    """As mlx-lm wraps a tokenizer."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


@pytest.mark.parametrize("wrap", [_Wrapper, lambda tokenizer: tokenizer], ids = ["mlx-lm", "mlx-vlm"])
def test_mlx_finds_the_special_tokens_of_both_kinds_of_model(wrap):
    from core.inference.mlx_inference import MLXInferenceBackend

    tokenizer = _TOKENIZERS["bos"]()
    backend = MLXInferenceBackend.__new__(MLXInferenceBackend)
    backend._tokenizer = wrap(tokenizer)
    prompt = "<|im_start|>user\nthe boats<|im_end|>\n" * 200
    for text in (prompt, prompt + prompt, "<s>" + prompt):
        whole = len(backend._encode_prompt(text))
        assert backend._count_text(text, lambda part: len(backend._encode_prompt(part))) == whole
    assert backend._prompt_counter.tokenizer is tokenizer
    assert backend._prompt_counter._marks
