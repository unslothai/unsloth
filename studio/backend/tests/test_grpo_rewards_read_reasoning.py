# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""TRL hides special tokens from the rewards; some models mark their reasoning with exactly those."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

pytest.importorskip("transformers")

REWARDS = [
    {"type": "numeric_match"},
    {"type": "exact_match"},
    {"type": "xml_format", "answer_tag": None},
]
GEMMA4 = ("<|channel>", "<channel|>", "<turn|>")
GPT_OSS = ("<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|return|>")
MUSE = ("<|message|>", "<|start|>", "<|eom|>", "<|eot|>")
MISTRAL = ("[THINK]", "[/THINK]", "</s>")
QWEN = ("<|im_end|>",)
PLAIN = "{{ messages[0]['content'] }} assistant:"


def _tokenizer(special, template = PLAIN):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend)
    tokenizer.add_special_tokens({"additional_special_tokens": list(special)})
    tokenizer.chat_template = template
    return tokenizer


def _score(
    tokenizer,
    replies,
    answer = "42",
    rewards = REWARDS,
    parsed = None,
):
    """What TRL hands to the reward functions."""
    from core.training.grpo import build_reward_functions

    ids = [tokenizer.encode(r, add_special_tokens = False) for r in replies]
    texts = tokenizer.batch_decode(ids, skip_special_tokens = True)
    completions = parsed or [[{"role": "assistant", "content": t}] for t in texts]
    functions, _ = build_reward_functions(rewards, tokenizer)
    return [
        f(
            prompts = ["Q"] * len(ids),
            completions = completions,
            completion_ids = ids,
            answer = [answer] * len(ids),
        )
        for f in functions
    ]


@pytest.mark.parametrize(
    "special, right, cut, no_reasoning",
    [
        (
            GEMMA4,
            "<|channel>thought\n6 times 7 is 42.<channel|>42<turn|>",
            "<|channel>thought\nMaybe 42",
            "<|channel>thought\n<channel|>42<turn|>",
        ),
        (
            GPT_OSS,
            "<|channel|>analysis<|message|>6 times 7 is 42.<|end|><|start|>assistant<|channel|>final<|message|>42<|return|>",
            "<|channel|>analysis<|message|>Maybe 42",
            "<|channel|>final<|message|>42<|return|>",
        ),
        (
            MUSE,
            " to=self<|message|>6 times 7 is 42.<|eom|><|start|>assistant to=user<|message|>42<|eot|>",
            " to=self<|message|>Maybe 42",
            " to=user<|message|>42<|eot|>",
        ),
        (MISTRAL, "[THINK]6 times 7 is 42.[/THINK]42</s>", "[THINK]Maybe 42", "42</s>"),
        (
            QWEN,
            "<think>\n6 times 7 is 42.\n</think>\n\n42<|im_end|>",
            "<think>\nMaybe 42",
            "<think>\n\n</think>\n\n42<|im_end|>",
        ),
    ],
    ids = ["gemma4", "gpt-oss", "muse", "mistral", "qwen"],
)
def test_only_a_finished_answer_is_graded(special, right, cut, no_reasoning):
    numeric, exact, layout = _score(_tokenizer(special), [right, cut, no_reasoning])
    assert numeric == [1.0, 0.0, 1.0]
    assert exact == [1.0, 0.0, 1.0]
    assert layout[1] < 1.0
    # "Reasoning, then an answer" is checked with the answer tag switched off: nothing may follow the reasoning.
    tagged = right.replace("42<", "<answer>42</answer><") if right.endswith((">",)) else right
    rewards = [{"type": "xml_format"}]
    assert _score(_tokenizer(special), [tagged], rewards = rewards) == [[1.0]]


def test_a_number_in_the_reasoning_does_not_replace_the_answer():
    draft = "<|channel>thought\nTry \\boxed{99}.<channel|>42<turn|>"
    assert _score(_tokenizer(GEMMA4), [draft])[:2] == [[1.0], [1.0]]


def test_gpt_oss_is_graded_on_its_last_finished_final_message():
    final = "<|channel|>final<|message|>"
    then = "<|end|><|start|>assistant"
    right = [
        f"{final}42{then} to=functions.f2<|channel|>commentary json<|message|>7",
        f"{final}42{then}",
        f"{final}41{then}{final}42<|return|>",
        f"<|channel|>commentary<|message|>Step 7{then}{final}42<|return|>",
    ]
    no_answer = [
        "<|channel|>commentary to=functions.f json<|message|>42",
        f"<|channel|>analysis<|message|>42{then}<|channel|>final",
        f"{final}42{then}{final}41<|return|>",
    ]
    assert _score(_tokenizer(GPT_OSS), right + no_answer)[:2] == [[1.0] * 4 + [0.0] * 3] * 2


@pytest.mark.parametrize("special", [QWEN, ("<think>", "</think>", *QWEN)])
def test_reasoning_opened_by_the_prompt_and_closed_at_once_is_finished(special):
    tokenizer = _tokenizer(special, PLAIN + "<think>")
    replies = ["</think>42<|im_end|>", "<think></think>42<|im_end|>"]
    assert _score(tokenizer, replies)[:2] == [[1.0, 1.0], [1.0, 1.0]]
    parsed = [[{"role": "assistant", "reasoning_content": "", "content": "42"}]] * 2
    assert _score(tokenizer, replies, parsed = parsed)[:2] == [[1.0, 1.0], [1.0, 1.0]]


def test_a_template_that_opens_the_reasoning_needs_it_closed():
    opens = _tokenizer(QWEN, PLAIN + "<think>\n")
    numeric, exact, layout = _score(
        opens, ["6 times 7 is 42.\n</think>\n\n42<|im_end|>", "Maybe 42"]
    )
    assert numeric == [1.0, 0.0] and exact == [1.0, 0.0]
    assert layout[1] == 0.0
    closed = _tokenizer(QWEN, PLAIN + "<think>\n\n</think>\n\n")
    assert _score(closed, ["42<|im_end|>"])[:2] == [[1.0], [1.0]]


def test_reasoning_that_trl_split_off_is_seen():
    tokenizer = _tokenizer(QWEN)
    parsed = [
        [{"role": "assistant", "reasoning_content": "6 times 7", "content": "<answer>42</answer>"}],
        [{"role": "assistant", "reasoning_content": "Maybe 42"}],
    ]
    rewards = [{"type": "xml_format"}, {"type": "numeric_match"}]
    assert _score(tokenizer, ["a", "b"], rewards = rewards, parsed = parsed) == [
        [1.0, 0.125],
        [1.0, 0.0],
    ]


def test_a_tokenizer_without_reasoning_tokens_keeps_the_text_of_trl():
    from core.training.grpo import build_reward_functions, _reasoning_reader

    assert _reasoning_reader(_tokenizer(QWEN)) is None
    assert _reasoning_reader(None) is None
    functions, _ = build_reward_functions([{"type": "numeric_match"}])
    assert functions[0](completions = ["so 42"], answer = ["42"]) == [1.0]
