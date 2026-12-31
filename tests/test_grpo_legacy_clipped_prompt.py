# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL 0.22 and 0.23: a prompt over max_prompt_length is generated from as the loss scores it."""

import re
import textwrap
import types

import pytest


# Copied from trl 0.22.2 grpo_trainer.py, shortened between the steps that move prompts; the same in 0.23.1.
_SOURCE = """
    def _generate_and_score_completions(self, inputs):
        images = [example.get("image") for example in inputs]
        has_images = "image" in inputs[0]
        prompts_text = [example["text"] for example in inputs]
        kwargs = {"images": [[image] if image else [] for image in images]} if has_images else {}
        prompt_inputs = self.processing_class(prompts_text)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None:
            # If max_prompt_length is set, we trim the prompt to keep only the last `max_prompt_length` tokens.
            protected = [self.image_token_id, self.vision_start_token_id, self.vision_end_token_id]
            protected = [token for token in protected if token is not None]
            prompt_ids, prompt_mask = truncate_with_protected_tokens(
                prompt_ids, prompt_mask, self.max_prompt_length, protected
            )

            prompts_text = self.processing_class.batch_decode(
                prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            prompts_text = [re.sub(rf"^({re.escape(self.pad_token)})+", "", text) for text in prompts_text]

        # Generate completions using either vLLM or regular generation
        if self.use_vllm:
            if self.vllm_mode == "server":
                return prompt_ids, prompt_mask, gather_object(prompts_text)

            if self.vllm_tensor_parallel_size > 1:
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.tp_group)
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
                all_images = None
            else:
                all_prompts_text = prompts_text
                all_images = images if has_images else None

            if has_images and all_images:
                vllm_inputs = []
                for prompt, image in zip(all_prompts_text, all_images):
                    if image is not None:
                        vllm_inputs.append({"prompt": prompt, "multi_modal_data": {"image": image}})
                    else:
                        vllm_inputs.append(prompt)
            else:
                vllm_inputs = all_prompts_text
            return prompt_ids, prompt_mask, vllm_inputs
        return prompt_ids, prompt_mask, prompts_text
"""

_WORDS = ["<pad>", "<bos>", "<img>", "<soi>", "<eoi>", "<row>"] + [f"w{i} " for i in range(20)]
_PAD, _BOS, _IMG, _SOI, _EOI, _ROW = range(6)
_QWEN = dict(marker = "<soi><img><eoi>", block = "<soi><img><img><img><eoi>", ids = (_IMG, _SOI, _EOI))
_GEMMA_3 = dict(
    marker = "<soi>", block = "<soi><img><img><img><eoi>", ids = (_IMG, None, None), start = "<soi>"
)
_GEMMA_3_V5 = {**_GEMMA_3, "ids": (_SOI, None, None), "image_token": "<soi>"}
_GEMMA_4 = {**_GEMMA_3, "marker": "<img>"}
_LLAVA = dict(marker = "<img>", block = "<img><img><img>", ids = (_IMG, None, None))
_PIXTRAL = dict(marker = "<img>", block = "<img><img><row><img><img><eoi>", ids = (_IMG, None, None))


class _Tokenizer:
    def __init__(self, family = None):
        self.family = family
        self.tokenizer = self
        if family:
            self.image_token, self.image_token_id = "<img>", _IMG
            if "start" in family:
                self.boi_token, self.eoi_token = "<soi>", "<eoi>"

    def encode(self, text):
        return [_WORDS.index(word) for word in re.findall(r"<\w+>|w\d+ ", text)]

    def decode(self, ids, **kwargs):
        return "".join(_WORDS[i] for i in ids)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row.tolist()) for row in rows]

    def __call__(self, texts):
        import torch

        if self.family:
            texts = [text.replace(self.family["marker"], self.family["block"]) for text in texts]
        rows = [self.encode(text) for text in texts]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([[_PAD] * (width - len(row)) + row for row in rows]),
            "attention_mask": torch.tensor(
                [[0] * (width - len(row)) + [1] * len(row) for row in rows]
            ),
        }


def _truncate(ids, mask, target_length, protected_tokens):
    """trl.trainer.utils.truncate_with_protected_tokens of 0.22.2: keeps the protected and the rightmost others."""
    import torch

    rows = []
    for row in ids.tolist():
        others = [i for i, x in enumerate(row) if x not in protected_tokens]
        room = target_length - (len(row) - len(others))
        keep = set(others[-room:]) | {i for i, x in enumerate(row) if x in protected_tokens}
        rows.append(sorted(keep))
    return (
        torch.stack([row[keep] for row, keep in zip(ids, rows)]),
        torch.stack([row[keep] for row, keep in zip(mask, rows)]),
    )


def _run(
    texts,
    limit,
    family = None,
    pictures = None,
    **trainer,
):
    import torch

    from unsloth.models.rl_replacements import (
        _unsloth_clipped_prompts,
        grpo_trainer__generate_and_score_completions,
    )

    patched = grpo_trainer__generate_and_score_completions(
        "_generate_and_score_completions", _SOURCE
    )
    namespace = {
        "re": re,
        "torch": torch,
        "gather_object": list,
        "truncate_with_protected_tokens": _truncate,
        "_unsloth_reject_grpo_image_list": lambda *args: None,
        "_unsloth_clipped_prompts": _unsloth_clipped_prompts,
    }
    exec(compile(textwrap.dedent(patched), "<legacy-trl>", "exec"), namespace)
    image, start, end = family["ids"] if family else (None, None, None)
    settings = dict(
        max_prompt_length = limit,
        processing_class = _Tokenizer(family),
        pad_token = "<pad>",
        image_token = family.get("image_token", "<img>") if family else None,
        image_token_id = image,
        vision_start_token_id = start,
        vision_end_token_id = end,
        use_vllm = True,
        vllm_mode = "colocate",
        vllm_tensor_parallel_size = 1,
        tp_group = None,
    )
    settings.update(trainer)
    pictures = pictures or ["picture" if family else None] * len(texts)
    inputs = [
        {"text": text, **({"image": picture} if family else {})}
        for text, picture in zip(texts, pictures)
    ]
    ids, mask, sent = namespace["_generate_and_score_completions"](
        types.SimpleNamespace(**settings), inputs
    )
    return [row[keep.bool()].tolist() for row, keep in zip(ids, mask)], sent


def _words(count, first = 0):
    return "".join(f"w{i} " for i in range(first, first + count))


_LONG, _SHORT = "<bos>" + _words(9), "<bos>" + _words(2, 10)


@pytest.mark.parametrize("texts", [[_LONG, _LONG], [_LONG, _SHORT], [_SHORT, _LONG]])
def test_vllm_in_the_process_gets_the_ids_the_loss_scores(texts):
    scored, sent = _run(texts, 6)
    assert [len(row) for row in scored] == [6 if text is _LONG else 3 for text in texts]
    assert [row["prompt_token_ids"] for row in sent] == scored


@pytest.mark.parametrize("limit", [10, 64, None])
def test_prompts_within_the_limit_stay_text(limit):
    scored, sent = _run([_LONG, _SHORT], limit)
    assert sent == [_LONG, _SHORT]
    assert [_Tokenizer().encode(text) for text in sent] == scored


def test_a_pad_token_inside_the_prompt_stays():
    # pad = eos: the turns of a chat end on it.
    text = "<bos>" + _words(4) + "<pad>" + _words(2, 10) + "<pad>"
    scored, sent = _run([text, _SHORT], 5)
    assert scored[0] == _Tokenizer().encode(text)[-5:] and scored[0].count(_PAD) == 2
    assert [row["prompt_token_ids"] for row in sent] == scored
    # The text of a cut prompt keeps it at the start too.
    scored, sent = _run([text], 4, vllm_mode = "server")
    assert _Tokenizer().encode(sent[0]) == scored[0] and scored[0][0] == _PAD


def test_a_tensor_parallel_group_gathers_the_clipped_ids(monkeypatch):
    import torch

    def gather(
        out,
        mine,
        group = None,
    ):
        out[:] = [mine, [_SHORT]]  # the other rank had nothing to clip

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather, raising = False)
    scored, sent = _run([_LONG], 6, vllm_tensor_parallel_size = 2)
    assert sent == [{"prompt_token_ids": scored[0]}, _SHORT]


def test_a_vllm_server_and_paged_generation_get_the_clipped_text():
    for route in (dict(vllm_mode = "server"), dict(use_vllm = False)):
        scored, sent = _run([_LONG, _SHORT], 6, **route)
        assert [_Tokenizer().encode(text) for text in sent] == scored


_FAMILIES = [
    pytest.param(_QWEN, id = "qwen"),
    pytest.param(_GEMMA_3, id = "gemma3"),
    pytest.param(_GEMMA_3_V5, id = "gemma3-transformers5"),
    pytest.param(_GEMMA_4, id = "gemma4"),
    pytest.param(_LLAVA, id = "llava"),
]


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("words", [5, 3, 2], ids = ["before", "at", "after"])
def test_a_picture_stays_one_marker_wherever_the_cut_is(family, words):
    marker = family["marker"]
    text = "<bos>" + _words(4) + marker + _words(3, 10)
    protected = 5 if family is _QWEN else 4 if family is _GEMMA_3_V5 else 3
    scored, sent = _run([text, _SHORT], protected + words, family, ["picture", None])
    assert scored[0].count(_IMG) == 3 and len(scored[0]) == protected + words
    (long, short) = sent
    assert long["multi_modal_data"] == {"image": "picture"} and short == _SHORT
    assert long["prompt"].count(marker) == 1 and "<img><img>" not in long["prompt"]
    # What is left of the words is the same in both.
    words_only = [x for x in scored[0] if x > _ROW]
    assert [x for x in _Tokenizer().encode(long["prompt"]) if x > _ROW] == words_only


@pytest.mark.parametrize("family", _FAMILIES)
def test_two_pictures_that_run_together_stay_two_markers(family):
    from unsloth.models.rl_replacements import _unsloth_clipped_prompts

    import torch

    tokenizer, marker = _Tokenizer(family), family["marker"]
    text = "<bos>" + marker + _words(2) + marker + _words(3, 10)
    ids = tokenizer([text])["input_ids"]
    protected = [_IMG] + [x for x in family["ids"] if x is not None]
    limit = 3 + sum(x in protected for x in ids[0].tolist())
    kept, mask = _truncate(ids, torch.ones_like(ids), limit, protected)
    (clipped,), sent = _unsloth_clipped_prompts(
        tokenizer, [text], [["a", "b"]], kept, mask, [ids.shape[1]]
    )
    assert sent is None and clipped.count(marker) == 2 and clipped.endswith(_words(3, 10))


def test_a_picture_that_cannot_be_put_back_keeps_the_whole_prompt():
    text = "<bos>" + _words(4) + "<img>" + _words(3, 10)
    with pytest.warns(UserWarning, match = "max_prompt_length = None"):
        _, sent = _run([text], 10, _PIXTRAL)
    assert sent == [{"prompt": text, "multi_modal_data": {"image": "picture"}}]
