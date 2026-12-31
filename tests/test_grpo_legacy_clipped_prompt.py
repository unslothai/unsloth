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
                    vllm_inputs.append({"prompt": prompt, "multi_modal_data": {"image": image}})
            else:
                vllm_inputs = all_prompts_text
            return prompt_ids, prompt_mask, vllm_inputs
        return prompt_ids, prompt_mask, prompts_text
"""

_WORDS = ["<pad>", "<bos>", "<img>", "<soi>", "<eoi>"] + [f"w{i} " for i in range(20)]
_PAD, _BOS, _IMG, _SOI, _EOI = range(5)


class _Tokenizer:
    def __init__(self, chat_template):
        self.chat_template = chat_template
        self.tokenizer = self

    def encode(self, text):
        return [_WORDS.index(word) for word in re.findall(r"<\w+>|w\d+ ", text)]

    def decode(self, ids):
        return "".join(_WORDS[i] for i in ids)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row.tolist()) for row in rows]

    def __call__(self, texts):
        import torch

        rows = [self.encode(text) for text in texts]
        # A processor writes one id per patch of a picture.
        rows = [[i for x in row for i in ([x] * 3 if x == _IMG else [x])] for row in rows]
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
    image = False,
    chat_template = "<img>",
    **trainer,
):
    import torch

    from unsloth.models.rl_replacements import grpo_trainer__generate_and_score_completions

    patched = grpo_trainer__generate_and_score_completions(
        "_generate_and_score_completions", _SOURCE
    )
    namespace = {
        "re": re,
        "torch": torch,
        "gather_object": list,
        "truncate_with_protected_tokens": _truncate,
        "_unsloth_reject_grpo_image_list": lambda *args: None,
    }
    exec(compile(textwrap.dedent(patched), "<legacy-trl>", "exec"), namespace)
    settings = dict(
        max_prompt_length = limit,
        processing_class = _Tokenizer(chat_template),
        pad_token = "<pad>",
        image_token = "<img>" if image else None,
        image_token_id = _IMG if image else None,
        vision_start_token_id = _SOI if image else None,
        vision_end_token_id = _EOI if image else None,
        use_vllm = True,
        vllm_mode = "colocate",
        vllm_tensor_parallel_size = 1,
        tp_group = None,
    )
    settings.update(trainer)
    inputs = [{"text": text, **({"image": "picture"} if image else {})} for text in texts]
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
    assert [_Tokenizer("").encode(text) for text in sent] == scored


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
        assert [_Tokenizer("").encode(text) for text in sent] == scored


@pytest.mark.parametrize(
    "chat_template, prompt, kept",
    [
        ("<soi><img><eoi>", "<soi><img><eoi>", "<soi><img><eoi>"),  # Qwen
        (
            "<soi>",
            "<soi><img><eoi>",
            "<soi>",
        ),  # Gemma 3: the engine's processor adds the rest again
    ],
)
def test_a_picture_stays_one_marker_in_the_clipped_text(chat_template, prompt, kept):
    text = "<bos>" + _words(4) + prompt + _words(3, 10)
    scored, sent = _run([text], 8, image = True, chat_template = chat_template)
    assert scored[0].count(_IMG) == 3 and len(scored[0]) == 8
    assert sent == [{"prompt": kept + _words(3, 10), "multi_modal_data": {"image": "picture"}}]
