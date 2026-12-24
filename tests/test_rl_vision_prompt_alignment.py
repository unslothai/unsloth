# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Vision GRPO / RLOO: token_type_ids (Gemma 3) and mm_token_type_ids (Qwen-VL in RLOO) must sit on the image tokens of
every left padded prompt. TRL reads them from a second processor call, which padded right and doubled the BOS."""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap

import pytest
import torch
import unsloth  # noqa: F401

IMAGE, PAD, BOS = 9, 0, 1


class _Tokenizer:
    bos_token = "1"


class _Processor:
    padding_side = "right"  # what Unsloth's generated trainers set
    tokenizer = _Tokenizer()

    def __call__(
        self,
        text,
        images = None,
        padding = False,
        padding_side = None,
        add_special_tokens = True,
        return_tensors = None,
        **truncation,
    ):
        rows = [
            ([BOS] if add_special_tokens else []) + [int(x) for x in row.split()] for row in text
        ]
        width = max(map(len, rows))
        left = (padding_side or self.padding_side) == "left"
        pads = [[PAD] * (width - len(row)) for row in rows]
        ids = torch.tensor([p + r if left else r + p for p, r in zip(pads, rows)])
        return {"input_ids": ids, "token_type_ids": (ids == IMAGE).long()}


def _call(source, target):
    """Code of the first `target = self.processing_class(...)`, or None."""
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == target:
            code = ast.unparse(node.value)
            if code.startswith("self.processing_class("):
                return code
    return None


def _second_call(source):
    """The image branch's own call; below TRL 0.24 `prompt_inputs` is the prompt itself."""
    code = _call(source, "prompt_inputs")
    return None if code and "add_special_tokens=False" in code else code


def _run(
    code,
    namespace,
    prompts,
    use_vllm = False,
):
    images = [["a"] for _ in prompts]
    scope = {
        "self": type(
            "T",
            (),
            {
                "processing_class": _Processor(),
                "use_vllm": use_vllm,
                "use_transformers_paged": False,
                "max_prompt_length": None,
            },
        )(),
        "prompts_text": prompts,
        "images": images,
        "kwargs": {"images": images},
    }
    return eval(code, namespace, scope)["token_type_ids"]


@pytest.mark.parametrize("bos_in_template", [True, False])
@pytest.mark.parametrize("name", ["GRPO", "RLOO", "Distillation"])
def test_token_types_follow_the_left_padded_prompts(name, bos_in_template):
    module = pytest.importorskip(f"trl.trainer.{name.lower()}_trainer")
    cls = getattr(module, f"{name}Trainer")
    assert cls.__name__.startswith("Unsloth"), f"{cls} was not patched"
    owner = next(c for c in cls.__mro__[1:] if "_generate_and_score_completions" in vars(c))
    code = _second_call(inspect.getsource(owner._generate_and_score_completions))
    generate = None
    if code is None and hasattr(owner, "_generate_single_turn"):  # TRL 0.24
        source = inspect.getsource(owner._generate_single_turn)
        code, generate = _second_call(source), _call(source, "generate_inputs")
    if code is None:
        pytest.skip(reason = "TRL below 0.24 has no second processor call and already pads left")
    # apply_chat_template tokenizes with a BOS unless the template already wrote one: one BOS in prompt_ids either way.
    bos = f"{BOS} " if bos_in_template else ""
    prompts = [f"{bos}5 {IMAGE} {IMAGE} 6", f"{bos}5 {IMAGE} {IMAGE} 6 7 7 7"]
    prompt_ids = torch.tensor(
        [[PAD] * 3 + [BOS, 5, IMAGE, IMAGE, 6], [BOS, 5, IMAGE, IMAGE, 6, 7, 7, 7]]
    )
    namespace = vars(sys.modules[owner.__module__])
    types = _run(code, namespace, prompts)
    if generate is not None:
        assert types.tolist() == _run(generate, namespace, prompts).tolist()
        return
    assert types.tolist() == (prompt_ids == IMAGE).long().tolist()


@pytest.mark.parametrize(
    "call",
    [
        # TRL 0.25 to 1.20, then newer
        'self.processing_class(images=images, text=prompts_text, padding=True, return_tensors="pt")',
        "self.processing_class(\n        images=images,\n        text=prompts_text,\n        padding=True,\n"
        '        return_tensors="pt",\n        add_special_tokens=add_special_tokens,\n    )',
    ],
)
def test_every_trl_spelling_is_aligned(call):
    from unsloth.models import rl_replacements as R

    source = f"def f():\n    prompt_inputs = {call}\n"
    assert R.rl_trainer_align_vision_prompts("_generate", source) == source
    code = _second_call(
        R.rl_trainer_align_vision_prompts("_generate_and_score_completions", source)
    )
    types = _run(code, vars(R), [f"{BOS} {IMAGE} 6", f"{BOS} {IMAGE} 6 7 7"])
    assert types.tolist() == [[0, 0, 0, 1, 0], [0, 1, 0, 0, 0]]


@pytest.mark.parametrize(
    "own_flag, use_vllm, bos", [(True, False, 0), (True, True, 1), (False, False, 1)]
)
def test_trl_024_follows_its_own_generate_call(own_flag, use_vllm, bos):
    from unsloth.models import rl_replacements as R

    source = (
        "def f():\n"
        '    prompt_inputs = self.processing_class(text=prompts_text, padding=True, return_tensors="pt", **kwargs)\n'
        f"    generate_inputs = g({'add_special_tokens=False' if own_flag else ''})\n"
    )
    code = _second_call(R.rl_trainer_align_vision_prompts("_generate_single_turn", source))
    types = _run(code, vars(R), [f"{IMAGE} 6", f"{IMAGE} 6 7 7"], use_vllm)
    assert types.tolist() == [[0] * bos + [0, 0, 1, 0], [0] * bos + [1, 0, 0, 0]]
