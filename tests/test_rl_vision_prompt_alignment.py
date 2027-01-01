# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    bos_token, bos_token_id, eos_token_id = "1", BOS, 2

    def __call__(
        self,
        text,
        return_tensors = None,
    ):
        return {"input_ids": [[BOS] + [int(x) for x in row.split()] for row in text]}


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


def _method(owner, name):
    """By name: another test may rewrite the generated trainer, and then the line numbers in memory are off."""
    with open(inspect.getsourcefile(sys.modules[owner.__module__]), encoding = "utf-8") as file:
        source = file.read()
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == owner.__name__:
            found = [x for x in node.body if getattr(x, "name", None) == name]
            return ast.get_source_segment(source, found[-1], padded = True)
    raise AssertionError(f"{owner} is not in its own file")


def _call(source, target):
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == target:
            code = ast.unparse(node.value)
            if code.startswith(("self.processing_class(", "_unsloth_tokenize_prompts(")):
                return code
    return None


def _second_call(source):
    """Below TRL 0.24 `prompt_inputs` is the prompt itself, not a second call."""
    code = _call(source, "prompt_inputs")
    return None if code and "add_special_tokens=False" in code else code


def _run(
    code,
    namespace,
    prompts,
    use_vllm = False,
    key = "token_type_ids",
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
    return eval(code, namespace, scope)[key]


@pytest.mark.parametrize("bos_in_template", [True, False])
@pytest.mark.parametrize("name", ["GRPO", "RLOO", "Distillation"])
def test_token_types_follow_the_left_padded_prompts(name, bos_in_template, monkeypatch):
    monkeypatch.delenv("UNSLOTH_RL_SINGLE_BOS", raising = False)
    module = pytest.importorskip(f"trl.trainer.{name.lower()}_trainer")
    cls = getattr(module, f"{name}Trainer")
    assert cls.__name__.startswith("Unsloth"), f"{cls} was not patched"
    owner = next(c for c in cls.__mro__[1:] if "_generate_and_score_completions" in vars(c))
    code = _second_call(_method(owner, "_generate_and_score_completions"))
    generate = None
    if code is None and hasattr(owner, "_generate_single_turn"):  # TRL 0.24
        source = _method(owner, "_generate_single_turn")
        code, generate = _second_call(source), _call(source, "generate_inputs")
    if code is None:
        pytest.skip(reason = "TRL below 0.24 has no second processor call and already pads left")
    # One BOS in prompt_ids either way: apply_chat_template adds it unless the template did.
    bos = f"{BOS} " if bos_in_template else ""
    prompts = [f"{bos}5 {IMAGE} {IMAGE} 6", f"{bos}5 {IMAGE} {IMAGE} 6 7 7 7"]
    prompt_ids = torch.tensor(
        [[PAD] * 3 + [BOS, 5, IMAGE, IMAGE, 6], [BOS, 5, IMAGE, IMAGE, 6, 7, 7, 7]]
    )
    namespace = vars(sys.modules[owner.__module__])
    types = _run(code, namespace, prompts)
    if generate is not None:
        assert types.tolist() == _run(generate, namespace, prompts).tolist()
        ids = _run(generate, namespace, prompts, key = "input_ids")
        bos_seen = (ids == BOS).sum(1).tolist()
        assert bos_seen == [1 if bos_in_template or name == "GRPO" else 0] * 2
        if name == "GRPO":
            assert _run(code, namespace, prompts, True, "input_ids").tolist() == (
                _Processor()(prompts, padding_side = "left")["input_ids"].tolist()
            )
            monkeypatch.setenv("UNSLOTH_RL_SINGLE_BOS", "0")
            for call in (code, generate):
                ids = _run(call, namespace, prompts, key = "input_ids")
                assert (ids == BOS).sum(1).tolist() == [1 + bos_in_template] * 2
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
