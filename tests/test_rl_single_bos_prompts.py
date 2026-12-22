# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO / RLOO text prompts rendered with apply_chat_template(tokenize = False) must keep one BOS, row by row."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import unsloth  # noqa: F401


def _tokenizer(adds_bos = True, bos = "<s>"):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"<s>": 0, "</s>": 1, "<pad>": 2, "<unk>": 3, "hi": 4, "there": 5, "you": 6}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if adds_bos:
        backend.post_processor = processors.TemplateProcessing(
            single = "<s> $A", special_tokens = [("<s>", 0)]
        )
    return PreTrainedTokenizerFast(
        tokenizer_object = backend,
        bos_token = bos,
        eos_token = "</s>",
        pad_token = "<pad>",
        unk_token = "<unk>",
    )


class _Counting:
    def __init__(self, tokenizer):
        self.tokenizer, self.calls = tokenizer, []

    def __call__(
        self,
        text = None,
        **kwargs,
    ):
        self.calls.append((list(text), kwargs))
        return self.tokenizer(text = text, **kwargs)


# prompts, ids with one BOS each; the last row carries two on purpose, so it keeps two.
CASES = {
    "rendered": (["<s> hi there", "<s> you"], [[0, 4, 5], [0, 6]]),
    "plain": (["hi there", "you"], [[0, 4, 5], [0, 6]]),
    "mixed": (["hi", "<s> hi there", "you", "<s> you"], [[0, 4], [0, 4, 5], [0, 6], [0, 6]]),
    "mixed_rendered_first": (["<s> hi there", "hi"], [[0, 4, 5], [0, 4]]),
    "two_on_purpose": (["<s><s> hi", "you"], [[0, 0, 4], [0, 6]]),
}


@pytest.mark.parametrize("name", ["GRPO", "RLOO", "Distillation"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_trainer_prompt_ids(name, case):
    module = pytest.importorskip(f"trl.trainer.{name.lower()}_trainer")
    cls = getattr(module, f"{name}Trainer")
    if not hasattr(cls, "_tokenize_prompts"):
        pytest.skip("TRL below 1.0 tokenizes in _generate_single_turn")
    trainer = types.SimpleNamespace(processing_class = _tokenizer(), _is_vlm = False)
    prompts, expected = CASES[case]
    # These ids are what vLLM, generate, the log-probs and the loss all read.
    ids, images, fields = cls._tokenize_prompts(trainer, prompts)
    assert [list(x) for x in ids] == expected
    assert images is None and fields == {}


@pytest.mark.parametrize("case", sorted(CASES))
def test_padded_batch_of_trl_026_to_029(case):
    from unsloth.utils.single_bos import tokenize_prompts

    prompts, expected = CASES[case]
    kwargs = {"padding": True, "padding_side": "left", "return_tensors": "pt"}
    out = tokenize_prompts(_tokenizer(), prompts, **kwargs)
    mask = out["attention_mask"].bool()
    assert [x[m].tolist() for x, m in zip(out["input_ids"], mask)] == expected
    assert bool(mask[:, -1].all())


@pytest.mark.parametrize("name", ["GRPO", "RLOO", "Distillation"])
def test_generated_trainer_has_no_plain_text_call(name):
    module = pytest.importorskip(f"trl.trainer.{name.lower()}_trainer")
    cls = getattr(module, f"{name}Trainer")
    assert cls.__name__.startswith("Unsloth"), f"{cls} was not patched"
    source = inspect.getsource(cls.__mro__[1])
    if "_unsloth_tokenize_prompts(" not in source:
        # TRL 0.22 to 0.25 passes add_special_tokens = False for every text prompt.
        assert "self.processing_class(text=prompts)" not in source
        pytest.skip("this TRL adds no BOS to text prompts")
    assert callable(vars(sys.modules[cls.__mro__[1].__module__])["_unsloth_tokenize_prompts"])
    assert not any(
        call in "".join(source.split())
        for call in ("processing_class(text=prompts)", "processing_class(text=prompts,padding")
    )


def test_plain_and_no_bos_batches_take_the_stock_call_once():
    from unsloth.utils.single_bos import tokenize_prompts

    for tokenizer, prompts in (
        (_tokenizer(), ["hi", "you"]),
        (_tokenizer(adds_bos = False, bos = None), ["<s> hi", "you"]),
    ):
        counting = _Counting(tokenizer)
        tokenize_prompts(counting, prompts, padding = False)
        assert counting.calls == [(prompts, {"padding": False})]
    # A tokenizer with a bos_token that adds none (Gemma 4): the ids do not change.
    tokenizer = _tokenizer(adds_bos = False)
    prompts = ["<s> hi", "<s><s> you", "there"]
    assert tokenize_prompts(tokenizer, prompts)["input_ids"] == [[0, 4], [0, 0, 6], [5]]


def test_kill_switch(monkeypatch):
    from unsloth.utils.single_bos import tokenize_prompts
    monkeypatch.setenv("UNSLOTH_RL_SINGLE_BOS", "0")
    assert tokenize_prompts(_tokenizer(), ["<s> hi"])["input_ids"] == [[0, 0, 4]]


@pytest.mark.parametrize(
    "arguments",
    [
        "text=prompts",  # TRL 1.0 to 1.19
        "text=prompts, return_tensors=None",  # 1.20
        "\n    text=prompts, return_tensors=None, padding=False, add_special_tokens=add_special_tokens\n",  # after 1.20
    ],
)
def test_every_trl_spelling_is_per_row(arguments):
    from unsloth.models import rl_replacements as R
    from unsloth.utils.single_bos import tokenize_prompts

    source = f'ids = self.processing_class({arguments})["input_ids"]'
    for edit in R.RL_FUNCTIONS["grpo_trainer"]:
        source = edit("_tokenize_prompts", source)
    for case in ("mixed", "mixed_rendered_first"):
        prompts, expected = CASES[case]
        scope = {
            "self": types.SimpleNamespace(processing_class = _tokenizer()),
            "prompts": prompts,
            "add_special_tokens": not prompts[0].startswith("<s>"),
            "_unsloth_tokenize_prompts": tokenize_prompts,
        }
        exec(source, scope)
        assert scope["ids"] == expected


_CPU_PROBE = """
import types, unsloth
from trl import GRPOTrainer, RLOOTrainer
from test_rl_single_bos_prompts import CASES, _tokenizer
assert unsloth.DEVICE_TYPE == "cpu"
trainer = types.SimpleNamespace(processing_class = _tokenizer(), _is_vlm = False)
for cls in (GRPOTrainer, RLOOTrainer):
    if hasattr(cls, "_tokenize_prompts"):
        for prompts, expected in CASES.values():
            ids, images, fields = cls._tokenize_prompts(trainer, prompts)
            assert [list(x) for x in ids] == expected, (cls, prompts, ids)
            assert images is None and fields == {}
print("CPU_OK")
"""


def test_cpu_backend_keeps_one_bos():
    root = Path(__file__).resolve().parents[1]
    path = os.pathsep.join([str(root), str(root / "tests"), os.environ.get("PYTHONPATH", "")])
    env = {**os.environ, "PYTHONPATH": path, "UNSLOTH_FORCE_CPU": "1", "CUDA_VISIBLE_DEVICES": ""}
    env.pop("UNSLOTH_IS_PRESENT", None)
    done = subprocess.run(
        [sys.executable, "-c", _CPU_PROBE], env = env, capture_output = True, text = True, timeout = 600
    )
    assert "CPU_OK" in done.stdout, (done.stdout + done.stderr)[-3000:]
