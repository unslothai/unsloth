# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL below 1.15 stopped answers only at the tokenizer's EOS, not at the other end tokens of the model."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("trl")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EOS, END, PAD, LIMIT = 2, 4, 0, 24

SCRIPT = f"""
import json, os, sys, tempfile
import unsloth
import torch, transformers
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
kind, own, asked = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
import trl
from unsloth.models.rl import _patch_trl_rl_trainers
_patch_trl_rl_trainers(kind + "_trainer")  # the trainer users get on a GPU
module = __import__("trl.trainer." + kind + "_trainer", fromlist = ["_"])
name = kind.upper()
Config, Trainer = getattr(module, name + "Config"), getattr(module, name + "Trainer")
assert "Unsloth" in Trainer.__name__
EOS, END, PAD, LIMIT = {EOS}, {END}, {PAD}, {LIMIT}
# Row 0 ends with END, row 1 with the tokenizer's EOS, row 2 never.
PLAN = [[9, 9, 9, END], [8] * 7 + [EOS], [7] * LIMIT]

class Force(transformers.LogitsProcessor):
    start = None
    def __call__(self, ids, scores):
        self.start = ids.shape[1] if self.start is None else self.start
        at = ids.shape[1] - self.start
        out = torch.full_like(scores, float("-inf"))
        for i in range(ids.shape[0]):
            row = PLAN[i % len(PLAN)]
            out[i, row[at] if at < len(row) else 11] = 0
        return out

tokenizer = Tokenizer(models.WordLevel({{f"x{{i}}": i for i in range(64)}}, unk_token = "x3"))
tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object = tokenizer, pad_token = "x0", eos_token = "x2", unk_token = "x3")
tokenizer.model_input_names = ["input_ids", "attention_mask"]
torch.manual_seed(0)
model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
    vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
    num_key_value_heads = 2, pad_token_id = PAD, eos_token_id = EOS))
folder = tempfile.mkdtemp(); model.save_pretrained(folder)  # RLOO loads its reference from there
model = transformers.LlamaForCausalLM.from_pretrained(folder, dtype = torch.float32)
model.warnings_issued = {{}}
model.generation_config.eos_token_id = own
seen = {{}}
generate = model.generate
def forced(*args, **kwargs):
    out = generate(*args, logits_processor = transformers.LogitsProcessorList([Force()]), **kwargs)
    seen["width"] = (out if torch.is_tensor(out) else out.sequences).shape[1]
    return out
model.generate = forced
def reward(completions, completion_ids, **kwargs):
    seen["lengths"] = [len(x) for x in completion_ids]
    return [float(i) for i in range(len(completions))]
extra = {{}} if asked is None else {{"generation_kwargs": {{"eos_token_id": asked}}}}
args = Config(
    output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 3, num_generations = 3, max_steps = 1,
    max_completion_length = LIMIT, report_to = "none", use_cpu = True, bf16 = False, fp16 = False, logging_steps = 1,
    save_strategy = "no", **extra)
trainer = Trainer(
    model = model, reward_funcs = reward, args = args, processing_class = tokenizer,
    train_dataset = Dataset.from_list([{{"prompt": "x5 x6"}}] * 3))
trainer.train()
log = next(x for x in trainer.state.log_history if "completions/clipped_ratio" in x)
print("SEEN", json.dumps(dict(lengths = seen["lengths"][:3], width = seen["width"] - 2, clipped = log["completions/clipped_ratio"])))
"""


def _trl_below(release):
    from importlib.metadata import version

    from packaging.version import Version
    return Version(version("trl")) < Version(release)


def _run(
    tmp_path,
    kind,
    own,
    asked = None,
    **env,
):
    import json

    env = {
        **os.environ,
        "UNSLOTH_FORCE_CPU": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])),
        "CUDA_VISIBLE_DEVICES": "",
        "UNSLOTH_COMPILE_DISABLE": "1",
        "UNSLOTH_COMPILE_LOCATION": str(tmp_path / "cache"),
        **env,
    }
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, kind, json.dumps(own), json.dumps(asked)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
        cwd = tmp_path,
    )
    lines = [x for x in run.stdout.splitlines() if x.startswith("SEEN ")]
    assert run.returncode == 0 and lines, (run.stdout + run.stderr)[-3000:]
    return json.loads(lines[-1][5:])


@pytest.mark.parametrize("kind", ["grpo", "rloo"])
def test_an_answer_ends_at_every_end_token_of_the_model(tmp_path, kind):
    if kind == "rloo" and _trl_below("0.22"):
        pytest.skip(reason = "the older RLOO trainer has other arguments and is left alone")
    seen = _run(tmp_path, kind, [EOS, END])
    assert seen["lengths"] == [4, 8, LIMIT]
    assert seen["clipped"] == pytest.approx(1 / 3)


def test_the_stop_ids_of_the_user_win(tmp_path):
    if not _trl_below("1.15"):
        pytest.skip(reason = "TRL has its own rule from 1.15 on")
    assert _run(tmp_path, "grpo", [EOS, END], asked = [EOS])["lengths"] == [LIMIT, 8, LIMIT]


def test_a_model_with_one_end_token_is_unchanged(tmp_path):
    assert _run(tmp_path, "grpo", EOS)["lengths"] == [LIMIT, 8, LIMIT]


@pytest.mark.parametrize("own", [EOS, [EOS, END], None])
def test_paged_generation_gets_an_id_it_can_stop_on(own):
    import dataclasses
    from types import SimpleNamespace

    cb = pytest.importorskip("transformers.generation.continuous_batching")
    from unsloth.models.rl_replacements import rollout_stop_ids

    ids = rollout_stop_ids(
        SimpleNamespace(use_transformers_paged = True),
        SimpleNamespace(eos_token_id = EOS),
        SimpleNamespace(generation_config = SimpleNamespace(eos_token_id = own)),
    )
    names = {f.name for f in dataclasses.fields(cb.RequestState)}
    prompt = {
        name: [5] for name in ("initial_tokens", "prompt_ids", "full_prompt_ids") if name in names
    }
    state = cb.RequestState(request_id = "r", eos_token_id = ids, **prompt)
    state.max_new_tokens = state._new_tokens_limit = LIMIT
    state.status = type(state.status).DECODING
    # Renamed in transformers 5.5, with a log probability as second argument.
    step = getattr(state, "update_with_token", None) or (
        lambda token: state.update_and_check_completion(token, None)
    )
    assert step(9) is False
    assert step(EOS) is True


@pytest.mark.parametrize(
    "own, expected", [(EOS, EOS), ([EOS], EOS), (None, EOS), ([END, PAD], [EOS, END, PAD])]
)
def test_stop_ids_without_generate(own, expected):
    """vLLM answers skip `generate`: the loss still needs the list, and one end token stays a plain id."""
    from types import SimpleNamespace

    from unsloth.models.rl_replacements import rollout_stop_ids

    model = SimpleNamespace(generation_config = SimpleNamespace(eos_token_id = own))
    trainer = SimpleNamespace(model = model)
    tokenizer = SimpleNamespace(eos_token_id = EOS)
    assert rollout_stop_ids(trainer, tokenizer, model) == expected
    every = expected if isinstance(expected, list) else [expected]
    assert rollout_stop_ids(trainer, tokenizer) == trainer.eos_token_ids == every


def test_the_switch_restores_the_tokenizer_eos(tmp_path):
    if not _trl_below("1.15"):
        pytest.skip(reason = "TRL has its own rule from 1.15 on")
    assert _run(tmp_path, "grpo", [EOS, END], UNSLOTH_RL_MODEL_STOPS = "0")["lengths"] == [
        LIMIT,
        8,
        LIMIT,
    ]
