# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import functools
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
CrossEntropyLoss = torch.nn.CrossEntropyLoss

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import torch
import trl
import unsloth
from datasets import Dataset
from unsloth import FastLanguageModel

path, targets = sys.argv[1], sys.argv[2].split(",")
rows = [dict(input_ids = [1] + [(7 * i + 3 * j) % 120 + 4 for j in range(11)]) for i in range(16)]
out = []
for batch, steps in ((4, 1), (2, 2), (1, 4)):
    model, tok = FastLanguageModel.from_pretrained(
        path, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(
        model, r = 4, random_state = 0, target_modules = targets, use_gradient_checkpointing = False)
    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, train_dataset = Dataset.from_list(rows),
        args = trl.SFTConfig(
            output_dir = path + "/out", use_cpu = True, bf16 = False, fp16 = False, max_steps = 1, max_length = 64,
            per_device_train_batch_size = batch, gradient_accumulation_steps = steps, optim = "adamw_torch",
            logging_steps = 1, report_to = "none", save_strategy = "no", dataset_num_proc = 1, seed = 1))
    trainer.train()
    first = next(h for h in trainer.state.log_history if "loss" in h)
    out.append([float(first["loss"]), float(first["grad_norm"])])
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "out": out}))
"""

_TEXT = dict(
    vocab_size = 128,
    hidden_size = 32,
    intermediate_size = 64,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    head_dim = 16,
    pad_token_id = 0,
    bos_token_id = 1,
    eos_token_id = 2,
    tie_word_embeddings = False,
)


def _gemma4(transformers):
    text = transformers.Gemma4TextConfig(
        **_TEXT, hidden_size_per_layer_input = 0, num_kv_shared_layers = 0
    )
    vision = dict(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
    )
    config = transformers.Gemma4Config(
        text_config = text.to_dict(),
        vision_config = vision,
        audio_config = None,
        image_token_id = 124,
        video_token_id = 125,
        boi_token_id = 126,
        eoi_token_id = 127,
    )
    return transformers.Gemma4ForConditionalGeneration(config)


def _mamba(transformers):
    config = transformers.MambaConfig(
        vocab_size = 128, hidden_size = 32, state_size = 4, num_hidden_layers = 2
    )
    return transformers.MambaForCausalLM(config)


def _llama(transformers):
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(**_TEXT))


@pytest.mark.parametrize(
    "needs, build, targets",
    [
        ("Gemma4Config", _gemma4, "q_proj,v_proj"),
        ("MambaConfig", _mamba, "in_proj,x_proj"),
        ("LlamaConfig", _llama, "q_proj,v_proj"),
    ],
    ids = ["gemma4", "mamba", "llama"],
)
def test_loss_and_gradient_do_not_grow_with_the_accumulation_steps(tmp_path, needs, build, targets):
    pytest.importorskip("trl")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    if not hasattr(transformers, needs):
        pytest.skip(f"this transformers has no {needs}")
    modeling = build is _mamba and transformers.models.mamba.modeling_mamba
    asks = ("lazy_load_kernel", "_lazy_load_causal_conv1d")
    if any(hasattr(modeling, name) for name in asks) and importlib.util.find_spec("kernels"):
        pytest.skip("this transformers asks the Hub for a kernel when it builds Mamba")
    torch.manual_seed(0)
    build(transformers).save_pretrained(tmp_path)
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t3")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t3", pad_token = "t0", eos_token = "t2", bos_token = "t1"
    ).save_pretrained(tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        CUDA_VISIBLE_DEVICES = "",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
    )
    run = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), targets],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, run.stdout[-2000:] + run.stderr[-4000:]
    got = json.loads(lines[-1][6:])
    if got["device_type"] != "cpu":
        pytest.skip("another backend took this process")
    whole, *split = got["out"]
    for loss, norm in split:
        assert loss == pytest.approx(whole[0], rel = 1e-3), got["out"]
        assert norm == pytest.approx(whole[1], rel = 5e-3), got["out"]


def cross_entropy(logits, labels):
    return F.cross_entropy(logits, labels, reduction = "sum")


class _PlainMean:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        return F.cross_entropy(logits, labels)


class _PassesKwargs:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        return self.loss_function(logits, labels, **kwargs)


class _DividesItself:
    def forward(
        self,
        logits,
        labels = None,
        num_items_in_batch = None,
        **kwargs,
    ):
        return F.cross_entropy(logits, labels) * labels.numel() / num_items_in_batch


class _PassesCountByPosition:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        F.cross_entropy(logits, labels)
        return self.loss_function(logits, labels, kwargs.get("num_items_in_batch"))


class _Sum:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        return F.cross_entropy(logits, labels, reduction = "sum")


class _PositionalSum:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        return F.cross_entropy(logits, labels, None, None, -100, None, "sum")


class _LegacySum:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        return CrossEntropyLoss(size_average = False)(logits, labels)


class _StarredSum:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        loss_args = (None, None, -100, None, "sum")
        return CrossEntropyLoss(*loss_args)(logits, labels)


class _OwnHelper:
    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        return cross_entropy(logits, labels)


class _OwnLossFunction:
    loss_function = staticmethod(cross_entropy)

    def forward(
        self,
        logits,
        labels = None,
        **kwargs,
    ):
        return self.loss_function(logits, labels)


class _Declared(_PlainMean):
    accepts_loss_kwargs = True


_LEFT_ALONE = (
    _PassesKwargs,
    _DividesItself,
    _PassesCountByPosition,
    _Sum,
    _PositionalSum,
    _LegacySum,
    _StarredSum,
    _OwnHelper,
    _OwnLossFunction,
    _Declared,
)


def _declare():
    tree = ast.parse((_ROOT / "unsloth" / "_cpu_init.py").read_text(encoding = "utf-8"))
    name = "_cpu_declare_own_mean_loss"
    node = next(n for n in tree.body if getattr(n, "name", "") == name)
    ns = {"functools": functools, "torch": torch}
    exec(compile(ast.Module([node], []), "_cpu_init.py", "exec"), ns)
    return ns[name]


def test_a_plain_mean_is_marked_as_a_guess():
    model = _PlainMean()
    _declare()(model)
    guess = dict(accepts_loss_kwargs = False, _unsloth_guessed_accepts_loss_kwargs = False)
    assert vars(model) == guess


@pytest.mark.parametrize("cls", _LEFT_ALONE)
def test_any_other_loss_is_left_alone(cls):
    model = cls()
    _declare()(model)
    assert vars(model) == {}


def test_a_forward_set_on_the_instance_is_the_one_read():
    model = _PlainMean()
    _declare()(model)
    model.forward = types.MethodType(_DividesItself.forward, model)
    _declare()(model)
    assert "accepts_loss_kwargs" not in vars(model)


def test_a_forward_without_source_is_left_alone():
    ns = {"F": F}
    exec(
        "class NoSource:\n    def forward(self, x, **kwargs):\n        return F.cross_entropy(x, x)",
        ns,
    )
    model = ns["NoSource"]()
    _declare()(model)
    assert vars(model) == {}


@pytest.mark.parametrize("value", [True, False])
def test_a_value_the_user_set_stays(value):
    model = _PlainMean()
    model.accepts_loss_kwargs = value
    _declare()(model)
    assert vars(model) == {"accepts_loss_kwargs": value}
