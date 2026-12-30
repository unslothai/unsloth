# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
sys.path.insert(0, sys.argv[2])
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2])), unsloth.__file__
from unsloth import FastLanguageModel
import torch, transformers as t, tokenizers, trl
from datasets import Dataset

import dataclasses
work, kind, ratio, how = sys.argv[1], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5]

def config(cls, **kw):
    if how == "parser":
        flags = []
        for key, value in kw.items():
            flags += [f"--{key}", str(value)]
        return t.HfArgumentParser(cls).parse_args_into_dataclasses(flags)[0]
    args = cls(**kw)
    return dataclasses.replace(args, learning_rate = 1e-3) if how == "copy" else args
fixture = os.path.join(work, "fixture")
torch.manual_seed(0)
t.Qwen3ForCausalLM(t.Qwen3Config(
    vocab_size = 512, hidden_size = 128, num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2,
    head_dim = 32, intermediate_size = 256, max_position_embeddings = 128, bos_token_id = 1, eos_token_id = 2,
    pad_token_id = 0, tie_word_embeddings = False, use_cache = False,
)).save_pretrained(fixture)
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 512)}}
backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
t.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                          unk_token = "<unk>").save_pretrained(fixture)

common = dict(output_dir = os.path.join(work, "out"), use_cpu = True, per_device_train_batch_size = 2, max_steps = 1,
              learning_rate = 1e-3, weight_decay = 0.01, loraplus_lr_ratio = ratio, optim = "adamw_torch",
              lr_scheduler_type = "constant", save_strategy = "no", report_to = "none", seed = 3407,
              disable_tqdm = True, bf16 = False, fp16 = False)
out = {}
try:
    if kind == "sft":
        rows = Dataset.from_list([{"text": f"w{13+i} w31 w122 w{37+i} w57 w{88+i} w98 </s>"} for i in range(8)])
        args = config(trl.SFTConfig, max_length = 64, **common)
    else:
        rows = Dataset.from_list([{"prompt": f"w{13+i} w31", "chosen": f" w{40+i} w57 </s>", "rejected": f" w{90+i} w8 </s>"}
                                  for i in range(8)])
        args = config(trl.DPOConfig, max_length = 64, **common)
except Exception as e:
    out["args_error"] = f"{type(e).__name__}: {e}"
else:
    model, tok = FastLanguageModel.from_pretrained(model_name = fixture, max_seq_length = 64, dtype = torch.float32,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                             use_gradient_checkpointing = False, random_state = 3407)
    if kind == "sft":
        trainer = trl.SFTTrainer(model = model, args = args, train_dataset = rows, processing_class = tok)
    else:
        trainer = trl.DPOTrainer(model = model, ref_model = None, args = args, train_dataset = rows, processing_class = tok)
    names = {id(p): n for n, p in model.named_parameters()}
    trainer.train()
    opt = trainer.optimizer
    while hasattr(getattr(opt, "optimizer", None), "param_groups") and opt.optimizer is not opt:
        opt = opt.optimizer
    for group in opt.param_groups:
        for p in group["params"]:
            out.setdefault("lr", {})[names[id(p)]] = group.get("initial_lr", group["lr"])
json.dump(out, open(os.path.join(work, "results.json"), "w"))
print("PROBE_DONE")
"""


def _run(
    tmp_path_factory,
    kind,
    ratio,
    how = "direct",
):
    pytest.importorskip("trl")
    work = tmp_path_factory.mktemp(f"loraplus_{kind}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(work / "compiled"),
        WANDB_DISABLED = "true",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(work), str(_ROOT), kind, json.dumps(ratio), how],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    assert proc.returncode == 0 and "PROBE_DONE" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    return json.loads((work / "results.json").read_text())


@pytest.mark.parametrize(
    "kind, how",
    [("sft", "direct"), ("dpo", "direct"), ("sft", "copy"), ("dpo", "copy"), ("sft", "parser")],
)
def test_trl_config_loraplus_scales_lora_b_lr(tmp_path_factory, kind, how):
    """`how`: the config itself, dataclasses.replace() of it, or HfArgumentParser flags."""
    out = _run(tmp_path_factory, kind, 16.0, how)
    assert "args_error" not in out, out
    lrs = out["lr"]
    lora_b = {n: lr for n, lr in lrs.items() if ".lora_B." in n}
    lora_a = {n: lr for n, lr in lrs.items() if ".lora_A." in n}
    assert lora_b and all(lr == pytest.approx(1e-3 * 16) for lr in lora_b.values()), lrs
    assert lora_a and all(lr == pytest.approx(1e-3) for lr in lora_a.values()), lrs


def test_trl_config_loraplus_rejects_non_positive_ratio(tmp_path_factory):
    out = _run(tmp_path_factory, "sft", -1.0)
    assert out.get("args_error", "").startswith("ValueError"), out


def _made(cls, how, **kw):
    import dataclasses

    from transformers import HfArgumentParser

    if how == "parser":
        kw = {**kw, "bf16": False}
        flags = [text for key, value in kw.items() for text in (f"--{key}", str(value))]
        return HfArgumentParser(cls).parse_args_into_dataclasses(flags)[0]
    args = cls(**kw)
    if how == "copy":
        return dataclasses.replace(args, learning_rate = kw["learning_rate"])
    if how == "dict":
        exported = {k: v for k, v in args.to_dict().items() if k in kw}
        return cls(**{**kw, **exported})
    return args


@pytest.mark.parametrize("how", ["copy", "dict", "parser"])
def test_unsloth_training_arguments_keep_both_rates(tmp_path, how):
    pytest.importorskip("trl")
    from unsloth import UnslothTrainingArguments

    rates = dict(loraplus_lr_ratio = 16.0, embedding_learning_rate = 1e-6)
    args = _made(
        UnslothTrainingArguments,
        how,
        output_dir = str(tmp_path),
        report_to = "none",
        learning_rate = 2e-5,
        **rates,
    )
    assert {k: getattr(args, k) for k in rates} == rates
    assert args.learning_rate == 2e-5
    assert {k: args.to_dict()[k] for k in rates} == rates


def test_a_script_field_of_the_same_name_still_parses(tmp_path):
    pytest.importorskip("trl")
    import dataclasses

    import trl
    from transformers import HfArgumentParser
    from unsloth import UnslothTrainingArguments

    @dataclasses.dataclass
    class Script:
        loraplus_lr_ratio: float = 4.0
        q_galore_config: str = "mine"

    flags = [f"--output_dir={tmp_path}", "--report_to=none", "--bf16=False"]
    flags += ["--loraplus_lr_ratio=8", "--embedding_learning_rate=1e-6"]
    configs = (trl.SFTConfig, UnslothTrainingArguments)
    for order in [(Script, c) for c in configs] + [(c, Script) for c in configs]:
        parsed = HfArgumentParser(order).parse_args_into_dataclasses(flags)
        script, args = parsed if order[0] is Script else parsed[::-1]
        assert type(args) in order and script == Script(8.0)
        assert args.loraplus_lr_ratio is None and args.embedding_learning_rate == 1e-6


def test_positions_of_a_config_subclass_do_not_move():
    pytest.importorskip("trl")
    import dataclasses
    import inspect

    import trl
    from unsloth import UnslothTrainingArguments

    if sys.version_info < (3, 10):
        pytest.skip("dataclasses have no keyword-only fields")
    for cls in (trl.SFTConfig, trl.DPOConfig, UnslothTrainingArguments):
        sub = dataclasses.make_dataclass("Sub", [("extra", int, 3)], bases = (cls,))
        kinds = {k: p.kind for k, p in inspect.signature(sub).parameters.items()}
        assert kinds["extra"] is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert kinds["loraplus_lr_ratio"] is inspect.Parameter.KEYWORD_ONLY
        assert kinds["embedding_learning_rate"] is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("how", ["copy", "dict", "parser"])
def test_q_galore_config_is_kept(tmp_path, how):
    pytest.importorskip("trl")
    import dataclasses

    from transformers import HfArgumentParser
    from unsloth import UnslothTrainingArguments
    from unsloth.trainer import QGaloreConfig

    kw = dict(output_dir = str(tmp_path), report_to = "none", bf16 = False)
    want = QGaloreConfig(rank = 64)
    args = UnslothTrainingArguments(**kw, q_galore_config = want)
    exported = json.loads(args.to_json_string())["q_galore_config"]
    if how == "copy":
        args = dataclasses.replace(args, learning_rate = 1e-3)
    elif how == "dict":
        args = UnslothTrainingArguments(**kw, q_galore_config = exported)
    else:
        flags = [f"--{k}={v}" for k, v in kw.items()]
        flags.append(f"--q_galore_config={json.dumps(exported)}")
        args = HfArgumentParser(UnslothTrainingArguments).parse_args_into_dataclasses(flags)[0]
    assert args.q_galore_config == want
    assert "q_galore_config" not in UnslothTrainingArguments(**kw).to_dict()


def test_a_ratio_given_to_the_trainer_is_checked(tmp_path):
    pytest.importorskip("trl")
    import unsloth  # noqa: F401
    import trl

    args = trl.SFTConfig(output_dir = str(tmp_path), report_to = "none")
    with pytest.raises(ValueError, match = "loraplus_lr_ratio must be a positive number"):
        trl.SFTTrainer(model = None, args = args, loraplus_lr_ratio = 0.0)


def _gpu_route_lrs(tmp_path, kind, how):
    # Tests run with CUDA mocked (conftest.py).
    import peft
    import torch
    import transformers as t

    import unsloth  # noqa: F401
    import trl

    config_cls = {"dpo": trl.DPOConfig, "grpo": trl.GRPOConfig}[kind]
    trainer_cls = {"dpo": trl.DPOTrainer, "grpo": trl.GRPOTrainer}[kind]
    args = _made(
        config_cls,
        how,
        output_dir = str(tmp_path),
        report_to = "none",
        learning_rate = 1e-3,
        optim = "adamw_torch",
        loraplus_lr_ratio = 16.0,
        embedding_learning_rate = 1e-5,
    )
    torch.manual_seed(0)
    model = t.LlamaForCausalLM(
        t.LlamaConfig(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
        )
    )
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "embed_tokens"]),
    )
    # Only what create_optimizer reads; a real trainer needs a dataset and GPU.
    trainer = object.__new__(trainer_cls)
    trainer.args, trainer.model, trainer.optimizer, trainer.optimizer_cls_and_kwargs = (
        args,
        model,
        None,
        None,
    )
    optimizer = trainer.create_optimizer()
    names = {id(p): n for n, p in model.named_parameters()}
    return {names[id(p)]: group["lr"] for group in optimizer.param_groups for p in group["params"]}


@pytest.mark.parametrize(
    "kind, how",
    [("dpo", "direct"), ("grpo", "direct"), ("dpo", "copy"), ("dpo", "parser"), ("grpo", "parser")],
)
def test_gpu_route_trl_config_routes_loraplus_and_embedding_lr(tmp_path, kind, how):
    pytest.importorskip("trl")
    lrs = _gpu_route_lrs(tmp_path, kind, how)
    lora_b = {n: lr for n, lr in lrs.items() if ".lora_B." in n}
    lora_a = {n: lr for n, lr in lrs.items() if ".lora_A." in n}
    # Input-embedding LoRA factors take embedding_learning_rate, not LoRA+.
    factors = {n: lr for n, lr in lrs.items() if ".lora_embedding_" in n}
    assert lora_b and all(lr == pytest.approx(1e-3 * 16) for lr in lora_b.values()), lrs
    assert lora_a and all(lr == pytest.approx(1e-3) for lr in lora_a.values()), lrs
    assert len(factors) == 2 and all(lr == pytest.approx(1e-5) for lr in factors.values()), lrs


def test_gpu_route_plain_trainer_reaches_q_galore(tmp_path, monkeypatch):
    # UnslothTrainer.create_optimizer must build Q-GaLore without any SFTTrainer method.
    pytest.importorskip("trl")
    import unsloth  # noqa: F401
    import trl
    from unsloth.trainer import QGaloreConfig, UnslothTrainer, UnslothTrainingArguments

    sentinel = object()
    seen = {}

    def fake_q_galore(
        self,
        config,
        embedding_lr = None,
        model = None,
    ):
        seen.update(config = config, embedding_lr = embedding_lr, model = model)
        return sentinel

    monkeypatch.setattr(UnslothTrainer, "_create_q_galore_optimizer", fake_q_galore)
    config = QGaloreConfig()
    args = UnslothTrainingArguments(
        output_dir = str(tmp_path),
        report_to = "none",
        q_galore_config = config,
        embedding_learning_rate = 1e-5,
    )
    trainer = object.__new__(trl.SFTTrainer)
    trainer.args, trainer.model, trainer.optimizer = args, object(), None
    assert not isinstance(trainer, UnslothTrainer)
    assert trainer.create_optimizer() is sentinel
    assert seen["config"] is config and seen["embedding_lr"] == 1e-5


def test_a_ratio_set_past_the_config_is_checked(tmp_path):
    pytest.importorskip("trl")
    import unsloth  # noqa: F401
    import trl

    trainer = object.__new__(trl.DPOTrainer)
    trainer.args = trl.DPOConfig(output_dir = str(tmp_path), report_to = "none")
    trainer.args.loraplus_lr_ratio = 0.0
    trainer.model = trainer.optimizer = None
    with pytest.raises(ValueError, match = "loraplus_lr_ratio must be a positive number"):
        trainer.create_optimizer()
