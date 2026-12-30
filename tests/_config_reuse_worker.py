# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs in its own process: the CUDA spoof below is process wide."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _zoo_aggressive_cuda_spoof  # noqa: E402

_zoo_aggressive_cuda_spoof.apply()

import unsloth  # noqa: E402, F401
import torch  # noqa: E402
import trl  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

WORDS = "red green blue cyan pink gold grey teal".split()
VOCAB = {w: i for i, w in enumerate(["<pad>", "<eos>", "<unk>", *WORDS])}


def words(n, start = 0):
    return " ".join(WORDS[(i * 3 + start) % len(WORDS)] for i in range(n))


def tokenizer():
    tok = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object = tok, pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>"
    )


def model(limit, dtype = torch.float32):
    config = LlamaConfig(
        vocab_size = len(VOCAB),
        hidden_size = 16,
        intermediate_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    base = LlamaForCausalLM(config).to(dtype)
    base.config._name_or_path = "tiny"
    base.config.dtype = dtype
    out = get_peft_model(base, LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM"))
    out.max_seq_length = limit
    return out


ROWS = {
    "SFT": [dict(text = words(150, i)) for i in range(4)],
    "DPO": [
        dict(prompt = words(4, i), chosen = words(150, i), rejected = words(140, i + 1)) for i in range(4)
    ],
    "KTO": [dict(prompt = words(4, i), completion = words(150, i), label = i % 2 == 0) for i in range(4)],
}


def classes(kind):
    return getattr(trl, f"{kind}Config"), getattr(trl, f"{kind}Trainer")


def config(kind, **kwargs):
    return classes(kind)[0](
        output_dir = tempfile.mkdtemp(),
        per_device_train_batch_size = 2,
        max_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        **kwargs,
    )


def build(
    kind,
    args,
    limit,
    dtype = torch.float32,
    checkpointing = None,
    attention = None,
    **kwargs,
):
    base = model(limit, dtype)
    if checkpointing is not None:
        base._unsloth_gradient_checkpointing = checkpointing
    if attention is not None:
        base.config._attn_implementation = attention
    return classes(kind)[1](
        model = base,
        args = args,
        processing_class = tokenizer(),
        train_dataset = Dataset.from_list(ROWS[kind]),
        **kwargs,
    )


def longest(trainer):
    batch = next(iter(trainer.get_train_dataloader()))
    lengths = batch.get("packed_seq_lengths")
    if lengths is not None:
        return int(max(lengths))
    return max(v.shape[1] for k, v in batch.items() if k.endswith("input_ids"))


out = {}
for kind in ("SFT", "DPO", "KTO"):
    args = config(kind)
    short = build(kind, args, 64)
    before = args.max_length, args.max_seq_length
    again = build(kind, args, 64)
    long = build(kind, args, 512)
    fresh = build(kind, config(kind), 512)
    out[kind] = dict(
        rows = [longest(t) for t in (short, long, fresh)],
        limits = [t.args.max_length or t.args.max_seq_length for t in (short, long, fresh)],
        first_is_mine = short.args is args,
        same_model_is_mine = again.args is args,
        first_keeps_its_limit = (short.args.max_length, short.args.max_seq_length) == before,
    )
    args.max_length = 100
    edited = build(kind, args, 512).args
    out[kind]["edited"] = edited.max_length or edited.max_seq_length

    # Transformers 5.23 renamed the setting and keeps the old name; training reads the new one.
    names = [
        name
        for name in ("gradient_checkpointing", "activation_checkpointing")
        if hasattr(config(kind), name)
    ]

    def checkpointing(args, limit):
        used = build(kind, args, limit, checkpointing = False).args
        values = {getattr(used, name) for name in names}
        return values.pop() if len(values) == 1 else "mixed"

    args = config(kind)
    out[kind]["checkpointing"] = [checkpointing(args, limit) for limit in (64, 64, 512)]
    out[kind]["written"] = []
    for name in names:
        for value in (True, False):
            for limit in (64, 512):
                args = config(kind)
                checkpointing(args, 64)
                setattr(args, name, value)
                out[kind]["written"].append([value, checkpointing(args, limit)])

    def rounding(args, limit, attention):
        return build(kind, args, limit, attention = attention).data_collator.pad_to_multiple_of

    # TRL 1.16 and newer leave "auto" for the trainer to decide on H100 / B200 cards.
    field = classes(kind)[0].__dataclass_fields__.get("pad_to_multiple_of")
    if field is not None and field.default == "auto":
        args = config(kind)
        args.pad_to_multiple_of = "auto"
        out[kind]["rounding"] = [
            rounding(args, 64, name) for name in ("sdpa", "sdpa", "eager", "sdpa")
        ]

args = config("DPO", bf16 = False, fp16 = False)
first = build("DPO", args, 64, torch.bfloat16)
try:
    second = build("DPO", args, 64, torch.float16)
    out["precision"] = [(t.args.bf16, t.args.fp16) for t in (first, second)]
except TypeError as error:
    out["precision"] = str(error)
print("RESULT " + json.dumps(out))
