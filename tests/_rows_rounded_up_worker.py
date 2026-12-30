# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs in its own process: the CUDA spoof below is process wide."""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _zoo_aggressive_cuda_spoof  # noqa: E402

_zoo_aggressive_cuda_spoof.apply()

import unsloth  # noqa: E402, F401
import torch  # noqa: E402
import trl  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import (  # noqa: E402
    Gemma2Config,
    Gemma2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaForSequenceClassification,
    PreTrainedTokenizerFast,
)

from unsloth.models import gemma as gemma_module  # noqa: E402
from unsloth.models import gemma2 as gemma2_module  # noqa: E402
from unsloth.models import llama as llama_module  # noqa: E402

VOCAB = {
    w: i for i, w in enumerate("<pad> <eos> <unk> red green blue cyan pink gold grey teal".split())
}
LIMIT = 100


def words(n, start = 0):
    names = list(VOCAB)[3:]
    return " ".join(names[(i * 3 + start) % len(names)] for i in range(n))


def tokenizer():
    tok = Tokenizer(models.WordLevel(VOCAB, unk_token = "<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object = tok, pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>"
    )


def model(kind):
    config = LlamaConfig(
        vocab_size = len(VOCAB),
        hidden_size = 16,
        intermediate_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        num_labels = 1,
        pad_token_id = 0,
    )
    cls = LlamaForSequenceClassification if kind == "Reward" else LlamaForCausalLM
    task = "SEQ_CLS" if kind == "Reward" else "CAUSAL_LM"
    out = get_peft_model(cls(config), LoraConfig(r = 2, target_modules = ["q_proj"], task_type = task))
    out.max_seq_length = out.base_model.model.model.max_seq_length = LIMIT
    return out


PAIRS = [dict(chosen = words(95, i), rejected = words(90, i + 1)) for i in range(2)]
ROWS = {
    "SFT": [dict(text = words(150, i)) for i in range(2)],
    "DPO": [dict(prompt = words(4), chosen = words(150, i), rejected = words(140, i)) for i in range(2)],
    "KTO": [dict(prompt = words(4), completion = words(150, i), label = i == 0) for i in range(2)],
    "Reward": PAIRS,
}


class Seen(Exception):
    pass


class Rotary(torch.nn.Module):
    def extend_rope_embedding(self, hidden_states, *args, **kwargs):
        raise Seen(hidden_states.shape[1])

    def get_cached(self, *args, **kwargs):
        raise Seen(-1)


def read(
    backbone,
    ids,
    mask = None,
):
    backbone.rotary_emb = Rotary()
    try:
        llama_module.LlamaModel_fast_forward(
            backbone, input_ids = ids, attention_mask = mask, use_cache = False
        )
    except Seen as seen:
        return seen.args[0]


def widths(kind, multiple):
    options = dict(pad_to_multiple_of = multiple) if multiple else {}
    if kind == "SFT":
        options.update(packing = False, padding_free = False)
    args = getattr(trl, f"{kind}Config")(
        output_dir = tempfile.mkdtemp(),
        per_device_train_batch_size = 2,
        max_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        **options,
    )
    if multiple == "auto":
        # What TRL leaves for the trainer to decide on H100 / B200 cards.
        args.pad_to_multiple_of = "auto"
    trainer = getattr(trl, f"{kind}Trainer")(
        model = model(kind),
        args = args,
        processing_class = tokenizer(),
        train_dataset = Dataset.from_list(ROWS[kind]),
    )
    batch = next(iter(trainer.get_train_dataloader()))
    ids, mask = batch["input_ids"], batch["attention_mask"]
    backbone = trainer.model.base_model.model.model
    if kind == "SFT" and multiple == 128:
        out["cut"] = {
            n: read(backbone, torch.ones(1, n, dtype = torch.long)) for n in (90, 128, 129, 300)
        }
    return [ids.shape[1], read(backbone, ids, mask)]


def gemma2_past_its_table():
    """max_position_embeddings = 100, as from_pretrained sets it for a max_seq_length above the model's own."""
    gemma_module.get_current_device = lambda: "cpu"
    gemma2_module.FastGemma2Model.pre_patch()
    config = Gemma2Config(
        vocab_size = len(VOCAB),
        hidden_size = 16,
        intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
        max_position_embeddings = LIMIT,
        sliding_window = 32,
    )
    backbone = Gemma2ForCausalLM(config).model.float().train()
    backbone.max_seq_length = LIMIT
    backbone._unsloth_rows_rounded_to = 128
    for module in (backbone, *(layer.self_attn for layer in backbone.layers)):
        module.rotary_emb = gemma2_module.GemmaFixedRotaryEmbedding(
            8, max_position_embeddings = LIMIT, base = 10000.0
        )
    calls, rope = [], gemma2_module.fast_rope_embedding
    gemma2_module.fast_rope_embedding = lambda *args: calls.append(len(args[2])) or rope(*args)
    ids = torch.randint(3, len(VOCAB), (2, 128))
    mask = (torch.arange(128) < torch.tensor([[LIMIT], [90]])).long()
    read, tables = [], []
    for width in (LIMIT, 128):
        calls.clear()
        hidden = llama_module.LlamaModel_fast_forward(
            backbone, input_ids = ids[:, :width], attention_mask = mask[:, :width], use_cache = False
        )[0]
        read.append(hidden[mask[:, :width].bool()])
        tables.append(list(calls))
    return dict(same = torch.allclose(*read, atol = 1e-5), tables = tables)


out = {"gemma2": gemma2_past_its_table()}
for name in sys.argv[1:]:
    kind, _, multiple = name.partition("-")
    if multiple:
        if "pad_to_multiple_of" not in getattr(trl, f"{kind}Config").__dataclass_fields__:
            continue
        trainer_file = Path(trl.__file__).with_name("trainer") / f"{kind.lower()}_trainer.py"
        if multiple == "auto" and 'pad_to_multiple_of == "auto"' not in trainer_file.read_text(
            "utf-8"
        ):
            continue
    out[name] = widths(kind, "auto" if multiple == "auto" else int(multiple or 0))
print("RESULT " + json.dumps(out))
