# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""_deleted_model_worker.py FOLDER ROUNDS FAMILY:TRAINER[,TRAINER] ...: train each tiny model, delete it, and print as
JSON who still holds a part of it. Run by test_deleted_models_are_freed.py in a process of its own (CPU backend)."""

import gc
import json
import os
import sys
import time
import traceback
import types
import weakref

START = time.perf_counter()

import unsloth  # noqa: F401  (first: it patches the trainers)
import torch
import transformers
import trl
from datasets import Dataset
from unsloth import FastLanguageModel

VOCAB = 512

_COMMON = dict(
    vocab_size = VOCAB, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, max_position_embeddings = 256,
)  # fmt: skip
_LINEAR = dict(
    linear_num_key_heads = 2, linear_num_value_heads = 4, linear_key_head_dim = 16, linear_value_head_dim = 16,
    linear_conv_kernel_dim = 4, layer_types = ["linear_attention", "full_attention"], head_dim = 16,
)  # fmt: skip
_EXPERTS = dict(num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 32)

FAMILIES = {
    "llama": ("LlamaConfig", {}),
    "qwen3": ("Qwen3Config", dict(head_dim = 16, tie_word_embeddings = True)),
    "gemma3": (
        "Gemma3TextConfig",
        dict(head_dim = 16, sliding_window = 16, layer_types = ["sliding_attention", "full_attention"]),
    ),
    "gemma4": (
        "Gemma4TextConfig",
        dict(
            head_dim = 16, global_head_dim = 32, sliding_window = 16, hidden_size_per_layer_input = 8,
            num_kv_shared_layers = 0, layer_types = ["sliding_attention", "full_attention"],
        ),
    ),
    "qwen3_moe": ("Qwen3MoeConfig", dict(head_dim = 16, **_EXPERTS)),
    "gpt_oss": ("GptOssConfig", dict(head_dim = 16, num_local_experts = 4, num_experts_per_tok = 2)),
    "qwen3_5": ("Qwen3_5TextConfig", _LINEAR),
    "qwen3_5_moe": ("Qwen3_5MoeTextConfig", dict(_LINEAR, shared_expert_intermediate_size = 32, **_EXPERTS)),
    "qwen4": (
        "Qwen4ExpTextConfig",
        dict(
            {k: v for k, v in _LINEAR.items() if k != "layer_types"}, hc_count = 4, hc_lowrank = 8,
            indexer_budget = 32, indexer_compress_ratio = 4, indexer_head_dim = 16, indexer_kv_heads = 1,
            indexer_n_heads = 2, shared_expert_intermediate_size = 32, ple_layer_ids = [1], ple_embed_dim = 64,
            heads_per_ngram = 8, ngram_size = 3, ngram_vocab_size_base = 509, split_ngram_parts = 4,
            make_ngram_vocab_size_divisible_by = 8, ple_conv_kernel_size = 4, mtp_num_hidden_layers = 0,
            num_hidden_layers = 4, tie_word_embeddings = False, **_EXPERTS,
        ),
    ),
    "lfm2": ("Lfm2Config", dict(layer_types = ["conv", "full_attention"], conv_L_cache = 3)),
}  # fmt: skip


def make_tokenizer():
    """Passed to the trainers as it is: a load by model type may put another tokenizer class around these words."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = {"<unk>": 0, "<eos>": 1, **{f"t{i}": i for i in range(2, VOCAB)}}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizer, unk_token = "<unk>", eos_token = "<eos>", pad_token = "<eos>",
        model_input_names = ["input_ids", "attention_mask"],
    )  # fmt: skip
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    return tokenizer


def save_model(family, folder):
    name, extra = FAMILIES[family]
    torch.manual_seed(0)
    config = getattr(transformers, name)(
        **{**_COMMON, **extra}, pad_token_id = 1, eos_token_id = 1, bos_token_id = 1
    )
    transformers.AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(folder)
    make_tokenizer().save_pretrained(folder)


def train(mode, folder):
    """One round; returns weak references to every parameter, buffer and module, the trainer and its optimizer, and how
    many embeddings bitsandbytes' manager knew at the end of the training."""
    model, _ = FastLanguageModel.from_pretrained(folder, max_seq_length = 128, load_in_4bit = False)
    tokenizer = make_tokenizer()
    model = FastLanguageModel.get_peft_model(
        model, r = 4, use_gradient_checkpointing = "unsloth", random_state = 0
    )
    refs = {f"parameter {n}": weakref.ref(p) for n, p in model.named_parameters()}
    refs.update({f"buffer {n}": weakref.ref(b) for n, b in model.named_buffers()})
    refs.update({f"module {n or 'model'}": weakref.ref(m) for n, m in model.named_modules()})
    rows = [" ".join(f"t{2 + (i * 7 + j) % 500}" for j in range(20)) for i in range(8)]
    common = dict(
        output_dir = os.path.join(folder, "out"), max_steps = 2, per_device_train_batch_size = 2, report_to = "none",
        save_strategy = "no", logging_steps = 1, optim = "adamw_8bit",
    )  # fmt: skip
    if mode == "sft":
        data = Dataset.from_dict({"text": rows})
        args = trl.SFTConfig(dataset_text_field = "text", max_length = 64, **common)
        trainer = trl.SFTTrainer(
            model = model, processing_class = tokenizer, train_dataset = data, args = args
        )
    elif mode == "dpo":
        data = Dataset.from_dict({"prompt": rows, "chosen": rows[::-1], "rejected": rows})
        args = trl.DPOConfig(max_length = 128, **common)
        trainer = trl.DPOTrainer(
            model = model, ref_model = None, processing_class = tokenizer, train_dataset = data, args = args
        )
    else:
        data = Dataset.from_dict({"prompt": rows})
        args = trl.GRPOConfig(num_generations = 2, max_completion_length = 8, **common)
        trainer = trl.GRPOTrainer(
            model = model, processing_class = tokenizer, train_dataset = data, args = args,
            reward_funcs = [lambda completions, **k: [float(len(c)) for c in completions]],
        )  # fmt: skip
    trainer.train()
    refs["trainer"] = weakref.ref(trainer)
    refs["optimizer"] = weakref.ref(getattr(trainer.optimizer, "optimizer", trainer.optimizer))
    bnb = sys.modules.get("bitsandbytes")
    known = (
        0
        if bnb is None
        else len(bnb.optim.GlobalOptimManager.get_instance().module_weight_config_triple)
    )
    return refs, known


def _name(o):
    if isinstance(o, types.ModuleType):
        return f"module {o.__name__}"
    if isinstance(o, dict):
        if "__spec__" in o:
            return f"globals of {o.get('__name__')}"
        return "dict(" + ", ".join(str(k)[:24] for k in list(o)[:4]) + ")"
    return f"{type(o).__module__}.{type(o).__qualname__} {getattr(o, '__qualname__', '')}".strip()


def holders(o, depth = 10):
    """The path from `o` up to the module or class that keeps it."""
    seen, level, last = {id(o)}, [(o, [_name(o)])], [_name(o)]
    for _ in range(depth):
        above = []
        for x, path in level:
            for r in gc.get_referrers(x):
                if (
                    id(r) in seen
                    or isinstance(r, types.FrameType)
                    or r is level
                    or r is above
                    or r is path
                ):
                    continue
                if isinstance(r, tuple) and len(r) == 2 and r[0] is x:
                    continue
                seen.add(id(r))
                here = path + [_name(r)]
                if (
                    isinstance(r, (types.ModuleType, type))
                    or isinstance(r, dict)
                    and "__spec__" in r
                ):
                    if r is not globals():
                        return here
                    continue
                above.append((r, here))
        if not above:
            break
        last, level = above[0][1], above[:300]
    return last


def _tensor_bytes():
    sizes = {}
    for o in gc.get_objects():
        try:
            if type(o) in (torch.Tensor, torch.nn.Parameter) and o.device.type == "cpu":
                sizes[o.untyped_storage().data_ptr()] = o.untyped_storage().nbytes()
        except Exception:
            pass  # a wrapper without storage
    return sum(sizes.values())


def check(mode, folder, rounds):
    kept, sizes, known, paths, seconds, error = [], [], [], {}, [], None
    for _ in range(rounds):
        begin = time.perf_counter()
        try:
            refs, count = train(mode, folder)
        except Exception:
            error = traceback.format_exc()[-1800:]
            break
        gc.collect()
        gc.collect()
        alive = {n: r() for n, r in refs.items() if r() is not None}
        kept.append(sorted(alive))
        for n in sorted(alive, key = lambda n: (n not in ("trainer", "module model"), n))[:3]:
            paths[n] = holders(alive[n])
        del alive, refs
        sizes.append(_tensor_bytes())
        known.append(count)
        seconds.append(round(time.perf_counter() - begin, 1))
    return dict(
        kept = kept, holders = paths, tensor_bytes = sizes, embeddings = known, seconds = seconds, error = error
    )


def main(folder, rounds, cases):
    print(f"SECONDS import {time.perf_counter() - START:.1f}", flush = True)
    result = {}
    for case in cases:
        family, modes = case.split(":")
        if not hasattr(transformers, FAMILIES[family][0]):
            result[family] = {"skip": f"this transformers has no {FAMILIES[family][0]}"}
            continue
        path = os.path.join(folder, family)
        save_model(family, path)
        result[family] = {mode: check(mode, path, int(rounds)) for mode in modes.split(",")}
    print("RESULT " + json.dumps(result), flush = True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
    sys.stdout.flush()
    os._exit(0)
