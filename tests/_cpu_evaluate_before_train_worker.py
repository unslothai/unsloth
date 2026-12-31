# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One rank of test_cpu_evaluate_before_train_gloo.py."""

import json
import os
import sys
from pathlib import Path

import unsloth  # isort: skip
import torch
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers

out, name = Path(sys.argv[1]), sys.argv[2]
rank = int(os.environ["RANK"])
torch.distributed.init_process_group("gloo")
assert unsloth.FastLanguageModel.__module__ == "unsloth._cpu_init"
VOCAB = 64
words = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, VOCAB)}}
words = Tokenizer(models.WordLevel(words, unk_token = "<unk>"))
words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok = transformers.PreTrainedTokenizerFast(
    tokenizer_object = words,
    pad_token = "<pad>",
    bos_token = "<s>",
    eos_token = "</s>",
    unk_token = "<unk>",
    model_input_names = ["input_ids", "attention_mask"],
)
tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
ROWS = [" ".join(f"w{4 + (7 * i + 3 * j) % 60}" for j in range(9)) for i in range(16)]


def tiny():
    torch.manual_seed(3407)
    config = transformers.LlamaConfig(
        vocab_size = VOCAB,
        hidden_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        intermediate_size = 64,
        max_position_embeddings = 64,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
    )
    model = transformers.LlamaForCausalLM(config)
    if name == "Trainer":
        return model
    model.warnings_issued = {}  # TRL < 1 reads it, Transformers 5 has none
    import peft

    return peft.get_peft_model(
        model,
        peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM"),
    )


def build(case):
    common = dict(
        output_dir = str(out / case),
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        max_steps = 2,
        learning_rate = 1e-2,
        optim = "sgd",
        max_grad_norm = 0.0,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        bf16 = False,
        fp16 = False,
        gradient_checkpointing = False,
    )
    if name == "Trainer":
        rows = [dict(input_ids = torch.tensor(tok(r)["input_ids"][:8])) for r in ROWS]
        rows = [dict(r, labels = r["input_ids"].clone()) for r in rows]
        return transformers.Trainer(
            model = tiny(),
            args = transformers.TrainingArguments(**common),
            train_dataset = rows,
            eval_dataset = rows[:8],
        )
    import trl
    from datasets import Dataset

    more = {}
    if name == "SFT":
        rows = [{"text": r} for r in ROWS]
        common.update(dataset_text_field = "text", max_length = 32)
    elif name == "DPO":
        rows = [dict(prompt = r[:11], chosen = r[11:23], rejected = r[23:35]) for r in ROWS]
        common.update(max_length = 32)
    else:
        rows = [{"prompt": r[:11]} for r in ROWS]
        common.update(num_generations = 2, max_completion_length = 6, beta = 0.0)
        more["reward_funcs"] = lambda completions, **k: [
            float(sum(map(ord, str(c))) % 7) for c in completions
        ]
    rows = Dataset.from_list(rows)
    return getattr(trl, f"{name}Trainer")(
        model = tiny(),
        processing_class = tok,
        args = getattr(trl, f"{name}Config")(**common),
        train_dataset = rows,
        eval_dataset = rows.select(range(8)),
        **more,
    )


def run(case, *order):
    trainer = build(case)
    wrapped, step = [], trainer.training_step

    def training_step(model, *args, **kwargs):
        ddp = torch.nn.parallel.DistributedDataParallel
        wrapped.append(any(isinstance(m, ddp) for m in model.modules()))
        return step(model, *args, **kwargs)

    trainer.training_step = training_step
    for call in order:
        torch.manual_seed(100 + rank)
        if call == "predict":
            trainer.predict(trainer.eval_dataset)
        else:
            getattr(trainer, call)()
    weights = [p.detach().flatten() for p in trainer.model.parameters() if p.requires_grad]
    return dict(weights = torch.cat(weights).tolist(), ddp = wrapped)


results = {"train": run("train", "train"), "evaluate": run("evaluate", "evaluate", "train")}
if name in ("Trainer", "SFT"):
    results["predict"] = run("predict", "predict", "train")
(out / f"rank{rank}.json").write_text(json.dumps(results), encoding = "utf-8")
torch.distributed.destroy_process_group()
