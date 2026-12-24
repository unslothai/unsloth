# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import sys

import unsloth  # noqa: F401
import torch
import trl
from datasets import Dataset

from unsloth import FastLanguageModel

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
NAMES = ("get_weather", "get_climate")


def tools(name):
    parameters = {"type": "object", "properties": {f"{name}_arg": {"type": "string"}}}
    return [{"type": "function", "function": {"name": name, "parameters": parameters}}]


def dataset(kind, form):
    user = [{"role": "user", "content": "How warm is it?"}]
    rows = []
    for name in NAMES:
        reply, bad = ([{"role": "assistant", "content": text}] for text in (name, "no"))
        if kind in ("grpo", "rloo"):
            row = {"prompt": user}
        elif kind == "kto":
            row = {"prompt": user, "completion": reply, "label": name == NAMES[0]}
        else:
            row = {"prompt": user, "chosen": reply, "rejected": bad}
        if form != "none":
            row["tools"] = json.dumps(tools(name)) if form == "json" else tools(name)
        rows.append(row)
    return Dataset.from_list(rows)


def trainer_for(kind, form, out, **kwargs):
    if kind == "orpo" and not hasattr(trl, "ORPOTrainer"):
        from trl.experimental.orpo import ORPOConfig as config_cls
        from trl.experimental.orpo import ORPOTrainer as trainer_cls
    else:
        trainer_cls = getattr(trl, f"{kind.upper()}Trainer")
        config_cls = getattr(trl, f"{kind.upper()}Config")
    model, tokenizer = FastLanguageModel.from_pretrained(
        MODEL, max_seq_length = 1024, load_in_4bit = False, dtype = torch.float32
    )
    model = FastLanguageModel.get_peft_model(
        model, r = 4, lora_alpha = 4, target_modules = ["q_proj"], use_gradient_checkpointing = False
    )
    args = {
        "output_dir": out,
        "max_steps": 1,
        "per_device_train_batch_size": 2,
        "report_to": "none",
        "save_strategy": "no",
        "max_length": 1024,
        "max_prompt_length": 768,
    }
    if kind in ("grpo", "rloo"):
        args.update(num_generations = 2, max_completion_length = 4)
    known = config_cls.__dataclass_fields__
    trainer = trainer_cls(
        model = model,
        processing_class = tokenizer,
        args = config_cls(**{k: v for k, v in args.items() if k in known}),
        train_dataset = dataset(kind, form),
        **kwargs,
    )
    return trainer, model, tokenizer


def preference(kind, form, out):
    trainer, _, tokenizer = trainer_for(kind, form, out)
    data = trainer.train_dataset
    prompt = next(k for k in ("prompt_ids", "prompt_input_ids") if k in data.column_names)
    answers = ("chosen_ids", "chosen_input_ids", "completion_ids", "completion_input_ids")
    answer = next(k for k in answers if k in data.column_names)
    shown = {}
    for row in data:
        reply = tokenizer.decode(row[answer])
        shown[next(name for name in NAMES if name in reply)] = tokenizer.decode(row[prompt])
    trainer.train()
    return shown


class _Generated(Exception):
    pass


def rollout(kind, form, out):
    def reward(prompts, completions, **kwargs):
        return [float(i) for i in range(len(prompts))]

    trainer, model, tokenizer = trainer_for(kind, form, out, reward_funcs = reward)
    seen, generate = [], model.generate

    def spy(*args, **kwargs):
        ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        seen.extend(tokenizer.batch_decode(ids))
        if kind == "rloo":  # its backward fails on the CPU with TRL 0.23
            raise _Generated
        return generate(*args, **kwargs)

    model.generate = spy
    try:
        trainer.train()
    except _Generated:
        pass
    return seen


if __name__ == "__main__":
    out, route = sys.argv[1:]
    if route == "gpu":
        import unsloth.models  # noqa: F401  (replaces TRL's trainers, as on a GPU)
    result = {}
    for form in ("list", "json", "none"):
        for kind in ("dpo", "kto", "orpo"):
            result[f"{kind}/{form}"] = preference(kind, form, out)
        if route == "gpu":  # CPU training keeps TRL's own GRPO and RLOO
            for kind in ("grpo", "rloo"):
                result[f"{kind}/{form}"] = rollout(kind, form, out)
    with open(f"{out}/prompts.json", "w", encoding = "utf-8") as f:
        json.dump(result, f)
