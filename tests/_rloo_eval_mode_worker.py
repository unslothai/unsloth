# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys

out = sys.argv[1]
tp = int(os.environ.get("WORLD_SIZE", "1")) > 1
if tp:
    os.environ["UNSLOTH_TP_SIZE"] = os.environ["WORLD_SIZE"]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
sys.path.insert(0, sys.argv[2])

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import (  # noqa: E402
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    TrainerCallback,
)
from trl import RLOOConfig, RLOOTrainer  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(
    os.path.realpath(sys.argv[2])
), unsloth.__file__
assert not torch.cuda.is_available()
rank = int(os.environ.get("RANK", "0"))
torch.set_num_threads(1)
if tp:
    dist.init_process_group("gloo")
V = 512
fixture = os.path.join(out, "tiny")
if rank == 0:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size = V,
        hidden_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        intermediate_size = 128,
        max_position_embeddings = 128,
        bos_token_id = 1,
        eos_token_id = 2,
        pad_token_id = 0,
        tie_word_embeddings = False,
    )
    Qwen3ForCausalLM(cfg).save_pretrained(fixture)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, V)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object = backend,
        pad_token = "<pad>",
        bos_token = "<s>",
        eos_token = "</s>",
        unk_token = "<unk>",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
if tp:
    dist.barrier()
model, tok = FastLanguageModel.from_pretrained(
    model_name = fixture, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False
)
model = FastLanguageModel.get_peft_model(
    model,
    r = 8,
    lora_alpha = 16,
    target_modules = ["q_proj", "v_proj"],
    use_gradient_checkpointing = False,
    random_state = 0,
)


def rows(start, n):
    return Dataset.from_list(
        [{"prompt": f"w{100 + k} w{200 + k} w{300 + k}", "pid": k} for k in range(start, start + n)]
    )


phase = {"eval": False}
scored = []


def reward(prompts, completions, completion_ids, pid, **kwargs):
    scored.append([phase["eval"], list(pid), trainer.model.training])
    return [float(sum(c)) / 1000 for c in completion_ids]


marks = []


class Marks(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        marks.append(["step", state.global_step, trainer._step, id(trainer._buffered_inputs)])

    def on_evaluate(self, args, state, control, **kwargs):
        marks.append(["eval", state.global_step, trainer._step, id(trainer._buffered_inputs)])


args = RLOOConfig(
    output_dir = os.path.join(out, "run"),
    max_completion_length = 4,
    use_cpu = True,
    gradient_checkpointing = False,
    use_vllm = False,
    beta = 0.0,
    num_generations = 2,
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 2,
    per_device_eval_batch_size = 2,
    eval_strategy = "steps",
    eval_steps = 1,
    max_steps = 2,
    learning_rate = 1e-3,
    report_to = "none",
    save_strategy = "no",
    logging_steps = 1,
    seed = 321,
    disable_tqdm = True,
)
trainer = RLOOTrainer(
    model = model,
    reward_funcs = reward,
    processing_class = tok,
    args = args,
    train_dataset = rows(0, 8),
    eval_dataset = rows(20, 4),
    callbacks = [Marks()],
)
evaluate = trainer.evaluate


def evaluate_marked(*a, **k):
    phase["eval"] = True
    try:
        return evaluate(*a, **k)
    finally:
        phase["eval"] = False


trainer.evaluate = evaluate_marked
trainer.train()
logs = [
    {k: v for k, v in h.items() if k.startswith("eval_reward")} for h in trainer.state.log_history
]
result = dict(scored = scored, marks = marks, eval_logs = [l for l in logs if l])
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
if tp:
    dist.destroy_process_group()
