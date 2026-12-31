# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import hashlib
import inspect
import json
import os
import sys

out, root, kind, save_steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
resume = sys.argv[5] if len(sys.argv) > 5 else None
sys.path.insert(0, root)

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM  # noqa: E402
import trl  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
if kind == "grpo":
    from trl import GRPOConfig as Config, GRPOTrainer as Trainer
elif kind == "rloo":
    from trl import RLOOConfig as Config, RLOOTrainer as Trainer
else:
    from trl import DistillationConfig as Config, DistillationTrainer as Trainer
distributed = "RANK" in os.environ
rank = int(os.environ.get("RANK", 0))
if distributed:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
V = 512
fixture = os.path.join(out, "tiny")
if rank == 0 and not os.path.exists(os.path.join(fixture, "config.json")):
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
    ).save_pretrained(fixture)
if distributed:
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
data = Dataset.from_list([{"prompt": f"w{100 + k} w{200 + k}", "pid": k} for k in range(8)])
seen = []


def reward(prompts, completions, completion_ids, pid, **kwargs):
    # One prompt per rank per step: num_generations = per_device_train_batch_size.
    seen.append(int(pid[0]))
    return [float(sum(c)) for c in completion_ids]


tag = "resumed" if resume else "full"
wanted = dict(
    output_dir = os.path.join(out, tag),
    max_prompt_length = 16,
    max_completion_length = 4,
    use_vllm = False,
    beta = 0.0,
    num_generations = 2,
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 1,
    num_train_epochs = 2,
    learning_rate = 1e-3,
    report_to = "none",
    save_strategy = "steps",
    save_steps = save_steps,
    logging_steps = 1,
    seed = 321,
    disable_tqdm = True,
)
fields = inspect.signature(Config.__init__).parameters
if kind == "distillation":
    wanted.update(beta = 1.0, per_device_train_batch_size = 1, bf16 = False, fp16 = False)
args = Config(**{k: v for k, v in wanted.items() if k in fields})
extra = {"teacher_model": fixture} if kind == "distillation" else {"reward_funcs": reward}
trainer = Trainer(model = model, processing_class = tok, args = args, train_dataset = data, **extra)
if kind == "distillation":
    step = trainer.training_step

    def training_step(model, inputs, *args, **kwargs):
        seen.extend(int(row["prompt"].split()[0][1:]) - 100 for row in inputs)
        return step(model, inputs, *args, **kwargs)

    trainer.training_step = training_step
trainer.train(resume_from_checkpoint = resume)
digest = None
if rank == 0:
    model.save_pretrained(os.path.join(out, f"adapter_{tag}"))
    with open(os.path.join(out, f"adapter_{tag}", "adapter_model.safetensors"), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
with open(os.path.join(out, f"{tag}_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(
        {
            "seen": seen,
            "step": trainer.state.global_step,
            "adapter": digest,
            "trl": trl.__version__,
            "trainer": type(trainer).__name__,
            "resumable": any(
                hasattr(trainer._get_train_sampler(data), name)
                for name in ("_unsloth_set_epoch", "set_epoch")  # TRL 1.21 has its own
            ),
        },
        f,
    )
if distributed:
    dist.destroy_process_group()
