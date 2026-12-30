# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys

out, root, layout = sys.argv[1:4]
if layout != "one":
    os.environ["UNSLOTH_PARALLEL"] = layout
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
sys.path.insert(0, root)

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from trl import DistillationConfig, DistillationTrainer, GRPOConfig, GRPOTrainer  # noqa: E402
from trl.experimental.sdft import SDFTConfig, SDFTTrainer  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
rank = int(os.environ.get("RANK", "0"))
torch.set_num_threads(1)
if layout != "one":
    dist.init_process_group("gloo")
V = 512
fixture = os.path.join(out, "tiny")
if rank == 0:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size = V,
        hidden_size = 64,
        num_hidden_layers = 2,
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
        chat_template = "{% for m in messages %}{{ m['content'] }} {% if m['role'] == 'assistant' %}{{ '</s>' }}"
        "{% endif %}{% endfor %}",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
if layout != "one":
    dist.barrier()


def load():
    model, tok = FastLanguageModel.from_pretrained(
        model_name = fixture, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "v_proj"],
        use_gradient_checkpointing = False,
        random_state = 0,
    )
    return model, tok


def rollout(prompts, trainer):
    ids = [tok(p)["input_ids"] for p in prompts]
    answers = [[10 + i % 2, 20 + i % 2] for i in range(len(prompts))]
    return dict(prompt_ids = ids, completion_ids = answers, logprobs = [[0.0, 0.0] for _ in ids])


class Engine:
    """In place of vLLM's: every rank gets answers of its own, as from a server that serves them one by one."""

    mode = "colocate"
    llm = None

    def sync_weights(self):
        pass

    def generate(self, prompts, **kwargs):
        ids = [[10 + i % 2, 20 + i % 3, 30 + rank] for i in range(len(prompts))]
        return prompts, ids, [[[-6.0]] * 3 for _ in ids], None, None


# Row k is the prompt token w{100 + k}; completions are not read.
N = 32
text = [f"w{100 + k} w5" for k in range(N)]
common = dict(
    use_cpu = True,
    fp16 = False,
    bf16 = False,
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 2,
    gradient_checkpointing = False,
    max_steps = 4,
    learning_rate = 1e-3,
    report_to = "none",
    save_strategy = "no",
    logging_steps = 1,
    seed = 321,
    disable_tqdm = True,
)
cases = dict(
    sdft = lambda: (
        SDFTTrainer,
        SDFTConfig(
            output_dir = os.path.join(out, "sdft"),
            num_generations = 2,
            max_completion_length = 4,
            **common,
        ),
        [{"prompt": p, "privileged_context": "w6 w7"} for p in text],
        {},
    ),
    distillation = lambda: (
        DistillationTrainer,
        DistillationConfig(
            output_dir = os.path.join(out, "distillation"), max_completion_length = 4, **common
        ),
        [{"prompt": [{"role": "user", "content": p}]} for p in text],
        dict(teacher_model = Qwen3ForCausalLM.from_pretrained(fixture, dtype = torch.float32)),
    ),
    grpo_rollout = lambda: (
        GRPOTrainer,
        GRPOConfig(
            output_dir = os.path.join(out, "grpo"),
            num_generations = 2,
            max_completion_length = 4,
            **common,
        ),
        [{"prompt": p} for p in text],
        dict(
            reward_funcs = lambda completion_ids, **k: [float(c[0]) for c in completion_ids],
            rollout_func = rollout,
        ),
    ),
    grpo_vllm = lambda: (
        GRPOTrainer,
        GRPOConfig(
            output_dir = os.path.join(out, "vllm"),
            num_generations = 2,
            max_completion_length = 4,
            **common,
        ),
        [{"prompt": p} for p in text],
        dict(reward_funcs = lambda completion_ids, **k: [float(c[0]) for c in completion_ids]),
    ),
)
result = {}
from unsloth.models import tp_native  # noqa: E402

for name, case in cases.items():
    model, tok = load()
    cls, args, rows, more = case()
    trainer = cls(
        model = model, args = args, processing_class = tok, train_dataset = Dataset.from_list(rows), **more
    )
    if name == "grpo_vllm":
        trainer.use_vllm, trainer.vllm_generation, trainer._last_loaded_step = True, Engine(), 0
        if layout == "tp=2":
            # Refused before the first step until a real engine has shown it right.
            tp_native._TP_VLLM_ROLLOUTS_PROVEN = False
            try:
                trainer.train()
                refused = ""
            except NotImplementedError as error:
                refused = str(error)
            assert "fast_inference = False" in refused, refused
            assert trainer.state.global_step == 0
            tp_native._TP_VLLM_ROLLOUTS_PROVEN = True
    trained, answers = {}, []
    prepare = trainer._prepare_inputs

    def prepared(*args_, **kwargs):
        batch = prepare(*args_, **kwargs)
        if trainer.model.training and "prompt_ids" in batch:
            found = [
                x - 100 for row in batch["prompt_ids"].tolist() for x in row if 100 <= x < 100 + N
            ]
            trained.setdefault(trainer.state.global_step, []).extend(found)
            answers.append(batch["completion_ids"].tolist())
        return batch

    trainer._prepare_inputs = prepared
    trainer.train()
    result[name] = dict(
        rows = [sorted(trained[step]) for step in sorted(trained)],
        answers = answers,
    )
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
if layout != "one":
    dist.destroy_process_group()
