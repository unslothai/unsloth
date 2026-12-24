# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys

out = sys.argv[1]
split = len(sys.argv) > 3 and sys.argv[3] == "split"
os.environ["UNSLOTH_TP_SIZE"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
sys.path.insert(0, sys.argv[2])

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(
    os.path.realpath(sys.argv[2])
), unsloth.__file__
rank = int(os.environ["RANK"])
torch.set_num_threads(1)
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
N = 8
data = Dataset.from_list([{"prompt": f"w{100 + k} w{200 + k}", "pid": k} for k in range(N)])
result = {}
# split_batches deals one batch over the dp replicas, so each needs twice the rows for a whole group.
for name, bs, ga in (("aligned", 2 if split else 1, 2), ("misaligned", 2 if split else 1, 1)):
    seen = []

    def reward(prompts, completions, completion_ids, pid, **kwargs):
        seen.append(list(pid))
        return [float(sum(c)) for c in completion_ids]

    args = GRPOConfig(
        output_dir = os.path.join(out, name),
        accelerator_config = {"split_batches": split},
        max_prompt_length = 16,
        max_completion_length = 4,
        use_cpu = True,
        use_vllm = False,
        beta = 0.0,
        num_generations = 2,
        per_device_train_batch_size = bs,
        gradient_accumulation_steps = ga,
        num_train_epochs = 1,
        learning_rate = 1e-3,
        report_to = "none",
        save_strategy = "no",
        logging_steps = 1,
        seed = 321,
        disable_tqdm = True,
    )
    error = None
    trainer = GRPOTrainer(
        model = model, reward_funcs = reward, processing_class = tok, args = args, train_dataset = data
    )
    try:
        trainer.train()
    except ValueError as e:
        error = str(e)
    grads = [h["grad_norm"] for h in trainer.state.log_history if "grad_norm" in h]
    result[name] = dict(seen = seen, error = error, grad_norms = grads)
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
dist.destroy_process_group()
