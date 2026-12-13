# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchrun --nproc-per-node 2 worker for test_grpo_tp_resume_order_gloo.py: 2-epoch GRPO under UNSLOTH_TP_SIZE=2."""

import json
import os
import sys

out, root, resume = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
os.environ["UNSLOTH_TP_SIZE"] = "2"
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
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
rank = int(os.environ["RANK"])
torch.set_num_threads(1)
dist.init_process_group("gloo")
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
data = Dataset.from_list([{"prompt": f"w{100 + k} w{200 + k}", "pid": k} for k in range(8)])
seen = []


def reward(prompts, completions, completion_ids, pid, **kwargs):
    seen.append(int(pid[0]))
    return [float(sum(c)) for c in completion_ids]


args = GRPOConfig(
    output_dir = os.path.join(out, "resumed" if resume else "full"),
    max_prompt_length = 16,
    max_completion_length = 4,
    use_cpu = True,
    use_vllm = False,
    beta = 0.0,
    num_generations = 2,
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 1,
    num_train_epochs = 2,
    learning_rate = 1e-3,
    report_to = "none",
    save_strategy = "steps",
    save_steps = 5,
    logging_steps = 1,
    seed = 321,
    disable_tqdm = True,
)
trainer = GRPOTrainer(
    model = model, reward_funcs = reward, processing_class = tok, args = args, train_dataset = data
)
trainer.train(resume_from_checkpoint = resume)
with open(os.path.join(out, f"{'resumed' if resume else 'full'}_{rank}.json"), "w") as f:
    json.dump({"seen": seen, "step": trainer.state.global_step}, f)
dist.destroy_process_group()
