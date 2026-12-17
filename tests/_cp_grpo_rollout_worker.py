# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One context parallel group (cp = 2) trains Unsloth's compiled GRPOTrainer on CPU with a reward that differs
per rank. Records what each rank trains on and what it logs. argv: out dir, repo root, per-device batch size,
optional num_iterations (above 1 the tokenizer pads with EOS, as Llama 3 / Qwen do)."""

import json
import os
import random
import sys

out, root, per_device = sys.argv[1], sys.argv[2], int(sys.argv[3])
num_iterations = int(sys.argv[4]) if len(sys.argv) > 4 else 1
pad_id = 2 if num_iterations > 1 else 0
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
sys.path.insert(0, root)

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth import context_parallel as cp  # noqa: E402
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
# CPU has no Ulysses attention: every peer runs the whole sequence. The rollout path (generation, rewards,
# advantages, the group root broadcast) is the real one.
cp.DEVICE_TYPE_TORCH = "cpu"
cp._check_cp_model = lambda *a, **k: None
cp.attach_rl_hooks = lambda *a, **k: None
cp._decoders = lambda model: []
# The CPU route refuses context parallelism outside SFT (#24178): with no Ulysses attention every rank would
# train plainly data parallel. The stubs above stand in for that attention side, and this harness only checks
# the GRPO rollout sharing, so lift the refusal here (tests/test_cpu_route_cp_non_sft.py holds it).
_cpu_route = sys.modules.get("unsloth._cpu_init")
if _cpu_route is not None and hasattr(_cpu_route, "_refuse_cpu_cp"):
    _cpu_route._refuse_cpu_cp = lambda *a, **k: None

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
        pad_token_id = pad_id,
        tie_word_embeddings = False,
    )
    Qwen3ForCausalLM(cfg).save_pretrained(fixture)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, V)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object = backend,
        pad_token = "</s>" if pad_id == 2 else "<pad>",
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
data = Dataset.from_list([{"prompt": f"w{100 + k} w{200 + k} w{300 + k}"} for k in range(16)])
prompt_len = 3
draws = []


def reward(prompts, completions, completion_ids, **kwargs):
    # A judge that is not reproducible across processes (sampling, timing, remote API).
    rng = random.Random(1000 * rank + len(draws))
    scores = [rng.random() for _ in completion_ids]
    draws.append(dict(scores = scores, tokens = [prompt_len + len(c) for c in completion_ids]))
    return scores


kwargs = dict(
    output_dir = os.path.join(out, "grpo"),
    use_cpu = True,
    fp16 = False,
    bf16 = False,
    use_vllm = False,
    beta = 0.0,
    num_generations = 2,
    max_completion_length = 4,
    per_device_train_batch_size = per_device,
    gradient_accumulation_steps = 1,
    max_steps = 2,
    gradient_checkpointing = False,
    learning_rate = 1e-4,
    report_to = "none",
    save_strategy = "no",
    logging_steps = 1,
    seed = 321,
    disable_tqdm = True,
    scale_rewards = "group",
    context_parallel_size = 2,
    context_parallel_backend = "ulysses",
    num_iterations = num_iterations,
)
if "max_prompt_length" in GRPOConfig.__dataclass_fields__:
    kwargs["max_prompt_length"] = 16
trainer = GRPOTrainer(
    model = model,
    reward_funcs = reward,
    processing_class = tok,
    args = GRPOConfig(**kwargs),
    train_dataset = data,
)
assert trainer._context_parallel_manager is not None and trainer._context_parallel_manager.size == 2
steps = []
generate = trainer._generate_and_score_completions


def recorded_generate(*args, **kwargs):
    output = generate(*args, **kwargs)
    metrics = trainer._metrics["train"]
    steps.append(
        dict(
            scored_adv = output["advantages"].tolist(),
            reward_func_std = metrics["rewards/reward/std"][-1],
            tokens_seen = trainer.state.num_input_tokens_seen,
        )
    )
    return output


trainer._generate_and_score_completions = recorded_generate
compute_loss = trainer.compute_loss
trained = []


def recorded_loss(model, inputs, *args, **kwargs):
    had_old = inputs.get("old_per_token_logps", None) is not None
    loss = compute_loss(model, inputs, *args, **kwargs)
    trained.append(
        dict(adv = inputs["advantages"].tolist(), loss = float(loss.detach()), had_old = had_old)
    )
    return loss


trainer.compute_loss = recorded_loss
total_batch = trainer.get_total_train_batch_size(trainer.args)
trainer.train()
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(
        dict(
            draws = draws,
            steps = steps,
            trained = trained,
            total_batch = total_batch,
            old_logps_stored = getattr(trainer, "_unsloth_old_logps_stored", 0),
        ),
        f,
    )
dist.barrier()
dist.destroy_process_group()
