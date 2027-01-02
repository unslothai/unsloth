# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys

out, root, tp = sys.argv[1], sys.argv[2], int(sys.argv[3])
if tp > 1:
    os.environ["UNSLOTH_TP_SIZE"] = str(tp)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
sys.path.insert(0, root)

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, TrainerCallback  # noqa: E402
from packaging.version import Version  # noqa: E402
import trl  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
rank = int(os.environ.get("RANK", "0"))
torch.set_num_threads(1)
if tp > 1:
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
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
if tp > 1:
    dist.barrier()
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
data = Dataset.from_list([{"prompt": f"w{100 + k} w{200 + k}", "pid": k} for k in range(8)])
prompt_len = 2
rollouts, rewards, grads = [], [], []


@torch.no_grad()
def rollout(prompts, trainer):
    # The live policy is sharded: every tensor parallel rank must call generate.
    policy = trainer.accelerator.unwrap_model(trainer.model)
    inputs = tok(prompts, return_tensors = "pt", add_special_tokens = False)
    training = policy.training
    policy.eval()
    try:
        g = policy.generate(
            **inputs,
            do_sample = True,
            top_k = 0,
            min_new_tokens = 4,
            max_new_tokens = 4,
            pad_token_id = tok.pad_token_id,
            return_dict_in_generate = True,
            output_scores = True,
        )
    finally:
        policy.train(training)
    ids = g.sequences[:, prompt_len:]
    logps = torch.stack(g.scores, dim = 1).float().log_softmax(-1)
    rollouts.append(ids.tolist())
    return dict(
        prompt_ids = inputs.input_ids.tolist(),
        completion_ids = ids.tolist(),
        logprobs = logps.gather(-1, ids.unsqueeze(-1)).squeeze(-1).tolist(),
    )


def reward(prompts, completions, completion_ids, pid, **kwargs):
    rewards.append(dict(pid = list(pid), ids = completion_ids))
    return [sum(c) / 1000 for c in completion_ids]


def flat(use_grad):
    parts = []
    for p in model.parameters():
        if p.requires_grad:
            v = (p.grad if use_grad else p).detach()
            v = v.full_tensor() if hasattr(v, "full_tensor") else v
            parts.append(v.float().flatten())
    return torch.cat(parts)


class Watch(TrainerCallback):
    def on_pre_optimizer_step(self, *args, **kwargs):
        grads.append(flat(True).tolist())


# One process on a CPU runs TRL's own loss, and before 1.10 its default one divides by the tokens of every
# steps_per_generation batch.
loss = {} if Version(trl.__version__) >= Version("1.10.0") else {"loss_type": "grpo"}
config = GRPOConfig(
    output_dir = os.path.join(out, "out"),
    use_cpu = True,
    fp16 = False,
    bf16 = False,
    use_vllm = False,
    beta = 0.0,
    num_generations = 4,
    max_completion_length = 4,
    per_device_train_batch_size = 4,
    # Explicit: CPU single-process and tensor parallel routes default to different accumulation.
    gradient_accumulation_steps = 1,
    steps_per_generation = 2,
    num_train_epochs = 1,
    shuffle_dataset = False,
    learning_rate = 1e-3,
    lr_scheduler_type = "constant",
    max_grad_norm = 0.0,
    report_to = "none",
    save_strategy = "no",
    logging_steps = 1,
    seed = 321,
    disable_tqdm = True,
    **loss,
)
trainer = GRPOTrainer(
    model = model,
    reward_funcs = reward,
    processing_class = tok,
    args = config,
    train_dataset = data,
    rollout_func = rollout,
    callbacks = [Watch()],
)
if tp > 1:
    assert getattr(trainer.accelerator, "_unsloth_tp_rollout_copies", None) == tp
trainer.train()
result = dict(
    steps = trainer.state.global_step,
    info = dict(
        ga = trainer.args.gradient_accumulation_steps,
        spg = trainer.args.steps_per_generation,
        gbs = trainer.args.generation_batch_size,
        max_steps = trainer.state.max_steps,
        rollouts = [len(r) for r in rollouts],
        losses = [h.get("loss") for h in trainer.state.log_history if "loss" in h],
    ),
    rollouts = rollouts,
    rewards = rewards,
    grads = grads,
    weights = flat(False).tolist(),
)


def tool_loop():
    """What the next prompt holds after a tool that answers differently in each process, or fails in one."""
    import inspect

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    async def later():
        return f"async answer of rank {rank}"

    def lookup():
        return f"answer of rank {rank}"

    def broken():
        if rank == 0:
            raise ValueError("down")
        return "up"

    sync, is_async = {"lookup": lookup, "broken": broken}, hasattr(trainer, "_async_tool_dicts")
    trainer._tool_dict = trainer._sync_tool_dict = sync
    trainer._sync_tool_dicts, trainer._async_tool_dicts = [sync] * 3, [{"later": later}] * 3
    trainer.tools = [lookup, broken]
    trainer.max_tool_calling_iterations = 1
    trainer._get_tool_suffix_ids = lambda messages: [5] * len(messages)
    trainer._generate_single_turn = stop
    if getattr(trainer, "async_loop", None) is None:
        import asyncio
        import threading

        trainer.async_loop = asyncio.new_event_loop()
        threading.Thread(target = trainer.async_loop.run_forever, daemon = True).start()
    names = [["lookup", "broken"], [], ["later"] if is_async else ["lookup"]]
    calls = [
        [dict(type = "function", function = dict(name = n, arguments = {})) for n in row] for row in names
    ]
    completions = [[dict(role = "assistant", content = "", tool_calls = c)] for c in calls]
    given = dict(
        prompts = [[dict(role = "user", content = "w100")] for _ in names],
        prompt_ids = [[100]] * 3,
        completion_ids = [[7, 2]] * 3,
        completions = completions,
        logprobs = [[0.0, 0.0]] * 3,
        images = None,
    )
    wanted = inspect.signature(trainer._tool_call_loop).parameters
    try:
        trainer._tool_call_loop(**{key: given.get(key) for key in wanted})
    except Stop:
        pass
    return [[m["content"] for m in row if m["role"] == "tool"] for row in completions]


if hasattr(trainer, "_tool_call_loop"):
    result["tools"] = tool_loop()
with open(os.path.join(out, f"result_{tp}_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
if tp > 1:
    dist.destroy_process_group()
