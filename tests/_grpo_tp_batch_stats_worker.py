# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import inspect
import json
import os
import sys

out = sys.argv[1]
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
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer  # noqa: E402
from unsloth.models._rollout_tail_cut import _innermost  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(
    os.path.realpath(sys.argv[2])
), unsloth.__file__
rank = int(os.environ["RANK"])
peer_rewards_differ = os.environ.get("UNSLOTH_TEST_PEER_REWARDS_DIFFER") == "1"
torch.set_num_threads(1)
dist.init_process_group("gloo")
V = 512
fixture = os.path.join(out, "tiny")
if rank == 0:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size = V,
        hidden_size = 64,
        num_hidden_layers = int(os.environ.get("UNSLOTH_PP_SIZE", "1")),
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
data = Dataset.from_list(
    [{"prompt": f"w{100 + k} w{200 + k} w{300 + k}", "pid": k} for k in range(8)]
)
prompt_len = 3
custom = os.environ.get("UNSLOTH_TEST_CUSTOM_ROLLOUT") == "1"
if custom:
    # A separate generator sees TRL's per-device seed, unlike the TP training model.
    sampler = Qwen3ForCausalLM.from_pretrained(fixture).eval()

    @torch.no_grad()
    def rollout(prompts, trainer):
        inputs = tok(prompts, return_tensors = "pt")
        out = sampler.generate(
            **inputs,
            do_sample = True,
            top_k = 0,
            min_new_tokens = 4,
            max_new_tokens = 4,
            return_dict_in_generate = True,
            output_scores = True,
        )
        ids = out.sequences[:, prompt_len:]
        logps = torch.stack(out.scores, dim = 1).log_softmax(-1)
        return dict(
            prompt_ids = inputs.input_ids.tolist(),
            completion_ids = ids.tolist(),
            logprobs = logps.gather(-1, ids.unsqueeze(-1)).squeeze(-1).tolist(),
            rollout_ids = ids.tolist(),
        )


result = {}
for algo in ("grpo", "rloo"):
    draws = []

    def reward(prompts, completions, completion_ids, pid, **kwargs):
        if custom and algo == "grpo":
            assert kwargs["rollout_ids"] == completion_ids
        scores = [sum(c) / 1000 for c in completion_ids]
        if peer_rewards_differ and rank % 2:
            scores = [s + 0.25 * j for j, s in enumerate(scores)]
            torch.rand(3)  # the peers now shuffle from different random states
        draws.append(
            dict(pid = list(pid), scores = scores, tokens = [prompt_len + len(c) for c in completion_ids])
        )
        return scores

    Config, Trainer = (GRPOConfig, GRPOTrainer) if algo == "grpo" else (RLOOConfig, RLOOTrainer)
    kwargs = dict(
        output_dir = os.path.join(out, algo),
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        use_vllm = False,
        beta = 0.0,
        num_generations = 2,
        max_completion_length = 4,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        max_steps = 2,
        gradient_checkpointing = False,
        learning_rate = 1e-4,
        report_to = "none",
        save_strategy = "no",
        logging_steps = 1,
        seed = 321,
        disable_tqdm = True,
    )
    if "max_prompt_length" in Config.__dataclass_fields__:
        kwargs["max_prompt_length"] = 16
    if os.environ.get("UNSLOTH_TEST_EXPLICIT_GENERATION_BATCH") == "1":
        kwargs["generation_batch_size"] = 4
    if algo == "grpo":
        kwargs["scale_rewards"] = "batch"
    else:
        kwargs["normalize_advantages"] = True
    trainer = Trainer(
        model = model,
        reward_funcs = reward,
        processing_class = tok,
        args = Config(**kwargs),
        train_dataset = data,
        **({"rollout_func": rollout} if custom and algo == "grpo" else {}),
    )
    # A reworded TRL line would skip the rewrite without an error.
    for method, call in (
        ("_generate_and_score_completions", "_unsloth_keep_shared_rng(self)"),
        ("_prepare_inputs", "_unsloth_own_rng = _unsloth_shuffle_like_peers(self)"),
    ):
        source = inspect.getsource(_innermost(getattr(type(trainer), method), method))
        assert call in source, (algo, method)
    steps = []
    generate = trainer._generate_and_score_completions

    def recorded(*args, **kwargs):
        output = generate(*args, **kwargs)
        steps.append(
            dict(adv = output["advantages"].tolist(), tokens = trainer.state.num_input_tokens_seen)
        )
        return output

    trained = []
    compute_loss = trainer.compute_loss

    def recorded_loss(model, inputs, *args, **kwargs):
        trained.append([inputs["completion_ids"].tolist(), inputs["advantages"].tolist()])
        return compute_loss(model, inputs, *args, **kwargs)

    trainer._generate_and_score_completions = recorded
    trainer.compute_loss = recorded_loss
    trainer.train()
    result[algo] = dict(draws = draws, steps = steps, trained = trained)
    dist.barrier()
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
dist.destroy_process_group()
