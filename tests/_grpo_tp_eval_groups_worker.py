# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
import trl  # noqa: E402
from packaging.version import Version  # noqa: E402
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer  # noqa: E402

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
data = Dataset.from_list(
    [{"prompt": f"w{100 + k} w{200 + k} w{300 + k}", "pid": k} for k in range(4)]
)
# RLOO under tp fails its first backward on TRL <= 0.26 with or without evaluation, so it is checked from 0.27.
algos = ("grpo", "rloo") if Version(trl.__version__) >= Version("0.27.0") else ("grpo",)
result = {}
for algo in algos:
    for eval_bs in (8, 1):
        name = f"{algo}_{eval_bs}"
        draws = []
        phase = []

        def reward(prompts, completions, completion_ids, pid, **kwargs):
            draws.append(
                dict(pid = list(pid), ids = [list(c) for c in completion_ids], train = not phase)
            )
            return [sum(c) / 1000 for c in completion_ids]

        Config, Trainer = (GRPOConfig, GRPOTrainer) if algo == "grpo" else (RLOOConfig, RLOOTrainer)
        kwargs = dict(
            output_dir = os.path.join(out, name),
            use_cpu = True,
            fp16 = False,
            bf16 = False,
            use_vllm = False,
            beta = 0.0,
            num_generations = 2,
            max_completion_length = 4,
            per_device_train_batch_size = 1,
            gradient_accumulation_steps = 2,
            per_device_eval_batch_size = eval_bs,
            eval_strategy = "steps",
            eval_steps = 1,
            max_steps = 1,
            learning_rate = 1e-4,
            report_to = "none",
            save_strategy = "no",
            logging_steps = 1,
            seed = 321,
            disable_tqdm = True,
        )
        if "max_prompt_length" in Config.__dataclass_fields__:
            kwargs["max_prompt_length"] = 16
        error = None
        trainer = None
        prepared, steps = [], []
        try:
            trainer = Trainer(
                model = model,
                reward_funcs = reward,
                processing_class = tok,
                args = Config(**kwargs),
                train_dataset = data,
                eval_dataset = data.select([0, 1]),
            )
            evaluate = trainer.evaluate
            prepare = trainer._prepare_inputs
            prepared = []
            steps = []

            def tagged(*args, **kwargs):
                phase.append(1)
                before = getattr(trainer, "_step", None)
                try:
                    return evaluate(*args, **kwargs)
                finally:
                    phase.clear()
                    steps.append([before, getattr(trainer, "_step", None)])

            def tracked(*args, **kwargs):
                # An eval batch must reach scoring in eval mode, whole, and outside the training buffer.
                training = bool(trainer.model.training)
                out_ = prepare(*args, **kwargs)
                if phase:
                    prepared.append([training, int(out_["completion_ids"].shape[0])])
                return out_

            trainer.evaluate = tagged
            trainer._prepare_inputs = tracked
            trainer.train()
        except ValueError as e:
            error = str(e)
        logs = [h for h in trainer.state.log_history if "eval_reward_std" in h] if trainer else []
        result[name] = dict(
            error = error,
            eval_prepared = prepared if trainer else [],
            eval_steps = steps if trainer else [],
            eval_bs = trainer.args.per_device_eval_batch_size if trainer else None,
            eval_draws = [d for d in draws if not d["train"]],
            eval_logs = [
                {k: h[k] for k in ("eval_reward_std", "eval_frac_reward_zero_std") if k in h}
                for h in logs
            ],
        )
        dist.barrier()
with open(os.path.join(out, f"result_{rank}.json"), "w") as f:
    json.dump(result, f)
dist.destroy_process_group()
