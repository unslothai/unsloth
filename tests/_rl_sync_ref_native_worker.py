# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
import json
import os
import sys

out, root, arch, trainer_kind = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["UNSLOTH_FORCE_CPU"] = "1"
sys.path.insert(0, root)

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import transformers  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, TrainerCallback  # noqa: E402

assert not torch.cuda.is_available()
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
from torch.distributed.tensor import DTensor  # noqa: E402
from unsloth.models.tp_native import _full, _param_layouts  # noqa: E402

rank = int(os.environ["RANK"])
torch.set_num_threads(1)
dist.init_process_group("gloo")
V = 128
tied = arch.endswith("Tied")
name = arch[: -len("Tied")] if tied else arch
fixture = os.path.join(out, arch)
if rank == 0:
    torch.manual_seed(0)
    Config = getattr(transformers, name + "Config")
    Model = getattr(transformers, name + "ForCausalLM")
    Model(
        Config(
            vocab_size = V,
            hidden_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 16,
            intermediate_size = 96,
            max_position_embeddings = 128,
            bos_token_id = 1,
            eos_token_id = 2,
            pad_token_id = 0,
            tie_word_embeddings = tied,
        )
    ).save_pretrained(fixture)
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

torch.manual_seed(1)
model, tok = FastLanguageModel.from_pretrained(
    fixture,
    max_seq_length = 128,
    dtype = torch.float32,
    load_in_4bit = False,
    full_finetuning = True,
    use_gradient_checkpointing = False,
)
alpha, steps = 0.25, 2
common = dict(
    output_dir = os.path.join(out, "run"),
    use_cpu = True,
    fp16 = False,
    bf16 = False,
    max_steps = steps,
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 1,
    optim = "sgd",
    learning_rate = 0.05,
    lr_scheduler_type = "constant",
    report_to = "none",
    save_strategy = "no",
    disable_tqdm = True,
    sync_ref_model = True,
    ref_model_sync_steps = 1,
    ref_model_mixup_alpha = alpha,
)
if trainer_kind in ("dpo", "dpo_compile"):
    from trl import DPOConfig, DPOTrainer
    rows = [
        {"prompt": f"w{5 + k} w{20 + k}", "chosen": " w8 w30 w41", "rejected": " w13 w44 w52"}
        for k in range(8)
    ]
    trainer = DPOTrainer(
        model = model,
        processing_class = tok,
        args = DPOConfig(
            max_length = 64,
            dataset_num_proc = 1,
            torch_compile = trainer_kind == "dpo_compile",
            **common,
        ),
        train_dataset = Dataset.from_list(rows),
    )
else:
    from trl import GRPOConfig, GRPOTrainer

    kw = dict(
        use_vllm = False,
        beta = 0.25,
        num_generations = 2,
        max_completion_length = 4,
        **common,
    )
    if "max_prompt_length" in GRPOConfig.__dataclass_fields__:
        kw["max_prompt_length"] = 16
    trainer = GRPOTrainer(
        model = model,
        reward_funcs = lambda completions, **k: [float(len(c)) for c in completions],
        processing_class = tok,
        args = GRPOConfig(**kw),
        train_dataset = Dataset.from_list([{"prompt": f"w{10 + k} w{20 + k}"} for k in range(8)]),
    )

ref_model = trainer.ref_model
compiled = hasattr(ref_model, "_orig_mod")
while hasattr(ref_model, "_orig_mod"):
    ref_model = ref_model._orig_mod
policy = dict(model.named_parameters())
reference = dict(ref_model.named_parameters())
layouts = _param_layouts(model)


def logical(param):
    return _full(param.detach(), param, layouts.get(id(param)))


sharded = sum(isinstance(p, DTensor) for p in policy.values())
packed = sum(
    id(p) in layouts or getattr(p, "_unsloth_tp_parts", None) is not None for p in policy.values()
)
assert sharded > 0 and not any(isinstance(p, DTensor) for p in reference.values())
assert policy.keys() == reference.keys(), (sorted(policy), sorted(reference))
initial = all(torch.equal(logical(policy[k]), reference[k]) for k in reference)
# Plain gather is out of order for fused qkv_proj / gate_up_proj.
naive = sum(
    isinstance(p, DTensor) and not torch.equal(p.detach().full_tensor(), reference[k])
    for k, p in policy.items()
)
prev = {k: v.detach().clone() for k, v in reference.items()}
checks = []


class Watch(TrainerCallback):
    # Runs after TRL's SyncRefModelCallback, so it sees the synced reference.
    def on_step_end(self, args, state, control, **kwargs):
        exact = close = changed = True
        moved = 0
        for k, v in reference.items():
            full = logical(policy[k])
            expected = prev[k].mul(1.0 - alpha).add_(full, alpha = alpha)
            exact &= torch.equal(v, expected)
            oracle = (1.0 - alpha) * prev[k].double() + alpha * full.double()
            close &= torch.allclose(v.double(), oracle, rtol = 2e-6, atol = 1e-7)
            moved += int(not torch.equal(v, prev[k]))
            prev[k] = v.detach().clone()
        checks.append(dict(step = state.global_step, exact = exact, close = close, moved = moved))


trainer.add_callback(Watch())
error = None
try:
    trainer.train()
except Exception as e:
    error = f"{type(e).__name__}: {e}"[:400]
digest = float(sum(v.double().sum() for v in reference.values()))
result = dict(
    device_type = unsloth.DEVICE_TYPE,
    compiled = compiled,
    sharded = sharded,
    packed = packed,
    params = len(reference),
    initial = initial,
    naive = naive,
    checks = checks,
    error = error,
    digest = digest,
)
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
dist.barrier()
dist.destroy_process_group()
