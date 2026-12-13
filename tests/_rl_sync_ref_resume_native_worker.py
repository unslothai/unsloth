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
from transformers import PreTrainedTokenizerFast  # noqa: E402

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

rows = [
    {
        "prompt": f"w{5 + k} w{20 + k} w{40 + k}",
        "chosen": f" w8 w{30 + k} w41",
        "rejected": f" w13 w{44 + k} w52",
    }
    for k in range(16)
]


def run(resume):
    torch.manual_seed(1)
    model, tok = FastLanguageModel.from_pretrained(
        fixture,
        max_seq_length = 128,
        dtype = torch.float32,
        load_in_4bit = False,
        full_finetuning = True,
        use_gradient_checkpointing = False,
    )
    # Mixing at steps 2 and 4, checkpoint at 2: resuming needs the step-2 mixed reference.
    common = dict(
        output_dir = os.path.join(out, "run"),
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        max_steps = 4,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        optim = "adamw_torch",
        learning_rate = 5e-3,
        lr_scheduler_type = "constant",
        report_to = "none",
        save_strategy = "steps",
        save_steps = 2,
        disable_tqdm = True,
        seed = 3,
        max_length = 64,
        dataset_num_proc = 1,
        sync_ref_model = True,
        ref_model_sync_steps = 2,
        ref_model_mixup_alpha = 0.6,
    )
    if trainer_kind == "dpo":
        from trl import DPOConfig as Config, DPOTrainer as Trainer
        data = rows
    else:
        from trl import KTOConfig as Config, KTOTrainer as Trainer
        data = [
            {
                "prompt": r["prompt"],
                "completion": r["chosen" if i % 2 else "rejected"],
                "label": bool(i % 2),
            }
            for i, r in enumerate(rows)
        ]
    trainer = Trainer(
        model = model,
        processing_class = tok,
        args = Config(**common),
        train_dataset = Dataset.from_list(data),
    )
    reference = trainer.ref_model
    while hasattr(reference, "_orig_mod"):
        reference = reference._orig_mod
    initial = {k: v.detach().clone() for k, v in reference.named_parameters()}
    trainer.train(
        resume_from_checkpoint = os.path.join(out, "run", "checkpoint-2") if resume else None
    )
    layouts = _param_layouts(model)
    policy = {
        k: _full(p.detach(), p, layouts.get(id(p))).clone() for k, p in model.named_parameters()
    }
    ref = {k: v.detach().clone() for k, v in reference.named_parameters()}
    sharded = sum(isinstance(p, DTensor) for p in model.parameters())
    return policy, ref, initial, sharded


error = None
result = {}
try:
    full_policy, full_ref, initial, sharded = run(False)
    saved = os.path.isfile(os.path.join(out, "run", "checkpoint-2", "unsloth_synced_ref.pt"))
    resumed_policy, resumed_ref, _, _ = run(True)
    result = dict(
        sharded = sharded,
        params = len(full_ref),
        moved = sum(not torch.equal(v, initial[k]) for k, v in full_ref.items()),
        saved = saved,
        policy_diff = sum(not torch.equal(v, resumed_policy[k]) for k, v in full_policy.items()),
        ref_diff = sum(not torch.equal(v, resumed_ref[k]) for k, v in full_ref.items()),
        ref_max = max(float((v - resumed_ref[k]).abs().max()) for k, v in full_ref.items()),
    )
except Exception as e:
    import traceback
    traceback.print_exc()
    error = f"{type(e).__name__}: {e}"[:400]
result.update(device_type = unsloth.DEVICE_TYPE, error = error)
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
dist.barrier()
dist.destroy_process_group()
