# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
import glob
import json
import os
import shutil
import sys

out, root, arch, trainer_kind = sys.argv[1:5]
precompute = sys.argv[5] == "precomputed"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["UNSLOTH_FORCE_CPU"] = "1"
layout = os.environ.get("UNSLOTH_PARALLEL", "")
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
from unsloth.models.fsdp2_native import is_native_fsdp2  # noqa: E402

rank = int(os.environ["RANK"])
torch.set_num_threads(1)
dist.init_process_group("gloo")
V = 128
tied = False
name = arch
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
            **(
                dict(num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 32)
                if arch.endswith("Moe")
                else {}
            ),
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


def run(
    folder,
    adapter = None,
    resume = None,
):
    torch.manual_seed(1)
    model, tok = FastLanguageModel.from_pretrained(
        adapter or fixture, max_seq_length = 128, dtype = torch.float32, load_in_4bit = False
    )
    if adapter is None:
        model = FastLanguageModel.get_peft_model(
            model,
            r = 4,
            lora_alpha = 4,
            target_modules = ["q_proj", "v_proj", "up_proj"],
            random_state = 3407,
        )
    common = dict(
        output_dir = os.path.join(out, folder),
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        max_steps = 4,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        optim = "adamw_torch",
        learning_rate = 1e-2,
        lr_scheduler_type = "constant",
        report_to = "none",
        save_strategy = "steps",
        save_steps = 2,
        logging_steps = 1,
        disable_tqdm = True,
        seed = 3,
        max_length = 64,
        precompute_ref_log_probs = precompute,
        dataset_num_proc = 1,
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
    ranks_state = getattr(trainer._load_from_checkpoint, "__name__", "")
    assert (ranks_state in ("_pp_load_from_checkpoint", "ep_load_from_checkpoint")) == bool(
        layout
    ), ranks_state
    trainer.train(resume_from_checkpoint = resume)
    assert is_native_fsdp2(trainer.model) == (os.environ.get("UNSLOTH_FSDP2") == "1")
    keys = ("loss", "rewards/margins")
    return [
        x[k]
        for x in trainer.state.log_history
        if "loss" in x and x["step"] > 2
        for k in keys
        if k in x
    ]


def has_ref(folder, step):
    return os.path.isfile(
        os.path.join(out, folder, f"checkpoint-{step}", "ref", "adapter_config.json")
    )


def other_layout(checkpoint):
    """A copy without the ranks' own files, which a checkpoint of another layout does not fit either."""
    copy = os.path.join(out, "other", os.path.basename(checkpoint))
    if rank == 0:
        shutil.copytree(checkpoint, copy)
        files = glob.glob(os.path.join(copy, "unsloth_*", "rank*.pt"))
        assert len(files) == 2, files
        for file in files:
            os.remove(file)
    dist.barrier()
    return copy


error = None
result = {}
try:
    base = run("base")
    middle = os.path.join(out, "base", "checkpoint-2")
    saved = os.path.join(out, "sft", "checkpoint-2")
    sft = run("sft", adapter = middle)
    result = dict(
        base = base,
        base_resumed = dict(
            same = run("base2", resume = middle),
            # Pipeline and expert parallel refuse these two (refuse_other_reference).
            **({} if layout else dict(loaded = run("base3", adapter = middle, resume = middle))),
        ),
        sft = sft,
        sft_resumed = dict(
            same = run("sft2", adapter = middle, resume = saved),
            **({} if layout else dict(new_lora = run("sft3", resume = saved))),
            loaded = run("sft4", adapter = saved, resume = saved),
            **(
                dict(resharded = run("sft5", adapter = saved, resume = other_layout(saved)))
                if layout
                else {}
            ),
        ),
        had_ref = has_ref("sft", 2),
        kept_ref = has_ref("sft4", 4),
        base_has_ref = has_ref("base2" if layout else "base3", 4),
    )
except Exception:
    import traceback
    error = traceback.format_exc()[-1500:]
result.update(device_type = unsloth.DEVICE_TYPE, error = error)
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
dist.barrier()
dist.destroy_process_group()
