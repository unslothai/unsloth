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
from transformers import (  # noqa: E402
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
)

assert os.path.realpath(unsloth.__file__).startswith(
    os.path.realpath(sys.argv[2])
), unsloth.__file__
assert not torch.cuda.is_available()
rank = int(os.environ["RANK"])
torch.set_num_threads(1)
dist.init_process_group("gloo")
V, L = 512, 8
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
# The last two positions of every row are padding: "non_padding" counts six per row, "all" eight.
rows = [
    {
        "input_ids": [10 + k + i for i in range(L - 2)] + [0, 0],
        "attention_mask": [1] * (L - 2) + [0, 0],
        "labels": [10 + k + i for i in range(L - 2)] + [-100, -100],
    }
    for k in range(32)
]
result = {}
for mode in ("all", "non_padding"):
    seen = []

    class Seen(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            seen.append(int(state.num_input_tokens_seen))

    args = TrainingArguments(
        output_dir = os.path.join(out, mode),
        use_cpu = True,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 2,
        max_steps = 2,
        learning_rate = 1e-3,
        include_num_input_tokens_seen = mode,
        report_to = "none",
        save_strategy = "no",
        logging_steps = 1,
        seed = 0,
        disable_tqdm = True,
        remove_unused_columns = False,
    )
    trainer = Trainer(
        model = model,
        args = args,
        train_dataset = Dataset.from_list(rows),
        data_collator = default_data_collator,
        callbacks = [Seen()],
    )
    trainer.train()
    result[mode] = dict(
        seen = seen,
        total_batch = int(trainer.get_total_train_batch_size(args)),
        tracker = hasattr(Trainer, "_track_num_input_tokens"),
    )
    import hashlib

    digest = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        if p.requires_grad:
            t = p.to_local() if hasattr(p, "to_local") else p
            digest.update(t.detach().double().cpu().numpy().tobytes())
    losses = [
        [h.get("loss"), h.get("grad_norm"), digest.hexdigest()[:16]]
        for h in trainer.state.log_history
        if "loss" in h
    ]
    with open(os.path.join(out, f"losses_{mode}_{rank}.json"), "w") as f:
        json.dump(losses, f)
with open(os.path.join(out, f"result_{rank}.json"), "w") as f:
    json.dump(result, f)
dist.destroy_process_group()
