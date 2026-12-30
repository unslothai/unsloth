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

sft_rows = [{"text": f"w{5 + k} w{20 + k} w{40 + k} w8 w{30 + k} w41"} for k in range(16)]
kto_rows = [
    {"prompt": f"w{5 + k} w{20 + k}", "completion": f" w8 w{30 + k}", "label": bool(k % 2)}
    for k in range(8)
]
error = None
result = {}
try:
    from trl import KTOConfig, KTOTrainer, SFTConfig, SFTTrainer

    torch.manual_seed(1)
    model, tok = FastLanguageModel.from_pretrained(
        fixture,
        max_seq_length = 128,
        dtype = torch.float32,
        load_in_4bit = False,
        full_finetuning = True,
        use_gradient_checkpointing = False,
    )
    common = dict(
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        optim = "adamw_torch",
        learning_rate = 5e-3,
        report_to = "none",
        save_strategy = "no",
        disable_tqdm = True,
        max_length = 64,
        dataset_num_proc = 1,
    )
    sft = SFTTrainer(
        model = model,
        processing_class = tok,
        args = SFTConfig(output_dir = os.path.join(out, "sft"), max_steps = 2, **common),
        train_dataset = Dataset.from_list(sft_rows),
    )
    sft.train()
    layouts = _param_layouts(model)

    def policy():
        # Cloned: _full returns replicated parameters as views of the live storage.
        return {
            k: _full(p.detach(), p, layouts.get(id(p))).clone() for k, p in model.named_parameters()
        }

    trained = policy()
    kto = KTOTrainer(
        model = model,
        processing_class = tok,
        args = KTOConfig(
            output_dir = os.path.join(out, "kto"),
            max_steps = 1,
            # A one step decaying / warmup schedule steps at learning rate 0.
            lr_scheduler_type = "constant",
            warmup_steps = 0,
            precompute_ref_log_probs = False,
            **common,
        ),
        train_dataset = Dataset.from_list(kto_rows),
    )
    reference = kto.ref_model
    while hasattr(reference, "_orig_mod"):
        reference = reference._orig_mod
    reference = dict(reference.named_parameters())
    layouts = _param_layouts(model)
    current = policy()
    disk = dict(
        getattr(transformers, name + "ForCausalLM")
        .from_pretrained(fixture, dtype = torch.float32)
        .named_parameters()
    )
    result = dict(
        sharded = sum(isinstance(p, DTensor) for p in model.parameters()),
        params = len(reference),
        same_keys = sorted(reference) == sorted(current),
        sft_moved = sum(not torch.equal(v, disk[k]) for k, v in trained.items() if k in disk),
        policy_kept = sum(torch.equal(v, trained[k]) for k, v in current.items()),
        ref_diff = sum(
            not torch.equal(reference[k], v) for k, v in current.items() if k in reference
        ),
    )
    ref_before = {k: v.detach().clone() for k, v in reference.items()}
    kto.train()
    layouts = _param_layouts(model)
    result.update(
        kto_moved = sum(not torch.equal(v, current[k]) for k, v in policy().items()),
        ref_kept = sum(torch.equal(v, ref_before[k]) for k, v in reference.items()),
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
