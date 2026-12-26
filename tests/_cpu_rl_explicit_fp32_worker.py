# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys

out, root = sys.argv[1], sys.argv[2]
os.environ["UNSLOTH_TP_SIZE"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["UNSLOTH_FORCE_CPU"] = "1"
sys.path.insert(0, root)

import unsloth  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer  # noqa: E402

assert not torch.cuda.is_available()
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
rank = int(os.environ["RANK"])
torch.set_num_threads(1)
dist.init_process_group("gloo")
V = 128
fixture = os.path.join(out, "tiny")
if rank == 0:
    torch.manual_seed(0)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size = V,
            hidden_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 16,
            intermediate_size = 128,
            max_position_embeddings = 64,
            bos_token_id = 1,
            eos_token_id = 2,
            pad_token_id = 0,
            tie_word_embeddings = False,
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

marks = {}
for label, args, kwargs in (
    ("positional", (fixture, 64, torch.float32), {}),
    ("keyword", (fixture,), {"max_seq_length": 64, "dtype": torch.float32}),
    ("torch_dtype", (fixture,), {"max_seq_length": 64, "torch_dtype": torch.float32}),
    ("string", (fixture,), {"max_seq_length": 64, "dtype": "float32"}),
    ("auto", (fixture,), {"max_seq_length": 64}),
    ("bfloat16", (fixture,), {"max_seq_length": 64, "dtype": torch.bfloat16}),
):
    model, tok = FastLanguageModel.from_pretrained(*args, load_in_4bit = False, **kwargs)
    marks[label] = getattr(model, "_unsloth_user_float32", None)
    del model

result = {"device_type": unsloth.DEVICE_TYPE, "marks": marks}
data = Dataset.from_list([{"prompt": f"w{10 + k} w{20 + k}"} for k in range(4)])
for name, (Config, Trainer) in (
    ("grpo", (GRPOConfig, GRPOTrainer)),
    ("rloo", (RLOOConfig, RLOOTrainer)),
):
    model, tok = FastLanguageModel.from_pretrained(
        fixture, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "v_proj"],
        use_gradient_checkpointing = False,
        random_state = 0,
    )
    kw = dict(
        output_dir = os.path.join(out, name),
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        use_vllm = False,
        beta = 0.0,
        num_generations = 2,
        max_completion_length = 4,
        per_device_train_batch_size = 2,
        max_steps = 1,
        report_to = "none",
        save_strategy = "no",
        disable_tqdm = True,
    )
    if "max_prompt_length" in Config.__dataclass_fields__:
        kw["max_prompt_length"] = 16
    trainer = Trainer(
        model = model,
        reward_funcs = lambda completions, **k: [0.0] * len(completions),
        processing_class = tok,
        args = Config(**kw),
        train_dataset = data,
    )
    result[name] = dict(
        tensor_parallel = bool(getattr(trainer, "_unsloth_tensor_parallel", False)),
        fp16 = bool(trainer.args.fp16),
        bf16 = bool(trainer.args.bf16),
        mixed_precision = str(trainer.accelerator.mixed_precision),
        scaler = type(trainer.accelerator.scaler).__name__,
    )
    del trainer, model
with open(os.path.join(out, f"result_{rank}.json"), "w", encoding = "utf-8") as f:
    json.dump(result, f)
dist.destroy_process_group()
