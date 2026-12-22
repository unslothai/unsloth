# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
# float32 compute over bfloat16-stored projections even on CPUs with native bfloat16 (AMX / AVX512-BF16).
os.environ.setdefault("UNSLOTH_CPU_FROZEN_BF16", "training")

import torch  # noqa: E402

import unsloth  # noqa: E402,F401
from unsloth import FastLanguageModel  # noqa: E402

MODEL = os.environ.get("CFL_MODEL", "trl-internal-testing/tiny-LlamaForCausalLM-3.2")


def main():
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    rank = int(os.environ.get("RANK", "0"))
    res = {"rank": rank, "world": int(os.environ.get("WORLD_SIZE", "1")), "ce": [], "losses": []}
    res["unsloth_file"] = os.path.realpath(unsloth.__file__)
    model, tok = FastLanguageModel.from_pretrained(
        MODEL, max_seq_length = 128, load_in_4bit = False, dtype = torch.float32
    )
    res["bf16_stored"] = sum(type(m).__name__ == "Bf16StoredLinear" for m in model.modules())
    res["config_dtype"] = str(
        getattr(model.config, "torch_dtype", None) or getattr(model.config, "dtype", None)
    )
    res["param_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    model = FastLanguageModel.get_peft_model(
        model,
        r = 8,
        lora_alpha = 16,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing = True,
        random_state = 0,
    )
    try:
        from unsloth_zoo.cpu import ops

        original = ops.chunked_linear_cross_entropy

        def spy(hidden, weight, *args, **kwargs):
            res["ce"].append([str(hidden.dtype), str(weight.dtype)])
            return original(hidden, weight, *args, **kwargs)

        ops.chunked_linear_cross_entropy = spy
    except Exception as e:  # noqa: BLE001
        res["spy_error"] = repr(e)
    rows = [
        {"text": f"Row {i}: the quick brown fox jumps over the lazy dog {i} times."}
        for i in range(16)
    ]
    kwargs = {}
    if os.environ.get("CFL_BF16", "unset") != "unset":
        kwargs["bf16"] = os.environ["CFL_BF16"] == "1"
    args = SFTConfig(
        output_dir = os.environ["CFL_OUT"] + ".dir",
        max_steps = 2,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        learning_rate = 1e-3,
        logging_steps = 1,
        report_to = [],
        save_strategy = "no",
        use_cpu = True,
        seed = 0,
        dataset_text_field = "text",
        max_length = 64,
        dataloader_num_workers = 0,
        **kwargs,
    )
    res["args_bf16"] = args.bf16
    trainer = SFTTrainer(
        model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), args = args
    )
    try:
        from torch.distributed.fsdp import FSDPModule

        policies = set()
        for m in trainer.model.modules():
            if isinstance(m, FSDPModule):
                state = m._get_fsdp_state()
                group = getattr(state, "_fsdp_param_group", None)
                mp = getattr(group, "mp_policy", None) or getattr(state, "_mp_policy", None)
                policies.add(str(getattr(mp, "param_dtype", None)))
        res["fsdp_param_dtypes"] = sorted(policies)
    except Exception as e:  # noqa: BLE001
        res["fsdp_probe_error"] = repr(e)
    try:
        trainer.train()
        res["status"] = "PASS"
    except Exception as e:  # noqa: BLE001
        res["status"] = "FAIL"
        res["error"] = f"{type(e).__name__}: {e}"
        res["tb"] = traceback.format_exc()[-2500:]
    res["losses"] = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    if rank == 0:
        with open(os.environ["CFL_OUT"], "w", encoding = "utf-8") as f:
            json.dump(res, f, indent = 1)
    print("CFL_RESULT " + json.dumps({k: v for k, v in res.items() if k != "tb"}), flush = True)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
