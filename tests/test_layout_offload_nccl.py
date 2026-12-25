# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers under every two-card layout trains what the same layout trains without it (losses and the saved
adapter), with the losses of one card. Two GPUs over NCCL; the script is a plain Unsloth script, the layout comes from
UNSLOTH_PARALLEL alone."""

import functools
import json
import os
import subprocess
import sys
import tempfile

import pytest
import torch

# The ranks run this file as a script, where no conftest puts tests/_shared on sys.path.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from real_accelerator import has_real_cuda  # noqa: E402

LAYOUTS = {
    "dp": "dp=2",
    "cp": "cp=2",
    "tp": "tp=2",
    "pp": "pp=2",
    "ep": "ep=2",
    "fsdp2": "dp=2,fsdp=1",
}
LAYERS, SWAPPED, STEPS = 8, 6, 3  # more swapped layers than GPU slots, so that they really stream


def _model(path):
    """A small random mixture-of-experts checkpoint and a word tokenizer."""
    import tokenizers
    import transformers

    torch.manual_seed(460)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 512, hidden_size = 64, intermediate_size = 128, num_hidden_layers = LAYERS,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, moe_intermediate_size = 32,
        num_experts = 4, num_experts_per_tok = 2, max_position_embeddings = 512, tie_word_embeddings = False,
        bos_token_id = 3, eos_token_id = 2, pad_token_id = 1,
    )  # fmt: skip
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(path)
    special = ["<unk>", "<pad>", "<eos>", "<bos>"]
    vocab = {w: i for i, w in enumerate(special)} | {f"t{i}": i for i in range(4, 512)}
    words = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    words.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    words.add_special_tokens(special)
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = words, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>",
        bos_token = "<bos>",
    ).save_pretrained(path)  # fmt: skip


def _train(path, out, offload, accumulate):
    from unsloth import FastLanguageModel  # isort: skip

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        path, max_seq_length = 128, dtype = torch.float32, load_in_4bit = False
    )
    model = FastLanguageModel.get_peft_model(
        model, r = 8, lora_alpha = 16, random_state = 3407, offload_layers = offload,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )  # fmt: skip
    rows = [
        " ".join(f"t{4 + (i * 37 + j * (i % 7 + 3)) % 500}" for j in range(20 + i))
        for i in range(32)
    ]
    trainer = SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = Dataset.from_dict({"text": rows}),
        args = SFTConfig(
            per_device_train_batch_size = 2, gradient_accumulation_steps = accumulate, max_steps = STEPS,
            learning_rate = 2e-3, adam_epsilon = 1e-5, logging_steps = 1, optim = "adamw_torch", max_length = 128,
            weight_decay = 0.0, report_to = "none", save_strategy = "no", fp16 = False, bf16 = False, output_dir = out,
            router_aux_loss_coef = 0.0,
        ),
    )  # fmt: skip
    swaps = {
        id(s): s for m in trainer.model.modules() if (s := m.__dict__.get("_unsloth_block_swap"))
    }
    trainer.train()
    trainer.save_model(out)
    units = getattr(trainer.model, "_unsloth_fsdp2_cpu_offload_units", None)
    generated = None
    if os.environ.get("UNSLOTH_PARALLEL") == "tp=2" or "UNSLOTH_PARALLEL" not in os.environ:
        # Whole weights are gathered for this: the swapped shards come back first, and go out again for training.
        FastLanguageModel.for_inference(model)
        ids = torch.arange(10, 22, device = "cuda").view(1, -1)
        generated = model.generate(input_ids = ids, max_new_tokens = 8, do_sample = False)[0].tolist()
        FastLanguageModel.for_training(model)
        swaps = {
            id(s): s
            for m in trainer.model.modules()
            if (s := m.__dict__.get("_unsloth_block_swap"))
        }
    copies = sum((s.stats(reset = False) or {}).get("copies", 0) for s in swaps.values())
    result = dict(
        loss = [x["loss"] for x in trainer.state.log_history if "loss" in x],
        swapped = sorted(i for s in swaps.values() for i in s.indices) if swaps else units,
        copies = copies,
        generated = generated,
    )
    with open(f"{out}.{os.environ.get('RANK', '0')}.json", "w") as f:
        json.dump(result, f)


def _launch(
    path,
    out,
    offload,
    accumulate,
    layout = None,
):
    from _rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_PARALLEL")}
    env.update(
        UNSLOTH_COMPILE_LOCATION = out + "_cache", UNSLOTH_DISABLE_STATISTICS = "1", HF_HUB_OFFLINE = "1"
    )
    world = 1 if layout is None else 2
    if world == 2:
        env.update(WORLD_SIZE = "2", LOCAL_WORLD_SIZE = "2", MASTER_ADDR = "127.0.0.1",
                   MASTER_PORT = str(free_port()), UNSLOTH_PARALLEL = layout)  # fmt: skip
        if layout.startswith("cp"):
            env["UNSLOTH_BLOCK_COMPILE"] = (
                "0"  # context parallel refuses compiled mixture-of-experts blocks
            )
    command = [sys.executable, os.path.abspath(__file__), path, out, str(offload), str(accumulate)]
    ranks = [
        subprocess.Popen(
            command,
            env = env if world == 1 else dict(env, RANK = str(r), LOCAL_RANK = str(r)),
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
        )
        for r in range(world)
    ]
    try:
        logs = [p.communicate(timeout = 420)[0] for p in ranks]
    finally:
        for p in ranks:
            p.kill()
    assert not any(p.returncode for p in ranks), "\n".join(log[-3000:] for log in logs)
    from safetensors.torch import load_file

    results = [json.load(open(f"{out}.{r}.json")) for r in range(world)]
    return results, load_file(os.path.join(out, "adapter_model.safetensors"))


@functools.lru_cache(maxsize = None)
def _workdir():
    path = tempfile.mkdtemp(prefix = "layout_offload_")
    _model(os.path.join(path, "model"))
    return path


@functools.lru_cache(maxsize = None)
def _one_card(accumulate):
    path = _workdir()
    return _launch(
        os.path.join(path, "model"), os.path.join(path, f"one{accumulate}"), 0, accumulate
    )


@pytest.mark.skipif(
    not has_real_cuda()
    or torch.cuda.device_count() < 2
    or not torch.distributed.is_nccl_available(),
    reason = "needs two CUDA GPUs with NCCL",
)
@pytest.mark.parametrize("axis", list(LAYOUTS))
def test_offload_layers_matches_one_card(axis):
    # Data parallel ranks (ep's too) read two micro-batches, which one card accumulates.
    [want], _ = _one_card(2 if axis in ("dp", "ep", "fsdp2") else 1)
    path = _workdir()
    (plain, weights), (results, got) = (
        _launch(os.path.join(path, "model"), os.path.join(path, f"{axis}{n}"), n, 1, LAYOUTS[axis])
        for n in (0, SWAPPED)
    )
    for r in results:
        assert r["loss"] == pytest.approx(plain[0]["loss"], abs = 1e-5), (r["loss"], plain[0]["loss"])
        # The Trainer runs these cards in bf16, so another split of the matrices rounds differently.
        assert r["loss"] == pytest.approx(want["loss"], abs = 5e-3), (r["loss"], want["loss"])
    if axis == "pp":
        # The stages together swap what one process would.
        import unsloth  # noqa: F401  (first)
        from unsloth_zoo.block_swap import swap_indices

        together = sorted(i for r in results for i in r["swapped"])
        assert together == sorted(swap_indices(LAYERS, SWAPPED, "spread"))
    else:
        assert all(len(r["swapped"]) == SWAPPED and r["copies"] > 0 for r in results), results
    if axis == "tp":
        assert all(r["generated"] == plain[0]["generated"] for r in results)
    assert set(got) == set(weights)
    for name, w in weights.items():
        assert got[name].shape == w.shape
        # q_proj / k_proj gradients are rounding noise here (1e-9), and Adam scales noise up to whole steps.
        assert float((got[name] - w).norm()) <= 1e-2 * float(w.norm()) + 1e-6, name


if __name__ == "__main__":
    _train(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
