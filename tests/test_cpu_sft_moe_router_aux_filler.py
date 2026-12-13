# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: packed SFT batches on a MoE model carry filler (right padding of BFD rows, or the
pad_to_multiple_of tail of a padding-free row) and no attention_mask. The filler must not enter the router
load-balancing loss: the aux loss equals the loss over the real tokens only and filler router logits get no
gradient. A batch without filler is unchanged. Fresh interpreter since the backend is chosen at import."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_CODE = r"""
import json, sys, torch, tokenizers, transformers
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
from unsloth import FastLanguageModel
from datasets import Dataset
from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func
from trl import SFTConfig, SFTTrainer

root, V, PAD, E, K = sys.argv[1], 128, 1, 8, 2
torch.manual_seed(0)
Qwen3MoeForCausalLM(Qwen3MoeConfig(
    vocab_size = V, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 16,
    num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
    num_experts = E, num_experts_per_tok = K, decoder_sparse_step = 1, mlp_only_layers = [],
    output_router_logits = True, router_aux_loss_coef = 0.01, max_position_embeddings = 512,
    tie_word_embeddings = False, bos_token_id = 3, eos_token_id = 2, pad_token_id = PAD,
)).save_pretrained(root)
tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(V)}, unk_token = "t0"))
tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2").save_pretrained(root)
model, tok = FastLanguageModel.from_pretrained(root, max_seq_length = 512, dtype = torch.float32,
    load_in_4bit = False, use_gradient_checkpointing = False, local_files_only = True)
model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0,
    target_modules = ["q_proj", "v_proj"], use_gradient_checkpointing = False)

def run(lengths, **kw):
    g = torch.Generator().manual_seed(1)
    data = Dataset.from_list([dict(input_ids = torch.randint(4, V, (n,), generator = g).tolist()) for n in lengths])
    args = SFTConfig(output_dir = root + "/out", max_length = 128, per_device_train_batch_size = 8, max_steps = 1,
                     report_to = "none", save_strategy = "no", dataset_num_proc = 1, **kw)
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = data, args = args)
    batch = next(iter(trainer.get_train_dataloader()))
    ids = batch["input_ids"]
    has_mask = "attention_mask" in batch
    router_mask = "_unsloth_router_mask" in batch
    model.train()
    out = model(**batch, output_router_logits = True)
    real = ids.flatten() != PAD
    keep = real.nonzero().flatten()
    oracle = load_balancing_loss_func(tuple(r.detach().double().index_select(0, keep) for r in out.router_logits), E, K)
    grads = torch.autograd.grad(out.aux_loss, out.router_logits)
    filler = float(sum(gr[~real].abs().sum() for gr in grads))
    return dict(filler_tokens = int((~real).sum()), attention_mask = has_mask, router_mask = router_mask,
                err = abs(out.aux_loss.item() - oracle.item()), filler_grad = filler)

res = dict(
    bfd = run((100, 70, 40), packing = True),
    aligned = run((100, 60, 40), packing = True, padding_free = True, pad_to_multiple_of = 64),
    nofill = run((128,), packing = True),
)
print("RESULT " + json.dumps(res))
"""


def test_cpu_packed_moe_router_aux_ignores_filler():
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_MOE_AUX_PACKED_MASK")
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        OMP_NUM_THREADS = "2",
        TOKENIZERS_PARALLELISM = "false",
        HF_HUB_OFFLINE = "1",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    with tempfile.TemporaryDirectory() as root:
        out = subprocess.run(
            [sys.executable, "-c", _CODE, root],
            capture_output = True,
            text = True,
            env = env,
            timeout = 900,
            cwd = root,
        )
    line = next((l for l in out.stdout.splitlines() if l.startswith("RESULT ")), None)
    if line is None:
        pytest.fail(f"no RESULT line\nstdout:\n{out.stdout[-3000:]}\nstderr:\n{out.stderr[-5000:]}")
    res = json.loads(line[7:])
    packed = [res[k] for k in ("bfd", "aligned") if not res[k]["attention_mask"]]
    for case in packed:
        # Same keys with and without filler: Accelerate's dispatch_batches concatenates by the first batch's keys.
        assert case["router_mask"], res
        assert case["err"] < 1e-5, res
        assert case["filler_grad"] == 0.0, res
    if not any(case["filler_tokens"] for case in packed):
        pytest.skip(
            reason = "this TRL leaves no filler without an attention_mask in packed CPU batches"
        )
    assert res["nofill"]["filler_tokens"] == 0 and res["nofill"]["err"] < 1e-5, res
    assert res["nofill"]["attention_mask"] or res["nofill"]["router_mask"], res
