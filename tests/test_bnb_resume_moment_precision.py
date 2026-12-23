# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Resuming a bitsandbytes checkpoint under a different moment precision (8-bit <-> 32-bit, or a
different min_8bit_size) must give the moments this run asked for. bitsandbytes only initialises empty
slots and picks the update from the restored dtype, so without conversion the old precision silently
continues. Real flow: FastLanguageModel + LoRA + SFTTrainer on CPU, save at step 2, resume."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
sys.path.insert(0, sys.argv[2])
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2])), unsloth.__file__
from unsloth import FastLanguageModel
import torch, transformers as t, tokenizers
import bitsandbytes as bnb
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

work = sys.argv[1]
fixture = os.path.join(work, "fixture")
torch.manual_seed(0)
t.Qwen3ForCausalLM(t.Qwen3Config(
    vocab_size = 512, hidden_size = 128, num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2,
    head_dim = 32, intermediate_size = 256, max_position_embeddings = 128, bos_token_id = 1, eos_token_id = 2,
    pad_token_id = 0, tie_word_embeddings = False, use_cache = False,
)).save_pretrained(fixture)
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 512)}}
backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
t.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                          unk_token = "<unk>").save_pretrained(fixture)
rows = Dataset.from_list([{"text": f"w{13+i} w31 w122 w{37+i} w57 w{88+i} w98 w{201+i} </s>"} for i in range(16)])

# b = 8-bit (cutoff 4096), s = 32-bit, h = 8-bit with min_8bit_size 8192.
algorithm = sys.argv[4]
def run(name, dst, resume = None):
    model, tok = FastLanguageModel.from_pretrained(model_name = fixture, max_seq_length = 64, dtype = torch.float32,
                                                   load_in_4bit = False)
    # q_proj LoRA A / B hold 8192 elements, v_proj B 4096: the 8192 cutoff moves only v_proj B to 32-bit.
    model = FastLanguageModel.get_peft_model(model, r = 64, lora_alpha = 64, target_modules = ["q_proj", "v_proj"],
                                             use_gradient_checkpointing = False, random_state = 3407)
    extra = {}
    if algorithm != "AdamW" or dst in ("s", "h"):
        kw = dict(lr = 3e-4)
        if algorithm == "AdamW":
            kw["eps"] = 1e-8
        if dst == "h":
            kw["min_8bit_size"] = 8192
        cls = getattr(bnb.optim, algorithm + ("32bit" if dst == "s" else "8bit"))
        if algorithm == "AdEMAMix" and dst == "s":
            # bitsandbytes 0.50 AdEMAMix32bit is an Optimizer2State without AdEMAMix's (2, *shape) state: as Trainer's
            # optim="ademamix", build the 32-bit one through AdEMAMix.
            cls, kw["optim_bits"] = bnb.optim.AdEMAMix, 32
        extra["optimizer_cls_and_kwargs"] = (cls, kw)
    args = SFTConfig(output_dir = os.path.join(work, name), use_cpu = True, per_device_train_batch_size = 2,
                     max_steps = 4 if resume else 2, max_length = 64, learning_rate = 3e-4, optim = "adamw_8bit",
                     lr_scheduler_type = "linear", warmup_steps = 0, save_strategy = "no" if resume else "steps",
                     save_steps = 2, logging_steps = 1, report_to = "none", seed = 3407, disable_tqdm = True,
                     bf16 = False, fp16 = False)
    seen = {}
    names = {}

    def layout(tag):
        opt = trainer.optimizer
        while hasattr(opt, "optimizer"):
            opt = opt.optimizer
        if algorithm != "AdamW":
            assert isinstance(opt, cls)
        bad, total, kinds = 0, 0, {}
        for gi, group in enumerate(opt.param_groups):
            for pi, p in enumerate(group["params"]):
                st = opt.state.get(p)
                if not st:
                    continue
                cfg = opt.get_config(gi, pi, group)
                want = 8 if cfg["optim_bits"] == 8 and p.numel() >= cfg["min_8bit_size"] else 32
                got = 8 if st["state1"].dtype == torch.uint8 else 32
                total += 1
                bad += want != got
                kinds[names[id(p)]] = got
        seen[tag] = dict(bad = bad, total = total, kinds = kinds)

    def moments_match_checkpoint():
        # Loaded moments against an independent decode of the checkpoint (bitsandbytes' own blockwise codec).
        import bitsandbytes.functional as F
        saved = torch.load(os.path.join(resume, "optimizer.pt"), map_location = "cpu", weights_only = False)["state"]
        opt = trainer.optimizer
        while hasattr(opt, "optimizer"):
            opt = opt.optimizer
        params = [p for group in opt.param_groups for p in group["params"]]
        worst = 0.0
        for index, raw in saved.items():
            live = opt.state[params[index]]
            for i in (("1",) if algorithm == "Lion" else ("1", "2")):
                def dense(entry):
                    entry = entry.get("__bnb_optimizer_quant_state__", entry)  # bitsandbytes' FSDP-safe wrapping
                    v = entry["state" + i]
                    if v.dtype != torch.uint8:
                        return v.float()
                    if algorithm == "AdEMAMix" and i == "1":
                        # Two independently scaled EMAs. Each LoRA matrix here is block aligned.
                        scales = entry["absmax1"].repeat_interleave(256, dim = 1)
                        return entry["qmap1"][v.long()] * scales.reshape_as(v)
                    return F.dequantize_blockwise(v, absmax = entry["absmax" + i], code = entry["qmap" + i],
                                                  blocksize = 256).float()
                want, got = dense(raw).cpu(), dense(live).cpu()
                worst = max(worst, ((got - want).abs().max() / want.abs().max().clamp_min(1e-30)).item())
        seen["moment_rel_err"] = worst

    class Watch(t.TrainerCallback):
        def on_train_begin(self, *a, **k):
            if resume:
                layout("loaded")
                moments_match_checkpoint()
        def on_step_end(self, args, state, *a, **k):
            layout(f"step{state.global_step}")

    trainer = SFTTrainer(model = model, args = args, train_dataset = rows, processing_class = tok,
                         callbacks = [Watch()], **extra)
    names.update({id(p): n for n, p in model.named_parameters() if p.requires_grad})
    trainer.train(resume_from_checkpoint = resume)
    return seen

results = {}
for src in ("b", "s"):
    results["0" + src] = run("src_" + src, src)
for spec in sys.argv[3].split(","):
    src, dst = spec
    results[spec] = run("dst_" + spec, dst, resume = os.path.join(work, "src_" + src, "checkpoint-2"))
json.dump(results, open(os.path.join(work, "results.json"), "w"))
print("PROBE_DONE")
"""

_SPECS = ("bs", "sb", "bh", "bb", "ss")


@pytest.fixture(scope = "module", params = ["AdamW", "Lion", "AdEMAMix", "LAMB"])
def results(tmp_path_factory, request):
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("trl")
    work = tmp_path_factory.mktemp("bnb_precision_resume")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(work / "compiled"),
        WANDB_DISABLED = "true",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(work), str(_ROOT), ",".join(_SPECS), request.param],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    assert proc.returncode == 0 and "PROBE_DONE" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    return json.loads((work / "results.json").read_text())


@pytest.mark.parametrize("spec", ["bs", "sb", "bh"])
def test_resume_takes_requested_precision(results, spec):
    for tag in ("loaded", "step3", "step4"):
        got = results[spec][tag]
        assert got["total"] == 4 and got["bad"] == 0, (spec, tag, got)
    kinds = results[spec]["step4"]["kinds"]
    if spec == "bh":
        # Only the 4096-element v_proj B falls under the raised cutoff.
        assert sorted(n for n, k in kinds.items() if k == 32) == [
            n for n in kinds if "v_proj.lora_B" in n
        ]
    else:
        assert set(kinds.values()) == {32 if spec == "bs" else 8}
    # 8 -> 32 decodes exactly; 32 -> 8 stays within 8-bit blockwise error of the saved moments.
    assert results[spec]["moment_rel_err"] < (1e-6 if spec == "bs" else 0.05), results[spec][
        "moment_rel_err"
    ]


@pytest.mark.parametrize("spec", ["bb", "ss"])
def test_same_precision_resume_unchanged(results, spec):
    assert results["0" + spec[0]]["step2"]["bad"] == 0
    for tag in ("loaded", "step4"):
        assert results[spec][tag]["bad"] == 0 and results[spec][tag]["total"] == 4
    assert results[spec]["moment_rel_err"] == 0.0  # untouched
