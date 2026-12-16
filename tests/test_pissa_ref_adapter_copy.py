# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's DPO "ref" adapter (``model.add_adapter("ref", default_config)`` then a weight copy) must not re-run a
PiSSA init on the base weights: the base the "default" adapter was built against has to stay as it was, so its
saved adapter reloads to the same model, and the "ref" copy equals the initial model."""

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
import torch, transformers as t, tokenizers, trl
from datasets import Dataset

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
rows = Dataset.from_list([{"prompt": f"w{13+i} w31", "chosen": f" w{40+i} w57 </s>", "rejected": f" w{90+i} w8 </s>"}
                          for i in range(8)])

kw = dict(model_name = fixture, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False)
model, tok = FastLanguageModel.from_pretrained(**kw)
model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                         init_lora_weights = "pissa_niter_4", use_gradient_checkpointing = False,
                                         random_state = 3407)
bases = {n: p.detach().clone() for n, p in model.named_parameters() if n.endswith("base_layer.weight")}
args = trl.DPOConfig(output_dir = os.path.join(work, "out"), use_cpu = True, per_device_train_batch_size = 2,
                     max_steps = 1, learning_rate = 1e-3, max_length = 64, save_strategy = "no", report_to = "none",
                     bf16 = False, fp16 = False, disable_tqdm = True)
trainer = trl.DPOTrainer(model = model, ref_model = None, args = args, train_dataset = rows, processing_class = tok)
out = {"adapters": sorted(model.peft_config)}
now = dict(model.named_parameters())
out["base_moved"] = max((now[n].detach() - b).abs().max().item() for n, b in bases.items())
ids = torch.tensor([[13, 31, 40, 57, 2]])
model.eval()
with torch.no_grad():
    ref = model(input_ids = ids).logits.float()
model.save_pretrained(os.path.join(work, "adapter"))
reloaded, _ = FastLanguageModel.from_pretrained(**{**kw, "model_name": os.path.join(work, "adapter")})
reloaded.eval()
with torch.no_grad():
    new = reloaded(input_ids = ids).logits.float()
out["reload_maxdiff"] = (ref - new).abs().max().item()
out["scale"] = ref.abs().max().item()
json.dump(out, open(os.path.join(work, "results.json"), "w"))
print("PROBE_DONE")
"""


def test_dpo_ref_adapter_keeps_pissa_residual_base(tmp_path):
    pytest.importorskip("trl")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        WANDB_DISABLED = "true",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    assert proc.returncode == 0 and "PROBE_DONE" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    out = json.loads((tmp_path / "results.json").read_text())
    if "ref" not in out["adapters"]:
        pytest.skip(
            reason = f"this TRL keeps no 'ref' adapter (reference = adapters disabled): {out['adapters']}"
        )
    # Exact: nothing may write the base the "default" PiSSA adapter was built against.
    assert out["base_moved"] == 0.0, out
    assert out["reload_maxdiff"] <= 1e-4 * max(out["scale"], 1.0), out
