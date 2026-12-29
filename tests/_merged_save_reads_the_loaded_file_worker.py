# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A folder with model.safetensors and the shards of another save: the merged model must hold what was loaded."""

import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def test_the_merged_model_holds_the_weights_that_were_loaded(tmp_path):
    from safetensors.torch import load_file
    from unsloth import FastModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, later, out = tmp_path / "base", tmp_path / "later", tmp_path / "out"
    model = AutoModelForCausalLM.from_pretrained(TINY, dtype = torch.bfloat16)
    model.save_pretrained(base, max_shard_size = "200KB")
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(0.5)
    model.save_pretrained(later)
    shutil.copyfile(later / "model.safetensors", base / "model.safetensors")
    AutoTokenizer.from_pretrained(TINY).save_pretrained(base)
    assert (base / "model.safetensors.index.json").is_file()

    model, tokenizer = FastModel.from_pretrained(
        str(base),
        load_in_4bit = False,
        max_seq_length = 128,
        dtype = torch.bfloat16,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
    )
    model = FastModel.get_peft_model(
        model, r = 4, target_modules = ["q_proj"], use_gradient_checkpointing = False
    )
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit")

    want = load_file(base / "model.safetensors")
    got = {k: v for f in out.glob("*.safetensors") for k, v in load_file(f).items()}
    assert set(want) == set(got)
    # The LoRA is untrained, so the merge changes nothing.
    assert [k for k in want if not torch.equal(want[k], got[k])] == []
