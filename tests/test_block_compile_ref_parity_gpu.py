# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""GPU: a fresh LoRA adapter is its own reference, so with learning_rate 0 every DPO step scores log 2 and
every GRPO step a KL of exactly 0.

The reference forward (and the first pass of a checkpointed layer) runs the compiled decoder block without
grad. Inductor's inference graph fused the first residual add into the second one and kept it in fp32,
while the grad graph rounds it to bf16 like eager, so the reference scored different logps from the
policy: Qwen3-0.6B DPO 0.6954 instead of 0.6931 at step 1 without checkpointing and from step 2 with it
(layers whose activations fit stop checkpointing), GRPO KL 1e-3 at step 1."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or getattr(torch.cuda, "_unsloth_consolidated_spoof", False):
    pytest.skip("needs a real CUDA GPU", allow_module_level = True)
trl = pytest.importorskip("trl")

MODEL = os.environ.get(
    "UNSLOTH_TEST_REF_PARITY_MODEL", "trl-internal-testing/tiny-Qwen3ForCausalLM"
)

SCRIPT = textwrap.dedent(
    """
    import inspect, json, sys
    import unsloth
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset

    kind, model_name, out, gc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    model, tok = FastLanguageModel.from_pretrained(model_name, max_seq_length = 256, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(
        model, r = 8, lora_alpha = 8, lora_dropout = 0,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth" if gc == "unsloth" else False, random_state = 3407,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def config(cls, **kwargs):
        allowed = set(inspect.signature(cls).parameters)
        return cls(**{k: v for k, v in kwargs.items() if k in allowed})

    bf16 = torch.cuda.is_bf16_supported()
    common = dict(
        output_dir = out, per_device_train_batch_size = 4, max_steps = 3, learning_rate = 0.0,
        logging_steps = 1, report_to = "none", save_strategy = "no", seed = 3407, bf16 = bf16, fp16 = not bf16,
    )
    if kind == "dpo":
        from trl import DPOConfig, DPOTrainer
        rows = [
            {"prompt": f"Question {i}: what is {i} plus {i}?\\n", "chosen": f"It is {2 * i}, since {i} + {i} = {2 * i}.",
             "rejected": f"It is {2 * i + 1}."}
            for i in range(12)
        ]
        args = config(DPOConfig, beta = 0.1, max_length = 128, remove_unused_columns = False, **common)
        trainer = DPOTrainer(model = model, ref_model = None, args = args, train_dataset = Dataset.from_list(rows),
                             processing_class = tok)
    else:
        from trl import GRPOConfig, GRPOTrainer
        rows = [{"prompt": f"Question {i}: what is {i} plus {i}?"} for i in range(12)]

        def reward(completions, **kwargs):
            return [len(c) / 100.0 + 1e-3 * i for i, c in enumerate(completions)]

        args = config(GRPOConfig, beta = 0.04, num_generations = 4, max_completion_length = 16,
                      max_prompt_length = 64, **common)
        trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = args,
                              train_dataset = Dataset.from_list(rows), processing_class = tok)
    trainer.train()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    # Compiled-block engagement: _unsloth_block_checked gets bit 1 after a successful compiled no-grad
    # call and bit 2 / 4 after a grad one; a demoted layer is mode 0 (stock forward).
    layers = [m for m in model.modules() if "_unsloth_block_mode" in m.__dict__]
    blocks = {
        "installed": any(m.__dict__.get("_unsloth_block_compile_installed", False) for m in model.modules()),
        "layers": len(layers),
        "modes": [m.__dict__["_unsloth_block_mode"] for m in layers],
        "checked": [m.__dict__.get("_unsloth_block_checked", 0) for m in layers],
    }
    print("RESULT " + json.dumps({"loss": [h["loss"] for h in logs], "kl": [h.get("kl") for h in logs],
                                  "unsloth_file": unsloth.__file__, "blocks": blocks}))
    """
)


def _run(tmp_path, kind, gc):
    env = dict(os.environ)
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS",
    ):
        env.pop(key, None)
    env.setdefault("UNSLOTH_COMPILE_LOCATION", str(tmp_path / "cc"))
    # The child runs a script from tmp_path: pin it to this checkout, not whatever unsloth is installed.
    env["PYTHONPATH"] = os.pathsep.join(p for p in (REPO, env.get("PYTHONPATH")) if p)
    script = tmp_path / "run.py"
    script.write_text(SCRIPT, encoding = "utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), kind, MODEL, str(tmp_path / "out"), gc],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1200,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-4000:] + proc.stderr[-4000:]
    out = json.loads(lines[-1][len("RESULT ") :])
    origin = os.path.realpath(out["unsloth_file"])
    assert origin == os.path.realpath(os.path.join(REPO, "unsloth", "__init__.py")), (origin, REPO)
    # Correct numbers from an eager (stock) forward would pass the checks below without testing the
    # compiled block: every decoder block must have run compiled both without and with grad.
    blocks = out["blocks"]
    assert blocks["installed"] and blocks["layers"] > 0, blocks
    assert all(mode != 0 for mode in blocks["modes"]), blocks
    assert all(c & 1 and c & 6 for c in blocks["checked"]), blocks
    return out


@pytest.mark.parametrize("gc", ["unsloth", "off"])
def test_dpo_fresh_adapter_scores_log2_every_step(tmp_path, gc):
    out = _run(tmp_path, "dpo", gc)
    assert len(out["loss"]) == 3, out
    # Trainer logs the loss rounded to 4 decimals: log 2 shows as 0.6931 (the defect showed 0.6932+).
    for step, loss in enumerate(out["loss"], 1):
        assert abs(loss - math.log(2)) < 5e-5, (step, loss, out)


@pytest.mark.parametrize("gc", ["unsloth", "off"])
def test_grpo_fresh_adapter_kl_is_zero_every_step(tmp_path, gc):
    out = _run(tmp_path, "grpo", gc)
    assert len(out["kl"]) == 3 and all(kl is not None for kl in out["kl"]), out
    for step, kl in enumerate(out["kl"], 1):
        assert kl == 0.0, (step, kl, out)
