# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GPU: full fine-tuning GRPO with beta > 0 and UNSLOTH_OFFLOAD_REF_MODEL=1 keeps the reference in pinned host
memory, scores it from a GPU copy, and the reference log-probs are bit-identical to a resident reference."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or getattr(torch.cuda, "_unsloth_consolidated_spoof", False):
    pytest.skip(
        "needs a real CUDA GPU: the offload copies weights host to device", allow_module_level = True
    )
pytest.importorskip("trl")

MODEL = os.environ.get(
    "UNSLOTH_TEST_REF_OFFLOAD_MODEL", "trl-internal-testing/tiny-Qwen3ForCausalLM"
)

SCRIPT = textwrap.dedent(
    """
    import inspect, json, sys
    import unsloth
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    model_name, out = sys.argv[1], sys.argv[2]
    model, tok = FastLanguageModel.from_pretrained(
        model_name, max_seq_length = 256, load_in_4bit = False, full_finetuning = True
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    allowed = set(inspect.signature(GRPOConfig).parameters)
    bf16 = torch.cuda.is_bf16_supported()
    kwargs = dict(
        output_dir = out, per_device_train_batch_size = 4, max_steps = 2, learning_rate = 1e-5,
        logging_steps = 1, report_to = "none", save_strategy = "no", seed = 3407, bf16 = bf16,
        fp16 = not bf16, beta = 0.04, num_generations = 4, max_completion_length = 16, max_prompt_length = 64,
    )
    args = GRPOConfig(**{k: v for k, v in kwargs.items() if k in allowed})
    rows = [{"prompt": f"Question {i}: what is {i} plus {i}?"} for i in range(8)]

    def reward(completions, **kwargs):
        return [len(c) / 100.0 + 1e-3 * i for i, c in enumerate(completions)]

    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = args,
                          train_dataset = Dataset.from_list(rows), processing_class = tok)
    ref = trainer.ref_model
    devices_after_init = sorted({str(p.device) for p in ref.parameters()})
    pinned = all(p.data.is_pinned() for p in ref.parameters())
    cls = type(trainer)
    scoring = cls._get_per_token_logps_and_entropies
    calls = []

    def spy(self, m, *a, **k):
        result = scoring(self, m, *a, **k)
        if m is self.ref_model:
            keep = lambda x: x.detach().clone() if isinstance(x, torch.Tensor) else x
            calls.append(([keep(x) for x in a], {n: keep(v) for n, v in k.items()}, result[0].detach().clone()))
        return result

    cls._get_per_token_logps_and_entropies = spy
    trainer.train()
    import unsloth.models.ref_offload as ro
    devices_after_train = sorted({str(p.device) for p in ref.parameters()})
    ro_state = getattr(ref, "_unsloth_ref_offload_state", None)
    ro_state.load()  # resident from here on: the wrapper passes straight through
    with torch.no_grad():
        equal = [bool(torch.equal(scoring(trainer, ref, *a, **k)[0], logps)) for a, k, logps in calls]
    print("RESULT " + json.dumps({
        "unsloth_file": unsloth.__file__, "devices_after_init": devices_after_init, "pinned": pinned,
        "devices_after_train": devices_after_train, "engaged": ro.ENGAGED_COUNT, "ref_calls": len(calls),
        "equal": equal,
    }))
    """
)


def test_grpo_full_finetune_reference_offload(tmp_path):
    env = dict(os.environ)
    env["UNSLOTH_OFFLOAD_REF_MODEL"] = "1"
    env.setdefault("UNSLOTH_COMPILE_LOCATION", str(tmp_path / "cc"))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (REPO, env.get("PYTHONPATH")) if p)
    script = tmp_path / "run.py"
    script.write_text(SCRIPT, encoding = "utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), MODEL, str(tmp_path / "out")],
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
    assert out["devices_after_init"] == ["cpu"] and out["pinned"], out
    assert out["devices_after_train"] == ["cpu"], out
    # One engaged call per generation batch; the scoring method recurses per chunk with the copy resident.
    assert out["engaged"] >= 2 and out["ref_calls"] >= out["engaged"], out
    assert all(out["equal"]), out
