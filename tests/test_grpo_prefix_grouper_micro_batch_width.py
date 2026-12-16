# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO micro-batch scoring forces the batch's max_left_pad on every micro-batch, so each part has the
batch's window. The PrefixGrouper forward sized its window from the micro-batch's own left pad, so a
micro-batch without the batch's longest-pad row came back narrower and merging the parts raised a
shape mismatch. Runs the real generated GRPO trainer on CPU in a subprocess (PatchFastRL is global);
only the CUDA / flex capability gate of the PrefixGrouper is stubbed on."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")

REPO = Path(__file__).resolve().parents[1]
SKIP = 77

SCRIPT = textwrap.dedent(
    """
    import os, sys
    import unsloth
    from unsloth import PatchFastRL
    os.environ["UNSLOTH_ALLOW_CPU"] = "0"
    PatchFastRL("GRPO", None)
    os.environ["UNSLOTH_ALLOW_CPU"] = "1"
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    name = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    try:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype = torch.float32)
    except OSError as exc:  # checkpoint not cached and no network
        print("tiny model unavailable:", exc)
        sys.exit(77)
    model = get_peft_model(model, LoraConfig(r = 8, target_modules = ["q_proj", "v_proj"]))
    for m in (model, model.base_model.model):
        m.for_training = lambda *a, **k: (model.train(), model)[1]
        m.for_inference = lambda *a, **k: (model.eval(), model)[1]
    rows, steps, completion = 4, 2, 8
    args = GRPOConfig(
        output_dir = "out", per_device_train_batch_size = rows, num_generations = 4,
        steps_per_generation = steps, gradient_accumulation_steps = steps,
        max_completion_length = completion, max_steps = 1, beta = 0.04, report_to = [],
        use_cpu = True, bf16 = False, fp16 = False, save_strategy = "no", seed = 0,
    )
    trainer = GRPOTrainer(
        model = model, args = args, train_dataset = Dataset.from_dict({"prompt": ["hi"] * 8}),
        reward_funcs = lambda completions, **k: [0.0] * len(completions), processing_class = tok,
    )
    module = sys.modules[type(trainer).__module__]
    if getattr(module, "_pg_enabled_fn", None) is None:
        print("no PrefixGrouper in this build")
        sys.exit(77)
    module._pg_enabled_fn = lambda m = None: True  # the CUDA / flex capability gate
    # Record each PrefixGrouper extraction's width, so a declined or failed PG path cannot pass silently.
    widths = []
    build = module._pg_build_layout
    def counting_build(*a, **k):
        layout = build(*a, **k)
        if layout is not None and not getattr(type(layout), "_counted", False):
            extract = type(layout).extract_logps
            def counting_extract(self, *ea, **ek):
                out = extract(self, *ea, **ek)
                widths.append(int(out.shape[1]))
                return out
            type(layout).extract_logps = counting_extract
            type(layout)._counted = True
        return layout
    module._pg_build_layout = counting_build

    # Two prompts, four completions each; B is 100 tokens shorter, so its rows are left padded by 100.
    # Rows are placed so the micro-batch split TRL's shuffle draws next puts all of A in one part.
    pad, long_a, long_b = tok.pad_token_id, 1200, 1100
    torch.manual_seed(0)
    state = torch.get_rng_state(); order = torch.randperm(rows * steps); torch.set_rng_state(state)
    ids = torch.full((rows * steps, long_a + completion), pad, dtype = torch.long)
    gen = torch.Generator().manual_seed(1)
    prompt_a = torch.randint(10, 1000, (long_a,), generator = gen)
    prompt_b = torch.randint(10, 1000, (long_b,), generator = gen)
    # NARROW_FIRST=1: the unpadded prompt A fills the first micro-batch (merged sized from a narrow part);
    # else the second one (a narrow part written into a wide merge lands its completion in the wrong columns).
    first, second = order[:rows], order[rows:]
    rows_a, rows_b = (first, second) if os.environ["NARROW_FIRST"] == "1" else (second, first)
    for r in rows_a.tolist():
        ids[r, :long_a] = prompt_a
    for r in rows_b.tolist():
        ids[r, long_a - long_b : long_a] = prompt_b
    ids[:, long_a:] = torch.randint(10, 1000, (rows * steps, completion), generator = gen)
    trainer.model.train()
    with torch.no_grad():
        logps = trainer._get_per_token_logps_and_entropies(
            trainer.model, ids, (ids != pad).long(), completion, batch_size = rows
        )[0]
    assert getattr(trainer, "_unsloth_grpo_micro_batch_scored", 0) == 1, "micro-batch scoring did not run"
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    assert not getattr(unwrapped, "_unsloth_prefix_grouper_nograd_disabled", False), "PrefixGrouper failed"
    # The unpadded prompt's micro-batch sizes its own window at 8, the padded one at 8 + 100.
    assert sorted(widths) == [completion, completion + long_a - long_b], widths
    # Rows are left packed, so A's completion is the window's last 8 columns and B's (padded by 100) the first 8.
    width = logps.shape[1]
    assert (logps[rows_a, width - completion :] != 0).all(), logps[rows_a]
    assert (logps[rows_a, : width - completion] == 0).all(), logps[rows_a]
    assert (logps[rows_b, :completion] != 0).all(), logps[rows_b]
    print("OK", tuple(logps.shape))
    """
)


@pytest.mark.parametrize("narrow_first", ["1", "0"])
@pytest.mark.parametrize("verify", ["0", "1"])
def test_micro_batches_keep_the_batch_window_under_prefix_grouper(tmp_path, verify, narrow_first):
    env = dict(os.environ)
    env.update(
        PYTHONPATH = str(REPO),
        UNSLOTH_ALLOW_CPU = "1",
        UNSLOTH_FORCE_GPU_PATH = "1",
        UNSLOTH_GRPO_PREFIX_GROUPER = "1",
        UNSLOTH_GRPO_SEQ_PACKING = "1",
        UNSLOTH_GRPO_MICRO_BATCH_SCORING = "1",
        UNSLOTH_GRPO_PREFIX_GROUPER_VERIFY = verify,
        NARROW_FIRST = narrow_first,
    )
    # Verify on: the micro-batch holding the batch's widest pad verifies the signature, so the
    # narrower one is trusted from then on; mark it verified up front to hit that in one call.
    script = SCRIPT
    if verify == "1":
        script = script.replace(
            "trainer.model.train()\n",
            "trainer.accelerator.unwrap_model(trainer.model)._unsloth_prefix_grouper_nograd_verified"
            " = {('pg', False, False): (1 << 20, 1 << 20)}\ntrainer.model.train()\n",
        )
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
    )
    output = done.stdout + done.stderr
    if done.returncode == SKIP:
        pytest.skip(
            reason = "tiny model or PrefixGrouper unavailable: " + output.strip().splitlines()[-1]
        )
    assert done.returncode == 0, output[-3000:]
    # completion (8) + the batch's max left pad (100)
    assert "OK (8, 108)" in output, output[-3000:]
