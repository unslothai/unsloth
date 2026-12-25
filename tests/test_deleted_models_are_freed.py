# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Nothing process-wide (a cache, a patched class, an optimizer registry) may hold a model after `del trainer, model`.

Trains tiny models on the CPU backend with the 8-bit optimizer that is our default: three families whose embeddings
differ, in one process. UNSLOTH_TEST_ALL_DELETED_MODELS=1 runs ten families with SFT, DPO and GRPO (several minutes)."""

import importlib.util
import json
import os
import subprocess
import sys
import warnings

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = [
    "llama",
    "qwen3",
    "gemma3",
    "gemma4",
    "qwen3_moe",
    "gpt_oss",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4",
    "lfm2",
]
if os.environ.get("UNSLOTH_TEST_ALL_DELETED_MODELS", "0") == "1":
    ROUNDS, RUNS = 3, [[f"{family}:sft,dpo,grpo"] for family in FAMILIES]
else:
    # One table, one more table per layer (Gemma 4), a lookup table of n-grams (Qwen4).
    ROUNDS, RUNS = 2, [["llama:sft,dpo,grpo", "gemma4:sft", "qwen4:sft"]]


@pytest.mark.parametrize("cases", RUNS, ids = lambda cases: "-".join(c.split(":")[0] for c in cases))
def test_nothing_holds_a_deleted_model(cases, tmp_path):
    if sys.platform == "darwin":
        pytest.skip("Unsloth trains with MLX on a Mac")
    for name in ("torch", "bitsandbytes", "trl", "peft", "datasets", "unsloth_zoo"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"{name} is not installed")
    env = dict(
        os.environ, PYTHONPATH = os.pathsep.join([REPO, os.environ.get("PYTHONPATH", "")]), UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1", HF_HUB_OFFLINE = "1", UNSLOTH_DISABLE_STATISTICS = "1",
    )  # fmt: skip
    # The child takes its route from here, not from what a CI job set for its own tests.
    for name in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH"):
        env.pop(name, None)
    worker = os.path.join(REPO, "tests", "_deleted_model_worker.py")
    out = subprocess.run(
        [sys.executable, worker, str(tmp_path), str(ROUNDS), *cases], env = env, capture_output = True, text = True,
        timeout = 1500,
    )  # fmt: skip
    lines = [line for line in out.stdout.splitlines() if line.startswith(("SECONDS ", "RESULT "))]
    assert lines and lines[-1].startswith("RESULT "), (out.stdout + out.stderr)[-3000:]
    print(lines[0])
    result = json.loads(lines[-1][7:])
    missing = {family: seen["skip"] for family, seen in result.items() if "skip" in seen}
    if len(missing) == len(result):
        pytest.skip(str(missing))
    if missing:
        warnings.warn(f"not checked: {missing}")
    faults = []
    for family, modes in result.items():
        if family in missing:
            continue
        for mode, seen in modes.items():
            print(family, mode, "seconds", seen["seconds"])
            if seen["error"]:
                faults.append(f"{family} {mode}: {seen['error']}")
            elif min(seen["embeddings"]) < 1:
                # The training never reached the 8-bit optimizer, whose registry is one of the holders to check.
                faults.append(
                    f"{family} {mode}: embeddings registered per round {seen['embeddings']}"
                )
            elif any(seen["kept"]):
                faults.append(f"{family} {mode}: {seen['kept'][-1][:6]} held by {seen['holders']}")
            elif seen["tensor_bytes"][-1] > seen["tensor_bytes"][-2]:
                faults.append(
                    f"{family} {mode}: tensor bytes grow per round {seen['tensor_bytes']}"
                )
    assert not faults, "\n".join(faults)
