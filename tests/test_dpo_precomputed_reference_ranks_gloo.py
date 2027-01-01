# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).with_name("_precomputed_reference_ranks_worker.py")


@pytest.mark.skipif(
    os.name == "nt",
    reason = "datasets flattens indices on every rank into one file, which Windows cannot replace while mapped",
)
@pytest.mark.parametrize("name", ["DPO", "KTO"])
def test_every_rank_reads_the_precomputed_reference(tmp_path, name):
    for package in ("torch", "trl", "peft", "datasets"):
        pytest.importorskip(package)
    from tests._rendezvous_port import free_port

    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_FSDP2", "ACCELERATE_"))
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        HF_DATASETS_CACHE = str(tmp_path / "datasets"),
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(WORKER.parents[1]), env.get("PYTHONPATH", "")]),
    )
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2"]
    command += ["--master-port", str(free_port()), str(WORKER), str(tmp_path), name]
    proc = subprocess.run(
        command, env = env, cwd = tmp_path, capture_output = True, text = True, timeout = 900
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    ranks = [json.loads((tmp_path / f"rank{r}.json").read_text(encoding = "utf-8")) for r in (0, 1)]
    want = ranks[0]["results"]["disk"]
    assert all(want["scores"][0] + want["scores"][1])
    for rank in ranks:
        for case, got in rank["results"].items():
            assert got == want, case
    first, second = (rank["writes"] for rank in ranks)
    if any(first.values()):  # TRL >= 1.6 reads the scores back from a file
        for case in first:
            assert len(first[case]) == len(set(first[case])), case
            assert not set(first[case]) & set(second[case]), case
        assert first["disk"] and not second["disk"] and not second["partly"]
        assert len(second["memory"]) == len(first["memory"])
