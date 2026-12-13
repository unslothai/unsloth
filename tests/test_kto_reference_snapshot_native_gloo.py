# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""KTO after SFT under native TP / FSDP2: the default reference is the in-memory trained policy, not the
checkpoint on disk (the DPO snapshot, applied to KTO)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_kto_reference_snapshot_native_worker.py"
)


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _zoo_has_cpu_backend():
    spec = importlib.util.find_spec("unsloth_zoo")
    locations = (
        list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []
    )
    return any((Path(p) / "cpu" / "loader.py").is_file() for p in locations)


def _torch_at_least(major, minor):
    try:
        import torch
    except ImportError:
        return False
    return tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (major, minor)


def _trl_kto_source():
    # TRL 0.29 - 1.9 keep the implementation in trl.experimental.kto behind a trl.trainer shim.
    spec = importlib.util.find_spec("trl")
    source = ""
    for p in (spec.submodule_search_locations or []) if spec else []:
        for rel in ("trainer/kto_trainer.py", "experimental/kto/kto_trainer.py"):
            path = Path(p) / rel
            if path.is_file():
                source += path.read_text(encoding = "utf-8")
    return source


_CPU_FSDP2 = pytest.mark.skipif(
    not _torch_at_least(2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
@pytest.mark.parametrize(
    "mode, arch, trainer",
    [
        ("tp", "Phi3", "kto"),
        pytest.param("fsdp2", "Qwen3Tied", "kto", marks = _CPU_FSDP2),
    ],
)
def test_kto_reference_snapshot_native_parallel(tmp_path, mode, arch, trainer):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"the generated RL trainers need {name}")
    if "create_model_from_path(ref_model_path" not in _trl_kto_source():
        pytest.skip(
            reason = "this TRL's KTOTrainer copies the in-memory policy itself (create_reference_model)"
        )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        OMP_NUM_THREADS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
    )
    for key in (
        "UNSLOTH_TP_SIZE",
        "UNSLOTH_FSDP2",
        "UNSLOTH_FSDP2_SHARD_REF",
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_PARALLEL",
        "UNSLOTH_MIXED_PRECISION",
        "ACCELERATE_MIXED_PRECISION",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    env["UNSLOTH_TP_SIZE" if mode == "tp" else "UNSLOTH_FSDP2"] = "2" if mode == "tp" else "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            "2",
            "--master-port",
            str(_free_port()),
            WORKER,
            str(tmp_path),
            ROOT,
            arch,
            trainer,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    results = [
        json.loads((tmp_path / f"result_{rank}.json").read_text(encoding = "utf-8"))
        for rank in range(2)
    ]
    result = results[0]
    if result["device_type"] != "cpu":
        pytest.skip(reason = f"needs the CPU backend; this host selected {result['device_type']}")
    for r in results:
        assert r["error"] is None, r["error"]
        assert r["sharded"] > 0 and r["same_keys"] and r["sft_moved"] > 0, r
        assert r["policy_kept"] == r["params"], r
        # Before the fix every reference tensor held the pre-SFT checkpoint weights.
        assert r["ref_diff"] == 0, r
