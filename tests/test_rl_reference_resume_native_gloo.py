# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_rl_reference_resume_native_worker.py"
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


_CPU_FSDP2 = pytest.mark.skipif(
    not _torch_at_least(2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
@_CPU_FSDP2
@pytest.mark.parametrize("scores", ["live", "precomputed"])
@pytest.mark.parametrize(
    "trainer, layout",
    [
        ("dpo", "fsdp2"),
        ("kto", "fsdp2"),
        ("dpo", ""),
        ("dpo", "pp=2"),
        ("kto", "pp=2"),
        ("dpo", "ep=2"),
    ],
    ids = ["dpo", "kto", "dpo-ddp", "dpo-pp", "kto-pp", "dpo-ep"],
)
def test_a_resumed_run_keeps_the_reference_it_was_trained_against(
    tmp_path, trainer, layout, scores
):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"the generated RL trainers need {name}")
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
    if layout == "fsdp2":
        env["UNSLOTH_FSDP2"] = "1"
    elif layout:
        env["UNSLOTH_PARALLEL"] = layout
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
            "Qwen3Moe" if layout == "ep=2" else "Qwen3",
            trainer,
            scores,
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
        for start in ("base", "sft"):
            for how, resumed in r[start + "_resumed"].items():
                assert resumed == pytest.approx(r[start], rel = 1e-3), (start, how, r)
        assert r["kept_ref"] == r["had_ref"] and not r["base_has_ref"], r
