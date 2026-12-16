# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_FSDP2=1 torchrun on the CPU route (gloo, 2 ranks): FastLanguageModel LoRA SFT end to end.

The CPU route computes in float32 and only stores frozen attention / MLP projections in bfloat16
(Bf16StoredLinear upcasts them per call). Native FSDP2 must gather in the compute dtype, so the
chunked CE sees a float32 head beside float32 hidden states, and the first step's loss matches DDP."""

import json
import os
import socket
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "_fsdp2_cpu_route_lora_worker.py")


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(tmp_path, dist, bf16):
    out = str(tmp_path / f"{dist}_{bf16}.json")
    env = dict(
        os.environ,
        CFL_OUT = out,
        CFL_BF16 = bf16,
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "2",
        UNSLOTH_FORCE_CPU = "1",
    )
    env.pop("UNSLOTH_FSDP2", None)
    if dist == "fsdp2":
        env["UNSLOTH_FSDP2"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        "2",
        "--master_port",
        str(_port()),
        WORKER,
    ]
    p = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 900)
    log = p.stdout + p.stderr
    print(
        f"===== {dist} bf16={bf16} rc={p.returncode}\n"
        + "\n".join(
            l for l in log.splitlines() if "CFL_RESULT" in l or "Unsloth" in l or "Error" in l
        )[-6000:]
    )
    res = (
        json.load(open(out)) if os.path.exists(out) else {"status": "NO_RESULT", "log": log[-4000:]}
    )
    return p.returncode, res


@pytest.mark.parametrize("bf16", ["unset", "0", "1"])
def test_fsdp2_cpu_route_lora_trains_like_ddp(tmp_path, bf16):
    rc, fsdp = _run(tmp_path, "fsdp2", bf16)
    assert fsdp.get("status") == "PASS", fsdp.get("error") or fsdp.get("tb") or fsdp.get("log")
    assert rc == 0
    # The CPU route computes in float32: the head reaches the chunked CE in float32, like one process.
    assert fsdp["ce"] and all(
        pair == ["torch.float32", "torch.float32"] for pair in fsdp["ce"]
    ), fsdp["ce"]
    rc, ddp = _run(tmp_path, "ddp", bf16)
    assert rc == 0 and ddp.get("status") == "PASS", ddp.get("error") or ddp.get("log")
    # Same weights before the first update: FSDP2's first loss equals DDP's (a bfloat16 gather would not).
    assert fsdp["losses"] and ddp["losses"]
    assert abs(fsdp["losses"][0] - ddp["losses"][0]) <= 1e-4 * max(1.0, abs(ddp["losses"][0])), (
        fsdp["losses"],
        ddp["losses"],
    )


def _toy(stored, config_dtype):
    import torch

    class Bf16StoredLinear(
        torch.nn.Linear
    ):  # the CPU route's class (unsloth_zoo.cpu.ops), matched by name
        pass

    proj = (Bf16StoredLinear if stored else torch.nn.Linear)(64, 64, bias = False)
    proj.weight.requires_grad_(False)
    proj.weight.data = proj.weight.data.to(torch.bfloat16)
    model = torch.nn.Sequential(torch.nn.Embedding(8, 64), proj, torch.nn.Linear(64, 8, bias = False))
    model.config = type("C", (), {"torch_dtype": config_dtype, "dtype": config_dtype})()
    return model


@pytest.mark.parametrize("config_dtype", ["bfloat16", None])
def test_param_dtype_ignores_cpu_route_bf16_stored_weights(config_dtype):
    """Bf16StoredLinear weights compute in float32: no bfloat16 gather for the float32 rest of the model."""
    import torch
    from test_fsdp2_native_units import _load_native

    native = _load_native()
    config = native.FSDP2Config()
    assert native._resolve_param_dtype(_toy(True, config_dtype), config) is None
    # Plain bfloat16 weights (GPU / bfloat16 loads) still gather in bfloat16, as before.
    assert native._resolve_param_dtype(_toy(False, config_dtype), config) == torch.bfloat16
