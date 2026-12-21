# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""AdamW4bit optimizer_dcp checkpoints resumed into torch AdamW when a weight changes between sharded and
replicated (FSDP2 ignored_params) across the resume, for 4-bit and 8-bit state, and into AMSGrad. Each rank's
restored exp_avg / exp_avg_sq must equal AdamW4bit's own decode of the saved state, and the next step runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys, types
from pathlib import Path

out, root = Path(sys.argv[1]), Path(sys.argv[2])
for name in ("unsloth", "unsloth.models", "unsloth.optimizers"):
    mod = sys.modules[name] = types.ModuleType(name)
    mod.__path__ = [str(root / name.replace(".", "/"))]
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from unsloth.models import fsdp2_native as f
from unsloth.optimizers import adamw_4bit as a

dist.init_process_group("gloo")
rank = dist.get_rank()


def local(x):
    return x.to_local() if isinstance(x, DTensor) else x


def model(plain):
    torch.manual_seed(4)
    # The bias stays a dense float32 entry in AdamW4bit.
    net = torch.nn.Sequential(torch.nn.Linear(128, 128, bias = False), torch.nn.Linear(128, 128, bias = True))
    fully_shard(net, ignored_params = {net[0].weight} if plain else set())
    return net


rows = []
for src, bits in ((False, 4), (True, 4), (True, 8)):
    path = out / f"{src}-{bits}"
    net = model(src)
    p, q, b = net.parameters()
    opt = a.AdamW4bitFromTrainer(
        [dict(params = [p]), dict(params = [q, b])], token_row_ids = {id(p)}, embedding_bits = bits, eps = 1e-5,
    )
    net(torch.randn(8, 128)).square().mean().backward()
    opt.step()
    st = opt.state[p]
    if bits == 4:
        m, v = a._dequantize_4bit(st, local(p).numel(), a._table(), 1e-5)
    else:
        m, v = [a._dequantize_8bit(st["state" + i], st["absmax" + i], st["qmap" + i]) for i in "12"]

    def full(t):
        t = t.reshape(local(p).shape)
        if src:
            return t
        parts = [torch.empty_like(t) for _ in range(2)]
        dist.all_gather(parts, t)
        return torch.cat(parts)

    ref = [full(t) for t in (m, v)]
    f.native_save_optimizer_sharded(net, opt, path)
    for dst, ams in ((False, False), (True, False), (False, True)):
        new = model(dst)
        par = new[0].weight
        target = torch.optim.AdamW([dict(params = [par]), dict(params = [new[1].weight, new[1].bias])], amsgrad = ams)
        row = dict(src = src, bits = bits, dst = dst, amsgrad = ams)
        try:
            f.native_load_optimizer_sharded(new, target, path)
            state = target.state[par]
            row["keys"] = sorted(state)
            row["bias_keys"] = sorted(target.state[new[1].bias])
            row["diff"] = []
            for key, want in zip(("exp_avg", "exp_avg_sq"), ref):
                got = local(state[key])
                want = want if dst else want.chunk(2)[rank]
                row["diff"].append(int((got != want).sum()) if got.shape == want.shape else -1)
            new(torch.randn(8, 128)).square().mean().backward()
            target.step()
            row["stepped"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        rows.append(row)
(out / f"result{rank}.json").write_text(json.dumps(rows))
dist.destroy_process_group()
"""


@pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails",
)
def test_adamw4bit_dcp_resumes_into_torch_adamw_across_layouts(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        HIP_VISIBLE_DEVICES = "",
        UNSLOTH_CPU_ADAMW4BIT_NATIVE = "0",
        UNSLOTH_CPU_SR_NATIVE = "0",
        OMP_NUM_THREADS = "1",
        GLOO_SOCKET_IFNAME = "lo",
    )
    env.pop("UNSLOTH_ADAMW_4BIT_DCP_PACKED", None)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT)]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 900, cwd = tmp_path)
    files = [tmp_path / f"result{rank}.json" for rank in (0, 1)]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    for rank, f in enumerate(files):
        rows = json.loads(f.read_text())
        print(rank, json.dumps(rows))
        assert len(rows) == 9, rows
        for row in rows:
            assert "error" not in row and row.get("stepped"), (rank, row)
            # Bit for bit: sharded column scales stay with their rows, 8-bit codes are decoded, not cast.
            assert row["diff"] == [0, 0], (rank, row)
            assert ("max_exp_avg_sq" in row["keys"]) == row["amsgrad"], (rank, row)
            assert ("max_exp_avg_sq" in row["bias_keys"]) == row["amsgrad"], (rank, row)
