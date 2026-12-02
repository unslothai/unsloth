# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Q-GaLore INT8 weight quantization with stochastic rounding under data parallelism: two gloo ranks with equal
all-reduced gradients must keep bitwise equal weights, even when they use the global RNG differently."""

import importlib.util
import os
import socket
import subprocess
import sys

import pytest
import torch

pytest.importorskip("bitsandbytes")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_WORKER = os.path.join(os.path.dirname(__file__), "_q_galore_ddp_worker.py")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _projector():
    path = os.path.join(_ROOT, "unsloth", "optimizers", "q_galore_projector.py")
    spec = importlib.util.spec_from_file_location("_q_galore_projector_for_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason = "gloo is required")
@pytest.mark.parametrize("weight_quant", [False, True])
def test_replicas_stay_identical(tmp_path, weight_quant):
    # weight_quant False: only the randomized SVD's test matrix; True: also the stochastic INT8 rounding.
    port = str(_free_port())
    procs = []
    for rank in range(2):
        env = dict(
            os.environ,
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = port,
            RANK = str(rank),
            WORLD_SIZE = "2",
            LOCAL_RANK = str(rank),
            CUDA_VISIBLE_DEVICES = "",
        )
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    _WORKER,
                    _ROOT,
                    str(tmp_path / f"rank{rank}.pt"),
                    "6",
                    str(int(weight_quant)),
                ],
                env = env,
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                text = True,
            )
        )
    for proc in procs:
        log, _ = proc.communicate(timeout = 300)
        assert proc.returncode == 0, log
    w0 = torch.load(tmp_path / "rank0.pt")
    w1 = torch.load(tmp_path / "rank1.pt")
    if weight_quant:
        assert torch.equal(w0["q"], w1["q"])
    assert torch.equal(w0["weight"], w1["weight"])


def test_stochastic_quantize_uses_the_given_generator():
    proj = _projector()
    w = torch.randn(8, 64)
    a = proj._quantize_stochastic(w, 64, generator = torch.Generator().manual_seed(5))
    torch.rand(1000)  # global RNG use in between does not change the draw
    b = proj._quantize_stochastic(w, 64, generator = torch.Generator().manual_seed(5))
    assert torch.equal(a[0], b[0])
    c = proj._quantize_stochastic(w, 64, generator = torch.Generator().manual_seed(6))
    assert not torch.equal(a[0], c[0])


@pytest.mark.parametrize("shape", [(96, 40), (40, 96)])
def test_seeded_svd_lowrank_matches_torch(shape):
    proj = _projector()
    m = torch.randn(*shape, generator = torch.Generator().manual_seed(0))
    torch.manual_seed(11)
    want = torch.svd_lowrank(m, q = 14, niter = 2)
    got = proj._svd_lowrank_seeded(m, 14, 2, 11)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)
