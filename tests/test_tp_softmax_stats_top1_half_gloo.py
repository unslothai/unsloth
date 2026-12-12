# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"

import socket  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VOCAB = 64
WANT = dict(entropy = True, mean_logits = True, log_sum_sq_probs = True, is_top1 = True)


def _tiles():
    g = torch.Generator().manual_seed(0)
    out = []
    for i in range(6):
        z = torch.randn(17, VOCAB, generator = g) * (1 + i)
        top = z.max(-1).values + 1
        if i == 1:  # tie across shards once rounded
            z[:, 7], z[:, VOCAB // 2 + 1] = top, top + top.abs() * 1e-3
        elif i == 2:  # past the fp16 range and +inf
            z[:, 10], z[:, VOCAB // 2 + 9], z[::2, 4] = 70000.0, 66000.0, float("inf")
        elif i == 3:  # all -inf rows
            z[::3] = float("-inf")
        elif i == 4:  # exact tie, lowest id wins
            z[:, 3] = z[:, VOCAB // 2 + 5] = top
        t = torch.randint(0, VOCAB, (17,), generator = g)
        t[::2] = z.to(torch.bfloat16).float().argmax(-1)[::2]
        out.append((z, t))
    return out


def _worker(rank, port, queue):
    import torch.distributed as dist
    from test_tp_native_oracle import tpn

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = 2)
    try:
        calls = []
        real_max = tpn._all_reduce_max
        tpn._all_reduce_max = lambda t, g: calls.append(1) or real_max(t, g)
        width, lo = VOCAB // 2, rank * VOCAB // 2
        bad, max_calls = [], set()
        for i, (zf, t) in enumerate(_tiles()):
            for dtype in (torch.bfloat16, torch.float16):
                local = t - lo
                owned = (local >= 0) & (local < width)
                calls.clear()
                top1 = tpn._VocabParallelSoftmaxStats.apply(
                    zf[:, lo : lo + width].clone(),
                    local,
                    owned,
                    dist.group.WORLD,
                    VOCAB,
                    dict(WANT, top1_dtype = dtype),
                )[4]
                max_calls.add(len(calls))
                dense = zf.to(dtype).float().argmax(-1) == t
                if not torch.equal(top1, dense):
                    bad.append((i, str(dtype)))
        queue.put((rank, bad, sorted(max_calls)))
    except Exception as e:
        queue.put((rank, repr(e), None))
    finally:
        dist.destroy_process_group()


def test_half_top1_matches_dense_argmax_with_one_max_all_reduce():
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("gloo unavailable")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target = _worker, args = (r, port, queue)) for r in range(2)]
    for p in procs:
        p.start()
    results = sorted(queue.get(timeout = 300) for _ in procs)
    for p in procs:
        p.join(60)
    for rank, bad, max_calls in results:
        assert bad == [], (rank, bad)
        # the half-dtype argmax reuses the softmax max all-reduce: one MAX collective per tile
        assert max_calls == [1], (rank, max_calls)
