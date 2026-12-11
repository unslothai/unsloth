# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native EP sends a token only to ranks owning one of its valid experts: a masked id (num_experts) costs no
all-to-all row, and outputs and gradients still match one process."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

E, PER, H, T, K, WORLD = 4, 2, 3, 3, 2, 2


def _routes(case):
    """Per rank ([T, K] ids, [T, K] slot weights); id E masks a slot."""
    ids = {
        # Every slot valid.
        "all_valid": ([[0, 1], [0, 2], [1, 3]], [[2, 3], [0, 1], [2, 0]]),
        # Masked slot beside a valid route to the last rank, a wholly masked row, a rank-0 only row.
        "masked": ([[3, E], [E, E], [0, E]], [[E, 1], [2, E], [E, 3]]),
        # Rank 1 has no valid slot at all.
        "empty_sender": ([[0, 1], [0, 2], [1, 3]], [[E, E], [E, E], [E, E]]),
    }[case]
    out = []
    for rank in range(WORLD):
        g = torch.Generator().manual_seed(100 + rank)
        w = torch.rand(T, K, generator = g, dtype = torch.float64)
        w[0, 0] = 0.0  # a valid slot with weight 0 keeps its route and its gradient
        out.append((torch.tensor(ids[rank]), w))
    return out


def _data(rank):
    g = torch.Generator().manual_seed(rank)
    return torch.randn(1, T, H, generator = g, dtype = torch.float64), torch.randn(
        1, T, H, generator = g, dtype = torch.float64
    )


def _stack():
    return torch.randn(E, H, H, generator = torch.Generator().manual_seed(7), dtype = torch.float64)


def _send_rows(case):
    """Expected rows rank s sends to rank d: tokens with a valid expert owned by d."""
    rows = []
    for ids, _ in _routes(case):
        rows.append(
            tuple(
                sum(any(0 <= e < E and e // PER == d for e in row) for row in ids.tolist())
                for d in range(WORLD)
            )
        )
    return tuple(rows)


def _reference(case):
    W = _stack().requires_grad_()
    out = []
    for rank, (ids, w) in enumerate(_routes(case)):
        x, g = _data(rank)
        x = x.requires_grad_()
        w = w.clone().requires_grad_()
        valid = ids < E
        y = torch.einsum("th,tkhj->tkj", x[0], W[ids.clamp(max = E - 1)])
        y = (y * (w * valid).unsqueeze(-1)).sum(1)
        out.append((x, w, y, g))
    sum((y * g[0]).sum() for _, _, y, g in out).backward()
    return [(y.detach(), x.grad[0], w.grad) for x, w, y, _ in out], W.grad


def _run(rank, case):
    from unsloth.models import ep_native as epn

    lo, hi = rank * PER, rank * PER + PER
    leaf = torch.nn.Module()
    leaf.W = torch.nn.Parameter(_stack()[lo:hi].clone())
    shard = types.SimpleNamespace(
        leaf = leaf,
        block = leaf,
        group = None,
        ep = WORLD,
        calls = 0,
        lo = lo,
        hi = hi,
        per_rank = PER,
        experts = E,
        by_expert = None,
        swaps = [],
        frozen = {},
    )

    def prior(xc, ic, wc):
        return torch.einsum("rh,rhj->rj", xc, leaf.W[ic[:, 0]]) * wc

    sends, real = [], epn._Exchange

    class Spy:
        @staticmethod
        def apply(send, recv, group, *tensors):
            sends.append(tuple(send))
            return real.apply(send, recv, group, *tensors)

    epn._Exchange = Spy
    try:
        ids, w = _routes(case)[rank]
        x, g = _data(rank)
        x = x.requires_grad_()
        w = w.clone().requires_grad_()
        y = epn._ep_experts(shard, prior, x, ids.unsqueeze(0), w.unsqueeze(0))
        (y * g).sum().backward()
    finally:
        epn._Exchange = real
    return {
        "y": y.detach()[0],
        "x_grad": x.grad[0],
        "w_grad": w.grad,
        "W_grad": leaf.W.grad,
        "send": sends[0],
        "sends": sends,
    }


def _worker(rank, world, port, tmp, case):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    for key in ("UNSLOTH_EP_SIZE", "UNSLOTH_PARALLEL", "UNSLOTH_EP_EXPERT_ROWS"):
        os.environ.pop(key, None)
    torch.set_num_threads(1)
    import torch.distributed as dist

    try:
        error = _import_checkout_unsloth()
        if error is not None:
            res = {"skip": error}
        else:
            dist.init_process_group("gloo")
            res = _run(rank, case)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))


def _spawn(case):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, WORLD, port, tmp, case)) for r in range(WORLD)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
            if p.is_alive():
                p.kill()
        results = []
        for r in range(WORLD):
            path = os.path.join(tmp, f"r{r}.pt")
            results.append(
                torch.load(path, weights_only = False)
                if os.path.exists(path)
                else {"error": f"rank {r} died"}
            )
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


@pytest.mark.parametrize("case", ("all_valid", "masked", "empty_sender"))
def test_ep_masked_expert_ids_are_not_dispatched(case):
    results = _spawn(case)
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
    # Index, activation + weight and return exchanges all use the same valid-only split.
    sent = tuple(res["send"] for res in results)
    assert sent == _send_rows(case), (case, sent)
    if case == "empty_sender":
        assert sent[1] == (0, 0), sent
    ref, W_grad = _reference(case)
    for rank, res in enumerate(results):
        y, x_grad, w_grad = ref[rank]
        torch.testing.assert_close(res["y"], y, rtol = 1e-12, atol = 1e-12)
        torch.testing.assert_close(res["x_grad"], x_grad, rtol = 1e-12, atol = 1e-12)
        torch.testing.assert_close(res["w_grad"], w_grad, rtol = 1e-12, atol = 1e-12)
        torch.testing.assert_close(
            res["W_grad"], W_grad[rank * PER : rank * PER + PER], rtol = 1e-12, atol = 1e-12
        )
