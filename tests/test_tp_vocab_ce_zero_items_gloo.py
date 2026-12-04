# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402
from test_tp_vocab_parallel_gloo import _assert_grad_close, _build, _head  # noqa: E402

_COMPACT_ENV = "UNSLOTH_TP_VOCAB_CE_COMPACT"
# MKL picks its GEMM kernels by CPU, so the reduction order (and the last ulps of each grad) differs between
# a dev box and a CI runner. COMPATIBLE forces MKL's portable code path: running both makes a tolerance that
# only holds for one machine's kernels fail here too, not only on the runner.
_BLAS_MODES = ("", "COMPATIBLE")
_N_ITEMS = (None, 0, "tensor")


def _divisor(n_items, labels):
    # Mirror the one-process losses (fast_cross_entropy_loss, unsloth_zoo fused CE): divide by 1 for n_items 0.
    if n_items is None:
        n_items = int((labels != -100).sum())
    return 1 if int(n_items) == 0 else n_items


def _ref(head, hidden, labels, n_items):
    hidden = hidden.detach().clone().requires_grad_(True)
    head.zero_grad(set_to_none = True)
    shifted = torch.full_like(labels, -100)
    shifted[..., :-1] = labels[..., 1:]
    logits = head(hidden).float()
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        shifted.reshape(-1),
        ignore_index = -100,
        reduction = "sum",
    ) / _divisor(n_items, shifted)
    loss.backward()
    grads = {"hidden": hidden.grad.clone()}
    grads.update({n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None})
    return float(loss), grads


def _case(rank, world):
    from torch.distributed.device_mesh import init_device_mesh

    ref, model = _build("lora", {}), _build("lora", {})
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    head, ref_head = _head(model), _head(ref)
    vocab = ref_head.weight.shape[0]
    g = torch.Generator().manual_seed(5)
    base = torch.randn(2, 12, ref_head.weight.shape[1], generator = g)
    partly = torch.randint(0, vocab, (2, 12), generator = g)
    partly[:, :4] = -100
    masked = torch.full((2, 12), -100)
    out = {"file": tpn.__file__}
    for compact in ("1", "0"):
        os.environ[_COMPACT_ENV] = compact
        try:
            for lname, labels in (("masked", masked), ("partly", partly)):
                for n in _N_ITEMS:
                    n_items = torch.tensor(0) if n == "tensor" else n
                    hidden = base.clone().requires_grad_(True)
                    head.zero_grad(set_to_none = True)
                    loss = tpn.vocab_parallel_cross_entropy(
                        head, hidden, labels, n_items = n_items, chunk_tokens = 5
                    )
                    loss.backward()
                    grads = {"hidden": hidden.grad.detach().clone()}
                    for name, p in head.named_parameters():
                        if p.grad is not None:
                            grads[name] = tpn._full(p.grad, p).detach().clone()
                    out[(compact, lname, n)] = (
                        float(loss.detach()),
                        grads,
                        _ref(ref_head, base, labels, n_items),
                    )
        finally:
            os.environ.pop(_COMPACT_ENV, None)
    return out


def _worker(rank, world, port, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    finished = False
    try:
        torch.save(_case(rank, world), os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn(world, mkl_cbwr = ""):
    import tempfile

    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, port, tmp)) for r in range(world)]
        # Spawned ranks read MKL_CBWR when MKL first initialises, so it has to be in the env they start with.
        previous = os.environ.get("MKL_CBWR")
        if mkl_cbwr:
            os.environ["MKL_CBWR"] = mkl_cbwr
        else:
            os.environ.pop("MKL_CBWR", None)
        try:
            for p in procs:
                p.start()
        finally:
            if previous is None:
                os.environ.pop("MKL_CBWR", None)
            else:
                os.environ["MKL_CBWR"] = previous
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.fixture(scope = "module", params = _BLAS_MODES, ids = lambda m: m or "native")
def results(request):
    return _spawn(2, request.param)


@pytest.mark.parametrize("compact", ["1", "0"])
@pytest.mark.parametrize("labels", ["masked", "partly"])
@pytest.mark.parametrize("n_items", _N_ITEMS)
def test_zero_n_items_matches_one_process(results, compact, labels, n_items):
    print("tp_native imported from", results[0]["file"])
    for res in results:
        loss, grads, (ref_loss, ref_grads) = res[(compact, labels, n_items)]
        assert loss == loss, f"NaN loss for n_items={n_items!r} labels={labels}"
        torch.testing.assert_close(torch.tensor(loss), torch.tensor(ref_loss), rtol = 1e-5, atol = 1e-6)
        for name, ref in ref_grads.items():
            assert torch.isfinite(grads[name]).all(), name
            # n_items 0 divides by 1, so these grads are sums over every label: a fixed 1e-6 floor failed on
            # CI's MKL path for near-zero entries of a lora_A grad peaking at 5.1 (off by 4.4e-5).
            _assert_grad_close(grads[name], ref, name)
        if labels == "masked":
            assert loss == 0.0 and not any(g.any() for g in grads.values())
