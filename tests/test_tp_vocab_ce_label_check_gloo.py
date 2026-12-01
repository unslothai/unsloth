# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vocab_parallel_cross_entropy rejects a label outside [0, vocab) like F.cross_entropy. No rank owns such a
label, so before the check it silently added log-sum-exp to the loss."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402
from test_tp_vocab_parallel_gloo import _build, _ce_ref, _head  # noqa: E402

_ENV = "UNSLOTH_TP_VOCAB_CE_CHECK_LABELS"


def _case(rank, world):
    from torch.distributed.device_mesh import init_device_mesh

    ref, model = _build("lora", {}), _build("lora", {})
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    head, ref_head = _head(model), _head(ref)
    vocab = ref_head.weight.shape[0]
    g = torch.Generator().manual_seed(3)
    hidden = torch.randn(2, 12, ref_head.weight.shape[1], generator = g)
    labels = torch.randint(0, vocab, (2, 12), generator = g)
    labels[:, :4] = -100
    out = {"vocab": vocab}

    def run(lab):
        before = tpn.VOCAB_PARALLEL_CALLS.get("label_checks", 0)
        try:
            loss = tpn.vocab_parallel_cross_entropy(head, hidden, lab, chunk_tokens = 5)
            res = ("ok", float(loss))
        except IndexError as error:
            res = ("IndexError", str(error))
        return res, tpn.VOCAB_PARALLEL_CALLS.get("label_checks", 0) - before

    out["valid"] = run(labels)
    with torch.no_grad():
        out["valid_ref"] = float(_ce_ref(ref_head, hidden, labels, None, 0, 0))
    for name, value in (("eq_vocab", vocab), ("above_vocab", vocab + 7), ("negative", -1)):
        bad = labels.clone()
        bad[1, 6] = value
        out[name] = run(bad)
        # The loss main returned: the same labels with the bad one ignored, plus lse at that position.
        os.environ[_ENV] = "0"
        try:
            out[name + "_unchecked"] = run(bad)
        finally:
            os.environ.pop(_ENV, None)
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


def _spawn(world):
    import tempfile

    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, port, tmp)) for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


def test_out_of_vocab_label_raises_on_every_rank():
    for res in _spawn(2):
        for name in ("eq_vocab", "above_vocab", "negative"):
            (status, message), checks = res[name]
            assert status == "IndexError" and checks == 1, (name, res[name])
            assert f"vocabulary of {res['vocab']}" in message, message
            # Kill switch: the unchecked path still returns a loss (the pre-fix behaviour), with no check counted.
            (status, _), checks = res[name + "_unchecked"]
            assert status == "ok" and checks == 0, (name, res[name + "_unchecked"])
        (status, loss), checks = res["valid"]
        assert status == "ok" and checks == 1, res["valid"]
        torch.testing.assert_close(
            torch.tensor(loss), torch.tensor(res["valid_ref"]), rtol = 1e-5, atol = 1e-6
        )


def test_check_is_a_device_assert_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    good = torch.tensor([3, -100, 0], device = "cuda")
    tpn._check_vocab_labels(good, 4)
    torch.cuda.synchronize()


def test_out_of_vocab_label_fires_the_device_assert_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    import subprocess

    code = (
        "import sys, torch; sys.path.insert(0, sys.argv[1]); from test_tp_native_oracle import tpn; "
        "tpn._check_vocab_labels(torch.tensor([3, -100, 4], device = 'cuda'), 4); torch.cuda.synchronize(); "
        "print('NO_ASSERT')"
    )
    here = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        [sys.executable, "-c", code, here], capture_output = True, text = True, timeout = 300
    )
    assert proc.returncode != 0 and "NO_ASSERT" not in proc.stdout, (
        proc.returncode,
        proc.stdout,
        proc.stderr[-2000:],
    )
