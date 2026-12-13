# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An explicit CPU tensor parallel mesh trains in the HF Trainer without UNSLOTH_TP_SIZE.

The CPU loader does not install the Trainer integration the GPU loader does, and an explicit
apply_tensor_parallel(model, init_device_mesh("cpu", ...)["tp"]) has no launch flag to install it at import.
Accelerate then wrapped the tp ranks in DDP, whose state sync failed on the mixed Tensor / DTensor
parameters before the first update. apply_tensor_parallel on a CPU mesh installs the wrapper itself; the
losses equal one process under the same integration. The tp ranks never patch the Trainer by hand: that
is what the fix must do."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_tp_native_gloo import _free_port, _import_checkout_unsloth, _Rows, _trainer_args  # noqa: E402
from test_tp_native_oracle import LLAMA, _batch, build  # noqa: E402


def _case(rank, world, tmp, tp):
    for key in (
        "UNSLOTH_TP_SIZE",
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_FSDP2",
    ):
        os.environ.pop(key, None)
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models import tp_native

    class SequentialTrainer(transformers.Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    wrapped_before = bool(
        getattr(transformers.Trainer, "_unsloth_init_wrapped_for_accelerate_gas", False)
    )
    model = build(LLAMA)
    data = _Rows(list(_batch(model, bsz = 12, seq = 9)))
    if tp > 1:
        mesh = init_device_mesh("cpu", (tp,), mesh_dim_names = ("tp",))
        tp_native.apply_tensor_parallel(model, mesh["tp"])
    else:
        # The reference trains under the same integration a FastLanguageModel load installs.
        from unsloth.models._utils import patch_gradient_accumulation_fix
        patch_gradient_accumulation_fix(transformers.Trainer)
    trainer = SequentialTrainer(model = model, args = _trainer_args(tmp, 2), train_dataset = data)
    out = {"wrapped_before": wrapped_before, "error": None, "losses": []}
    try:
        trainer.train()
    except Exception as e:  # main: DDP state sync on mixed Tensor / DTensor parameters
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    out["losses"] = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    out["steps"] = trainer.state.global_step
    return out


def _worker(rank, world, port, tmp, kwargs):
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

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        res = _case(rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(world, **kwargs):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, kwargs)) for r in range(world)
        ]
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


def test_explicit_cpu_tp_mesh_trains_in_trainer_like_one_process():
    ref = _spawn(1, tp = 1)[0]
    if "skip" in ref:
        pytest.skip(
            reason = f"import unsloth failed on this host, so there is no checkout to train: {ref['skip']}"
        )
    assert ref["error"] is None, ref["error"]
    assert len(ref["losses"]) == 3
    results = _spawn(2, tp = 2)
    for rank, res in enumerate(results):
        # The wrapper was absent before apply_tensor_parallel, else this test proves nothing.
        assert res["wrapped_before"] is False, rank
        assert res["error"] is None, (rank, res["error"])
        assert res["steps"] == 3, (rank, res["steps"])
        assert res["losses"] == pytest.approx(ref["losses"], rel = 1e-5), (
            rank,
            res["losses"],
            ref["losses"],
        )
