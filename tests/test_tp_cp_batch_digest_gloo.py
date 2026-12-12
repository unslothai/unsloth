# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""First-step batch digests on gloo: tp peers compare their first batch; the cp digest covers packed_seq_lengths
(tensor or plain list)."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
pytest.importorskip("accelerate")
pytest.importorskip("transformers")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip(reason = "gloo backend unavailable", allow_module_level = True)

WORLD = 2


def _accelerator_less_import():
    if torch.cuda.is_available():
        return
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent / "conftest.py"
    spec = importlib.util.spec_from_file_location("_unsloth_tests_conftest", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _outcome(check, *args):
    try:
        check(*args)
        return "passed"
    except RuntimeError as error:
        return "raised" if "different batches" in str(error) else str(error)


class _Trainer:
    def __init__(self):
        self.calls = 0

    def training_step(
        self,
        model,
        inputs,
        num_items = None,
    ):
        self.calls += 1
        return num_items


def _worker(rank, port, out_dir):
    _accelerator_less_import()
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(WORLD), MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port)
    )
    dist.init_process_group("gloo", rank = rank, world_size = WORLD)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        from unsloth import context_parallel as cp
        from unsloth.models import tp_native as tpn

        cp.DEVICE_TYPE_TORCH = "cpu"
        mesh = init_device_mesh("cpu", (WORLD,), mesh_dim_names = ("tp",))["tp"]
        ids = torch.arange(16).reshape(1, 16)
        base = {"input_ids": ids, "labels": ids.clone(), "packed_seq_lengths": [6, 10]}
        res = {
            "tp_same": _outcome(tpn._check_same_tp_batch, base, mesh),
            "tp_ids": _outcome(tpn._check_same_tp_batch, dict(base, input_ids = ids + rank), mesh),
            "tp_packed": _outcome(
                tpn._check_same_tp_batch, dict(base, packed_seq_lengths = [6 + rank, 10 - rank]), mesh
            ),
        }
        manager = cp.ContextParallelManager(WORLD, "ulysses")
        res["cp_same"] = _outcome(cp._check_same_batch, base, manager)
        res["cp_packed_list"] = _outcome(
            cp._check_same_batch, dict(base, packed_seq_lengths = [6 + rank, 10 - rank]), manager
        )
        res["cp_packed_tensor"] = _outcome(
            cp._check_same_batch,
            dict(base, packed_seq_lengths = torch.tensor([6 + rank, 10 - rank])),
            manager,
        )
        # Supplied next-token targets and packed boundaries take precedence over labels / inferred segments.
        for key in (
            "shift_labels",
            "mm_token_type_ids",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "seq_idx",
        ):
            changed = dict(base, **{key: ids + rank})
            res[f"tp_{key}"] = _outcome(tpn._check_same_tp_batch, changed, mesh)
            res[f"cp_{key}"] = _outcome(cp._check_same_batch, changed, manager)
        res["cp_unrelated"] = _outcome(cp._check_same_batch, dict(base, extra = ids + rank), manager)
        # Only the first step gathers.
        trainer = _Trainer()
        tpn._tp_first_batch_check(trainer, mesh)
        out = [trainer.training_step(None, base, 7)]
        gathers = {"n": 0}
        real = dist.all_gather_object

        def counted(*args, **kwargs):
            gathers["n"] += 1
            return real(*args, **kwargs)

        dist.all_gather_object = counted
        try:
            out.append(trainer.training_step(None, dict(base, input_ids = ids + rank), 8))
        finally:
            dist.all_gather_object = real
        res["hook"] = [out, trainer.calls, gathers["n"]]
        bad = _Trainer()
        tpn._tp_first_batch_check(bad, mesh)
        res["hook_first_bad"] = _outcome(bad.training_step, None, dict(base, labels = ids + rank), 1)
        with open(os.path.join(out_dir, f"r{rank}.txt"), "w") as f:
            f.write(repr(res))
    finally:
        dist.destroy_process_group()


def test_tp_and_cp_first_batch_digests(tmp_path):
    import ast

    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    mp.spawn(_worker, args = (free_port(), str(tmp_path)), nprocs = WORLD, join = True)
    for rank in range(WORLD):
        res = ast.literal_eval((tmp_path / f"r{rank}.txt").read_text())
        assert res == {
            "tp_same": "passed",
            "tp_ids": "raised",
            "tp_packed": "raised",
            "cp_same": "passed",
            "cp_packed_list": "raised",
            "cp_packed_tensor": "raised",
            "hook": [[7, 8], 2, 0],
            "hook_first_bad": "raised",
            "cp_unrelated": "passed",
            **{
                f"{side}_{key}": "raised"
                for side in ("tp", "cp")
                for key in (
                    "shift_labels",
                    "mm_token_type_ids",
                    "cu_seq_lens_q",
                    "cu_seq_lens_k",
                    "seq_idx",
                )
            },
        }, (rank, res)
