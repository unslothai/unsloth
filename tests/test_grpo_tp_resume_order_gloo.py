# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Resuming after a completed epoch must keep TRL's prompt order; a tp peer check alone would miss a replay."""

import importlib.util
import json
import os
import socket
import subprocess
import sys

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_resume_order_worker.py")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _torchrun(tmp_path, nproc, *extra):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
    )
    for key in (
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_FSDP2",
        "UNSLOTH_PARALLEL",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            str(nproc),
            "--master-port",
            str(_free_port()),
            WORKER,
            str(tmp_path),
            ROOT,
            *extra,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]


@pytest.mark.parametrize("nproc", [2, 4], ids = ["tp", "dp_x_tp"])
def test_grpo_tensor_parallel_resume_after_an_epoch_keeps_the_prompt_order(tmp_path, nproc):
    for name in ("trl", "datasets"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"{name} is not installed: the GRPO worker needs it")
    dp = nproc // 2
    per_epoch = 8 // dp
    resume = per_epoch + 2  # two updates into the second epoch
    _torchrun(tmp_path, nproc)
    _torchrun(tmp_path, nproc, str(tmp_path / "full" / f"checkpoint-{resume}"))
    full = [json.loads((tmp_path / f"full_{r}.json").read_text()) for r in range(nproc)]
    resumed = [json.loads((tmp_path / f"resumed_{r}.json").read_text()) for r in range(nproc)]
    for epoch in range(2):
        window = slice(epoch * per_epoch, (epoch + 1) * per_epoch)
        rows = sorted(p for f in full[::2] for p in f["seen"][window])
        assert rows == list(range(8)), [f["seen"] for f in full]
    for rank in range(nproc):
        assert full[rank]["step"] == resumed[rank]["step"] == 2 * per_epoch
        assert full[rank]["seen"] == full[rank ^ 1]["seen"]  # tp peers share rows
        got, want = resumed[rank]["seen"], full[rank]["seen"][resume:]
        assert got == want, (rank, got, full[rank]["seen"])


def test_repeat_sampler_set_epoch_keeps_the_uninterrupted_order():
    trl_utils = pytest.importorskip("trl.trainer.utils")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_tp_native_oracle import tpn

    def sampler():
        return trl_utils.RepeatSampler(
            list(range(8)),
            mini_repeat_count = 2,
            batch_size = 1,
            repeat_count = 1,
            shuffle = True,
            seed = 321,
        )

    plain = sampler()
    expected = [list(plain) for _ in range(4)]
    args = type("Args", (), {"seed": 321, "data_seed": None})()
    fixed = tpn._tp_fix_train_sampler(sampler(), args, 1, 0)
    got = []
    for epoch in range(4):
        fixed._unsloth_tp_set_epoch(epoch)
        fixed._unsloth_tp_set_epoch(epoch)  # the Trainer and Accelerate both call it
        got.append(list(fixed))
    assert got == expected
    for epoch in range(1, 4):
        resumed = tpn._tp_fix_train_sampler(sampler(), args, 1, 0)
        resumed._unsloth_tp_set_epoch(epoch)
        resumed._unsloth_tp_set_epoch(
            0
        )  # accelerate < 1.15: the rebuilt skip loader starts at iteration 0
        assert list(resumed) == expected[epoch], epoch
    # A late call for the running epoch must not shift the next one.
    late = tpn._tp_fix_train_sampler(sampler(), args, 1, 0)
    late._unsloth_tp_set_epoch(0)
    list(late)
    late._unsloth_tp_set_epoch(0)
    late._unsloth_tp_set_epoch(1)
    assert list(late) == expected[1]
    for dp in (1, 2):
        hooked = tpn._tp_fix_train_sampler(sampler(), args, dp, 0)
        assert not hasattr(hooked, "set_epoch") and callable(hooked._unsloth_tp_set_epoch)
    unshuffled = trl_utils.RepeatSampler(
        list(range(8)), mini_repeat_count = 2, batch_size = 1, shuffle = False
    )
    assert not hasattr(tpn._tp_fix_train_sampler(unshuffled, args, 1, 0), "_unsloth_tp_set_epoch")


class _EpochAwareRows(list):
    def set_epoch(self, epoch):
        self.epochs.append(epoch)


@pytest.mark.parametrize("dp", [1, 2], ids = ["tp", "dp_x_tp"])
@pytest.mark.parametrize("order", ["transformers_4", "transformers_5_0", "transformers_5_17"])
def test_resumed_accelerate_loader_delivers_the_epoch(dp, order):
    # Real accelerate loaders, each Trainer call order: 4.x calls set_epoch before skip_first_batches, 5.0-5.16
    # after it on the skipped loader only, 5.17+ also on the batch sampler the skip wraps.
    trl_utils = pytest.importorskip("trl.trainer.utils")
    data_loader = pytest.importorskip("accelerate.data_loader")
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_tp_native_oracle import tpn

    args = type("Args", (), {"seed": 321, "data_seed": None})()
    perms = []
    plain = trl_utils.RepeatSampler(list(range(8)), mini_repeat_count = 1, shuffle = True, seed = 321)
    for _ in range(2):
        perms.append(list(plain))
    for rank in range(dp):
        rows = _EpochAwareRows(range(8))
        rows.epochs = []
        sampler = trl_utils.RepeatSampler(
            rows, mini_repeat_count = 1, batch_size = dp, shuffle = True, seed = 321
        )
        sampler = tpn._tp_fix_train_sampler(sampler, args, dp, rank)
        loader = torch.utils.data.DataLoader(rows, batch_size = 1, sampler = sampler)
        loader = data_loader.prepare_data_loader(
            loader, num_processes = dp, process_index = rank, put_on_device = False
        )
        tpn._tp_forward_set_epoch(loader)
        if order == "transformers_4":
            loader.set_epoch(1)
            loader = data_loader.skip_first_batches(loader, 2)
            loader.iteration = 0  # accelerate < 1.15 rebuilds the skipped loader at iteration 0
        else:
            loader = data_loader.skip_first_batches(loader, 2)
            loader.set_epoch(1)
            wrapped = getattr(loader.batch_sampler, "batch_sampler", None)
            if order == "transformers_5_17" and hasattr(wrapped, "set_epoch"):
                wrapped.set_epoch(1)
        got = [int(x) for batch in loader for x in batch]
        assert got == perms[1][rank::dp][2:], (rank, got, perms)
        assert 1 in rows.epochs, rows.epochs


def test_length_grouped_resume_ignores_the_stale_skip_loader_epoch():
    # dp x tp: its set_epoch is not monotone, so the RepeatSampler skip forward must not hand it the skipped
    # loader's stale set_epoch(0) (accelerate < 1.15).
    dp = 2
    data_loader = pytest.importorskip("accelerate.data_loader")
    import torch
    from transformers import trainer_pt_utils

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_tp_native_oracle import tpn

    args = type("Args", (), {"seed": 321, "data_seed": None})()
    lengths = [3, 9, 1, 7, 5, 2, 8, 4, 6, 10, 11, 12, 13, 14, 15, 16]

    def sampler(rank):
        built = trainer_pt_utils.LengthGroupedSampler(2, lengths = lengths)
        return tpn._tp_fix_train_sampler(built, args, dp, rank)

    reference = sampler(0)
    reference.set_epoch(1)
    epoch_1 = [list(reference)[i : i + 2] for i in range(0, len(lengths), 2)]
    for rank in range(dp):
        loader = torch.utils.data.DataLoader(
            list(range(len(lengths))), batch_size = 2, sampler = sampler(rank)
        )
        loader = data_loader.prepare_data_loader(
            loader, num_processes = dp, process_index = rank, put_on_device = False
        )
        tpn._tp_forward_set_epoch(loader)
        loader.set_epoch(1)
        loader = data_loader.skip_first_batches(loader, 1)
        loader.iteration = 0
        got = [[int(x) for x in batch] for batch in loader]
        assert got == epoch_1[rank::dp][1:], (rank, got, epoch_1)
