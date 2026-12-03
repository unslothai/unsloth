# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Context parallel peers must see the same sample after per-sample random transforms in dataloader
workers. Four gloo CPU ranks on a (dp = 2, cp = 2) mesh build the train dataloader through the real
transformers Trainer.get_train_dataloader with two workers and a dataset that random-crops each row.
transformers seeds workers by process_index, so cp peers cropped the same row differently and each
peer then trained on a shard of a different sequence. Workers must be seeded by the data parallel rank.
"""

from __future__ import annotations

import json
import os

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
pytest.importorskip("accelerate")
pytest.importorskip("transformers")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("gloo backend unavailable", allow_module_level = True)

WORLD = 4
CP = 2
ROWS = 8
SEQ = 64
CROP = 16


class RandomCropDataset(torch.utils.data.Dataset):
    """A map-style dataset with a per-sample random transform, like an augmenting collator would apply."""

    def __len__(self):
        return ROWS

    def __getitem__(self, index):
        row = torch.arange(SEQ) + 1000 * index
        start = int(torch.randint(0, SEQ - CROP, ()))
        ids = row[start : start + CROP]
        return {"input_ids": ids, "labels": ids.clone()}


def _accelerator_less_import():
    # Spawned ranks skip conftest, whose CUDA spoof lets `import unsloth` run on CPU-only runners.
    if torch.cuda.is_available():
        return
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent / "conftest.py"
    spec = importlib.util.spec_from_file_location("_unsloth_tests_conftest", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _worker(rank, port, out_dir):
    _accelerator_less_import()
    os.environ.update(
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = str(WORLD),
        LOCAL_WORLD_SIZE = str(WORLD),
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        ACCELERATE_USE_CPU = "true",
    )
    dist.init_process_group("gloo", rank = rank, world_size = WORLD)
    try:
        import transformers
        import trl
        from accelerate import Accelerator
        from unsloth import context_parallel as cp

        cp.DEVICE_TYPE_TORCH = "cpu"
        manager = cp.ContextParallelManager(CP, "ulysses")

        class Trainer(transformers.Trainer):
            pass

        trl.SFTTrainer = Trainer
        cp.patch_sft_trainer(install_cp_methods = True)
        trainer = cp._bind_cp_methods(object.__new__(Trainer))
        trainer._context_parallel_manager = manager
        trainer.args = transformers.TrainingArguments(
            output_dir = out_dir,
            per_device_train_batch_size = 1,
            dataloader_num_workers = 2,
            remove_unused_columns = False,
            use_cpu = True,
            seed = 0,
            report_to = [],
        )
        trainer.accelerator = Accelerator(cpu = True)
        trainer.accelerator.state.device_mesh = manager.device_mesh
        trainer.data_collator = transformers.default_data_collator
        trainer.train_dataset = RandomCropDataset()
        trainer._train_batch_size = 1
        transformers.set_seed(0)
        loader = trainer.get_train_dataloader()
        rows = [batch["input_ids"][0].tolist() for batch in loader]
        # Resuming rebuilds the loader from the prepared one (accelerate.skip_first_batches).
        from accelerate import skip_first_batches

        resumed = [batch["input_ids"][0].tolist() for batch in skip_first_batches(loader, 1)]
        gathered = [None] * WORLD
        dist.all_gather_object(gathered, (rows, resumed))
        if rank == 0:
            with open(os.path.join(out_dir, "rows.json"), "w") as f:
                json.dump(gathered, f)
    finally:
        dist.destroy_process_group()


def test_cp_peers_share_worker_random_transforms(tmp_path):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    mp.spawn(_worker, args = (free_port(), str(tmp_path)), nprocs = WORLD, join = True)
    gathered = json.loads((tmp_path / "rows.json").read_text())
    rows = [r for r, _ in gathered]
    resumed = [r for _, r in gathered]
    samples = [[row[0] // 1000 for row in r] for r in rows]
    # accelerate already hands cp peers the same samples, and dp groups different ones.
    assert samples[0] == samples[1] and samples[2] == samples[3], samples
    assert sorted(samples[0] + samples[2]) == list(range(ROWS)), samples
    # The random crop of each sample must match on cp peers too.
    assert rows[0] == rows[1], (rows[0], rows[1])
    assert rows[2] == rows[3], (rows[2], rows[3])
    assert resumed[0] == resumed[1] and resumed[2] == resumed[3], resumed
    assert len(resumed[0]) == len(rows[0]) - 1
    # Different dp groups keep different worker seeds (crops are not all forced equal).
    offsets = lambda r: [row[0] % 1000 for row in r]
    assert offsets(rows[0]) != offsets(rows[2]) or ROWS < 4


def _guard_worker(rank, port, out_dir):
    _accelerator_less_import()
    os.environ.update(
        RANK = str(rank),
        WORLD_SIZE = str(CP),
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
    )
    dist.init_process_group("gloo", rank = rank, world_size = CP)
    try:
        from unsloth import context_parallel as cp

        cp.DEVICE_TYPE_TORCH = "cpu"
        manager = cp.ContextParallelManager(CP, "ulysses")
        ids = torch.arange(CROP).reshape(1, CROP)
        cp._check_same_batch({"input_ids": ids, "labels": ids.clone()}, manager)
        outcome = "same batch passed"
        try:
            cp._check_same_batch({"input_ids": ids + rank, "labels": ids.clone()}, manager)
            outcome += ", different batch passed"
        except RuntimeError as error:
            outcome += (
                ", different batch raised" if "different batches" in str(error) else str(error)
            )
        with open(os.path.join(out_dir, f"guard_{rank}.txt"), "w") as f:
            f.write(outcome)
    finally:
        dist.destroy_process_group()


def test_cp_first_step_batch_guard(tmp_path):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    mp.spawn(_guard_worker, args = (free_port(), str(tmp_path)), nprocs = CP, join = True)
    for rank in range(CP):
        text = (tmp_path / f"guard_{rank}.txt").read_text()
        assert text == "same batch passed, different batch raised", text
