# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""train_sampling_strategy = "batch_rebalance" under standalone context parallelism, CPU gloo ranks.

transformers builds BatchRebalanceSampler from the global world size and rank and then turns off
accelerate's sharding, so context parallel peers drew different rows and the first step stopped on the
"different batches" guard. Peers must read the same rows, data ranks must split every epoch between
them, and each epoch must reshuffle.
"""

from __future__ import annotations

import json
import os

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
pytest.importorskip("accelerate")
transformers = pytest.importorskip("transformers")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip(
        reason = "torch.distributed gloo backend unavailable; the test spawns CPU gloo ranks",
        allow_module_level = True,
    )

CP = 2
LENGTHS = [15, 21, 27, 19, 12, 16, 31, 21, 13, 16, 17, 25, 21, 22, 11, 13]
EPOCHS = 2


def _accelerator_less_import():
    # Spawned ranks skip conftest, whose CUDA spoof lets `import unsloth` run on CPU-only runners.
    if torch.cuda.is_available():
        return
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent / "conftest.py"
    spec = importlib.util.spec_from_file_location("_unsloth_tests_conftest", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _collate(rows):
    return {"idx": torch.tensor([row["idx"] for row in rows])}


def _worker(rank, world, port, out_dir, kind):
    _accelerator_less_import()
    os.environ.update(
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_WORLD_SIZE = str(world),
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        ACCELERATE_USE_CPU = "true",
    )
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        import trl
        from accelerate import Accelerator
        from unsloth import context_parallel as cp

        cp.DEVICE_TYPE_TORCH = "cpu"
        manager = cp.ContextParallelManager(CP, "ulysses")

        class Trainer(transformers.Trainer):
            pass

        if kind == "sft":
            trl.SFTTrainer = Trainer
            cp.patch_sft_trainer(install_cp_methods = True)
        else:
            cp.patch_rl_trainer(Trainer, "dpo_trainer")
        trainer = cp._bind_cp_methods(object.__new__(Trainer))
        trainer._context_parallel_manager = manager
        trainer.args = transformers.TrainingArguments(
            output_dir = out_dir,
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 2,
            train_sampling_strategy = "batch_rebalance",
            dataloader_num_workers = 0,
            remove_unused_columns = False,
            use_cpu = True,
            seed = 3407,
            report_to = [],
        )
        trainer.accelerator = Accelerator(cpu = True)
        trainer.accelerator.state.device_mesh = manager.device_mesh
        trainer.data_collator = _collate
        trainer.train_dataset = [
            {"input_ids": list(range(n)), "idx": i} for i, n in enumerate(LENGTHS)
        ]
        trainer.processing_class = None
        trainer._train_batch_size = 2
        loader = trainer.get_train_dataloader()
        epochs = []
        for epoch in range(EPOCHS):
            # What Trainer's epoch loop does before iterating.
            if hasattr(loader, "set_epoch"):
                loader.set_epoch(epoch)
            inner = getattr(getattr(loader, "batch_sampler", None), "batch_sampler", None)
            if hasattr(inner, "set_epoch"):
                inner.set_epoch(epoch)
            epochs.append([batch["idx"].tolist() for batch in loader])
        gathered = [None] * world
        dist.all_gather_object(gathered, epochs)
        if rank == 0:
            with open(os.path.join(out_dir, "rows.json"), "w") as f:
                json.dump(gathered, f)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    "train_sampling_strategy"
    not in getattr(transformers.TrainingArguments, "__dataclass_fields__", {}),
    reason = "this transformers has no train_sampling_strategy = 'batch_rebalance'",
)
@pytest.mark.parametrize("kind", ["sft", "dpo"])
@pytest.mark.parametrize("world", [2, 4])
def test_cp_peers_share_rebalanced_batches(tmp_path, world, kind):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    mp.spawn(_worker, args = (world, free_port(), str(tmp_path), kind), nprocs = world, join = True)
    gathered = json.loads((tmp_path / "rows.json").read_text())
    dp = world // CP
    # Ranks [0, 1] are one cp group, [2, 3] the next: every peer reads its group's rows.
    for group in range(dp):
        first = group * CP
        for peer in range(first + 1, first + CP):
            assert gathered[peer] == gathered[first], (first, peer, gathered)
    groups = [gathered[group * CP] for group in range(dp)]
    updates = len(LENGTHS) // (2 * 2 * dp)
    for epoch in range(EPOCHS):
        seen = []
        for rows in groups:
            # Two micro-batches (gradient accumulation) per update on every data rank.
            assert len(rows[epoch]) == 2 * updates, rows[epoch]
            seen += [i for batch in rows[epoch] for i in batch]
        assert sorted(seen) == list(range(len(LENGTHS))), (epoch, seen)
    assert groups[0][0] != groups[0][1], "every epoch replayed the first epoch's order"
