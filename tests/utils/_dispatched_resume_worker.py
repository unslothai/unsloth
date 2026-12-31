# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One process of test_dispatched_batches_resume.py: a shortened loader against the end of a whole pass."""

import importlib.util
import os
from pathlib import Path

import torch
from accelerate import PartialState
from accelerate.data_loader import prepare_data_loader
from transformers import trainer


def check(split_batches = False, streamed = False):
    def prepared():
        torch.manual_seed(321)
        rows = torch.utils.data.DataLoader(range(32), batch_size = 4, shuffle = True)
        if streamed:
            from datasets import Dataset
            rows = Dataset.from_dict({"row": list(range(32))}).to_iterable_dataset()
            rows = torch.utils.data.DataLoader(rows.with_format("torch"), batch_size = 4)
        return prepare_data_loader(
            rows,
            device = torch.device("cpu"),
            put_on_device = True,
            dispatch_batches = True,
            split_batches = split_batches,
            use_seedable_sampler = not streamed,
        )

    def rows_of(loader):
        return [(b["row"] if streamed else b).tolist() for b in loader]

    for epoch in (0, 1):
        whole = prepared()
        whole.set_epoch(epoch)
        expected = rows_of(whole)[2:]
        assert expected
        for told_first in (
            True,
            False,
        ):  # Transformers 4 tells the whole loader, 5 the shortened one.
            loader = prepared()
            if told_first:
                loader.set_epoch(epoch)
            loader = trainer.skip_first_batches(loader, 2)
            if not told_first:
                loader.set_epoch(epoch)
            assert rows_of(loader) == expected, (split_batches, streamed, epoch, told_first)


if __name__ == "__main__":
    file = Path(__file__).resolve().parents[2] / "unsloth" / "utils" / "token_budget.py"
    spec = importlib.util.spec_from_file_location("token_budget", file)
    token_budget = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(token_budget)
    token_budget.patch_length_grouped_samplers()
    state = PartialState(cpu = True)
    check()
    check(split_batches = True)
    check(streamed = True)
    assert state.num_processes == int(os.environ["WORLD_SIZE"])
    print("RESUMED", flush = True)
    state.destroy_process_group()
