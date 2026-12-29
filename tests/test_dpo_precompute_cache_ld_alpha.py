# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LD-DPO reference log-probs depend on ld_alpha, which TRL's cache key omits."""

import os
import types

import pytest
import torch

datasets = pytest.importorskip("datasets")
from datasets import Dataset, concatenate_datasets  # noqa: E402
from datasets.fingerprint import Hasher  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import unsloth.models.rl as rl  # noqa: E402

# trl 1.19.0 trainer/dpo_trainer.py DPOTrainer._precompute_ref_logps, verbatim.
_TRL_SOURCE = """
class DPOTrainer:
    def _precompute_ref_logps(self, dataset: Dataset, name: str, batch_size: int) -> Dataset:
        if isinstance(dataset, IterableDataset):
            raise ValueError(
                "`precompute_ref_log_probs=True` is not supported with IterableDataset. Please use a map-style "
                "Dataset or set `precompute_ref_log_probs=False`."
            )
        model_hash = self._precompute_model_hash
        # Both inputs are rank-dependent under distributed training (ZeRO-3 shards the model), so broadcast rank 0's
        # value so all ranks share one cache file.
        fingerprint = [Hasher.hash((dataset._fingerprint, model_hash))]
        broadcast_object_list(fingerprint, from_process=0)
        fingerprint = fingerprint[0]
        cache_file = dataset._get_cache_file_path(fingerprint)

        if os.path.exists(cache_file):
            return concatenate_datasets([dataset, Dataset.from_file(cache_file)], axis=1)

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            shuffle=False,
        )
        data_loader = self.accelerator.prepare(dataloader)

        # This runs before the parent class prepares the model in `train`, so with DeepSpeed the parameters are still
        # on CPU (ZeRO-1/2) and sharded (ZeRO-3). Wrap the model in an inference engine to place and gather them. Build
        # it once and reuse it across precompute passes (train, eval, and later `evaluate` calls)
        if self.ref_model is None and self.is_deepspeed_enabled:
            if self._precompute_engine is None:
                self._precompute_engine = prepare_deepspeed(self.model, self.accelerator)
            model = self._precompute_engine
        else:
            model = self.ref_model or self.model

        ref_chosen_logps = []
        ref_rejected_logps = []
        for padded_batch in tqdm(
            iterable=data_loader,
            desc=f"Computing reference log probs for {name} dataset",
            disable=bool(os.environ.get("TQDM_DISABLE", "")),
        ):
            ref_chosen_logp, ref_rejected_logp = self.compute_ref_log_probs(model, padded_batch)
            ref_chosen_logp, ref_rejected_logp = self.accelerator.gather_for_metrics(
                (ref_chosen_logp, ref_rejected_logp)
            )
            ref_chosen_logps.append(ref_chosen_logp.cpu())
            ref_rejected_logps.append(ref_rejected_logp.cpu())

        ref_chosen_logps = torch.cat(ref_chosen_logps)
        ref_rejected_logps = torch.cat(ref_rejected_logps)

        if self.accelerator.is_main_process:

            def add_ref_logps(batch, indices):
                return {
                    "ref_chosen_logps": ref_chosen_logps[indices],
                    "ref_rejected_logps": ref_rejected_logps[indices],
                }

            dataset.map(
                add_ref_logps,
                with_indices=True,
                batched=True,
                remove_columns=dataset.column_names,
                new_fingerprint=fingerprint,
                cache_file_name=cache_file,
                desc=f"Caching reference log probs for {name} dataset",
            )
        self.accelerator.wait_for_everyone()

        return concatenate_datasets([dataset, Dataset.from_file(cache_file)], axis=1)
"""


def _trainer_class():
    namespace = {
        "os": os,
        "torch": torch,
        "Dataset": Dataset,
        "IterableDataset": datasets.IterableDataset,
        "DataLoader": DataLoader,
        "Hasher": Hasher,
        "broadcast_object_list": lambda objects, from_process = 0: objects,
        "concatenate_datasets": concatenate_datasets,
        "tqdm": lambda iterable, **kwargs: iterable,
        "prepare_deepspeed": None,
    }
    exec(_TRL_SOURCE, namespace)

    class Trainer(namespace["DPOTrainer"]):
        def __init__(self, ld_alpha):
            self.args = types.SimpleNamespace(
                ld_alpha = ld_alpha, dataloader_num_workers = 0, dataloader_pin_memory = False
            )
            self.ld_alpha = ld_alpha
            self.accelerator = types.SimpleNamespace(
                prepare = lambda loader: loader,
                gather_for_metrics = lambda tensors: tensors,
                is_main_process = True,
                wait_for_everyone = lambda: None,
            )
            self.data_collator = None
            self.ref_model = None
            self.model = object()
            self.is_deepspeed_enabled = False
            self._precompute_model_hash = "same-model"

        def compute_ref_log_probs(self, model, batch):
            scale = 1.0 if self.ld_alpha is None else self.ld_alpha
            x = batch["x"].to(torch.float32)
            return -x * scale, -2 * x * scale

    return Trainer


def _dataset(tmp_path):
    Dataset.from_dict({"x": [1, 2, 3, 4]}).save_to_disk(str(tmp_path / "data"))
    return datasets.load_from_disk(str(tmp_path / "data"))


def _ref(trainer_cls, ld_alpha, dataset):
    out = trainer_cls(ld_alpha)._precompute_ref_logps(dataset, "train", 2)
    return out["ref_chosen_logps"]


def test_ld_alpha_changes_the_reference_cache(tmp_path):
    trainer_cls = _trainer_class()
    dataset = _dataset(tmp_path)
    # TRL alone: the second ld_alpha reads the first one's file.
    assert _ref(trainer_cls, 0.5, dataset) == [-0.5, -1.0, -1.5, -2.0]
    assert _ref(trainer_cls, 0.25, dataset) == [-0.5, -1.0, -1.5, -2.0]

    rl._wrap_dpo_precompute_cache_key(trainer_cls)
    wrapped = trainer_cls._precompute_ref_logps
    rl._wrap_dpo_precompute_cache_key(trainer_cls)
    assert trainer_cls._precompute_ref_logps is wrapped
    dataset = _dataset(tmp_path / "fresh")
    fingerprint = dataset._fingerprint
    assert _ref(trainer_cls, 0.5, dataset) == [-0.5, -1.0, -1.5, -2.0]
    assert _ref(trainer_cls, 0.25, dataset) == [-0.25, -0.5, -0.75, -1.0]
    assert _ref(trainer_cls, 0.5, dataset) == [-0.5, -1.0, -1.5, -2.0]
    assert dataset._fingerprint == fingerprint
    # Without LD-DPO the key, and so every existing cache, is TRL's own.
    assert _ref(trainer_cls, None, dataset) == [-1.0, -2.0, -3.0, -4.0]
    assert dataset._fingerprint == fingerprint


@pytest.mark.parametrize("name", ["compute_ref_log_probs", "compute_reference_log_probs"])
@pytest.mark.parametrize("precompute", [True, False])
def test_precomputed_reference_is_scored_without_attention_dropout(name, precompute):
    seen = []
    trainer_cls = type(
        "Trainer", (), {name: lambda self, batch: seen.append(self.model[0].training) or batch}
    )
    rl._wrap_precompute_attention_dropout(trainer_cls)
    scorer = getattr(trainer_cls, name)
    rl._wrap_precompute_attention_dropout(trainer_cls)
    assert getattr(trainer_cls, name) is scorer

    trainer = trainer_cls()
    trainer.args = types.SimpleNamespace(precompute_ref_log_probs = precompute)
    trainer.model = torch.nn.Sequential(torch.nn.Identity()).train()
    trainer.model[0].attention_dropout = 0.1
    assert getattr(trainer, name)("batch") == "batch"
    # Without precomputing, TRL scores the reference inside the training step, in training mode.
    assert seen == [not precompute] and trainer.model[0].training
