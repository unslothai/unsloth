# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Stops a multi-GPU run in which one rank could not build Unsloth's trainer and would train with TRL's own.

The two make different collective calls, so the run would hang without a message."""

import inspect
import os
from datetime import timedelta

import torch.distributed as dist

__all__ = ["several_ranks", "trainer_class_of", "watch_trainer_class"]

_WAIT = timedelta(minutes = 10)


def several_ranks():
    try:
        if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
            return True
    except ValueError:
        pass
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def trainer_class_of(module, trainer_file):
    prefix = trainer_file.split("_")[0]
    names = [
        name
        for name in dir(module)
        if name.endswith("Trainer")
        and name != "Trainer"
        and not name.startswith("_")
        and prefix in name.lower()
    ]
    return getattr(module, names[0]) if len(names) == 1 else None


def watch_trainer_class(
    trainer_class,
    trainer_file,
    error = None,
):
    """error: why this rank could not build Unsloth's trainer from this class."""
    if not isinstance(trainer_class, type) or not several_ranks():
        return
    if "_unsloth_same_trainer" in vars(trainer_class):
        return
    trainer_class._unsloth_same_trainer = trainer_file
    kind = "Unsloth" if trainer_class.__name__.startswith("Unsloth") else "TRL"
    original = trainer_class.__new__
    original = getattr(
        original, "_unsloth_original", original
    )  # a watched base compares nothing here

    # Not __init__: what wraps that talks to the other ranks before it calls the trainer's own.
    def __new__(cls, *args, **kwargs):
        if args or kwargs:  # copy and pickle pass none
            _compare(trainer_class.__name__, trainer_file, kind, error)
        if original is object.__new__:
            return original(cls)
        return original(cls, *args, **kwargs)

    # inspect.signature(trainer) reads __new__ first.
    __new__.__signature__ = inspect.signature(trainer_class.__init__)
    __new__._unsloth_original = original
    trainer_class.__new__ = staticmethod(__new__)


def _compare(name, trainer_file, kind, error):
    """Through the store, not a collective: only a rank whose build failed waits for the others."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() < 2:
        return
    rank = dist.get_rank()
    try:
        store = dist.distributed_c10d._get_default_store()
        keys = [f"unsloth/{trainer_file}/{r}" for r in range(dist.get_world_size())]
        store.set(keys[rank], kind)
        if error is None:
            return
        store.wait([key for key in keys if key != keys[rank]], _WAIT)
        others = [r for r, key in enumerate(keys) if store.get(key) == b"Unsloth"]
    except Exception:
        return  # nobody to compare with: train as a single process would
    if others:
        raise RuntimeError(
            f"Unsloth: rank {rank} could not build Unsloth's {name} and would train with TRL's own, but rank "
            f"{', '.join(map(str, others))} trains with Unsloth's: they would wait for each other forever. Install the "
            "same packages for every rank, and keep files named like a package (gguf.py, trl.py) out of the folder it "
            f"starts in. The error on rank {rank}: {' '.join(error.split())[:300]}"
        )
