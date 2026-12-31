# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Streamed batches with pictures reach the model whole.

For a streamed dataset Accelerate makes the batches in one process and cuts every tensor to that process's number of
rows, even with a single process. Pixels have no row per text: a Qwen3-VL picture is hundreds of patches.
"""

import functools
import logging

__all__ = ["keep_streamed_pictures_whole"]


def _reads_pictures(collator):
    """Vision collators of Unsloth and TRL, their subclasses, and the one that picks between text and pictures."""
    collator = getattr(collator, "media", None) or collator
    names = [cls.__name__ for cls in type(collator).__mro__]
    return any("Vision" in name and "Collator" in name for name in names)


def keep_streamed_pictures_whole(Trainer):
    """Each process makes its own batches if they hold pictures, as it does for datasets that are not streamed."""

    def whole(original):
        @functools.wraps(original)
        def get_dataloader(self, *args, **kwargs):
            config = getattr(getattr(self, "accelerator", None), "dataloader_config", None)
            dispatch = getattr(config, "dispatch_batches", False)
            if dispatch is False or not _reads_pictures(getattr(self, "data_collator", None)):
                return original(self, *args, **kwargs)
            if dispatch:
                logging.getLogger("unsloth").warning(
                    "Unsloth: dispatch_batches = True cuts pictures by the number of rows, so it is off for this vision "
                    "dataset: each process makes its own batches."
                )
            config.dispatch_batches = False
            try:
                return original(self, *args, **kwargs)
            finally:
                config.dispatch_batches = dispatch

        get_dataloader._unsloth_pictures_whole = True
        return get_dataloader

    for name in ("get_train_dataloader", "get_eval_dataloader", "get_test_dataloader"):
        original = getattr(Trainer, name, None)
        if original is not None and not getattr(original, "_unsloth_pictures_whole", False):
            setattr(Trainer, name, whole(original))
