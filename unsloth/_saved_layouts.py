# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import inspect

__all__ = ["install"]

# What a save moves aside stays on the computer.
_LOCAL_ONLY = ["weights_before_this_save/*", "lora_adapter_before_merge*/*"]


def install():
    """save_pretrained of Transformers into a folder with an older save: it removes old shards, but neither an old
    single file, which is then loaded before the new shards, nor an old index of shards that are gone."""
    from huggingface_hub.utils import DEFAULT_IGNORE_PATTERNS
    from transformers import PreTrainedModel

    # The Trainer uploads its whole folder.
    DEFAULT_IGNORE_PATTERNS.extend(p for p in _LOCAL_ONLY if p not in DEFAULT_IGNORE_PATTERNS)
    original = PreTrainedModel.save_pretrained
    if getattr(original, "_unsloth_replaces_the_other_layout", False):
        return
    signature = inspect.signature(original)

    @functools.wraps(original)
    def save_pretrained(self, save_directory, *args, **kwargs):
        given = signature.bind(self, save_directory, *args, **kwargs).arguments
        if not given.get("is_main_process", True):
            return original(self, save_directory, *args, **kwargs)
        from .save import _replaces_the_other_layout

        variant = given.get("variant") or given.get("kwargs", {}).get("variant")
        with _replaces_the_other_layout(save_directory, variant):
            return original(self, save_directory, *args, **kwargs)

    save_pretrained._unsloth_replaces_the_other_layout = True
    PreTrainedModel.save_pretrained = save_pretrained
