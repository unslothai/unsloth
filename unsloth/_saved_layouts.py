# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import errno
import functools
import inspect
import json
import logging
import os
import re
import shutil
from contextlib import contextmanager

__all__ = ["install"]

# Imports nothing of Unsloth: save.py needs the GPU modules, which a CPU without Triton cannot import.
logger = logging.getLogger(__name__)

_WEIGHTS_BEFORE = "weights_before_this_save"
# What a save moves aside stays on the computer.
_LOCAL_ONLY = [f"{_WEIGHTS_BEFORE}/*", "lora_adapter_before_merge*/*"]
_LOCAL_ONLY += [f"*/{pattern}" for pattern in _LOCAL_ONLY]


def _has_every_shard(directory, name):
    if not name.endswith(".json"):
        return True
    with open(os.path.join(directory, name), encoding = "utf-8") as f:
        shards = set(json.load(f).get("weight_map", {}).values())
    return all(os.path.isfile(os.path.join(directory, shard)) for shard in shards)


@contextmanager
def _replaces_the_other_layout(save_directory, variant = None):
    """Moves aside old files a loader would read before this save's; never deletes them, they can be the user's."""
    directory, infix = os.fspath(save_directory), f".{variant}" if variant else ""
    safe = (f"model{infix}.safetensors", f"model.safetensors.index{infix}.json")
    pickled = (f"pytorch_model{infix}.bin", f"pytorch_model.bin.index{infix}.json")
    shard = re.compile(rf"model{re.escape(infix)}-\d{{5}}-of-\d{{5}}\.safetensors")

    def stamps():
        found = {}
        for name in os.listdir(directory) if os.path.isdir(directory) else ():
            if name not in safe + pickled and not shard.fullmatch(name):
                continue
            try:
                stat = os.stat(os.path.join(directory, name))
            except OSError:
                continue
            found[name] = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        return found

    before = stamps()
    yield
    after = stamps()
    new = {name for name in after if after[name] != before.get(name)}
    written = new.intersection(safe + pickled)
    if len(written) != 1 or not _has_every_shard(directory, *written):
        return
    if written.issubset(safe):
        others = [name for name in safe if name in after.keys() - new]
    else:  # some readers take every safetensors file of a folder
        others = sorted(after.keys() - new)
    if not others:
        return
    target = os.path.join(directory, _WEIGHTS_BEFORE)
    for name in others:
        try:
            os.makedirs(target, exist_ok = True)
            try:
                os.replace(os.path.join(directory, name), os.path.join(target, name))
            except FileNotFoundError:
                continue  # another process that saves the same model moved it
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.move(os.path.join(directory, name), os.path.join(target, name))
        except OSError as error:
            logger.warning(
                f"Unsloth: {os.path.join(directory, name)} from before this save could not be moved ({error}). Delete "
                "it, or Transformers may load it instead of this save."
            )
            return
    print(
        f"Unsloth: {directory} held {', '.join(others)} from before this save, which a loader could take instead of it. "
        f"Moved to {target}, which can be deleted."
    )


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
        variant = given.get("variant") or given.get("kwargs", {}).get("variant")
        with _replaces_the_other_layout(save_directory, variant):
            return original(self, save_directory, *args, **kwargs)

    save_pretrained._unsloth_replaces_the_other_layout = True
    PreTrainedModel.save_pretrained = save_pretrained
