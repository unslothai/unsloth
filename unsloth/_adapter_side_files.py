# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PEFT replaces only its own two files in a used folder: drop what an earlier LoRA's save left beside them."""

import functools
import inspect
import os

__all__ = ["MTP_HEAD_FILES", "SIDE_FILES", "install"]

MTP_HEAD_FILES = ("mtp_head.safetensors", "mtp_head.json")
SIDE_FILES = (
    "unsloth_base_precision.json",
    "unsloth_gguf.json",
    "frozen_tables.json",
) + MTP_HEAD_FILES

_MARK = "_unsloth_drops_old_side_files"
_LOADED = "_unsloth_loaded_side_files"


def _version(path):
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size, info.st_ino


def _side_files(folder):
    paths = (os.path.join(os.path.realpath(folder), name) for name in SIDE_FILES)
    return {path: version for path in paths if (version := _version(path)) is not None}


def _is_rank_0():
    # Only rank 0 cleans up: a slower rank would take the head rank 0 already wrote for an earlier LoRA's.
    import torch.distributed as dist
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def loaded_from(model, folder, name):
    path = os.path.join(os.path.realpath(folder), name)
    version = _version(path)
    return version is not None and any(
        files.get(path) == version for files in vars(model).get(_LOADED, {}).values()
    )


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        # The LoRA itself is saved: a file another program holds open must not fail the save.
        print(
            f"Unsloth: {path} is from an earlier LoRA and could not be deleted ({error}). Please delete it."
        )


def install():
    """Idempotent. On the class, as trainer checkpoints, pushes and the parallel savers all end there."""
    try:
        from peft import PeftModel
    except ImportError:
        return
    save, load = PeftModel.save_pretrained, PeftModel.load_adapter
    if getattr(save, _MARK, False):
        return
    save_signature, load_signature = inspect.signature(save), inspect.signature(load)

    @functools.wraps(save)
    def save_pretrained(self, save_directory, *args, **kwargs):
        given = save_signature.bind_partial(self, save_directory, *args, **kwargs).arguments
        if not given.get("is_main_process", True) or not _is_rank_0():
            return save(self, save_directory, *args, **kwargs)
        selected = given.get("selected_adapters")
        names = list(self.peft_config if selected is None else selected)
        root, before = os.fspath(save_directory), []
        for name in names:
            folder = root if name == "default" else os.path.join(root, name)
            config = os.path.join(folder, "adapter_config.json")
            before.append((name, config, _version(config), _side_files(folder)))
        out = save(self, save_directory, *args, **kwargs)
        # A LoRA saved back where it was loaded keeps files this process did not read, as the MTP head on a CPU.
        for name, config, old, side_files in before:
            if _version(config) in (None, old):
                continue
            loaded = self.__dict__.get(_LOADED, {}).get(name, {})
            for path, version in side_files.items():
                if loaded.get(path) != version == _version(path):
                    _remove(path)
        return out

    @functools.wraps(load)
    def load_adapter(self, model_id, *args, **kwargs):
        given = load_signature.bind_partial(self, model_id, *args, **kwargs).arguments
        found, folder = {}, ""
        if isinstance(model_id, (str, os.PathLike)) and os.path.isdir(model_id):
            subfolder = {**given, **(given.get("kwargs") or {})}.get("subfolder")
            folder = os.path.realpath(os.path.join(model_id, subfolder or ""))
            found = _side_files(folder)
        out = load(self, model_id, *args, **kwargs)
        loaded = self.__dict__.setdefault(_LOADED, {})
        name = given.get("adapter_name")
        # Trainer's resume and best model continue the same LoRA; any other load replaces it.
        if any(part.startswith("checkpoint-") for part in folder.split(os.sep)[-2:]):
            found = {**loaded.get(name, {}), **found}
        loaded[name] = found
        return out

    setattr(save_pretrained, _MARK, True)
    PeftModel.save_pretrained, PeftModel.load_adapter = save_pretrained, load_adapter
