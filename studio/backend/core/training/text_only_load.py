# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Text-only training: checkpoints keep the decoder's layer names; the finished LoRA gets the full model's."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

_PEFT_PREFIX = "base_model.model."
_FULL, _TEXT, _WRAPPER = "model.language_model.", "model.", "language_model."
# Llama 4 wraps the whole causal LM, lm_head included.
_WRAPS_CAUSAL_LM = ("llama4_text",)
_LORA_FILES = ("adapter_model.safetensors", "adapter_model.bin")
# Core's record that Unsloth's faster PiSSA start made this LoRA, valid only for the file with this hash. Without it a
# reload uses PEFT's PiSSA start, which gives other base weights.
_PISSA_RECORD = "unsloth_lora_init.json"


def _adapter_keys(folder: Path) -> list:
    path = next((folder / name for name in _LORA_FILES if (folder / name).is_file()), None)
    if path is None:
        return []
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework = "np") as state:
            return list(state.keys())
    import torch

    return list(torch.load(path, map_location = "cpu", weights_only = True))


def checkpoint_allows_text_only(checkpoint: Optional[str]) -> bool:
    if not checkpoint:
        return True
    from core.training.resume import get_resume_checkpoint_path

    try:
        keys = _adapter_keys(Path(get_resume_checkpoint_path(checkpoint) or checkpoint))
    except Exception:
        return False
    return bool(keys) and not any(_WRAPPER in key for key in keys)


def loaded_text_decoder(model, text_only: bool) -> bool:
    config = getattr(model, "config", None)
    return (
        text_only
        and str(getattr(config, "model_type", "")).endswith("_text")
        and not any("language_model" in name for name, _ in model.named_modules())
    )


def _full_name(name: str, wrapped: bool = False) -> str:
    if wrapped:
        return _WRAPPER + name if name.startswith((_TEXT, "lm_head")) else name
    return _FULL + name[len(_TEXT) :] if name.startswith(_TEXT) else name


def _full_target_modules(
    targets,
    keys,
    target_parameters = (),
):
    """A PEFT regex: the same layers of the decoder only, since a bare `q_proj` is in a vision tower too."""
    if isinstance(targets, str):
        # PEFT refuses a module that `target_parameters` already trains.
        stacks = tuple(name.rpartition(".")[0] for name in target_parameters or ())
        paths = {
            key.split(".lora_", 1)[0].split(".base_layer", 1)[0].removeprefix(_PEFT_PREFIX)
            for key in keys
            if ".lora_" in key
        }
        targets = {path for path in paths if not (stacks and path.endswith(stacks))}
    if not targets:
        return None if targets is None else []
    names = sorted({target.removeprefix(_TEXT) for target in targets})
    inner = "|".join(re.escape(name) for name in names if name != "lm_head")
    pattern = rf"(?:.*\.)?language_model\.(?:.*\.)?(?:{inner})"
    return f"{pattern}|(?:.*\\.)?lm_head" if "lm_head" in names else pattern


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _pissa_record(folder: Path, weights: Path) -> Optional[dict]:
    """The record if it belongs to these weights: one that another save left behind must stay invalid."""
    try:
        record = json.loads((folder / _PISSA_RECORD).read_text(encoding = "utf-8"))
        return record if record["sha256"] == _sha256(weights) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def name_layers_as_full_model(folder: str, model_type: str = "") -> bool:
    folder = Path(folder)
    weights, config_path = folder / _LORA_FILES[0], folder / "adapter_config.json"
    if not weights.is_file() or not config_path.is_file():
        return False
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(str(weights), framework = "pt") as state:
        metadata = state.metadata()
        tensors = {key: state.get_tensor(key) for key in state.keys()}
    if any(_WRAPPER in key for key in tensors):
        return False
    wrapped = model_type in _WRAPS_CAUSAL_LM
    renamed = {
        _PEFT_PREFIX + _full_name(key.removeprefix(_PEFT_PREFIX), wrapped): value
        for key, value in tensors.items()
    }
    config = json.loads(config_path.read_text(encoding = "utf-8"))
    parameters = config.get("target_parameters")
    config["target_modules"] = _full_target_modules(
        config.get("target_modules"), tensors, parameters
    )
    for field in ("target_parameters", "modules_to_save"):
        # A bare `lm_head` matches in either layout.
        if config.get(field):
            config[field] = [
                _full_name(name, wrapped) if name.startswith(_TEXT) else name
                for name in config[field]
            ]
    record = _pissa_record(folder, weights)
    new_weights, new_config = folder / "adapter_model.tmp", folder / "adapter_config.tmp"
    new_record = folder / "unsloth_lora_init.tmp"
    try:
        save_file(renamed, str(new_weights), metadata = metadata)
        new_config.write_text(json.dumps(config, indent = 2), encoding = "utf-8")
        if record is not None:
            # The same LoRA under other names.
            record = json.dumps({**record, "sha256": _sha256(new_weights)})
            new_record.write_text(record, encoding = "utf-8")
        os.replace(new_weights, weights)
        os.replace(new_config, config_path)
        if record is not None:
            os.replace(new_record, folder / _PISSA_RECORD)
    finally:
        new_record.unlink(missing_ok = True)
        new_weights.unlink(missing_ok = True)
        new_config.unlink(missing_ok = True)
    return True
