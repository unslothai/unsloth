# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Text-only runs of a vision or audio model keep the frozen weights of its towers in host RAM instead of on the GPU:
after a `text_only = True` load whose family has no text model of its own (Qwen2.5-VL, Qwen3-VL, Mistral 3, ...), and
from the start of training on a dataset without images or audio. The model stays whole, so LoRA files and exports are the
same, and the first image or audio that reaches a tower moves the weights back. UNSLOTH_MEDIA_TOWERS_IN_RAM=0 turns it
off."""

from __future__ import annotations

import functools
import os

import torch

__all__ = [
    "keep_media_towers_in_ram",
    "keep_media_towers_in_ram_for_training",
    "towers_in_ram",
]

_ATTR = "_unsloth_media_towers"
_NAMES = (
    "vision",
    "visual",
    "image",
    "audio",
    "speech",
    "video",
    "tower",
    "projector",
    "connector",
)
_MIN_BYTES = 64 << 20


def _base_model(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def towers_in_ram(model):
    """The towers whose weights wait in RAM. Text never reads them, so a check of the model's devices skips them."""
    keeper = getattr(_base_model(model), "__dict__", {}).get(_ATTR)
    return [] if keeper is None else keeper.towers


def _towers(model):
    """[(name, module)] beside the text decoder: next to a module on the path to the token embedding."""
    table = model.get_input_embeddings()
    path = next((name for name, module in model.named_modules() if module is table), None)
    if not path:
        return []
    parts = path.split(".")[:-1]
    towers = []
    # The last part holds the table itself: beside it are the decoder's own modules.
    for depth in range(len(parts)):
        parent = model.get_submodule(".".join(parts[:depth]))
        for name, child in parent.named_children():
            if name != parts[depth] and any(part in name.lower() for part in _NAMES):
                towers.append((".".join([*parts[:depth], name]), child))
    return towers


def _movable(param):
    return (
        type(param) is torch.nn.Parameter
        and type(param.data) is torch.Tensor
        and param.device.type not in ("cpu", "meta")
    )


def _frozen_weights(model, towers, at_load):
    """The towers' plain weights, each once; none when a tower is trained itself or is not one plain model's part."""
    inside = {id(param) for _, tower in towers for param in tower.parameters()}
    shared = {
        id(param)
        for name, param in model.named_parameters(remove_duplicate = False)
        if not any(name.startswith(tower + ".") for tower, _ in towers)
    }
    if inside & shared:
        return []
    weights = {}
    for _, tower in towers:
        if any(hasattr(module, "_hf_hook") for module in tower.modules()):
            return []
        for name, param in tower.named_parameters():
            if param.requires_grad and not at_load:
                if "lora_" in name:
                    continue
                return []
            if _movable(param):
                weights[id(param)] = param
    return list(weights.values())


class _MoveBack:
    """Forward pre-hook of every tower. A class, so that a deepcopy of the model gets hooks on its own towers."""

    def __init__(self, model, hosts, towers, device, size):
        self.model, self.hosts, self.towers = model, hosts, towers
        self.device, self.size, self.handles = device, size, []
        for tower in towers:
            for module in (tower, *tower.children()):
                self.handles.append(module.register_forward_pre_hook(self, with_kwargs = True))
            tower._unsloth_media_tower_in_ram = True

    def move_back(self, why):
        self._to_gpu(
            lambda param: True
        )  # first: out of memory here must leave the hooks for a retry
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for tower in self.towers:
            tower._unsloth_media_tower_in_ram = False
        self.model.__dict__.pop(_ATTR, None)
        for host in self.hosts:
            host._unsloth_media_in_ram = False
        print(
            f"Unsloth: {why}: moved the vision / audio weights ({self.size}) from RAM back to the GPU."
        )

    def _to_gpu(self, wanted):
        # generate() runs in inference mode, whose tensors a later training step could not use.
        with torch.inference_mode(False), torch.no_grad():
            for tower in self.towers:
                for param in tower.parameters():
                    if param.device.type == "cpu" and wanted(param):
                        param.data = param.data.to(self.device)

    def has_lora_on_gpu(self):
        return any(
            "lora_" in name and param.device.type != "cpu"
            for tower in self.towers
            for name, param in tower.named_parameters()
        )

    def trained_to_gpu(self):
        """LoRA made while the tower was in RAM is there too: optimizers want one device, also for a resumed state."""
        self._to_gpu(lambda param: param.requires_grad)

    def __call__(self, module, args, kwargs):
        self.move_back("An image or audio input arrived")
        # Inputs sent to `tower.device` are in RAM as well.
        move = lambda value: value.to(self.device) if isinstance(value, torch.Tensor) else value
        return tuple(map(move, args)), {name: move(value) for name, value in kwargs.items()}


def _patch_peft_merges():
    """PEFT adds the LoRA (GPU) to the weight in place, so a tower with LoRA moves back first."""
    from peft.tuners.tuners_utils import BaseTuner

    def make(original, name):
        @functools.wraps(original)
        def wrapped(self, *args, **kwargs):
            keeper = getattr(self.model, "__dict__", {}).get(_ATTR)
            merging = name == "merge_adapter" or kwargs.get("merge", args[0] if args else True)
            if keeper is not None and merging and keeper.has_lora_on_gpu():
                keeper.move_back("Merging the LoRA")
            return original(self, *args, **kwargs)

        wrapped._unsloth_media_towers = True
        return wrapped

    for name in ("_unload_and_optionally_merge", "merge_adapter"):
        original = getattr(BaseTuner, name, None)
        if original is not None and not getattr(original, "_unsloth_media_towers", False):
            setattr(BaseTuner, name, make(original, name))


def _enough_ram(size):
    try:
        import psutil
        return psutil.virtual_memory().available > 2 * size
    except Exception:
        return True


def keep_media_towers_in_ram(model, at_load = True):
    """Move the frozen weights of the vision / audio towers to host RAM. Returns the bytes moved, 0 when kept."""
    if os.environ.get("UNSLOTH_MEDIA_TOWERS_IN_RAM", "1").strip().lower() in ("0", "false", "off"):
        return 0
    from .loader_utils import is_distributed

    base = _base_model(model)
    if is_distributed() or _ATTR in getattr(base, "__dict__", {}):
        return 0
    towers = _towers(base)
    weights = _frozen_weights(base, towers, at_load) if towers else []
    size = sum(param.numel() * param.element_size() for param in weights)
    devices = {param.device for param in weights}
    if size < _MIN_BYTES or len(devices) != 1 or not _enough_ram(size):
        return 0
    from .vision import (
        _patch_trainer_move_keeps_host_embeddings,
        _pin_device_to_decoder,
        clean_gpu_cache,
    )

    # Every model class that holds a tower reports its first parameter as `.device`: the tower's.
    held = {id(tower) for _, tower in towers}
    hosts = [
        module
        for module in base.modules()
        if isinstance(getattr(type(module), "device", None), property)
        and id(module) not in held
        and any(id(child) in held for child in module.modules())
    ]
    if base not in hosts or not all(
        [_pin_device_to_decoder(host, "_unsloth_media_in_ram") for host in hosts]
    ):
        return 0
    _patch_trainer_move_keeps_host_embeddings()
    try:
        _patch_peft_merges()
    except ImportError:
        pass
    for param in weights:
        param.data = param.data.to("cpu")
    text = f"{size / 2**30:.2f} GB"
    base.__dict__[_ATTR] = _MoveBack(
        base, hosts, [tower for _, tower in towers], devices.pop(), text
    )
    clean_gpu_cache()
    print(
        f"Unsloth: Text only: the vision / audio weights ({text}) stay in RAM, not on the GPU. "
        "They move back by themselves if an image or audio arrives."
    )
    return size


def keep_media_towers_in_ram_for_training(trainer):
    """At the start of `trainer.train()`: only when every dataset is known to hold no images or audio."""
    model = getattr(trainer, "model", None)
    if not isinstance(model, torch.nn.Module):
        return 0
    keeper = _base_model(model).__dict__.get(_ATTR)
    if keeper is not None:
        keeper.trained_to_gpu()
        return 0
    if not any(map(_movable, model.parameters())):
        return 0  # all on the CPU, whose `unsloth.trainer` has none of the below
    from ..trainer import _is_text_only_dataset, _is_text_only_eval_dataset

    if (
        not hasattr(model, "get_input_embeddings")
        or getattr(model, "vllm_engine", None)
        is not None  # shares the weights: RAM would only add a copy
        or not _is_text_only_dataset(getattr(trainer, "train_dataset", None))
        or not _is_text_only_eval_dataset(getattr(trainer, "eval_dataset", None))
    ):
        return 0
    return keep_media_towers_in_ram(model, at_load = False)
