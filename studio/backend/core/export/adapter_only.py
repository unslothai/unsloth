# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Loads a LoRA onto a base model that has no weights, for an export that writes only the adapter."""

import contextlib
import copy
import json
import os

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_ADAPTER_TENSORS = (".lora_A.weight", ".lora_B.weight")


def base_weights_unused(checkpoint_path) -> bool:
    """True for a local plain LoRA: float32 lora_A / lora_B tensors alone, which the export writes as they are.
    Residual inits (PiSSA, LoftQ), DoRA, trained tokens or modules, a changed vocabulary and an MTP head read or
    save base weights."""
    from safetensors import safe_open

    folder = str(checkpoint_path)
    if os.path.exists(os.path.join(folder, "mtp_head.safetensors")):
        return False
    try:
        with open(os.path.join(folder, "adapter_config.json"), encoding = "utf-8-sig") as f:
            config = json.load(f)
        if (
            config.get("peft_type") != "LORA"
            or config.get("init_lora_weights", True) not in (True, False, "gaussian")
            or config.get("bias", "none") != "none"
            or any(
                config.get(key)
                for key in ("use_dora", "modules_to_save", "trainable_token_indices")
            )
        ):
            return False
        weights = os.path.join(folder, "adapter_model.safetensors")
        with safe_open(weights, framework = "pt") as tensors:
            names = list(tensors.keys())
            return bool(names) and all(
                name.endswith(_ADAPTER_TENSORS) and tensors.get_slice(name).get_dtype() == "F32"
                for name in names
            )
    except Exception:  # noqa: BLE001 - unreadable here: the full load says why
        return False


def export_reads_base(model) -> bool:
    """True when PEFT also saves the base embeddings (a LoRA on them, or their size changed), or when a GGUF LoRA
    multiplies Gemma 4's per-expert scales into the experts' LoRA."""
    from peft.utils.save_and_load import get_peft_model_state_dict

    names = list(get_peft_model_state_dict(model))
    if not all(name.endswith(_ADAPTER_TENSORS) for name in names):
        return True
    return any(".experts." in name for name in names) and any(
        name.endswith(".router.per_expert_scale") for name, _ in model.named_parameters()
    )


def _is_expanded(tensor) -> bool:
    return tensor.device.type != "meta" and tensor.numel() > 1 and not any(tensor.stride())


class _KeepExpanded(TorchDispatchMode):
    """A cast, move or copy of an expanded zero stays one, where torch would write it out in full. Zeroing a part of it,
    as Unsloth does with the padding row, changes nothing, where torch would refuse."""

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs = kwargs or {}
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.clone.default):
            source = args[0]
            if _is_expanded(source):
                kwargs = {key: value for key, value in kwargs.items() if key != "memory_format"}
                return func(source[(slice(1),) * source.ndim], **kwargs).expand(source.shape)
        if func is torch.ops.aten.fill_.Tensor:
            target, value = args
            if _is_expanded(target) and not value and not target[(0,) * target.ndim]:
                return target
        return func(*args, **kwargs)


@contextlib.contextmanager
def base_without_weights():
    """Inside, transformers builds a model from its config and no weights are downloaded or read. Every parameter is
    one zero expanded to its shape: it takes no memory, whatever dtype or device it moves to. torch may refuse to write to it.
    Only for the export worker's own process: it replaces transformers' loader."""
    from accelerate import init_empty_weights
    from transformers import PreTrainedModel
    from unsloth_zoo import hf_xet_fallback

    load = PreTrainedModel.__dict__["from_pretrained"]
    # Unsloth fetches a Hub base's files with this first, and raises when they lack the weights.
    download = hf_xet_fallback.snapshot_download_with_xet_fallback

    def build(
        cls,
        pretrained_model_name_or_path,
        *args,
        config,
        dtype = None,
        torch_dtype = None,
        attn_implementation = None,
        quantization_config = None,
        **kwargs,
    ):
        if not cls.__module__.startswith(("transformers.", "unsloth")):
            raise NotImplementedError(f"{cls.__name__} is custom code")
        dtype = dtype if dtype is not None else torch_dtype
        if not isinstance(dtype, torch.dtype):
            dtype = getattr(config, "dtype", None) or torch.float32
        attention = {"attn_implementation": attn_implementation} if attn_implementation else {}
        with init_empty_weights(include_buffers = False):
            model = cls._from_config(copy.deepcopy(config), dtype = dtype, **attention)
        if quantization_config is not None:
            model.config.quantization_config = quantization_config
        for module in model.modules():
            for name, param in module._parameters.items():
                if param is not None:
                    zero = torch.zeros((), dtype = param.dtype).expand(param.shape)
                    module._parameters[name] = torch.nn.Parameter(
                        zero, requires_grad = param.requires_grad
                    )
        model.tie_weights()
        return model.eval()

    PreTrainedModel.from_pretrained = classmethod(build)
    hf_xet_fallback.snapshot_download_with_xet_fallback = lambda *args, **kwargs: None
    try:
        with _KeepExpanded():
            yield
    finally:
        PreTrainedModel.from_pretrained = load
        hf_xet_fallback.snapshot_download_with_xet_fallback = download


def base_is_out_of_reach(error) -> bool:
    """The Hub has no such base, or not for this token: loading its weights would only ask again."""
    from huggingface_hub.errors import RepositoryNotFoundError  # GatedRepoError is one too

    while error is not None:
        if isinstance(error, RepositoryNotFoundError):
            return True
        error = error.__cause__ or error.__context__
    return False
