# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Speed LoRAs for Wan also change biases (``.diff_b``), norms and modulations (``.diff``): base + strength * change, no alpha or rank."""

from __future__ import annotations

import contextlib
import re
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

ORIGINALS_ATTR = "_unsloth_lora_original_params"

_NORM = re.compile(
    r"^(blocks\.\d+\.)(?:(self_attn|attn1|cross_attn|attn2)\.(norm_q|norm_k|norm_k_img|norm_added_k)|(norm[23]))$"
)
_KOHYA_NORM = re.compile(r"^lora_unet__?blocks_(\d+)_(?:(self_attn|cross_attn)_)?(norm\w+)$")
_ATTN = {"self_attn": "attn1", "cross_attn": "attn2"}
_NOT_IN_BLOCKS = {
    "img_emb.proj.0": "condition_embedder.image_embedder.norm1",
    "img_emb.proj.4": "condition_embedder.image_embedder.norm2",
}


def _norm_name(module: str) -> Optional[str]:
    kohya = _KOHYA_NORM.match(module)
    if kohya is not None:
        module = ".".join(filter(None, ("blocks", *kohya.groups())))
    hit = _NORM.match(module)
    if hit is None:
        return _NOT_IN_BLOCKS.get(module)
    block, attn, norm, plain = hit.groups()
    if plain:
        # Only one of Wan's three norms has weights: norm3 in Wan's own files, norm2 in diffusers.
        return f"{block}norm2"
    return f"{block}{_ATTN.get(attn, attn)}.{norm.replace('norm_k_img', 'norm_added_k')}"


def _has_bias(module: str) -> bool:
    from .video_lora import _WAN_NATIVE_LEAF, _WAN_NONBLOCK_RENAMES

    leaf = re.sub(r"^blocks\.\d+\.", "", module)
    if leaf != module:
        return leaf == "norm2" or leaf in _WAN_NATIVE_LEAF.values()
    return module in {
        "patch_embedding",
        *_NOT_IN_BLOCKS.values(),
        *_WAN_NONBLOCK_RENAMES.values(),
    }


def parameter_name(key: str) -> Optional[str]:
    from .video_lora import _PREFIXES, _diffusers_module_name

    for prefix in _PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    if key.endswith(".diff_b"):
        module = key[: -len(".diff_b")]
        module = _norm_name(module) or _diffusers_module_name(module)
        return f"{module}.bias" if _has_bias(module) else None
    if not key.endswith(".diff"):
        return None
    module = key[: -len(".diff")]
    if module == "head.modulation" or re.fullmatch(r"blocks\.\d+\.modulation", module):
        return module.removeprefix("head.").replace("modulation", "scale_shift_table")
    norm = _norm_name(module)
    return norm and f"{norm}.weight"


def _shown(names: Iterable[str]) -> str:
    names = sorted(set(names))
    return ", ".join(names[:3]) + (" ..." if len(names) > 3 else "")


def refusal(lora_id: str, extra: Iterable[str]) -> Optional[str]:
    unknown = [k for k in extra if parameter_name(k) is None]
    return unknown_parts(lora_id, unknown, "clip") if unknown else None


def unknown_parts(lora_id: str, unknown: list, result: str) -> str:
    if all(k.endswith(".diff") for k in unknown):
        return (
            f"'{lora_id}' changes whole weights of the model ({_shown(unknown)}). Studio can load LoRA layers and "
            "small bias and norm changes only. Pick a plain LoRA version of this file."
        )
    return (
        f"'{lora_id}' holds parts that Studio cannot use ({_shown(unknown)}), so the {result} would come out wrong. "
        "Pick a plain LoRA file."
    )


def read(files: Iterable[tuple[str, float]]) -> dict:
    from safetensors import safe_open

    out: dict = {}
    for path, strength in files:
        with safe_open(str(path), framework = "pt", device = "cpu") as handle:
            for key in handle.keys():
                name = parameter_name(key)
                if name is not None:
                    out.setdefault(name, []).append((handle.get_tensor(key), float(strength)))
    return out


def _parameter(module: Any, name: str) -> Any:
    owner_name, _, leaf = name.rpartition(".")
    try:
        owner = module.get_submodule(owner_name)
    except AttributeError:
        return None
    base = getattr(owner, "get_base_layer", None)
    return getattr(base() if callable(base) else owner, leaf, None)


def check(module: Any, changes: dict, label: str) -> None:
    from .video_lora import _plain_float

    params = {name: _parameter(module, name) for name in changes}
    absent = [name for name, param in params.items() if param is None]
    if absent:
        raise ValueError(
            f"This LoRA adapts layers the {label} does not have ({_shown(absent)}); it was trained for a different "
            "model."
        )
    for name, param in params.items():
        if not _plain_float(param.data):
            raise ValueError(
                f"The {label}'s {name} is stored as {param.dtype}, so the LoRA cannot change it."
            )
        for change, _strength in changes[name]:
            if change.shape != param.shape:
                raise ValueError(
                    f"The LoRA's change of {name} is {tuple(change.shape)}, the {label}'s is {tuple(param.shape)}"
                )


def _changed(name: str, original: Any, terms: Iterable[tuple]) -> Any:
    """On the CPU for every load and every new strength, so that both give the same bits."""
    import torch

    from .lora_rounding import round_merged

    terms = [(change, strength) for change, strength in terms if strength]
    if not terms:
        return original
    value = original.to(torch.float32, copy = True)
    for change, strength in terms:
        value.add_(change.to(torch.float32), alpha = strength)
    return round_merged(value, original, original.dtype, name)


def apply_(module: Any, changes: dict, *, keep: bool) -> None:
    originals = {}
    for name, terms in changes.items():
        param = _parameter(module, name)
        original = param.data.detach().to("cpu", copy = True)
        originals[name] = original
        # A new tensor: the old one can be a read-only page of the model file.
        param.data = _changed(name, original, terms).to(param.device, copy = True)
    if not changes:
        return
    if keep:
        setattr(module, ORIGINALS_ATTR, originals)
    logger.info("video.lora_bake: %d bias and norm change(s) applied", len(changes))


def rewrites(module: Any, files: Iterable[tuple[str, float]]) -> list[tuple]:
    originals = getattr(module, "__dict__", {}).get(ORIGINALS_ATTR) or {}
    if not originals:
        return []
    changes = read(files)
    if changes.keys() != originals.keys():
        raise ValueError("the LoRA's bias and norm changes are not the ones of this selection")
    out = []
    for name, original in originals.items():
        param = _parameter(module, name)
        if param is None or param.is_meta or param.dtype != original.dtype:
            raise ValueError(f"{name} was moved or cast since the load")
        out.append((param, _changed(name, original, changes[name])))
    return out


def ram_places(module: Any) -> Any:
    """``places(parameter)``: [(dictionary, key)] of what offloading holds of it in RAM. Not while a render runs."""
    from .diffusion_memory import _BG_PIN_ATTR, _KEEP_ATTR, TOP_GROUP_HOST_ATTR, _offload_groups
    from .diffusion_offload_prefetch import module_prefetcher

    kept = getattr(module, "__dict__", {}).get(_KEEP_ATTR) or {}
    pinner = kept.get("pinner") and kept["pinner"]()
    if pinner is not None:
        pinner.wait(module)
    groups = _offload_groups(module)
    for group in groups:
        # A pin in progress copies the old values: let it finish.
        wait = getattr(getattr(group, _BG_PIN_ATTR, None), "wait", None)
        if callable(wait):
            wait(group)
    prefetcher = module_prefetcher(module)
    if prefetcher is not None:
        prefetcher.drop_carried()
    held = [
        getattr(group, name, None) or {}
        for group in groups
        for name in ("cpu_param_dict", TOP_GROUP_HOST_ATTR)
    ]
    # Whole-module offload restores these host copies and cannot see this write, so update them too.
    whole = kept.get("host") or {}
    names = {p: name for name, p in (kept.get("owner") or {}).items() if name in whole}
    swapped = getattr(module, "_unsloth_pinned_swap", None) or {}

    def places(param: Any) -> list:
        at = [(swapped, id(param)), *((cpu, param) for cpu in held), (whole, names.get(param))]
        return [(where, key) for where, key in at if key in where]

    return places


def ram_copies(module: Any) -> Any:
    places = ram_places(module)
    return lambda param: [where[key] for where, key in places(param)]


def _write(copies: Iterable[Any], param: Any, value: Any) -> None:
    # detach() and last: unlike .data it bumps the version that the MPS norm cache is keyed on.
    for copy in {t.data_ptr(): t for t in (*copies, param.detach()) if t is not None}.values():
        copy.copy_(value)


def every_copy(module: Any) -> Any:
    """``write(parameter, value)`` that also reaches its copies in RAM. Not while a render runs."""
    copies = ram_copies(module)
    return lambda param, value: _write(copies(param), param, value)


def every_place(module: Any) -> Any:
    """``put(parameter, value)``: the parameter stays for offloading. RAM that is not pinned takes ``value`` itself: a write
    would copy the old LoRA file's pages into RAM and keep that file open."""
    import torch

    from .video_minimax_h3_residency import _pin_host_tensor

    places = ram_places(module)

    def put(param: Any, value: Any) -> None:
        value, held = value.to(param.dtype), places(param)
        pinned = any(where[key].is_pinned() for where, key in held)
        in_ram = not pinned and (held or param.device.type == "cpu")
        if value.shape == param.shape and not in_ram:
            # A host copy rebuilt during a render is an inference tensor, read-only outside inference mode.
            with torch.inference_mode():
                _write([where[key] for where, key in held], param, value)
            return
        # Normal tensors: compiled blocks compile again for an inference tensor.
        with torch.inference_mode(False), torch.no_grad():
            host = (value.clone() if value.is_inference() else value).contiguous()
            if pinned:
                with contextlib.suppress(RuntimeError):  # WSL2 may refuse: then each use pins it
                    host = _pin_host_tensor(host)
            for where, key in held:
                where[key] = host
            param.data = host if param.device.type == "cpu" else host.to(param.device)

    return put
