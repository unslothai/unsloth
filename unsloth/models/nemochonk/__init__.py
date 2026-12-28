# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os

__all__ = [
    "NEMOCHONK_MODEL_TYPES",
    "nemochonk_merge_base",
    "raise_if_merging_nemochonk",
    "register_nemochonk",
    "resolve_nemochonk",
]

NEMOCHONK_MODEL_TYPES = ("nemochonk",)


def register_nemochonk():
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    from .configuration import NemoChonkConfig
    from .modeling import NemoChonkForCausalLM, NemoChonkModel

    for register, args in (
        (AutoConfig.register, ("nemochonk", NemoChonkConfig)),
        (AutoModel.register, (NemoChonkConfig, NemoChonkModel)),
        (AutoModelForCausalLM.register, (NemoChonkConfig, NemoChonkForCausalLM)),
    ):
        try:
            register(*args)
        except ValueError:
            pass
    return NemoChonkConfig, NemoChonkForCausalLM


def _merge_base(model):
    model = model.get_base_model() if hasattr(model, "get_base_model") else model
    return model.__dict__.get("_unsloth_merge_base")


def raise_if_merging_nemochonk(model, save_method):
    """Only the generic 16-bit merge can write this model. The rest is refused before any work."""
    if getattr(getattr(model, "config", None), "model_type", None) not in NEMOCHONK_MODEL_TYPES:
        return
    method = str(save_method).strip().lower()
    if method == "lora":
        return
    needs = ""
    if method == "merged_16bit" and _merge_base(model) is not None:
        from unsloth_zoo import saving_utils
        if hasattr(saving_utils, "_merges_into_stacked_mxfp4"):
            return
        needs = (
            " This needs a newer unsloth_zoo: `pip install --upgrade --no-cache-dir unsloth_zoo`."
        )
    raise NotImplementedError(
        f"Unsloth: a merged NemoChonk model cannot be saved as {save_method!r} yet.{needs} Save the LoRA adapter with "
        "`model.save_pretrained(...)` and load it on top of the released model."
    )


def nemochonk_merge_base(model):
    """The released files name their tensors differently, so the merge reads the converted copy the model came from."""
    folder = _merge_base(model)
    if folder is None or getattr(model.config, "model_type", None) not in NEMOCHONK_MODEL_TYPES:
        return None
    if not os.path.isdir(folder):
        folder = resolve_nemochonk(model.config._name_or_path)
    return lambda *args, **kwargs: folder


def resolve_nemochonk(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = None,
    tokenizer = False,
):
    name = str(model_name)
    if os.path.isdir(name):
        if not os.path.isfile(os.path.join(name, "params.json")):
            return model_name
    elif "nemochonk" not in name.lower():
        return model_name
    from .convert import ensure_converted, ensure_tokenizer

    hub = dict(
        token = token,
        revision = revision,
        cache_dir = cache_dir,
        local_files_only = bool(local_files_only),
    )
    if tokenizer:
        return ensure_tokenizer(model_name, **hub)
    path = ensure_converted(model_name, **hub)
    if path != model_name:
        register_nemochonk()
    return path
