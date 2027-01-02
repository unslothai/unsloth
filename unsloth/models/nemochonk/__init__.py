# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os

__all__ = [
    "NEMOCHONK_MODEL_TYPES",
    "is_nemochonk",
    "nemochonk_merge_base",
    "raise_if_merging_nemochonk",
    "raise_if_vllm_lacks_nemochonk",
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


def is_nemochonk(model):
    return getattr(getattr(model, "config", None), "model_type", None) in NEMOCHONK_MODEL_TYPES


def _converted_base(model):
    model = model.get_base_model() if hasattr(model, "get_base_model") else model
    return model.__dict__.get("_unsloth_converted_base")


def raise_if_merging_nemochonk(model, save_method):
    if not is_nemochonk(model):
        return
    method = str(save_method).strip().lower()
    if method == "lora":
        return
    works = ""
    if _converted_base(model) is not None:
        from unsloth_zoo import saving_utils
        if not hasattr(saving_utils, "_merges_into_stacked_mxfp4"):
            works = " `merged_16bit` needs a newer unsloth_zoo: `pip install --upgrade --no-cache-dir unsloth_zoo`."
        elif method == "merged_16bit":
            return
        else:
            works = ' Use `save_method = "merged_16bit"`.'
    raise NotImplementedError(
        f"Unsloth: a merged NemoChonk model cannot be saved as {save_method!r} yet.{works} Or save the LoRA adapter "
        "with `model.save_pretrained(...)` and load it on top of the released model."
    )


def nemochonk_merge_base(model, token = None):
    """Converted copy to merge into, since released tensor names differ; None when the model's own folder is the base."""
    if not is_nemochonk(model) or _converted_base(model) is None:
        return None
    folder, commit = _converted_base(model)
    name = model.config._name_or_path
    if folder == name:
        return None
    if not os.path.isfile(os.path.join(folder, "config.json")):
        again = str(resolve_nemochonk(name, token, commit))
        # The folder name is a stamp of the released files: another one holds other weights.
        if again == name or (
            commit is None and os.path.basename(again) != os.path.basename(folder)
        ):
            raise RuntimeError(
                f"Unsloth: {folder} is gone, and {name} was changed or cannot be read, so the weights this model was "
                "trained on are not there to merge into. Nothing was written. Save the LoRA adapter with "
                "`model.save_pretrained(...)`."
            )
        folder = again
    return lambda *args, **kwargs: folder


def _may_be_released(name):
    if os.path.isdir(name):
        return os.path.isfile(os.path.join(name, "params.json"))
    return "nemochonk" in name.lower()


def raise_if_vllm_lacks_nemochonk(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = None,
):
    """Before anything reads the release, which downloads and converts all its weights."""
    if not _may_be_released(str(model_name)):
        return
    from .convert import _released_folder

    hub = dict(
        token = token,
        revision = revision,
        cache_dir = cache_dir,
        local_files_only = bool(local_files_only),
    )
    if _released_folder(str(model_name), ["params.json"], **hub) is not None:
        from .._vllm_registry import raise_if_vllm_lacks
        raise_if_vllm_lacks(["NemoChonkForCausalLM"], "NemoChonk")


def resolve_nemochonk(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = None,
    tokenizer = False,
    full_finetuning = False,
    fast_inference = False,
):
    name = str(model_name)
    if not _may_be_released(name):
        return model_name
    from .convert import (
        FULL_FINETUNING_REFUSED,
        _released_folder,
        ensure_converted,
        ensure_tokenizer,
    )

    hub = dict(
        token = token,
        revision = revision,
        cache_dir = cache_dir,
        local_files_only = bool(local_files_only),
    )
    if tokenizer:
        return ensure_tokenizer(model_name, **hub)
    # Before the weights are downloaded and converted.
    if full_finetuning and _released_folder(name, ["params.json"], **hub) is not None:
        raise NotImplementedError(FULL_FINETUNING_REFUSED)
    if fast_inference:
        raise_if_vllm_lacks_nemochonk(model_name, **hub)
    path = ensure_converted(model_name, **hub)
    if path != model_name:
        register_nemochonk()
    return path
