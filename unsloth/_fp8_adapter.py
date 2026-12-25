# SPDX-License-Identifier: AGPL-3.0-only
"""The base a `load_in_fp8` LoRA names. Unsloth converts a 16-bit model into a temporary FP8 copy and trains on that
copy, so without this a saved adapter named the copy's folder and only loaded on the same machine, until the folder was
emptied. Saved adapters name the original model, and ADAPTER_BASE_RECORD beside them says how it was converted."""

import functools
import hashlib
import inspect
import json
import os
import re

__all__ = [
    "ADAPTER_BASE_RECORD",
    "FP8_SOURCE_FILE",
    "fp8_copy_source",
    "original_model_name",
    "point_adapters_at_original",
    "record_fp8_source",
    "resolve_adapter_fp8_base",
]

# Inside the FP8 copy: {"model_name", "revision"} of the 16-bit model.
FP8_SOURCE_FILE = "unsloth_fp8_source.json"
# Beside a saved adapter: {"load_in_fp8": true (per row) | "block", "model_name", "revision"}, the values to pass to
# from_pretrained. Unsloth Studio also writes {"load_in_4bit": "nvfp4" | "mxfp4", ...}, which nothing here reads.
# A separate file, because PEFT warns about unknown keys inside adapter_config.json.
ADAPTER_BASE_RECORD = "unsloth_base_precision.json"

_MODEL_ATTR = "_unsloth_fp8_source"
_MARK = "_unsloth_adapter_fp8_record"
# <name>-fp8-<mode>[-<hash>][-rev-<revision>][-text-only[-<kind>]], as _offline_quantize_to_fp8 names its copies (the hash came
# with the per-user folder; older copies sit in the temp folder itself).
_COPY_NAME = re.compile(
    r"^(?P<name>.+)-fp8-(?P<mode>row|block)(?:-(?P<hash>[0-9a-f]{12}))?(?:-rev-[^\\/]+)?(?:-text-only[a-z-]*)?$"
)


def _copy_name(path):
    path = str(path)
    absolute = path.startswith(("/", "\\")) or re.match(r"[A-Za-z]:[\\/]", path)
    return _COPY_NAME.match(re.split(r"[\\/]", path.rstrip("\\/"))[-1]) if absolute else None


def _load_in_fp8(name):
    return "block" if name is not None and name["mode"] == "block" else True


def _read(path):
    try:
        with open(path, encoding = "utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("model_name") else None


def fp8_copy_source(path):
    """{"load_in_fp8", "model_name", "revision", "copy"} of the model an FP8 copy was converted from, else None."""
    if not isinstance(path, (str, os.PathLike)) or not os.path.isdir(path):
        return None
    record = _read(os.path.join(path, FP8_SOURCE_FILE))
    if record is None:
        return None
    return {
        "load_in_fp8": _load_in_fp8(_copy_name(os.path.abspath(path))),
        "model_name": record["model_name"],
        "revision": record.get("revision"),
        "copy": os.fspath(path),
    }


# Publishers to try besides the models in the Hub cache; the hash in the copy's name decides.
_PUBLISHERS = (
    "unsloth Qwen google meta-llama mistralai microsoft openai deepseek-ai zai-org ibm-granite HuggingFaceTB nvidia "
    "allenai LiquidAI tiiuae moonshotai"
).split()


def _converted_model(copy):
    """The Hub model a copy that is gone was made from: its name holds a hash of the model's full name."""
    name = copy["name"]
    found = [name] + [f"{publisher}/{name}" for publisher in _PUBLISHERS]
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        repos = [
            entry[len("models--") :]
            for entry in os.listdir(HF_HUB_CACHE)
            if entry.startswith("models--")
        ]
        found += [repo.replace("--", "/", 1) for repo in repos if repo.endswith("--" + name)]
    except (ImportError, OSError):
        pass
    digest = lambda model: hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
    return next((model for model in found if digest(model) == copy["hash"]), None)


def resolve_adapter_fp8_base(adapter_name, base):
    """fp8_copy_source of the base an adapter names, when that base is a temporary FP8 copy (adapters saved before the
    original was named), else None. Raises when the copy is gone: nothing else says which model it was."""
    source = fp8_copy_source(base)
    if source is not None or not isinstance(base, str) or os.path.exists(base):
        return source
    copy = _copy_name(base)
    if copy is None:
        return None
    model = _converted_model(copy)
    if model is not None:
        fix = f'set "base_model_name_or_path" to "{model}", the model it was trained on'
    else:
        fix = (
            f'set "base_model_name_or_path" to the model you trained (its name ends in `{copy["name"]}`, for example '
            f'"unsloth/{copy["name"]}")'
        )
    raise ValueError(
        f"Unsloth: the LoRA `{adapter_name}` was trained with `load_in_fp8`, and an older Unsloth saved the temporary "
        f"FP8 copy of the base model as its base: `{base}`. That folder does not exist here. The LoRA itself is fine: "
        f"in its adapter_config.json, {fix}, then load it again with `load_in_4bit = False, "
        f"load_in_fp8 = {_load_in_fp8(copy)!r}`."
    )


def record_fp8_source(model, loaded_from):
    """After a load from an FP8 copy: remember the original on the model, so every adapter saved from it names it."""
    source = fp8_copy_source(loaded_from)
    if source is None:
        return
    setattr(model, _MODEL_ATTR, source)
    _install()


def point_adapters_at_original(model, source):
    """Name the original model in each adapter config of `model` that names its FP8 copy, or no base yet."""
    if not source:
        return
    _install()
    if not source.get("copy"):
        return
    for config in (getattr(model, "peft_config", None) or {}).values():
        base = getattr(config, "base_model_name_or_path", None)
        if not base or base == source["copy"]:
            config.base_model_name_or_path = source["model_name"]
            config.revision = source["revision"]


def original_model_name(model, name):
    """`name`, or the model it was converted from when `name` is the FP8 copy `model` was loaded from."""
    source = getattr(model, _MODEL_ATTR, None)
    return source["model_name"] if source and name == source["copy"] else name


def _name_original_in_card(folder, source):
    path = os.path.join(folder, "README.md")
    try:
        with open(path, encoding = "utf-8", newline = "") as f:
            text = f.read()
        if source["copy"] in text:
            with open(path, "w", encoding = "utf-8", newline = "") as f:
                f.write(text.replace(source["copy"], source["model_name"]))
    except (OSError, UnicodeDecodeError):
        pass


def _install():
    """Idempotent. On the class: push_to_hub, save_lora, checkpoints, GGUF LoRA exports and the sharded saves all
    write their adapter through PeftModel.save_pretrained."""
    from peft import PeftModel

    save = PeftModel.save_pretrained
    if getattr(save, _MARK, False):
        return
    signature = inspect.signature(save)

    @functools.wraps(save)
    def save_pretrained(self, save_directory, *args, **kwargs):
        # PeftModel forwards attribute reads to its base.
        source = getattr(self, _MODEL_ATTR, None)
        point_adapters_at_original(self, source)
        out = save(self, save_directory, *args, **kwargs)
        bound = signature.bind_partial(self, save_directory, *args, **kwargs).arguments
        if not bound.get("is_main_process", True):
            return out
        from .models.frozen_table_provenance import adapter_directories

        for folder in adapter_directories(self, save_directory, bound.get("selected_adapters")):
            record = os.path.join(folder, ADAPTER_BASE_RECORD)
            if source is None:
                # This folder held an FP8 LoRA before; the one just written trained on something else.
                if os.path.isfile(record):
                    os.remove(record)
            elif os.path.isfile(os.path.join(folder, "adapter_config.json")):
                with open(record, "w", encoding = "utf-8") as f:
                    json.dump({k: v for k, v in source.items() if k != "copy"}, f, indent = 1)
        if source is not None:
            _name_original_in_card(os.fspath(save_directory), source)
        return out

    setattr(save_pretrained, _MARK, True)
    PeftModel.save_pretrained = save_pretrained
