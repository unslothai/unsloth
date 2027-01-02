# SPDX-License-Identifier: AGPL-3.0-only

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

FP8_SOURCE_FILE = "unsloth_fp8_source.json"
# Own file: PEFT warns on unknown keys in adapter_config.json.
ADAPTER_BASE_RECORD = "unsloth_base_precision.json"

_MODEL_ATTR = "_unsloth_fp8_source"
_MARK = "_unsloth_adapter_fp8_record"
# Names from _offline_quantize_to_fp8; the hash is missing from copies older than the per-user folder.
_COPY_NAME = re.compile(
    r"^(?P<name>.+)-fp8-(?P<mode>row|block)(?:-(?P<hash>[0-9a-f]{12}))?(?:-rev-[^\\/]+)?(?:-(?:text-only|renamed|checked)[a-z-]*)?$"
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


_PUBLISHERS = (
    "unsloth Qwen google meta-llama mistralai microsoft openai deepseek-ai zai-org ibm-granite HuggingFaceTB nvidia "
    "allenai LiquidAI tiiuae moonshotai"
).split()


def _converted_model(copy):
    name = copy["name"]
    found = [(model, "") for model in (name, *(f"{owner}/{name}" for owner in _PUBLISHERS))]
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        for entry in os.listdir(HF_HUB_CACHE):
            if not entry.startswith("models--") or not entry.endswith("--" + name):
                continue
            model = entry[len("models--") :].replace("--", "/", 1)
            found.append((model, ""))
            snapshots = os.path.join(HF_HUB_CACHE, entry, "snapshots")
            if os.path.isdir(snapshots):
                # As _fp8_source_version.
                found += [(model, "\n" + commit) for commit in os.listdir(snapshots)]
    except (ImportError, OSError):
        pass
    for model, version in found:
        if hashlib.sha256((model + version).encode("utf-8")).hexdigest()[:12] == copy["hash"]:
            return model
    return None


def resolve_adapter_fp8_base(adapter_name, base):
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
    source = fp8_copy_source(loaded_from)
    if source is None:
        return
    setattr(model, _MODEL_ATTR, source)
    _install()


def point_adapters_at_original(model, source):
    # A revision alone is PEFT's own pin, already in adapter_config.json.
    if not source or "model_name" not in source:
        return
    _install()
    if source["revision"] is not None and getattr(model, _MODEL_ATTR, None) is None:
        # Loaded without FP8: the next save keeps the pin.
        kept = {"model_name": source["model_name"], "revision": source["revision"]}
        setattr(model, _MODEL_ATTR, {"load_in_fp8": False, **kept})
    if not source.get("copy"):
        return
    for config in (getattr(model, "peft_config", None) or {}).values():
        base = getattr(config, "base_model_name_or_path", None)
        # A 4bit repo is never converted: its 16bit repo was, so the name no longer fits the weights.
        if not base or base == source["copy"] or base.lower().endswith("-bnb-4bit"):
            config.base_model_name_or_path = source["model_name"]
            config.revision = source["revision"]


def original_model_name(model, name):
    source = getattr(model, _MODEL_ATTR, None)
    return source["model_name"] if source and name == source.get("copy") else name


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
    """Idempotent. Patched on the class, since push, checkpoint and GGUF saves all go through it."""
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
                # Drop the record an earlier FP8 LoRA left in this folder.
                if os.path.isfile(record):
                    os.remove(record)
            elif os.path.isfile(os.path.join(folder, "adapter_config.json")):
                with open(record, "w", encoding = "utf-8") as f:
                    json.dump({k: v for k, v in source.items() if k != "copy"}, f, indent = 1)
        if source is not None and source.get("copy"):
            _name_original_in_card(os.fspath(save_directory), source)
        return out

    setattr(save_pretrained, _MARK, True)
    PeftModel.save_pretrained = save_pretrained
