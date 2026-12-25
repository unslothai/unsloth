# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Stop a load that leaves weights of the model at random numbers.

transformers 4 logs "Some weights of ... are newly initialized", which `RaiseUninitialized` (_utils.py) turns into an
error. transformers 5 logs a table instead, so the same check reads its loading report here. It runs only while Unsloth
loads a model, and looks at nothing but the names that transformers reports as missing."""

import contextlib
import functools
import os
import re
import threading

__all__ = [
    "install_missing_weight_check",
    "missing_weight_check",
    "no_missing_weight_check",
    "lost_weights",
]

_active = threading.local()

# New weights are normal here: a task head (as in the transformers 4 check), a pooler, a position table, ESM's contact map.
_NEW_HEADS = re.compile(
    r"(?:^|\.)(?:score|classifier|classification_head|qa_outputs|pooler|v_head|value_head|position_ids|contact_head)(?:\.|$)"
    r"|cls\.predictions|predictions\.decoder"
)
_TASK_CLASS = re.compile(r"(?:Classification|QuestionAnswering|MultipleChoice|RewardModel|Reward)$")
# Parts a checkpoint may leave out as a whole: a text-only save of a multimodal model, or its prediction layers.
_OPTIONAL_PART = re.compile(
    r"^(.*?(?:^|\.)[^.]*(?:vision|visual|image|video|audio|speech|multi_modal|multimodal|mm_|mtp|nextn)[^.]*)(?:\.|$)"
)
_QUANT_SUFFIX = re.compile(
    r"-(?:NVFP4|MXFP4|MXFP8|FP8|W4A16|W8A16|INT8|INT4|AWQ|GPTQ|bnb-4bit|unsloth-bnb-4bit)(?:[-_].*)?$",
    re.I,
)


def _optional_part(name):
    m = _OPTIONAL_PART.match(name)
    return m[1] if m else None


def lost_weights(model, missing):
    """The missing parameters that make this model wrong: not tied to a loaded one, no new head, no whole part left out."""
    if not missing:
        return []
    missing = set(missing)
    parameters = dict(model.named_parameters(remove_duplicate = False))
    loaded, parts = set(), set()
    for name, parameter in parameters.items():
        if name not in missing:
            loaded.add(id(parameter))
            parts.add(_optional_part(name))
    prefix = getattr(model, "base_model_prefix", "") or ""
    task = _TASK_CLASS.search(type(model).__name__) is not None and bool(prefix)
    lost = []
    for name, parameter in parameters.items():
        if name not in missing or id(parameter) in loaded or _NEW_HEADS.search(name):
            continue
        if task and not name.startswith(prefix + "."):
            continue
        part = _optional_part(name)
        if part is not None and part not in parts:
            continue
        lost.append(name)
    return lost


def _repo_that_works(name):
    """The unquantized repo this one was made from, if the Hub has it. Only asked once a load has failed."""
    stem = _QUANT_SUFFIX.sub("", str(name or ""))
    if stem == name or stem.count("/") != 1 or os.path.exists(str(name)):
        return None
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for candidate in (stem, stem + "-BF16"):
            try:
                api.model_info(candidate, timeout = 5)
                return candidate
            except Exception:
                continue
    except Exception:
        pass
    return None


def _refuse(model, name, lost):
    config = getattr(model, "config", None)
    quantized = getattr(config, "quantization_config", None) is not None
    works = _repo_that_works(name) if quantized else None
    if works is not None:
        instead = f'Load "{works}" with `load_in_4bit = True` instead.'
    elif quantized:
        instead = "Load the 16-bit version of this model instead, with `load_in_4bit = True` if memory is short."
    else:
        instead = (
            "Check that the checkpoint is complete and belongs to this model, or update: "
            "`pip install --upgrade unsloth unsloth_zoo transformers`."
        )
    shown = ", ".join(f"`{n}`" for n in lost[:3])
    raise RuntimeError(
        f"Unsloth: `{name}` was not loaded: {len(lost)} weights of {type(model).__name__} were not found in the "
        f"checkpoint and would be random, for example {shown}. {instead} To go on with random weights, set the "
        "environment variable UNSLOTH_WARN_UNINITIALIZED=0."
    )


def install_missing_weight_check():
    """Wrap transformers 5's last loading step; idempotent, nothing on transformers 4."""
    from transformers import PreTrainedModel

    raw = PreTrainedModel.__dict__.get("_finalize_model_loading")
    original = getattr(raw, "__func__", raw)
    if original is None or getattr(original, "_unsloth_missing_weights", False):
        return

    @functools.wraps(original)
    def _finalize_model_loading(model, load_config, loading_info, *args, **kwargs):
        loading_info = original(model, load_config, loading_info, *args, **kwargs)
        missing = getattr(loading_info, "missing_keys", None)
        if (
            missing
            and getattr(_active, "depth", 0)
            and os.environ.get("UNSLOTH_WARN_UNINITIALIZED", "1") == "1"
        ):
            lost = lost_weights(model, missing)
            if lost:
                name = getattr(load_config, "pretrained_model_name_or_path", None)
                _refuse(model, name or getattr(model.config, "_name_or_path", ""), lost)
        return loading_info

    _finalize_model_loading._unsloth_missing_weights = True
    PreTrainedModel._finalize_model_loading = staticmethod(_finalize_model_loading)


@contextlib.contextmanager
def no_missing_weight_check():
    """For a load that fills some weights itself afterwards."""
    depth, _active.depth = getattr(_active, "depth", 0), 0
    try:
        yield
    finally:
        _active.depth = depth


class missing_weight_check:
    """The check is on, in this thread, from start() to stop()."""

    def start(self):
        install_missing_weight_check()
        _active.depth = getattr(_active, "depth", 0) + 1
        return self

    def stop(self):
        _active.depth = max(0, getattr(_active, "depth", 0) - 1)
