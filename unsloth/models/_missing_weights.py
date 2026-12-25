# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Stop a load that leaves weights of a quantized repo at random numbers, and warn for a 16-bit repo.

transformers 4 logs "Some weights of ... are newly initialized", which `RaiseUninitialized` (_utils.py) turns into an
error. transformers 5 logs a table instead, so the same check reads its loading report here. It runs only while Unsloth
loads a model, and looks at nothing but the names that transformers reports as missing."""

import contextlib
import functools
import os
import re
import sys
import threading

__all__ = [
    "install_missing_weight_check",
    "missing_weight_check",
    "no_missing_weight_check",
    "lost_weights",
]

# Per thread: the checks that were started, oldest first.
_active = threading.local()


def _running():
    """The checks whose starting call is still running. One that was never stopped (its load failed on the way) is
    dropped here, so that it cannot reach a later load of plain transformers."""
    checks = getattr(_active, "checks", None)
    if not checks:
        return []
    calls, frame = set(), sys._getframe(1)
    while frame is not None:
        calls.add((id(frame), frame.f_code))
        frame = frame.f_back
    _active.checks = [check for check in checks if check.call in calls]
    return _active.checks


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
# name = part, layer number, tensor
_LAYER = re.compile(r"^((?:.*?\.)?(?:layers?|h|blocks?))\.(\d+)\.(.+)$")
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


def _in_every_decoder_layer(model, lost):
    """Lost names whose tensor is missing in every decoder layer that has it: all experts, all attention, ..."""
    lost, layers = set(lost), {}
    for name, _ in model.named_parameters(remove_duplicate = False):
        m = _LAYER.match(name)
        if m and _optional_part(name) is None and not re.search("encoder|head", m[1]):
            layers.setdefault((m[1], m[3]), []).append(name)
    return [name for names in layers.values() if lost.issuperset(names) for name in names]


def _only_zero_biases(model, lost):
    """A config that asks for biases the checkpoint was made without: transformers fills zeros, which may be right."""
    if not all(name.endswith("bias") for name in lost):
        return False
    parameters = dict(model.named_parameters(remove_duplicate = False))
    return not any(parameters[name].is_meta or bool(parameters[name].any()) for name in lost)


def _message(
    model,
    name,
    lost,
    quantized,
    stop,
    zeros = False,
):
    shown = ", ".join(f"`{n}`" for n in lost[:3])
    many = len(lost) > 1
    count, are = f"{len(lost)} weights" if many else "1 weight", "are" if many else "is"
    have, them = ("have", "them") if many else ("has", "it")
    if stop:
        works = _repo_that_works(name) if quantized else None
        if works is not None:
            advice = f'Load "{works}" with `load_in_4bit = True` instead.'
        elif quantized:
            advice = "Load the 16-bit version of this model instead, with `load_in_4bit = True` if memory is short."
        else:
            advice = "Check that the checkpoint is complete and belongs to this model."
        return (
            f"Unsloth: `{name}` was not loaded. {count} of {type(model).__name__} {are} not in the checkpoint and would "
            f"have random values, for example {shown}. {advice} To load it anyway, set the environment variable "
            "UNSLOTH_WARN_UNINITIALIZED=0."
        )
    if zeros:
        return (
            f"Unsloth: Warning: {count} of `{name}` {are} not in the checkpoint and now zero, for example {shown}. This "
            "is right only if the model was made without them. To hide this warning, set the environment variable "
            "UNSLOTH_WARN_UNINITIALIZED=0."
        )
    return (
        f"Unsloth: Warning: {count} of `{name}` {are} not in the checkpoint and now {have} random values, for example "
        f"{shown}. The model will give wrong answers unless you train {them}. Check that the checkpoint is complete and "
        "belongs to this model. To hide this warning, set the environment variable UNSLOTH_WARN_UNINITIALIZED=0."
    )


def _repo_is_quantized(name, load_config):
    """Whether the checkpoint itself is quantized. Quantizing a 16-bit repo on load (load_in_4bit) does not count,
    requantizing a packed repo on load does: then only the repo's own config still says so."""
    if getattr(getattr(load_config, "hf_quantizer", None), "pre_quantized", False):
        return True
    try:
        from transformers import PretrainedConfig
        config, _ = PretrainedConfig.get_config_dict(name, local_files_only = True)
    except Exception:
        return False
    return bool(config.get("quantization_config"))


def _report(check, model, load_config, lost):
    """Stop for a quantized repo, or when a kind of tensor is missing in every decoder layer; else warn after the load."""
    name = getattr(load_config, "pretrained_model_name_or_path", None)
    name = name or getattr(model.config, "_name_or_path", "")
    if _only_zero_biases(model, lost):
        check.warning = _message(model, name, lost, False, stop = False, zeros = True)
        return
    quantized = _repo_is_quantized(name, load_config)
    everywhere = [] if quantized else _in_every_decoder_layer(model, lost)
    if quantized or everywhere:
        seen = set(everywhere)
        first = everywhere + [n for n in lost if n not in seen]
        raise RuntimeError(_message(model, name, first, quantized, stop = True))
    check.warning = _message(model, name, lost, quantized, stop = False)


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
        checks = _running() if missing else []
        if checks and os.environ.get("UNSLOTH_WARN_UNINITIALIZED", "1") == "1":
            lost = lost_weights(model, missing)
            if lost:
                _report(checks[-1], model, load_config, lost)
        return loading_info

    _finalize_model_loading._unsloth_missing_weights = True
    PreTrainedModel._finalize_model_loading = staticmethod(_finalize_model_loading)


@contextlib.contextmanager
def no_missing_weight_check():
    """For a load that fills some weights itself afterwards."""
    checks, _active.checks = getattr(_active, "checks", None), []
    try:
        yield
    finally:
        _active.checks = checks


class missing_weight_check:
    """The check is on, in this thread, from start() to stop(), and at most while `frame`'s call runs."""

    warning = _handled = None

    def start(self, frame):
        install_missing_weight_check()
        self._handled = sys.exc_info()[1]  # a caller's `except` block that retries the load
        # The id and the code, not the frame: holding a frame would keep the model in its locals alive.
        self.call = (id(frame), frame.f_code)
        _active.checks = [*_running(), self]
        return self

    def stop(self):
        _active.checks = [c for c in getattr(_active, "checks", None) or [] if c is not self]
        warning, self.warning = self.warning, None
        failed = sys.exc_info()[1] is not self._handled
        self._handled = None
        if warning and not failed:
            print(warning)
