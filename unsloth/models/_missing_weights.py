# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Stop or warn when a load leaves weights newly initialized, or an adapter unused."""

import contextlib
import functools
import os
import re
import sys
import threading

__all__ = [
    "adapter_must_fit",
    "install_missing_weight_check",
    "is_output_head",
    "missing_weight_check",
    "no_missing_weight_check",
    "lost_weights",
    "missing_media_parts",
    "stop_for_mlx_checkpoint",
]

# Per thread: the checks that were started, oldest first.
_active = threading.local()


def _running():
    """Drops checks whose starting call has ended, so a failed load cannot affect a later one."""
    checks = getattr(_active, "checks", None)
    if not checks:
        return []
    calls, frame = set(), sys._getframe(1)
    while frame is not None:
        calls.add((id(frame), frame.f_code))
        frame = frame.f_back
    _active.checks = [check for check in checks if check.call in calls]
    return _active.checks


# New weights are normal here: a task head, a pooler, a position table, ESM's contact map.
_NEW_HEADS = re.compile(
    r"(?:^|\.)(?:score|classifier|classification_head|qa_outputs|pooler|v_head|value_head|position_ids|contact_head)(?:\.|$)"
    r"|cls\.predictions|predictions\.decoder"
)
_OUTPUT_HEAD = re.compile(r"(?:^|\.)(?:lm_head|embed_out)\.(?:weight|bias)$")
# Must match _fp8_adapter.FP8_SOURCE_FILE; the CPU loader loads this file alone and cannot import it.
_FP8_SOURCE_FILE = "unsloth_fp8_source.json"
_TASK_CLASS = re.compile(r"(?:Classification|QuestionAnswering|MultipleChoice|RewardModel|Reward)$")
# Parts a checkpoint may omit whole: a multimodal model's towers, or its prediction layers.
_OPTIONAL_PART = re.compile(
    r"^(.*?(?:^|\.)[^.]*(?:vision|visual|image|video|audio|speech|multi_modal|multimodal|mm_|mtp|nextn)[^.]*)(?:\.|$)"
)
_PREDICTION_LAYERS = re.compile(r"(?:mtp|nextn)[^.]*$")
_MEDIA = {
    "vision": re.compile(r"vision|visual|image|video"),
    "audio": re.compile(r"audio|speech|sound"),
}
# name = part, layer number, tensor
_LAYER = re.compile(r"^((?:.*?\.)?(?:layers?|h|blocks?))\.(\d+)\.(.+)$")
_QUANT_SUFFIX = re.compile(
    r"-(?:NVFP4|MXFP4|MXFP8|FP8|W4A16|W8A16|INT8|INT4|AWQ|GPTQ|bnb-4bit|unsloth-bnb-4bit)(?:[-_].*)?$",
    re.I,
)


def _optional_part(name):
    m = _OPTIONAL_PART.match(name)
    return m[1] if m else None


def is_output_head(name):
    return _OUTPUT_HEAD.search(name) is not None


def lost_weights(model, missing):
    """Missing parameters that matter: not tied to a loaded one, no new head, no whole part left out."""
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


def new_layers(model, missing):
    """Layers of a classifier its checkpoint lacks: those beside the backbone, and a pooler inside it."""
    if not _TASK_CLASS.search(type(model).__name__):
        return []
    prefix = f"{getattr(model, 'base_model_prefix', '')}.".replace("-", "_")
    missing = set(missing)
    missing = [name for name, _ in model.named_parameters() if name in missing]
    layers = {n.split(".")[0] for n in missing if not n.startswith(prefix)}
    layers |= {
        n[: n.index(".pooler.") + 7] for n in missing if n.startswith(prefix) and ".pooler." in n
    }
    # PEFT matches the end of a name: a new `norm` would also take the norms of the backbone.
    names = [name for name, _ in model.named_modules()]
    return [
        name
        for name in names
        if name in layers and all(n in layers for n in names if n.endswith(name))
    ]


def missing_media_parts(model, missing):
    """{part: its parameters} for each tower or projector left out whole, and the parts that did load."""
    missing, parts, loaded = set(missing), {}, set()
    for name, _ in model.named_parameters():
        part = _optional_part(name)
        if part is None or _PREDICTION_LAYERS.search(part):
            continue
        if name in missing:
            parts.setdefault(part, []).append(name)
        else:
            loaded.add(part)
    return {part: names for part, names in parts.items() if part not in loaded}, loaded


def _media_message(name, parts, loaded, unexpected):
    first = next(iter(parts.values()))[0]
    kinds = [k for k, words in _MEDIA.items() if any(map(words.search, parts))]
    has_others = not kinds or any(_MEDIA[k].search(part) for k in kinds for part in loaded)
    kinds = " and ".join(kinds) or "image or audio"
    other = [
        key
        for key in sorted(unexpected or ())
        if any(words.search(key) and any(map(words.search, parts)) for words in _MEDIA.values())
    ]
    if other:
        why = f"The checkpoint has {kinds} weights under names this model does not use, for example `{other[0]}`"
    elif has_others and loaded:
        why = f"The checkpoint has no weights for `{next(iter(parts))}`"
    else:
        why = f"The checkpoint has no {kinds} weights"
    count = sum(map(len, parts.values()))
    return (
        f"Unsloth: Warning: {why}, so {count} weights of `{name}` now have random values, for example `{first}`. Text "
        f"works, but {kinds} input gives wrong answers. For {kinds} input, load the original model and train that. To "
        "hide this warning, set the environment variable UNSLOTH_WARN_UNINITIALIZED=0."
    )


def _repo_that_works(name):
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
    """Lost names whose tensor is missing in every decoder layer that has it."""
    lost, layers = set(lost), {}
    for name, _ in model.named_parameters(remove_duplicate = False):
        m = _LAYER.match(name)
        if m and _optional_part(name) is None and not re.search("encoder|head", m[1]):
            layers.setdefault((m[1], m[3]), []).append(name)
    return [name for names in layers.values() if lost.issuperset(names) for name in names]


def _only_zero_biases(model, lost):
    """transformers fills biases the checkpoint lacks with zeros, which may be right."""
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
        if quantized and type(model).__name__.startswith("GptOss") and ".mlp.experts." in lost[0]:
            # Written with one matrix per expert: Studio since v0.1.481-beta, July to December 2026.
            advice = (
                "FP8, FP4, INT8 and INT4 exports of GPT-OSS made with an older Unsloth have this fault: "
                "update Unsloth and export the trained model again."
            )
        elif works is not None:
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
    """Whether the checkpoint itself is quantized; quantizing a 16-bit repo on load does not count."""
    if getattr(getattr(load_config, "hf_quantizer", None), "pre_quantized", False):
        return True
    try:
        from transformers import PretrainedConfig
        config, _ = PretrainedConfig.get_config_dict(name, local_files_only = True)
    except Exception:
        return False
    return bool(config.get("quantization_config"))


def _checkpoint_name(model, load_config):
    name = getattr(load_config, "pretrained_model_name_or_path", None)
    return name or getattr(model.config, "_name_or_path", "")


def _report(check, model, load_config, lost):
    """Stop for a quantized repo or a tensor missing in every decoder layer; else warn after the load."""
    name = _checkpoint_name(model, load_config)
    if _only_zero_biases(model, lost):
        check.warning = _message(model, name, lost, False, stop = False, zeros = True)
        return
    quantized = _repo_is_quantized(name, load_config)
    if quantized and all(map(is_output_head, lost)):
        # Our FP8 copy lacks its head only if its 16-bit source does, so report it as that source.
        quantized = not os.path.isfile(os.path.join(str(name), _FP8_SOURCE_FILE))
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
        if missing:
            model._unsloth_new_layers = new_layers(model, missing)
        checks = _running() if missing else []
        if checks and os.environ.get("UNSLOTH_WARN_UNINITIALIZED", "1") == "1":
            lost = lost_weights(model, missing)
            if checks[-1].headless:
                lost = [name for name in lost if not is_output_head(name)]
            if lost:
                _report(checks[-1], model, load_config, lost)
            else:
                parts, loaded = missing_media_parts(model, missing)
                if parts:
                    unexpected = getattr(loading_info, "unexpected_keys", None)
                    checks[-1].warning = _media_message(
                        _checkpoint_name(model, load_config), parts, loaded, unexpected
                    )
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

    def __init__(self, headless = False):
        self.headless = headless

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


def _stop_if_unused(model, result, adapter_name):
    saved = getattr(result, "unexpected_keys", None)
    unfilled = getattr(result, "missing_keys", None)
    if not saved or not unfilled:
        return
    prefix = getattr(model.base_model, "prefix", None)  # "lora_", "ia3_"; prompt tuning has none
    own = [name for name, _ in model.named_parameters() if prefix and prefix in name]
    if not own or set(own) - set(unfilled):
        return
    kind = type(model.get_base_model()).__name__
    base = getattr(next(iter(model.peft_config.values())), "base_model_name_or_path", None)
    trained = f" It was trained on `{base}`." if base else ""
    raise RuntimeError(
        f"Unsloth: None of the {len(saved)} tensors of the adapter `{adapter_name}` fit {kind}, so the model would "
        f"answer as if there were no adapter. The adapter has for example "
        f"`{saved[0].removeprefix('base_model.model.')}`, the model `{own[0].removeprefix('base_model.model.')}`."
        f"{trained}"
    )


_loading = threading.local()  # .name: the adapter that this thread loads
_load_hook = {"lock": threading.Lock(), "users": 0, "original": None}


@contextlib.contextmanager
def adapter_must_fit(adapter_name):
    """Stop when no saved adapter tensor has a place in the model: it would answer as if there were no adapter."""
    from peft import PeftModel

    hook = _load_hook
    with hook["lock"]:
        if hook["users"] == 0:
            original = hook["original"] = PeftModel.load_adapter

            @functools.wraps(original)
            def load_adapter(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                name = getattr(_loading, "name", None)
                if name is not None:
                    _stop_if_unused(self, result, name)
                return result

            PeftModel.load_adapter = load_adapter
        hook["users"] += 1
    _loading.name = adapter_name
    try:
        yield
    finally:
        _loading.name = None
        with hook["lock"]:
            hook["users"] -= 1
            if hook["users"] == 0:
                PeftModel.load_adapter = hook["original"]


def stop_for_mlx_checkpoint(
    quant,
    model_name,
    token = None,
):
    """MLX writes its bits and group size as a quantization_config without a method, which nothing here can read."""
    if not isinstance(quant, dict) or quant.get("quant_method"):
        return
    if "bits" not in quant or "group_size" not in quant:
        return
    original = None
    if not os.path.exists(str(model_name)):
        try:
            from huggingface_hub import HfApi

            card = HfApi().model_info(model_name, token = token, timeout = 5).card_data
            original = getattr(card, "base_model", None)
            original = original[0] if isinstance(original, list) and original else original
        except Exception:
            pass
    instead = f'"{original}"' if isinstance(original, str) else "the original model"
    raise ValueError(
        f"Unsloth: `{model_name}` is quantized for MLX, which only runs on a Mac with Apple Silicon. "
        f"Load {instead} instead, with `load_in_4bit = True` if memory is short."
    )
