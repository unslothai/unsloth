# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Drops or renames config arguments the installed TRL rejects. Stdlib only: generated cache files import it."""

import dataclasses
import functools
import inspect

__all__ = [
    "classify_config_kwarg",
    "filter_config_init_kwargs",
    "TRANSFORMERS_CONFIG_RENAMES",
    "TRANSFORMERS_REMOVED_FIELD_ADVICE",
    "TRL_ADDED_FIELDS",
    "TRL_CONFIG_RENAMES",
    "TRL_REMOVED_FIELD_ADVICE",
]


# Straight renames only: anything needing a different value goes in the advice table.
TRL_CONFIG_RENAMES = {
    "use_liger_loss": "use_liger_kernel",
    "vllm_guided_decoding_regex": "vllm_structured_outputs_regex",
    "wandb_log_unique_prompts": "log_unique_prompts",
}


# Only consulted for arguments the installed config rejects.
TRL_REMOVED_FIELD_ADVICE = {
    "max_prompt_length": ("filter overlong prompts out of your dataset before training instead"),
    "max_completion_length": "use `max_length` to cap total sample length instead",
    "base_model_attribute_name": "the base model is now retrieved via `get_decoder`",
    "force_use_ref_model": "no longer needed, pass `ref_model` and it is used automatically",
    "generate_during_eval": "use a `TrainerCallback` instead",
    "label_pad_token_id": "this value is no longer configurable",
    "model_adapter_name": "only the default adapter is supported now",
    "ref_adapter_name": "the trainer handles the reference adapter itself now",
    "ref_model_init_kwargs": ("build the reference model yourself and pass it as `ref_model`"),
    "reference_free": "use `CPOTrainer` for a reference-free objective",
    "rpo_alpha": ("add 'sft' to `loss_type` and set its weight in `loss_weights` instead"),
    "tools": "pass tools through the dataset instead",
    "use_logits_to_keep": "the DPO trainer no longer uses this setting",
    "padding_value": "this value is no longer configurable",
}


# (config, field) -> (first TRL with the field, values an older TRL already behaves as).
TRL_ADDED_FIELDS = {
    ("SFTConfig", "loss_type"): ("0.23.0", ("nll",)),
}


def _added_field(config_class, key):
    config_name = getattr(config_class, "__name__", None)
    return TRL_ADDED_FIELDS.get((config_name, key))


# transformers 5 removals (MIGRATION_GUIDE_V5.md; its `warmup_step` is a typo for warmup_steps).
TRANSFORMERS_CONFIG_RENAMES = {
    "warmup_ratio": "warmup_steps",
    "push_to_hub_token": "hub_token",
    "per_gpu_train_batch_size": "per_device_train_batch_size",
    "per_gpu_eval_batch_size": "per_device_eval_batch_size",
}


# transformers 5 removals whose value cannot be carried across.
TRANSFORMERS_REMOVED_FIELD_ADVICE = {
    # Not a rename: only __post_init__ normalises bools, so a migrated False would read as truthy.
    "include_tokens_per_second": ('set `include_num_input_tokens_seen = "all"` instead'),
    # Not a rename: __post_init__ already settled `device`, so use_cpu afterwards is a no-op.
    "no_cuda": "set `use_cpu = True` on the config you construct instead",
    "group_by_length": 'set `train_sampling_strategy = "group_by_length"` instead',
    "include_inputs_for_metrics": 'add "inputs" to the `include_for_metrics` list instead',
    "tpu_metrics_debug": "use `debug` instead",
    "push_to_hub_model_id": "set the full repository name in `hub_model_id` instead",
    "push_to_hub_organization": "set the full repository name in `hub_model_id` instead",
    "jit_mode_eval": "use `torch_compile` instead, torchscript is no longer recommended",
    "torchdynamo": "use `torch_compile_backend` instead",
    "fsdp_min_num_params": "use `fsdp_config` instead",
    "fsdp_transformer_layer_cls_to_wrap": "use `fsdp_config` instead",
    "fp16_backend": "transformers relies on torch.amp now, so this is no longer configurable",
    "half_precision_backend": (
        "transformers relies on torch.amp now, so this is no longer configurable"
    ),
    "fp16_opt_level": "the apex backend is gone, torch.amp is used instead",
    "adafactor": 'pass `optim = "adafactor"` instead',
    "save_safetensors": "safetensors is the only checkpoint format now",
    "overwrite_output_dir": "use `resume_from_checkpoint` to control this instead",
    "logging_dir": "set the TENSORBOARD_LOGGING_DIR environment variable instead",
    "tpu_num_cores": "set the TPU_NUM_CORES environment variable instead",
    "ray_scope": "set the RAY_SCOPE environment variable instead",
    "use_mps_device": "mps is used automatically when it is detected",
    "use_legacy_prediction_loop": "only `evaluation_loop` is used now",
    "past_index": "this was only ever used by a few special architectures",
    "mp_parameters": "this was a legacy SageMaker-only argument",
}


_ACCEPTED_CACHE = {}


def _accepted_parameters(config_class):
    """Names `config_class.__init__` accepts, and whether it takes `**kwargs`."""
    try:
        cached = _ACCEPTED_CACHE.get(config_class)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    names = set()
    takes_var_keyword = False
    try:
        parameters = inspect.signature(config_class.__init__).parameters
    except (TypeError, ValueError):
        parameters = None

    if parameters is not None:
        for name, parameter in parameters.items():
            if name == "self":
                continue
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                takes_var_keyword = True
            elif parameter.kind is not inspect.Parameter.VAR_POSITIONAL:
                names.add(name)
    elif dataclasses.is_dataclass(config_class):
        names = {f.name for f in dataclasses.fields(config_class) if f.init}
    else:
        takes_var_keyword = True

    result = (frozenset(names), takes_var_keyword)
    try:
        _ACCEPTED_CACHE[config_class] = result
    except TypeError:
        pass
    return result


_MISSING = object()


def _field_default(config_class, name):
    try:
        if dataclasses.is_dataclass(config_class):
            for field in dataclasses.fields(config_class):
                if field.name != name:
                    continue
                if field.default is not dataclasses.MISSING:
                    return field.default
                if field.default_factory is not dataclasses.MISSING:
                    return field.default_factory()
                return _MISSING
        parameter = inspect.signature(config_class.__init__).parameters.get(name)
        if parameter is not None and parameter.default is not inspect.Parameter.empty:
            return parameter.default
    except Exception:
        pass
    return _MISSING


def _init_default(config_class, name):
    """Reads the signature: `Unsloth<X>Config` overrides some defaults that `dataclasses.fields` reports as TRL's."""
    try:
        parameter = inspect.signature(config_class.__init__).parameters.get(name)
    except (TypeError, ValueError):
        return _MISSING
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return _MISSING
    return parameter.default


def _is_untouched(
    config_class,
    name,
    value,
    mirrored_from = None,
):
    """True if value is the default; mirrored_from's __init__ wins, as generated configs override some defaults."""
    default = _MISSING
    if mirrored_from is not None:
        default = _init_default(mirrored_from, name)
    if default is _MISSING:
        default = _field_default(config_class, name)
    if default is _MISSING:
        return False
    try:
        return bool(default == value)
    except Exception:
        return default is value


def rename_value_is_unset(config_class, renamed, value):
    """True if `value` is an unset None that must not overwrite `renamed`'s non-None default."""
    if value is not None:
        return False
    default = _field_default(config_class, renamed)
    return default is not _MISSING and default is not None


def _default_notifier(message):
    print(message)


def rename_source(key):
    return "transformers" if key in TRANSFORMERS_CONFIG_RENAMES else "TRL"


def removal_source(key):
    return "transformers" if key in TRANSFORMERS_REMOVED_FIELD_ADVICE else "TRL"


def classify_config_kwarg(config_class, key):
    """A trailing **kwargs is not acceptance: generated Unsloth configs have one and would swallow retired fields."""
    accepted, takes_var_keyword = _accepted_parameters(config_class)
    if key in accepted:
        return "accepted", key
    if takes_var_keyword and not accepted:
        return "opaque", None

    # trl first: it can retire a name transformers still has.
    for renames in (TRL_CONFIG_RENAMES, TRANSFORMERS_CONFIG_RENAMES):
        renamed = renames.get(key)
        if renamed is not None and renamed in accepted:
            return "rename", renamed

    for table in (TRL_REMOVED_FIELD_ADVICE, TRANSFORMERS_REMOVED_FIELD_ADVICE):
        advice = table.get(key)
        if advice is not None:
            return "retired", advice

    return "unknown", None


def filter_config_init_kwargs(
    config_class,
    kwargs,
    notify = None,
    mirrored_from = None,
):
    if not kwargs:
        return kwargs

    accepted, takes_var_keyword = _accepted_parameters(config_class)
    if takes_var_keyword:
        return kwargs

    if notify is None:
        notify = _default_notifier
    config_name = getattr(config_class, "__name__", str(config_class))

    # Two passes so the outcome does not depend on dict ordering.
    forwarded = {key: value for key, value in kwargs.items() if key in accepted}

    for key, value in kwargs.items():
        if key in accepted:
            continue

        verdict, detail = classify_config_kwarg(config_class, key)

        if verdict == "rename":
            renamed = detail
            # The new name is mirrored, so it holds the caller's value or the default; only overwrite the default.
            existing = kwargs.get(renamed, _MISSING)
            who = rename_source(key)
            if rename_value_is_unset(config_class, renamed, value):
                continue
            if existing is _MISSING or _is_untouched(
                config_class, renamed, existing, mirrored_from = mirrored_from
            ):
                forwarded[renamed] = value
                # A mirrored parameter cannot tell an explicit default from unset, so report which value won.
                ambiguous = existing is not _MISSING and mirrored_from is not None
                notify(
                    f"Unsloth: {who} renamed `{key}` to `{renamed}`. Forwarding your "
                    f"value to `{renamed}` - update your code when convenient."
                    + (
                        f" If you also passed `{renamed}` as {existing!r}, that is its "
                        f"default here and cannot be distinguished from leaving it "
                        f"unset, so `{key}` was used; drop `{key}` to keep it."
                        if ambiguous
                        else ""
                    )
                )
            else:
                notify(
                    f"Unsloth: `{key}` was renamed to `{renamed}` by {who} and this "
                    f"{config_name} accepts only the new name. You set both, so "
                    f"`{key}` is ignored and your `{renamed}` is kept."
                )
            continue

        added = _added_field(config_class, key) if verdict == "unknown" else None
        if verdict == "retired":
            notify(
                f"Unsloth: `{key}` is not supported by the installed "
                f"{removal_source(key)}'s {config_name} and will be IGNORED - {detail}."
            )
        elif added is not None:
            version, noop_values = added
            if isinstance(value, str) and value in noop_values:
                continue
            notify(
                f"Unsloth: `{key}` needs TRL >= {version} for {config_name}, and "
                f"the installed TRL is older, so `{key} = {value!r}` will be IGNORED. "
                f"Upgrade TRL to use it."
            )
        else:
            notify(
                f"Unsloth: `{key}` is not a valid {config_name} argument for the "
                f"installed TRL and will be IGNORED. Check the spelling, or your "
                f"TRL version if this argument used to work."
            )

    return forwarded


_CHOSEN_EVAL_BATCH = "_unsloth_eval_batch_is_chosen"


def track_chosen_eval_batch(config_class):
    """Notes on each config whether an eval batch of 8 is a choice: plain TRL configs hold an untouched 8."""
    init = config_class.__init__
    # A signature that defaults to 8 too says nothing about the caller.
    if _init_default(config_class, "per_device_eval_batch_size") in (_MISSING, 8):
        return

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        # HfArgumentParser, dataclasses.replace and to_dict() pass all fields (over 100), the untouched 8 included.
        self.__dict__[_CHOSEN_EVAL_BATCH] = len(args) + len(kwargs) < 50

    config_class.__init__ = __init__


def keeps_chosen_eval_batch(args, model, group):
    from ._utils import _is_unsloth_tensor_parallel, _unsloth_env_size
    return (
        getattr(args, _CHOSEN_EVAL_BATCH, False)
        # Its retry after running out of memory lowers only the training batch.
        and not getattr(args, "auto_find_batch_size", False)
        and args.per_device_eval_batch_size * args.world_size % group == 0
        # Tensor parallel ranks share their rows; UNSLOTH_TP_SIZE splits the model only later.
        and not _is_unsloth_tensor_parallel(model)
        and _unsloth_env_size("UNSLOTH_TP_SIZE") <= 1
    )
