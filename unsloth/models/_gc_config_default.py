# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""TRL configs default gradient_checkpointing=True, which would override the model's False."""

import functools
import inspect

__all__ = [
    "EXPLICIT_FLAG",
    "track_explicit_gradient_checkpointing",
    "honour_gradient_checkpointing_off",
    "is_activation_checkpointing",
]

EXPLICIT_FLAG = "_unsloth_gradient_checkpointing_explicit"
_WRAPPED_FLAG = "_unsloth_tracks_explicit_gradient_checkpointing"
_NOTED = set()
_FIELDS = ("gradient_checkpointing", "activation_checkpointing")


def is_activation_checkpointing(model, default = False):
    """transformers 5.23 renamed is_gradient_checkpointing; the old name warns on every read."""
    for name in ("is_activation_checkpointing", "is_gradient_checkpointing"):
        try:
            return getattr(model, name)
        except AttributeError:
            continue
    return default


def _note(key, message):
    if key in _NOTED:
        return
    _NOTED.add(key)
    print(message)


def track_explicit_gradient_checkpointing(config_class):
    init = config_class.__dict__.get("__init__")
    if init is None or getattr(init, _WRAPPED_FLAG, False):
        return False
    try:
        names = list(inspect.signature(init).parameters)
    except (TypeError, ValueError):
        return False
    if "gradient_checkpointing" not in names:
        return False
    # transformers >= 5.23 renames it activation_checkpointing and mirrors the old name from the new one.
    fields = [name for name in _FIELDS if name in names]
    positions = [names.index(name) - 1 for name in fields]

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        explicit = any(name in kwargs for name in fields) or len(args) > min(positions)
        init(self, *args, **kwargs)
        # Not a dataclass field: to_dict(), to_json_string() and asdict() never see it.
        self.__dict__[EXPLICIT_FLAG] = explicit

    setattr(__init__, _WRAPPED_FLAG, True)
    config_class.__init__ = __init__

    # Inside __init__ the flag is not set yet, so the dataclass's own assignments do not count.
    original_setattr = config_class.__setattr__

    def __setattr__(self, name, value):
        original_setattr(self, name, value)
        if name in _FIELDS and EXPLICIT_FLAG in self.__dict__:
            self.__dict__[EXPLICIT_FLAG] = True
            # The Trainer reads the new name, TRL and Unsloth the old one.
            for other in _FIELDS:
                if other in self.__dict__:
                    self.__dict__[other] = value

    config_class.__setattr__ = __setattr__
    return True


def honour_gradient_checkpointing_off(args, model):
    if args is None or model is None or not getattr(args, "gradient_checkpointing", False):
        return False
    try:
        recorded = model._unsloth_gradient_checkpointing
    except Exception:
        return False
    if recorded is not False:
        return False
    explicit = getattr(args, "__dict__", {}).get(EXPLICIT_FLAG, None)
    if explicit is None:
        _note(
            "unknown",
            "Unsloth: the model was set up with use_gradient_checkpointing = False, but the trainer config "
            f"({type(args).__name__}) has gradient_checkpointing = True, so gradient checkpointing stays on. "
            "Pass gradient_checkpointing = False in the config to train without it.",
        )
        return False
    if explicit:
        _note(
            "explicit",
            "Unsloth: the model was set up with use_gradient_checkpointing = False, but the trainer config sets "
            "gradient_checkpointing = True explicitly, so gradient checkpointing stays on.",
        )
        return False
    args.gradient_checkpointing = False
    if hasattr(args, "activation_checkpointing"):
        args.activation_checkpointing = False
    _note(
        "off",
        "Unsloth: the model was set up with use_gradient_checkpointing = False, so gradient checkpointing stays "
        f"off (TRL's {type(args).__name__} defaults it to True). If you run out of memory, use "
        'use_gradient_checkpointing = "unsloth" (or pass gradient_checkpointing = True in the config).',
    )
    return True
