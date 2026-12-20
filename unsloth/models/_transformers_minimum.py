# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Name the transformers release a new model type needs. Plain Python: the CPU loader imports it without Triton."""

import re

from transformers import __version__ as transformers_version

__all__ = [
    "_MIN_TRANSFORMERS_FOR_MODEL_TYPE",
    "_raise_if_transformers_too_old",
    "raise_if_transformers_too_old_in_chain",
    "transformers_minimum_error",
]


# (model type pattern, name, first transformers release registering it). qwen4_exp shipped earlier.
# Matched whole against the refused type.
_MIN_TRANSFORMERS_FOR_MODEL_TYPE = (
    (re.compile(r"qwen4(?:_moe)?(?:_text)?"), "Qwen4", "5.26.0"),
    (re.compile(r"qwen3_5(?:_moe)?(?:_text)?"), "Qwen3.5", "5.2.0"),
    (re.compile(r"qwen3_5(?:_moe)?_vision"), "Qwen3.5 vision", "5.6.0"),
    (re.compile(r"inkling2(?:_loop)?(?:_text)?"), "Inkling 2", "5.24.0"),
)


def _transformers_model_types():
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
        return CONFIG_MAPPING_NAMES
    except Exception:
        return {}


# transformers' own wording for a type it lacks: AutoConfig (4.57 - 5.26) and the GGUF config reader.
_MODEL_TYPE_IN_ERROR = (
    re.compile(r"has model type `([^`]+)` but Transformers does not recognize this architecture"),
    re.compile(r"GGUF model with architecture ([\w.\-]+) is not supported yet"),
)


def _transformers_release_below(minimum):
    # A dev / pre-release may predate the type whatever its number says: treat it as below.
    try:
        from packaging.version import Version
        installed = Version(transformers_version)
        return installed.is_prerelease or installed.release < Version(minimum).release
    except Exception:
        return True


def transformers_minimum_error(name, minimum):
    # transformers 5.23.0 onwards requires Python >= 3.11.
    python = (
        " (it needs Python 3.11 or newer)"
        if tuple(map(int, minimum.split(".")[:2])) >= (5, 23)
        else ""
    )
    error = ImportError(
        f"Unsloth: Your transformers version of {transformers_version} does not support {name}.\n"
        f"The minimum required version is {minimum}.\n"
        f'Try `pip install --upgrade "transformers>={minimum}"`\n'
        f"to obtain the latest transformers build{python}, then restart this session."
    )
    # A plain ImportError (pickles across processes) marked final: the GGUF packed retry keeps it.
    error._unsloth_transformers_minimum = True
    return error


def _raise_if_transformers_too_old(autoconfig_error):
    # Only the type transformers names in its refusal: a path or repo id elsewhere in the message never counts.
    model_types = [m.group(1) for p in _MODEL_TYPE_IN_ERROR for m in p.finditer(autoconfig_error)]
    for pattern, name, minimum in _MIN_TRANSFORMERS_FOR_MODEL_TYPE:
        # Registered but refused (e.g. by its GGUF loader), or unregistered on a release at or above the minimum
        # (a misspelled type): not a version issue. Dev builds may predate the type whatever their number says.
        if _transformers_release_below(minimum) and any(
            pattern.fullmatch(t) and t not in _transformers_model_types() for t in model_types
        ):
            raise transformers_minimum_error(name, minimum)


def raise_if_transformers_too_old_in_chain(error, stop = None):
    """The same check over an error and its causes (a wrapper may re-raise transformers' refusal). `stop` is the
    exception already being handled when the load began (`sys.exc_info()[1]` at entry): the walk ends there."""
    seen = set()
    while error is not None and error is not stop and id(error) not in seen:
        if getattr(error, "_unsloth_transformers_minimum", False):
            raise error  # already named: final, no retry may replace it
        seen.add(id(error))
        _raise_if_transformers_too_old(str(error))
        error = error.__cause__ or error.__context__
