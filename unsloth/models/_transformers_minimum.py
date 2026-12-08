# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Name the transformers release a new model type needs. Plain Python: the CPU loader imports it without Triton."""

import re

from transformers import __version__ as transformers_version

__all__ = [
    "TransformersTooOldError",
    "_MIN_TRANSFORMERS_FOR_MODEL_TYPE",
    "_raise_if_transformers_too_old",
]


class TransformersTooOldError(ImportError):
    # Final: the GGUF packed retry must not replace it (its own refusals name older minimums).
    _unsloth_transformers_minimum = True


# (model type pattern, name, first transformers release registering it). qwen4_exp shipped earlier.
_MIN_TRANSFORMERS_FOR_MODEL_TYPE = (
    (re.compile(r"\bqwen4(?:_moe)?(?:_text)?\b"), "Qwen4", "5.26.0"),
    (re.compile(r"qwen3_5"), "Qwen3.5", "5.2.0"),
    (re.compile(r"\binkling2(?:_loop)?(?:_text)?\b"), "Inkling 2", "5.24.0"),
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


def _raise_if_transformers_too_old(autoconfig_error):
    # Only the type transformers names in its refusal: a path or repo id elsewhere in the message never counts.
    model_types = [m.group(1) for p in _MODEL_TYPE_IN_ERROR for m in p.finditer(autoconfig_error)]
    for pattern, name, minimum in _MIN_TRANSFORMERS_FOR_MODEL_TYPE:
        # Probe the registry, not the version (dev builds parse above the release): a transformers that registers
        # the type can still refuse it (e.g. its GGUF loader), which is not a version issue.
        if any(pattern.search(t) and t not in _transformers_model_types() for t in model_types):
            raise TransformersTooOldError(
                f"Unsloth: Your transformers version of {transformers_version} does not support {name}.\n"
                f"The minimum required version is {minimum}.\n"
                f'Try `pip install --upgrade "transformers>={minimum}"`\n'
                f"to obtain the latest transformers build, then restart this session."
            )
