# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import sys

_INIT_ONLY_STATE = ("_vocab", "_merges")
_MARKER = "_unsloth_studio_tokenizer_fingerprint"


def _is_rust_tokenizer(value) -> bool:
    from tokenizers import Tokenizer

    wrapper = getattr(sys.modules.get("unsloth.tokenizers_v1"), "TokenizersV1Backend", None)
    if wrapper is not None and type(value) is wrapper:
        value = value._unsloth_base
    return isinstance(value, Tokenizer)


def _is_transformers_class(cls) -> bool:
    # Remote code in transformers_modules must not match.
    module = getattr(cls, "__module__", None) or ""
    return module == "transformers" or module.startswith("transformers.")


def _without_init_only(state):
    return {key: value for key, value in state.items() if key not in _INIT_ONLY_STATE}


class _InitStateFilter:
    """A proxy filters the emitted state, so concurrent readers see the object whole."""

    def __init__(self, pickler, target):
        self._pickler = pickler
        self._target = target

    def __getattr__(self, name):
        return getattr(self._pickler, name)

    def save_reduce(self, *args, **kwargs):
        if kwargs.get("obj") is self._target:
            if isinstance(kwargs.get("state"), dict):
                kwargs["state"] = _without_init_only(kwargs["state"])
            elif len(args) > 2 and isinstance(args[2], dict):
                args = args[:2] + (_without_init_only(args[2]),) + args[3:]
        return self._pickler.save_reduce(*args, **kwargs)


def install_tokenizer_fingerprint() -> bool:
    try:
        from datasets.utils import _dill
        import tokenizers  # noqa: F401
    except Exception:
        return False
    original = getattr(_dill, "_save_transformersPreTrainedTokenizerBase", None)
    pickler = getattr(_dill, "Pickler", None)
    if original is None or pickler is None:
        return False
    if getattr(original, _MARKER, False):
        return True

    def _save_tokenizer(pickler, obj):
        state = obj.__dict__
        if (
            not _is_transformers_class(type(obj))
            or not _is_rust_tokenizer(state.get("_tokenizer"))
            or not any(key in state for key in _INIT_ONLY_STATE)
        ):
            return original(pickler, obj)
        # Delegate so what datasets keeps out of the hash stays out.
        return original(_InitStateFilter(pickler, obj), obj)

    setattr(_save_tokenizer, _MARKER, True)
    _save_tokenizer.__wrapped__ = original
    # datasets caches the reducer per class, so patch dispatch too.
    _dill._save_transformersPreTrainedTokenizerBase = _save_tokenizer
    for obj_type, reducer in list(pickler.dispatch.items()):
        if reducer is original:
            pickler.dispatch[obj_type] = _save_tokenizer
    return True
