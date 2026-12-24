# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Hub error in transformers' Mistral regex probe must not fail a cached tokenizer load.

transformers 4.57.x up to the 5.x releases before the upstream guard call ``huggingface_hub.model_info`` from
``_patch_mistral_regex`` on every load of a large-vocabulary tokenizer by repo id (even ``local_files_only``, unless
HF_HUB_OFFLINE is set), and let its error escape: a 429 rate limit, a timeout or no connection then surfaces as
``OSError: Unable to load vocabulary from file`` with every file already on disk. Later transformers catch it and
assume "not a Mistral base"; ``install()`` gives the older ones the same answer. Only Hub and transport errors are
caught, so a broken tokenizer file still fails. Torch-free; a no-op without transformers.
"""

from __future__ import annotations

import functools
import threading
from typing import Any, Iterable, Optional

_MARK = "_unsloth_hub_probe_guarded"
_LOCK = threading.Lock()


def hub_probe_error(exc: BaseException) -> bool:
    """An error from asking the Hub (any HTTP status, offline mode, no connection, a timeout), not from a file."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled
        if isinstance(exc, (HfHubHTTPError, OfflineModeIsEnabled)):
            return True
    except ImportError:
        pass
    from core.inference.hub_reachability import httpx_modules

    if any(isinstance(exc, httpx.HTTPError) for httpx in httpx_modules()):
        return True
    try:
        import requests
        if isinstance(exc, requests.RequestException):
            return True
    except ImportError:
        pass
    return False


def _guard(func: Any) -> Any:
    @functools.wraps(func)
    def _patch_mistral_regex(cls, tokenizer, *args, **kwargs):
        try:
            return func(cls, tokenizer, *args, **kwargs)
        except Exception as exc:
            if not hub_probe_error(exc):
                raise
            # Same answer as later transformers: an unanswered probe means "not a Mistral base", tokenizer as is.
            return tokenizer

    setattr(_patch_mistral_regex, _MARK, True)
    return _patch_mistral_regex


def _default_targets() -> list:
    """The transformers base classes that define the probe on 5.x (TokenizersBackend) and 4.57.x."""
    classes = []
    try:
        from transformers.tokenization_utils_tokenizers import TokenizersBackend
        classes.append(TokenizersBackend)
    except Exception:  # noqa: BLE001 - not this transformers
        pass
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        classes.append(PreTrainedTokenizerBase)
    except Exception:  # noqa: BLE001
        pass
    try:
        from transformers.tokenization_utils_fast import PreTrainedTokenizerFast
        classes.append(PreTrainedTokenizerFast)
    except Exception:  # noqa: BLE001
        pass
    return classes


def install(targets: Optional[Iterable[Any]] = None) -> int:
    """Guard every loaded tokenizer class that defines ``_patch_mistral_regex``; idempotent, never raises.

    ``targets``: classes (tests); default the transformers base classes. Returns how many were guarded now."""
    done = 0
    try:
        if targets is None:
            classes = _default_targets()
        else:
            classes = list(targets)
        with _LOCK:
            for cls in classes:
                raw = cls.__dict__.get("_patch_mistral_regex")
                if not isinstance(raw, classmethod) or getattr(raw.__func__, _MARK, False):
                    continue
                setattr(cls, "_patch_mistral_regex", classmethod(_guard(raw.__func__)))
                done += 1
    except Exception:  # noqa: BLE001 - a guard that cannot install leaves transformers as it was
        return done
    return done
