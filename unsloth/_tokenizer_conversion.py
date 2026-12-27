# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Converts a repo without tokenizer.json (Qwen4: tiktoken.model) once: later loads and starts read the result."""

import functools
import hashlib
import json
import os
import sys
import threading

__all__ = ["fix_transformers_repeated_tokenizer_conversion"]

_SWITCH = "UNSLOTH_TOKENIZER_CACHE"
_FORMAT = 1
_KEEP = 8
_FLAG = "_unsloth_tokenizer_conversion"
_CONVERTERS = "transformers.convert_slow_tokenizer"

_own_stack = threading.local()
_unsaved = {}


def _enabled():
    return os.environ.get(_SWITCH, "1").strip().lower() not in ("0", "false", "no", "off")


def _cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "unsloth", "tokenizers")


def _on_own_stack(function, *args, **kwargs):
    # A loop that calls at the end of a 16 KB block of Python's stack maps and unmaps a block on every
    # call, so the same conversion took 2 or 9 seconds by the caller's depth. A thread starts a new block.
    if getattr(_own_stack, "active", False):
        return function(*args, **kwargs)
    outcome = {}

    def run():
        _own_stack.active = True
        try:
            outcome["value"] = function(*args, **kwargs)
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target = run, name = "unsloth-tokenizer-conversion", daemon = True)
    try:
        thread.start()
    except RuntimeError:
        return function(*args, **kwargs)
    thread.join()
    if "error" in outcome:
        try:
            raise outcome["error"]
        finally:
            outcome.clear()
    return outcome["value"]


def _key(converter):
    """What the result depends on, or None when that is not known."""
    try:
        import tokenizers
        import transformers

        arguments = dict(vars(converter))
        vocab_file = arguments.pop("vocab_file")
        for name, value in arguments.items():
            if value is None or isinstance(value, (str, bool)):
                continue
            arguments[name] = value = list(value)
            if not all(type(token) is str for token in value):
                return None
        kind = type(converter)
        source = os.stat(sys.modules[kind.__module__].__file__)
        about = [_FORMAT, transformers.__version__, tokenizers.__version__]
        about += [source.st_size, source.st_mtime_ns, kind.__module__, kind.__qualname__, arguments]
        digest = hashlib.sha256(json.dumps(about, sort_keys = True).encode())
        with open(vocab_file, "rb") as file:
            digest.update(file.read())
        return digest.hexdigest()
    except Exception:
        return None


def _load(key):
    from tokenizers import Tokenizer

    try:
        if key in _unsaved:
            return Tokenizer.from_buffer(_unsaved[key])
        path = os.path.join(_cache_dir(), f"{key}.json")
        if not os.path.isfile(path):
            return None
        tokenizer = Tokenizer.from_file(path)
    except Exception:
        return None
    try:
        os.utime(path)
    except OSError:
        pass
    return tokenizer


def _save(key, tokenizer):
    folder = _cache_dir()
    path = os.path.join(folder, f"{key}.json")
    temporary = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(folder, exist_ok = True)
        try:
            tokenizer.save(temporary, pretty = False)
            os.replace(temporary, path)
        except BaseException:
            try:
                os.remove(temporary)
            except OSError:
                pass
            raise
    except Exception:
        _unsaved.clear()  # no place on disk: keep the last one for this process
        _unsaved[key] = tokenizer.to_str().encode()
        return
    try:
        files = [os.path.join(folder, name) for name in os.listdir(folder)]
        for old in sorted(files, key = os.path.getmtime)[:-_KEEP]:
            os.remove(old)
    except OSError:
        pass


def _converted_once(converted, owner):
    @functools.wraps(converted)
    def once(self):
        if not _enabled():
            return converted(self)
        key = _key(self) if type(self) is owner else None
        tokenizer = None if key is None else _load(key)
        if tokenizer is None:
            tokenizer = _on_own_stack(converted, self)
            if key is not None:
                _save(key, tokenizer)
        return tokenizer

    return once


class _Unshared:
    """Holds a tokenizer nobody else has: the backend copies what it is given, 1 second for 250,000 tokens."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __deepcopy__(self, memo):
        return self.tokenizer


def _native_format(convert, owner):
    @functools.wraps(convert)
    def once(cls, *args, **kwargs):
        if not _enabled():
            return convert(cls, *args, **kwargs)
        found = _on_own_stack(convert, cls, *args, **kwargs)
        tokenizer = found.get("tokenizer_object")
        if tokenizer is not None and "tokenizer_object" not in kwargs:
            if cls.__init__ is owner.__init__:
                found["tokenizer_object"] = _Unshared(tokenizer)
        return found

    return once


def _with_own_stack(function, owner):
    @functools.wraps(function)
    def call(*args, **kwargs):
        if not _enabled():
            return function(*args, **kwargs)
        return _on_own_stack(function, *args, **kwargs)

    return call


def _patch(module, owner, name, wrap):
    owner = getattr(module, owner, None)
    current = vars(owner).get(name) if owner is not None else None
    function = getattr(current, "__func__", current)
    if function is None or getattr(function, _FLAG, False):
        return
    patched = wrap(function, owner)
    setattr(patched, _FLAG, True)
    setattr(owner, name, patched if current is function else type(current)(patched))


def fix_transformers_repeated_tokenizer_conversion():
    """transformers converts tiktoken.model again on every load, twice per Unsloth load, 2 to 9 seconds each."""
    import importlib
    for module, owner, name, wrap in (
        (_CONVERTERS, "TikTokenConverter", "converted", _converted_once),
        # tekken.json gives two tokens one id: its result cannot be read back from a file.
        (_CONVERTERS, "MistralConverter", "converted", _with_own_stack),
        (_CONVERTERS, "SentencePieceExtractor", "extract", _with_own_stack),
        (_CONVERTERS, "GemmaSentencePieceExtractor", "extract", _with_own_stack),
        (
            "transformers.tokenization_utils_tokenizers",
            "TokenizersBackend",
            "convert_to_native_format",
            _native_format,
        ),
    ):
        try:
            _patch(importlib.import_module(module), owner, name, wrap)
        except Exception:
            continue
