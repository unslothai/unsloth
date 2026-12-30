# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton names its cached kernels after a hash of its own installation: every process reads 500 MB before the first
kernel, 1.6 s on Colab. Keep the hash until a file of the installation changes. Stdlib only."""

import functools
import hashlib
import json
import os
import sys

from ._import_transformers_index import cache_dir, is_off, run_after_import, write_json

__all__ = ["install"]

# Defined in triton.compiler.compiler before Triton 3.3.
_TARGETS = ("triton.runtime.cache", "triton.compiler.compiler")


def _signature(triton, version):
    digest = hashlib.sha256(
        f"1\0{version}\0{sys.version}\0{triton}".encode("utf-8", "surrogatepass")
    )
    folders = [
        os.path.join(triton, x) for x in ("_C", "backends", "compiler", "language", "runtime")
    ]
    while folders:
        with os.scandir(folders.pop()) as entries:
            entries = sorted(entries, key = lambda entry: entry.name)
        for entry in entries:
            if entry.is_dir():
                if entry.name != "__pycache__":
                    folders.append(entry.path)
                continue
            # The change time as well: pip and uv may give a new file the size and date of the old one.
            stat = os.stat(entry.path)
            line = (
                f"{entry.path} {stat.st_size} {stat.st_mtime_ns} {stat.st_ctime_ns} {stat.st_ino}\n"
            )
            digest.update(line.encode("utf-8", "surrogatepass"))
    return digest.hexdigest()


def _keep_key(module):
    stock = getattr(module, "triton_key", None)
    if getattr(stock, "__module__", None) != module.__name__:
        return  # imported from the other module, where it is wrapped already

    @functools.lru_cache()
    @functools.wraps(stock)
    def triton_key():
        try:
            triton = os.path.dirname(os.path.dirname(os.path.abspath(module.__file__)))
            name = hashlib.sha256(triton.encode("utf-8", "surrogatepass")).hexdigest()[:16]
            path = os.path.join(cache_dir(), f"triton-{name}.json")
            signature = _signature(triton, getattr(module, "__version__", ""))
        except Exception:
            return stock()
        try:
            with open(path, encoding = "utf-8") as file:
                kept = json.load(file)
            if kept["signature"] == signature and isinstance(kept["key"], str) and kept["key"]:
                return kept["key"]
        except Exception:
            pass
        key = stock()
        try:
            write_json(path, dict(signature = signature, key = key))
        except Exception:
            pass
        return key

    module.triton_key = triton_key


def install():
    if not is_off():
        for target in _TARGETS:
            run_after_import(target, _keep_key)
