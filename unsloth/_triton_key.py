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
_ENDS = 4096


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
            code = entry.name.endswith(".py")
            if code or os.path.basename(os.path.dirname(entry.path)) == "_C":
                # Not the stat alone: Windows, read-only images and network drives may repeat it for another file. The
                # start of a library holds its build id. Opening first also refreshes the stat of a network drive.
                with open(entry.path, "rb") as file:
                    stat = os.fstat(file.fileno())
                    content = file.read() if code else file.read(_ENDS)
                    if not code and stat.st_size > _ENDS:
                        file.seek(-_ENDS, os.SEEK_END)
                        content += file.read()
            else:
                stat, content = os.stat(entry.path), b""
            line = (
                f"{entry.path} {stat.st_size} {stat.st_mtime_ns} {stat.st_ctime_ns} {stat.st_ino} "
            )
            digest.update(line.encode("utf-8", "surrogatepass"))
            digest.update(hashlib.sha256(content).digest())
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
            # An update that ran while the key was computed: this key may be of both versions.
            if _signature(triton, getattr(module, "__version__", "")) == signature:
                write_json(path, dict(signature = signature, key = key))
        except Exception:
            pass
        return key

    module.triton_key = triton_key


def install():
    if not is_off():
        for target in _TARGETS:
            run_after_import(target, _keep_key)
