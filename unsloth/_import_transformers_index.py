# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Remember which transformers file defines which name.

`import transformers` opens and reads every file under transformers/models (about 3,600) to list the public names, at
every start: about a second. The list only depends on those files, so it is kept in ~/.cache/unsloth/import_index and
used again while every file there still has the same name, size and modification time. Anything unexpected takes
transformers' own scan. UNSLOTH_IMPORT_INDEX=0 turns it off. Stdlib only."""

import functools
import hashlib
import importlib.machinery
import json
import os
import sys

__all__ = ["install"]

_TARGET = "transformers.utils.import_utils"
_FORMAT = 1
_KEEP = 8  # one file per environment


def _cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "unsloth", "import_index")


def _signature(models, import_utils):
    """Name, size and modification time of everything the scan reads, and of the scan itself."""
    digest = hashlib.sha256(f"{_FORMAT}\0{models}".encode("utf-8", "surrogatepass"))
    stat = os.stat(import_utils)
    digest.update(f"{stat.st_size} {stat.st_mtime_ns}".encode())
    folders = [models]
    while folders:
        folder = folders.pop()
        with os.scandir(folder) as entries:
            entries = sorted(entries, key = lambda entry: entry.name)
        for entry in entries:
            if entry.name == "__pycache__":
                continue
            if entry.is_dir():
                folders.append(entry.path)
                line = f"{entry.path}\n"
            else:
                stat = entry.stat()
                line = f"{entry.path} {stat.st_size} {stat.st_mtime_ns}\n"
            digest.update(line.encode("utf-8", "surrogatepass"))
    return digest.hexdigest()


def _encode(structure):
    return [
        [sorted(backends), {module: sorted(names) for module, names in modules.items()}]
        for backends, modules in structure.items()
    ]


def _decode(rows):
    return {
        frozenset(backends): {module: set(names) for module, names in modules.items()}
        for backends, modules in rows
    }


class _Index:
    def __init__(self, models, import_utils):
        name = hashlib.sha256(models.encode("utf-8", "surrogatepass")).hexdigest()[:16]
        self.path = os.path.join(_cache_dir(), f"transformers-{name}.json")
        self.signature = _signature(models, import_utils)
        self.scans = {}
        try:
            with open(self.path, encoding = "utf-8") as file:
                stored = json.load(file)
            if stored["signature"] == self.signature:
                self.scans = stored["scans"]
        except Exception:
            pass

    def get(self, prefix):
        rows = self.scans.get(prefix or "")
        return None if rows is None else _decode(rows)

    def put(self, prefix, structure):
        rows = _encode(structure)
        if _decode(rows) != structure:
            return
        self.scans[prefix or ""] = rows
        folder = os.path.dirname(self.path)
        temporary = f"{self.path}.{os.getpid()}.tmp"
        os.makedirs(folder, exist_ok = True)
        try:
            with open(temporary, "w", encoding = "utf-8") as file:
                json.dump(dict(signature = self.signature, scans = self.scans), file)
            os.replace(temporary, self.path)
        except BaseException:
            try:
                os.remove(temporary)
            except OSError:
                pass
            raise
        files = [os.path.join(folder, x) for x in os.listdir(folder) if x.endswith(".json")]
        for old in sorted(files, key = os.path.getmtime)[:-_KEEP]:
            os.remove(old)


def _remembering(module):
    scan = module.define_import_structure
    models = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(module.__file__))), "models"
    )
    state = {}

    @functools.wraps(scan)
    def define_import_structure(module_path, prefix = None):
        try:
            folder = os.path.abspath(os.fspath(module_path))
            if os.path.basename(folder) == "__init__.py":
                folder = os.path.dirname(folder)
            if folder != models:
                return scan(module_path, prefix)
            if prefix in state:
                return state[prefix]
            index = state.get(_Index)
            if index is None:
                index = state[_Index] = _Index(models, module.__file__)
            found = index.get(prefix)
        except Exception:
            return scan(module_path, prefix)
        if found is None:
            found = scan(module_path, prefix)
            try:
                index.put(prefix, found)
            except Exception:
                pass
        state[prefix] = found  # the scan is an lru_cache: the same object again
        return found

    def cache_clear():
        state.clear()
        scan.cache_clear()

    for name in ("cache_info", "cache_parameters"):
        if hasattr(scan, name):
            setattr(define_import_structure, name, getattr(scan, name))
    define_import_structure.cache_clear = cache_clear
    module.define_import_structure = define_import_structure


class _Finder:
    """Finds transformers.utils.import_utils as usual and wraps its scan once it is loaded."""

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        loader = getattr(spec, "loader", None)
        run = getattr(loader, "exec_module", None)
        if run is None:
            return None

        def exec_module(module):
            run(module)
            try:
                del loader.exec_module
                _remembering(module)
            except Exception:
                pass

        try:
            loader.exec_module = exec_module
        except Exception:
            return None
        return spec


def install():
    if os.environ.get("UNSLOTH_IMPORT_INDEX", "1").strip().lower() in ("0", "off", "false", "no"):
        return
    if _TARGET not in sys.modules and not any(isinstance(x, _Finder) for x in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
