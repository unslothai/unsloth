#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Plans the test files a change can affect; what the record does not cover, or any error, runs them."""

from __future__ import annotations

import ast
import builtins
import collections
import contextlib
import fnmatch
import functools
import glob
import gzip
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Suite: its workflow and planned jobs ("floor": the same files at the lowest pins).
SUITES = {
    "distributed": (
        ".github/workflows/distributed-cpu-ci.yml",
        {"main": "distributed-cpu-tests", "floor": "cp-floor-pins"},
    ),
    "core": (".github/workflows/core-repo-tests-ci.yml", {"main": "core-repo-tests"}),
}
FORMAT = 1
OLDEST_DAYS = 4
# Decide how every test runs. Other shared helpers need no entry: what conftest loads counts for all.
EVERYTHING = (
    "pyproject.toml",
    "tests/conftest.py",
    "tests/__init__.py",
    "tests/_shared/ran_record.py",
    "tests/_shared/file_processes.py",
    "tests/_shared/rank_zygote.py",
    "tests/_shared/shard_split.py",
    ".github/scripts/distributed_ci_plan.py",
    ".github/actions/merge-ref-age/",
)
REQUIREMENTS = "studio/backend/requirements/"
TRAINER_WRITERS = ("unsloth/models/rl.py", "unsloth/models/rl_replacements.py")
TRAINERS = r"unsloth_compiled_cache/Unsloth\w+Trainer\.py"
SETUP_MINUTES = 1.7
JOB_MINUTES = {"distributed": 9, "core": 15}
RECORD_JOB_MINUTES = 18
FILE_WORKERS = 4
FILE_SECONDS = 2  # what a file costs beside its tests in tests/_shared/file_processes.py
UNKNOWN_SECONDS = 40
SMALL_MINUTES = 5
SCANS_FROM_FILES = (
    40  # a test that reads this many files of unsloth/ or tests/ also reads a new one
)

LOADED = re.compile(
    r"^\s*(?:from\s+[\w.]+\s+import\s+(?:\([^)]*\)|.*)|import\s.*|from\s+[\w.]+)|['\"/.]test_\w+(?:\.py)?['\"]",
    re.M,
)

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
# Harmless at module load: decorators that only wrap, and calls that cannot fail without arguments.
DECORATORS = set(
    "property staticmethod classmethod functools.cache functools.lru_cache functools.cached_property "
    "abc.abstractmethod contextlib.contextmanager torch.no_grad() torch.inference_mode()".split()
)
HOLDS = set("list set tuple frozenset collections.deque".split())
CALLS = HOLDS | set(
    "dict object collections.Counter collections.OrderedDict collections.defaultdict threading.Lock threading.RLock "
    "threading.local weakref.WeakKeyDictionary weakref.WeakSet weakref.WeakValueDictionary".split()
)


class Everything(Exception):
    """The change can affect any test."""


def units(
    source: str,
    layout = None,
    harmless = None,
) -> dict:
    """{key: (hash, names used, names bound)}; prefix f: function, c: class body, i: import, s: other statement

    harmless(rule, node): what else than the rules below cannot act at module load; it adds a: an attribute
    of a class body, and b: the rest of it without the names of its methods."""
    out, place = {}, []
    ready = {
        *dir(builtins),
        "__file__",
        "__name__",
    }

    def known(rule, n):
        if harmless is not None and harmless(rule, n):
            return True
        used = {
            x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)
        }
        return used <= ready and rule(n)

    def put(
        key,
        parts,
        names,
        binds = (),
    ):
        digest = hashlib.sha256("\0".join(parts).encode("utf-8", "replace")).hexdigest()[:12]
        if key in out:
            old = out[key]
            digest, names, binds = old[0] + digest, old[1] | names, (*old[2], *binds)
        out[key] = (digest, names, tuple(binds))
        if layout is not None and (key[0] in "is" or "." not in key):
            layout.append((key, tuple(place)))

    def walk(node, parts, names, prefix):
        todo = [node]
        while todo:
            n = todo.pop()
            if isinstance(n, FUNCTION):
                parts.append(f"def {n.name}")
                for d in filter(None, (*n.decorator_list, n.args, n.returns)):
                    walk(d, parts, names, prefix)
                function(n, prefix)
                continue
            if isinstance(n, ast.ClassDef):
                parts.append(f"class {n.name}")
                names.add(n.name)
                klass(n, prefix)
                continue
            if isinstance(n, ast.Name):
                names.add(n.id)
            elif isinstance(n, ast.Attribute):
                names.add(n.attr)
            elif isinstance(n, ast.alias):
                names.update(n.name.split("."))
            elif isinstance(n, ast.ImportFrom) and n.module:
                names.update(n.module.split("."))
            elif isinstance(n, ast.keyword) and n.arg:
                names.add(n.arg)
            elif (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and n.value.replace(".", "_").isidentifier()
            ):
                names.update(filter(None, n.value.split(".")))
            parts.append(type(n).__name__)
            for field, value in ast.iter_fields(n):
                if isinstance(value, ast.AST):
                    parts.append(field)
                    todo.append(value)
                elif isinstance(value, list):
                    parts.append(f"{field}{len(value)}")
                    for item in reversed(value):
                        todo.append(item) if isinstance(item, ast.AST) else parts.append(repr(item))
                elif field not in ("type_comment", "kind"):
                    parts.append(f"{field}={value!r}")

    def function(n, prefix):
        name = prefix + n.name
        parts, names = [type(n).__name__], set()
        for x in (*n.decorator_list, n.args, n.returns, *_without_docstring(n.body)):
            if x is None:
                continue
            walk(x, parts, names, name + ".<locals>.")
        put("f:" + name, parts, names)

    def klass(n, prefix):
        name = prefix + n.name
        parts, names = ["class"], set()
        for x in (*n.decorator_list, *n.bases, *n.keywords, *_without_docstring(n.body)):
            walk(x, parts, names, name + ".")
        put("c:" + name, parts, names)
        if harmless is not None:
            whole, names = ["class"], set()
            fields = [d for d in n.decorator_list if not known(_pure_decorator, d)]
            fields += [b for b in n.bases if not known(_plain_base, b)]
            for x in (*n.decorator_list, *n.bases, *n.keywords, *_without_docstring(n.body)):
                bound = _binds(x) if not fields and not n.decorator_list else ()
                if bound:
                    parts, used = [], set()
                    walk(x, parts, used, name + ".")
                    for attribute in bound:
                        put(f"a:{name}.{attribute}", parts, used)
                elif not isinstance(x, (*FUNCTION, ast.ClassDef)):
                    walk(x, whole, names, name + ".")
            put("b:" + name, whole, names, ("!fields",) if fields else ())
        parts, names = [], set()
        for x in (n, *(m for m in n.body if isinstance(m, FUNCTION))):
            for d in x.decorator_list:
                if not known(_pure_decorator, d):
                    walk(d, parts, names, name + ".")
            for d in _signature(x, lazy, known) if x is not n else ():
                walk(d, parts, names, name + ".")
        decorated = [
            d for d in n.decorator_list if harmless is None or not known(_pure_decorator, d)
        ]
        bases = (b for b in n.bases if isinstance(b, ast.Constant) or not known(_plain_base, b))
        for x in (*bases, *n.keywords, *_without_docstring(n.body)):
            # A class decorator such as dataclass reads the body, so its statements count.
            if not isinstance(x, (*FUNCTION, ast.ClassDef)) and (decorated or not known(_pure, x)):
                walk(x, parts, names, name + ".")
        if parts:
            put("s:!class " + name, parts, names)

    def branch(name, body):
        place.append(name)
        statements(body)
        place.pop()

    def statements(body):
        for n in body:
            parts, names = [], set()
            if isinstance(n, FUNCTION):
                function(n, "")
                effects = _signature(n, lazy, known)
                if effects:
                    for d in effects:
                        walk(d, parts, names, "")
                    put("s:!def " + n.name, parts, names)
                    parts, names = [], set()
                for d in _evaluated(n, lazy):
                    walk(d, parts, names, "")
                if names:
                    put("s:&" + n.name, parts, names)
                parts, names = [], set()
                if n.decorator_list:
                    for d in n.decorator_list:
                        walk(d, parts, names, "")
                    if not all(known(_pure_decorator, d) for d in n.decorator_list):
                        names.add("!load")
                    put("s:@" + n.name, parts, names, (n.name,))
            elif isinstance(n, ast.ClassDef):
                klass(n, "")
            elif isinstance(n, ast.If):
                test = ast.unparse(n.test)
                if test.rpartition(".")[2] == "TYPE_CHECKING":
                    statements(n.orelse)
                    continue
                walk(n.test, parts, names, "")
                put("s:!if " + test, parts, names)
                branch("if " + test, n.body)
                branch("else " + test, n.orelse)
            elif isinstance(n, (ast.Try, ast.TryStar)):
                caught = [ast.unparse(h.type) if h.type else "" for h in n.handlers]
                branch(f"try {caught}", n.body)
                for h, name in zip(n.handlers, caught):
                    branch(f"except {name}", h.body)
                branch("else", n.orelse)
                branch("finally", n.finalbody)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    bound = a.asname or a.name.split(".")[0]
                    of = [str(getattr(n, "module", "")), str(getattr(n, "level", 0)), a.name]
                    module = a.name
                    if isinstance(n, ast.Import):
                        whole = (a.asname or a.name) == a.name.split(".")[0]
                        kept = whole and (a.name in sys.stdlib_module_names or a.name == "torch")
                    else:
                        kept = False
                    if kept or ast.unparse(n) in ("import torch.nn as nn", "from torch import nn"):
                        ready.add(bound)
                    else:
                        ready.discard(bound)
                    if isinstance(n, ast.ImportFrom):
                        module = "." * n.level + (n.module or "")
                    put(
                        "i:" + bound,
                        of,
                        {bound, "!" + module, f"?{module}:{of[2]}", *a.name.split(".")},
                        (bound,),
                    )
            elif not isinstance(n, ast.Pass) and not (
                isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
            ):
                walk(n, parts, names, "")
                bound = _binds(n)
                if not known(_pure, n):
                    names.add("!load")
                put(
                    "s:" + (",".join(bound) if bound else "!" + ast.unparse(n)[:200]),
                    parts,
                    names,
                    bound,
                )

    body = ast.parse(source).body
    lazy = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in body
    )
    statements(_without_docstring(body))
    return out


def _without_docstring(body: list) -> list:
    first = body[0] if body else None
    text = (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    )
    return body[1:] if text else body


def _pure(n) -> bool:
    """Whether a module-level statement or expression is known to only make a value and not to fail."""
    if isinstance(n, ast.Assign):
        for t in n.targets:
            pairs = isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple)
            if pairs and len(t.elts) == len(n.value.elts):
                if all(isinstance(x, ast.Name) for x in t.elts):
                    continue
            if not isinstance(t, ast.Name):
                return False
        return _pure(n.value)
    if isinstance(n, ast.AnnAssign):
        return (
            isinstance(n.target, ast.Name)
            and _plain_type(n.annotation)
            and (n.value is None or _pure(n.value))
        )
    if isinstance(n, ast.Name):
        return _builtin(n)
    if isinstance(n, (ast.Pass, ast.Constant, ast.Lambda)):
        return True
    if isinstance(n, (ast.Tuple, ast.List)):
        return all(map(_pure, n.elts))
    if isinstance(n, ast.Set):
        return all(map(_hashable, n.elts))
    if isinstance(n, ast.Dict):
        return all(map(_hashable, n.keys)) and all(map(_pure, n.values))
    if isinstance(n, (ast.UnaryOp, ast.BinOp)):
        return _number(n)
    if isinstance(n, ast.Compare):
        kinds = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)
        literal = all(isinstance(c, ast.Tuple) and _hashable(c) for c in n.comparators) or all(
            isinstance(c, ast.Constant) and isinstance(c.value, str) for c in n.comparators
        )
        return _text(n.left) and literal and all(isinstance(o, kinds) for o in n.ops)
    if isinstance(n, ast.Attribute):
        module, _, name = ast.unparse(n).rpartition(".")
        return _in_stdlib(module, name)
    return isinstance(n, ast.Call) and _pure_call(n)


def _builtin(n) -> bool:
    return isinstance(n, ast.Name) and (n.id in dir(builtins) or n.id == "__file__")


def _pure_call(n) -> bool:
    call, first = ast.unparse(n.func), n.args[0] if n.args else None
    if call == "re.compile":
        try:
            pattern, *flags = map(ast.unparse, [*n.args, *(k.value for k in n.keywords)])
            if all(re.fullmatch(r"re\.[A-Z]+( \| re\.[A-Z]+)*", f) for f in flags):
                flags = [eval(f, {"re": re}) for f in flags]  # noqa: S307 - only re.X | re.Y
                re.compile(ast.literal_eval(pattern), *flags)
                return True
        except Exception:  # noqa: BLE001 - not a literal, or not a pattern
            pass
        return False
    if call in CALLS and not n.args and not n.keywords or _text(n):
        return True
    if len(n.args) != 1 or n.keywords:
        return False
    if call in HOLDS:
        literal = isinstance(first, (ast.Tuple, ast.List, ast.Set))
        return literal and all(map(_hashable, first.elts))
    if call == "collections.defaultdict":
        return ast.unparse(first) in ("list", "set", "dict", "int")
    text = isinstance(first, ast.Constant) and isinstance(first.value, str)
    if call == "logging.getLogger":
        return text or ast.unparse(first) == "__name__"
    return text and call in ("contextvars.ContextVar", "os.environ.get", "os.getenv")


def _hashable(n) -> bool:
    if isinstance(n, ast.Tuple):
        return all(map(_hashable, n.elts))
    return isinstance(n, ast.Constant) or _number(n)


def _text(n) -> bool:
    """os.environ.get("NAME", "default"), also with .strip() and .lower()."""
    if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
        return False
    if ast.unparse(n.func) == "os.environ.get":
        texts = [a for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        return len(texts) == len(n.args) == 2 and not n.keywords
    return n.func.attr in ("strip", "lower", "upper") and not n.args and _text(n.func.value)


def _number(n) -> bool:
    if isinstance(n, ast.UnaryOp):
        return isinstance(n.op, (ast.USub, ast.UAdd)) and _number(n.operand)
    if isinstance(n, ast.BinOp):
        safe = isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)) and _number(n.right)
        right = n.right.value if isinstance(n.right, ast.Constant) else None
        whole = isinstance(n.op, (ast.Pow, ast.LShift, ast.FloorDiv)) and type(right) is int
        whole = whole and not any(isinstance(getattr(x, "value", 0), float) for x in ast.walk(n))
        return _number(n.left) and (safe or whole and 0 < right < 100)
    return isinstance(n, ast.Constant) and type(n.value) in (int, float)


def _in_stdlib(module: str, name: str) -> bool:
    top = module.split(".")[0]
    if top not in sys.stdlib_module_names or top in ("this", "antigravity"):
        return False
    try:
        found = importlib.import_module(module)
        if name and name != "*" and not hasattr(found, name):
            importlib.import_module(f"{module}.{name}")
        return True
    except Exception:  # noqa: BLE001 - not on this platform or not there at all
        return False


def _evaluated(n, lazy: bool) -> list:
    """The defaults and annotations that run where a function is defined."""
    a = n.args
    every = () if lazy else (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
    notes = [None if lazy else n.returns, *(x.annotation for x in every if x)]
    return [x for x in (*a.defaults, *a.kw_defaults, *notes) if x]


def _signature(n, lazy: bool, known) -> list:
    """Those that can fail or act."""
    values = {id(d) for d in (*n.args.defaults, *n.args.kw_defaults)}
    rules = ((x, _pure if id(x) in values else _plain_type) for x in _evaluated(n, lazy))
    return [x for x, rule in rules if not known(rule, x)]


def _plain_type(n) -> bool:
    """Whether an annotation or base uses only built-in, known torch or standard library names."""
    known = ("torch.Tensor", "torch.dtype", "torch.device", "torch.nn.Module", "nn.Module")
    if isinstance(n, ast.Attribute):
        return ast.unparse(n) in known or _pure(n)
    if isinstance(n, ast.BinOp):
        text = any(isinstance(x, ast.Constant) and x.value is not None for x in (n.left, n.right))
        return isinstance(n.op, ast.BitOr) and not text and all(map(_plain_type, (n.left, n.right)))
    if isinstance(n, ast.Subscript):
        return _plain_type(n.value) and _plain_type(n.slice)
    if isinstance(n, (ast.Tuple, ast.List)):
        return all(map(_plain_type, n.elts))
    return _builtin(n) or isinstance(n, ast.Constant)


def _plain_base(n) -> bool:
    return _plain_type(n)


def _pure_decorator(d) -> bool:
    if isinstance(d, ast.Call) and ast.unparse(d.func) == "functools.lru_cache" and not d.args:
        sizes = [k.value for k in d.keywords if k.arg == "maxsize"]
        whole = [
            x for x in sizes if isinstance(x, ast.Constant) and type(x.value) in (int, type(None))
        ]
        return len(whole) == len(d.keywords) == 1
    return ast.unparse(d) in DECORATORS


def _binds(n) -> tuple:
    """The names a module statement sets; () when it can do anything else."""
    if isinstance(n, ast.Assign):
        targets = [
            x for t in n.targets for x in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])
        ]
        if all(isinstance(t, ast.Name) for t in targets):
            return tuple(t.id for t in targets)
    if isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
        return (n.target.id,)
    # TABLE["a"] = x, TABLE["a"].append(x), TABLE.update(x): a change of TABLE.
    if (
        isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Subscript)
    ):
        target = n.targets[0]
    elif (
        isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr in ("append", "extend", "update", "add", "setdefault")
    ):
        target = n.value.func.value
    else:
        return ()
    while isinstance(target, ast.Subscript):
        target = target.value
    constant = isinstance(target, ast.Name) and target.id.lstrip("_")[:1].isupper()
    return (target.id,) if constant else ()


class Layout:
    """Where the recorded source and its tests are, and how a change selects tests (backend_ci_plan.py has its own)."""

    folders = ("unsloth/", "tests/")
    conftest = "tests/conftest.py"
    helpers = ("tests/_",)
    kinds = ()  # what else the record keeps of a test file
    own_errors = False  # a recorder error counts for its own test file only, not for all of its job
    harmless_at_load = None

    def source(self, path: str) -> bool:
        return path.startswith("unsloth/")

    def test(self, path: str) -> bool:
        return path.startswith("tests/")

    def loads(self, word: str) -> bool:
        """Whether a word of conftest can be a module that it loads."""
        return True

    def recorded(self, path: str) -> bool:
        """Whether the record keeps the hashes of its functions."""
        return self.source(path)

    def moved(self, path: str, record) -> set:
        """The tests that run because a file of the tests changed after the record."""
        if path.startswith(EVERYTHING):
            raise Everything(f"{path}, merged after the record")
        return _loaders(path, record)

    def select(self, *change, suite: str) -> set:
        return select(*change, suite)


class Git:
    def __init__(
        self,
        repo = None,
        layout = None,
    ):
        self.repo, self._units, self._names, self._trees = str(repo or REPO), {}, {}, {}
        self.layout = layout or Layout()
        self._words, self._batch = {}, None

    def run(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", self.repo, *args],
            check = True,
            capture_output = True,
            text = True,
            errors = "replace",
        ).stdout

    def text(self, blob: str) -> str:
        """One process for all of them: a plan reads thousands."""
        if self._batch is None:
            self._batch = subprocess.Popen(
                ["git", "-C", self.repo, "cat-file", "--batch"],
                stdin = subprocess.PIPE,
                stdout = subprocess.PIPE,
            )
        self._batch.stdin.write(f"{blob}\n".encode())
        self._batch.stdin.flush()
        found, kind, size = self._batch.stdout.readline().split()
        text = self._batch.stdout.read(int(size) + 1)[:-1]
        if found.decode() != blob or kind != b"blob" or len(text) != int(size):
            raise RuntimeError(f"git cat-file: {blob}")
        return text.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")

    def tree(self, commit: str) -> dict:
        """{path: blob} of the source and the tests."""
        if commit not in self._trees:
            rows = self.run("ls-tree", "-r", "-z", commit, *self.layout.folders).split("\0")
            self._trees[commit] = {row.split("\t", 1)[1]: row.split()[2] for row in rows if row}
        return self._trees[commit]

    def has(self, commit: str, folder: str) -> bool:
        return bool(self.run("ls-tree", "-d", commit, folder))

    def units(self, blob) -> dict:
        if blob is None:
            return {}
        if blob not in self._units:
            self._units[blob] = units(self.text(blob), harmless = self.layout.harmless_at_load)
        return self._units[blob]

    def moved(self, before: str, after: str) -> bool:
        """Whether module statements in both versions changed order or moved under another if / try."""
        old, new = [], []
        for blob, layout in ((before, old), (after, new)):
            units(self.text(blob), layout, self.layout.harmless_at_load)
        both = {key for key, _ in old} & {key for key, _ in new}
        return [x for x in old if x[0] in both] != [x for x in new if x[0] in both]

    def words(self, blob: str) -> set:
        """The words of a file of tests/; another test file only where it is imported or a string."""
        if blob not in self._words:
            text = self.text(blob)
            words = {word for word in re.findall(r"\w+", text) if not word.startswith("test_")}
            self._words[blob] = words.union(*map(re.compile(r"\w+").findall, LOADED.findall(text)))
        return self._words[blob]

    def names(self, blob) -> set:
        if blob not in self._names:
            names = set().union(*(unit[1] for unit in self.units(blob).values()))
            self._names[blob] = names.union(*(n[1:].split(".") for n in names if n[0] == "!"))
        return self._names[blob]

    def changed(self, base: str, head: str) -> list:
        """(path, blob before or None, blob after or None)"""
        rows = self.run("diff", "--raw", "--no-renames", "--no-abbrev", "-z", base, head).split(
            "\0"
        )
        gone = "0" * 40
        return [
            (path, *(None if blob == gone else blob for blob in meta.split()[2:4]))
            for meta, path in zip(rows[::2], rows[1::2])
        ]


class Record:
    """function -> the test files that ran it; a test file of the floor pins is "floor:tests/x.py"."""

    def __init__(self, data: dict, words: dict):
        self.units, self.blobs = data["units"], data["blobs"]
        self.files, self.words, self.conftest = (
            {name for name in data["files"] if name != "-"},
            words,
            {},
        )
        table = data["names"]
        kinds = ("ran", "modules", "reads", "lists", "source", "programs", "called")
        for kind in (*kinds, "imported"):
            setattr(self, kind, collections.defaultdict(set))
        for name, record in data["files"].items():
            tests = self.files if name == "-" else {name}
            for kind in kinds:
                for i in record.get(kind, ()):
                    getattr(self, kind)[table[i]] |= tests
            for i in record["imports"]:
                for j in data["imports"][str(i)]:
                    self.imported[table[j]] |= tests
        files_read = collections.Counter(
            (test, path.partition("/")[0]) for path, tests in self.reads.items() for test in tests
        )
        self.scanners = collections.defaultdict(set)
        for (test, folder), count in files_read.items():
            if count >= SCANS_FROM_FILES:
                self.scanners[folder].add(test)
        self.trainers = set()
        self.copied = collections.defaultdict(set)
        self.of_module = collections.defaultdict(set)
        for name, tests in self.ran.items():
            path, function = name.split(":", 1)
            self.of_module[path] |= tests
            if re.match(TRAINERS, path):
                self.trainers |= tests
                self.copied[re.split(r"[.]", function)[-1]] |= tests
        for path, tests in self.modules.items():
            self.of_module[path] |= tests
        # A function that runs while its module loads was recorded only for the first test file in the process.
        self.at_load = {table[i] for functions in data["loads"].values() for i in functions}
        for path, functions in data["loads"].items():
            for i in functions:
                self.ran[table[i]] |= self.of_module[path]
        self.methods = collections.defaultdict(set)
        for name in self.ran:
            path, function = name.split(":", 1)
            while "." in function:
                function = function.rpartition(".")[0]
                self.methods[f"{path}:{function}"].add(name)

    def named(self, name: str, path: str) -> set:
        """The tests with a file, their own or a helper, that names both the module and something in it."""
        module = _module(path)
        found = {i for i, words in self.texts.items() if name in words and module in words}
        tests = {test for test in self.files if not found.isdisjoint(self.takes.get(test, ()))}
        if len(name) > 3:
            tests |= {test for test in self.files if name in self.own.get(test, ())}
        return tests

    def sourced(self, path: str, name: str) -> set:
        """The tests that read the source of a function, or of what it is in."""
        found = set()
        while name:
            found |= self.source.get(f"{path}:{name}", set())
            name = name.rpartition(".")[0]
        return found


def _bound(units: dict) -> set:
    names = {name for unit in units.values() for name in unit[2]}
    return names | {key[2:] for key in units if key[0] in "fc" and "." not in key}


@functools.lru_cache(maxsize = None)
def _module(path: str) -> str:
    return Path(path).parent.name if path.endswith("/__init__.py") else Path(path).stem


def select(
    git: Git,
    base: str,
    head: str,
    record: Record,
    suite: str = "distributed",
) -> set:
    workflow, patterns = SUITES[suite][0], _trigger_paths(suite)
    changed, tests = git.changed(base, head), set()
    queue = []
    _with_helpers(git, head, record)
    tree = {
        p: b for p, b in git.tree(head).items() if p.startswith("unsloth/") and p.endswith(".py")
    }
    modules = {_module(p) for p in tree}

    def loads(path):
        """The tests for which the module loads: in `import unsloth`, or in a function that names it."""
        names[_module(path)].add(path)
        if path == TRAINER_WRITERS[1] and record.trainers:
            return record.trainers
        return record.imported.get(f"{path}:<module>", set()) | record.of_module.get(path, set())

    def safe_import(unit, others, added):
        """Whether an import cannot fail or act: stdlib names, or an unsloth module that `others` still import."""
        for origin in (name[1:] for name in unit[1] if name[0] == "!"):
            top = origin.split(".")[0]
            if top and top != "unsloth":
                takes = [n[1:].split(":") for n in unit[1] if n.startswith(f"?{origin}:")]
                if not all(_in_stdlib(m, "" if n == m else n) for m, n in takes):
                    return False
            elif (
                added
                or (unit[1] & modules) - set(origin.split("."))
                or not any("!" + origin in u[1] for k, u in others.items() if k[0] == "i")
            ):
                return False
        return True

    def library(path, name):
        """Whether a file has the name from another library: no test means this change by it."""
        blobs = (tree.get(path), git.tree(base).get(path))
        unit = next(filter(None, (git.units(blob).get("i:" + name) for blob in blobs)), None)
        origins = [n[1:].split(".")[0] for n in unit[1] if n[0] == "!"] if unit else []
        return bool(origins) and not {"", "unsloth"} & set(origins)

    gone = set()
    names = collections.defaultdict(set)
    for path, before, after in changed:
        if path.startswith(EVERYTHING) or path == workflow or path in _requirements():
            raise Everything(path)
        ours = path.startswith(("unsloth/", "tests/"))
        if not ours and not path.startswith(REQUIREMENTS) and _triggers(path, patterns):
            raise Everything(path)
        tests |= record.reads.get(path, set())
        if before is None or after is None:
            folder = os.path.dirname(path)
            tests |= record.lists.get(folder or "./", set())
            while folder and not git.has(base, folder) & git.has(head, folder):
                folder = os.path.dirname(
                    folder
                )  # a new or removed folder is an entry of the one above
                tests |= record.lists.get(folder or "./", set())
            tests |= record.scanners.get(path.partition("/")[0], set())
        if path.startswith("tests/"):
            tests |= _loaders(path, record) | record.modules.get(path, set())
        elif path.startswith("unsloth/") and path.endswith(".py"):
            tests |= record.source.get(f"{path}:*", set())
            old, new = git.units(before), git.units(after)
            for name in _bound(old) - _bound(new) | ({_module(path)} if after is None else set()):
                gone.add((path, name))
                names[name].add(path)
            for k in old.keys() | new.keys():
                one, two = old.get(k), new.get(k)
                if one and two and one[0] == two[0]:
                    continue
                queue.append((path, k, one, two))
                if k[0] == "i" and not all(
                    safe_import(*side) for side in ((one, new, False), (two, old, True)) if side[0]
                ):
                    tests |= loads(path)
            if before and after and git.moved(before, after):
                tests |= loads(path)
        elif path.startswith("unsloth/") and not path.endswith(".md"):
            raise Everything(path)
        elif path in record.of_module:
            tests |= record.of_module[path] | record.named(_module(path), path)
    # What a program the test starts on the checkout reads (git, a shell, a linter) is not recorded.
    tests |= set().union(*(ran for name, ran in record.programs.items() if name != "python -S"))
    if not queue and not names:
        return tests
    # Functions merged after the record may call what this change touches, and no test is known to run them.
    newer = {
        (path, key)
        for path, blob in tree.items()
        if git.tree(base).get(path) != record.blobs.get(path)
        for key, unit in git.units(blob).items()
        if record.units.get(path, {}).get(key) != unit[0]
    }
    needing = []
    done, defined, climbed = set(), collections.defaultdict(set), set()
    users, definers = collections.defaultdict(list), collections.defaultdict(set)
    if newer:
        for path, blob in tree.items():
            for key, unit in git.units(blob).items():
                if key[0] in "fc":
                    definers[key[2:].rpartition(".")[2]].add(path)
                for name in unit[1]:
                    users[name].append((path, key, unit))

    def uses(name, paths):
        """Queues every unit that uses a changed name, in its own file or in one that names that module."""
        package = any(path.endswith("/__init__.py") for path in paths)
        stems = {_module(path) for path in paths}
        lost = any((path, name) in gone for path in paths)
        imported = all("i:" + name in git.units(tree.get(path)) for path in paths)

        def taken(unit):
            return package or any(stems & set(n[1:].split(".")) for n in unit[1] if n[0] == "!")

        for path, blob in tree.items():
            words = git.names(blob)
            if path not in paths and not package and not stems & words:
                continue
            own = git.units(blob).get("i:" + name)
            if imported and path not in paths and own and not taken(own):
                continue
            for key, unit in git.units(blob).items():
                if name in unit[1] and key[2:] != name or key == "i:" + name and path not in paths:
                    queue.append((path, key, unit, unit))
                    if lost and key[0] in "isc":
                        needing.append(path)
                elif key == "i:*" and path not in paths and taken(unit):
                    if lost and name not in _bound(git.units(blob)):
                        gone.add((path, name))
                    names[name].add(path)  # from .module import *: the name is this file's too

    def climb(path, name):
        """Past direct callers a name links by itself only if one file defines it and it has several words."""
        todo = [(path, name, 0)]
        while todo:
            path, name, depth = todo.pop()  # 0: the function, 1: its callers, 2: theirs and so on
            for part in name.split("."):
                if part == "<locals>" or part.startswith("__") or (path, part, depth) in climbed:
                    continue
                climbed.add((path, part, depth))
                telling = "_" in part.strip("_") and len(definers[part]) == 1
                for user, key, unit in users[part]:
                    if key[0] == "i":
                        continue
                    near = user == path or _module(path) in git.names(tree[user])
                    if (user, key) in newer and (near or telling or depth < 2):
                        queue.append((user, key, unit, unit))
                    elif key[0] in "fc" and near:
                        todo.append((user, key[2:], min(depth + 1, 2)))

    while queue or names:
        while needing:
            tests |= loads(needing.pop())
        if not queue:
            name, paths = names.popitem()
            paths = paths - defined[name]
            if paths:
                defined[name] |= paths
                if name != "__all__":
                    ours = (path for path in paths if not library(path, name))
                    tests |= set().union(*(record.named(name, path) for path in ours))
                uses(name, paths)
            continue
        path, key, before, after = queue.pop()
        propagated = before is after
        if (path, key, propagated) in done:
            continue
        done.add((path, key, propagated))
        kind, name = key[0], key[2:]
        full, last = f"{path}:{name}", name.rpartition(".")[2]
        if kind in "fc":
            tests |= record.sourced(path, name)
        if kind == "f":
            tests |= record.ran.get(full, set())
            if full in record.imported:
                narrow = record.trainers if path in TRAINER_WRITERS else set()
                tests |= narrow or record.imported[full]
            if path in TRAINER_WRITERS:
                tests |= record.copied.get(last, set())
            owner = name.rpartition(".")[0]
            if before is None or after is None:
                if owner and not owner.endswith("<locals>"):
                    # A new or removed method: the tests of its class, or else any test running this method name.
                    names[owner.rpartition(".")[2]].add(path)
                    of_class = set().union(
                        *(record.ran[n] for n in record.methods.get(f"{path}:{owner}", ()))
                    )
                    tests |= of_class
                    if not of_class and not last.startswith("__"):
                        tests |= set().union(
                            *(t for n, t in record.ran.items() if n.endswith("." + last))
                        )
                elif not owner:
                    names[last].add(path)
        elif kind == "c":
            tests |= record.ran.get(full, set())
            tests |= set().union(*(record.ran[n] for n in record.methods.get(full, ())))
            names[last].add(path)
        elif name.startswith("!"):
            tests |= loads(path)
        else:
            if not propagated and any("!load" in u[1] for u in (before, after) if u):
                tests |= loads(path)
            for bound in {*(before or after)[2], *(after or before)[2]}:
                names[bound].add(path)
            if name == "__all__" and not propagated:
                for bound in (before[1] if before else set()) ^ (after[1] if after else set()):
                    names[bound].add(path)
        if newer and kind in "fc":
            climb(path, name)
    return tests


def _with_helpers(git: Git, commit: str, record: Record) -> None:
    """Adds to each test file's words those of the tests/ helpers it takes, transitively."""
    files, of, layout = collections.defaultdict(list), git.tree(commit), git.layout
    for path, blob in of.items():
        if layout.test(path) and path.endswith(".py"):
            files[_module(path)].append(blob)

    def spread(path, helper):
        words, seen = set(git.words(of[path])) if path in of else set(), set()
        todo, taken = words, {of.get(path)}
        while todo:
            for stem in [w for w in files.keys() & todo if w not in seen and helper(w)]:
                seen.add(stem)
                words |= set().union(*(git.words(blob) for blob in files[stem]))
                taken.update(files[stem])
            todo = {w for w in files.keys() & words if w not in seen and helper(w)}
        return words, taken - {None}

    record.own, record.takes = dict(record.words), {}
    for test in record.words:
        words, record.takes[test] = spread(test.rpartition(":")[2], lambda _: True)
        record.words[test] = record.words[test] | words
    record.texts = {blob: git.words(blob) for blob in set().union(*record.takes.values())}
    own = {_module(path) for path in of if path.startswith(layout.helpers)}
    words = spread(layout.conftest, own.__contains__)[0]
    record.conftest = {word for word in words if layout.loads(word)}


def _loaders(changed: str, record: Record) -> set:
    """The test files that name a changed file of tests/, themselves or through a helper that does."""
    name = set(re.findall(r"\w+", _module(changed)))
    if changed.endswith(".py") and name <= record.conftest:
        raise Everything(changed)
    return {
        t
        for t in record.files
        if t.rpartition(":")[2] == changed or name <= record.words.get(t, set())
    }


def _requirements() -> set:
    found, todo = set(), [REQUIREMENTS + "studio.txt"]
    while todo:
        path = todo.pop()
        if path not in found:
            found.add(path)
            text = (REPO / path).read_text(encoding = "utf-8") if (REPO / path).is_file() else ""
            for name in re.findall(r"^\s*-(?:r|c|-requirement|-constraint)[ =]*(\S+)", text, re.M):
                todo.append(os.path.normpath(os.path.join(os.path.dirname(path), name)))
    return found


def _workflow(suite: str) -> dict:
    import yaml
    return yaml.safe_load((REPO / SUITES[suite][0]).read_text(encoding = "utf-8"))


def _trigger_paths(suite: str) -> list:
    return _workflow(suite)[True]["pull_request"]["paths"]  # YAML reads the key `on` as true


def _triggers(path: str, patterns: list) -> bool:
    """Whether GitHub starts the workflow for the path: the last pattern that matches wins."""
    hit = False
    for pattern in patterns:
        negated, pattern = pattern.startswith("!"), pattern.lstrip("!")
        if ("/" in pattern or "/" not in path) and fnmatch.fnmatch(
            path, pattern.replace("**", "*")
        ):
            hit = not negated
    return hit


def _core_files(entry: dict) -> dict:
    """A core matrix entry with the files its selection collects, by pytest's root and --ignore rules."""
    words, roots, ignores, deselects = entry["selection"].split(), [], [], []
    while words:
        word = words.pop(0)
        if word == "--deselect":
            deselects.append(words.pop(0))
        elif word.startswith(("--ignore=", "--ignore-glob=")):
            ignores.append(word.partition("=")[2])
        else:
            roots.append(word)
    files = set()
    for root in (r for word in roots for r in glob.glob(word, root_dir = REPO)):
        found = (
            [root]
            if root.endswith(".py")
            else [
                f"{root.rstrip('/')}/{f}"
                for f in glob.glob("**/test_*.py", root_dir = REPO / root, recursive = True)
            ]
        )
        ignored = lambda f: any(
            f == i or f.startswith(i.rstrip("/") + "/") or "*" in i and fnmatch.fnmatch(f, i)
            for i in ignores
        )
        files |= {f for f in found if not ignored(f)}
    return {
        **entry,
        "files": sorted(files - set(deselects)),
        "deselect": [d for d in deselects if "::" in d],
    }


def shards(suite: str = "distributed") -> dict:
    """{leg: [matrix entry with its files]}"""
    legs, jobs = SUITES[suite][1], _workflow(suite)["jobs"]
    if suite == "core":
        return {
            "main": [_core_files(e) for e in jobs[legs["main"]]["strategy"]["matrix"]["include"]]
        }
    found = lambda text: sorted(
        {f for word in re.findall(r"tests/[^\s'\"]+", text) for f in glob.glob(word, root_dir = REPO)}
    )
    main = [
        dict(e, files = found(e["selection"]))
        for e in jobs[legs["main"]]["strategy"]["matrix"]["include"]
    ]
    run = next(
        s["run"] for s in jobs[legs["floor"]]["steps"] if "python -m pytest" in s.get("run", "")
    )
    parts = jobs[legs["floor"]]["strategy"]["matrix"]["part"]
    return {"main": main, "floor": [{"files": found(run), "split": part} for part in parts]}


def pack(
    tests: set,
    entries: list,
    seconds: dict,
    job_minutes: float = JOB_MINUTES["distributed"],
) -> list:
    """Matrix entries of the affected job: the files of one kind of shard (workers, zygote) share jobs."""
    kinds = {}
    for entry in entries:
        for path in entry["files"]:
            if path in tests:
                kinds.setdefault(
                    (entry.get("workers", 4), entry.get("rank_zygote", "1")), set()
                ).add(path)
    minutes = (
        lambda files, workers: sum(seconds.get(f, UNKNOWN_SECONDS) for f in files) / 60 / workers
    )

    def job(files, workers, zygote, part, parts):
        split = f"{part}/{parts}" if parts > 1 else ""
        return {
            "selection": " ".join(sorted(files)),
            "workers": workers,
            "rank_zygote": zygote,
            "split": split,
        }

    everything = set().union(*kinds.values()) if kinds else set()
    fewest = min((workers for workers, _ in kinds), default = 4)
    if len(kinds) > 1 and minutes(everything, fewest) <= SMALL_MINUTES:
        # Few tests: one job, with what every kind of shard is safe with (spawned ranks, the fewest workers).
        kinds = {(fewest, "0"): everything}
    jobs = []
    for (workers, zygote), files in sorted(kinds.items()):
        parts = max(1, math.ceil(minutes(files, workers) / job_minutes - 0.25))
        jobs += [job(files, workers, zygote, k + 1, parts) for k in range(parts)]
    return [{"shard": f"affected-{i + 1}", **job} for i, job in enumerate(jobs)]


def pack_files(
    tests: set,
    entries: list,
    seconds: dict,
    job_minutes: float,
    prefix = "affected",
    most = None,
) -> list:
    """Matrix entries for tests/_shared/file_processes.py: whole files, longest first, in jobs of equal length."""
    cost = {path: seconds.get(path, UNKNOWN_SECONDS) + FILE_SECONDS for path in tests}
    if not cost:
        return []
    count = max(1, math.ceil(sum(cost.values()) / 60 / FILE_WORKERS / job_minutes - 0.25))
    jobs = [[0.0, i, []] for i in range(min(count, len(cost), most or count))]
    for path in sorted(cost, key = lambda path: (-cost[path], path)):
        job = min(jobs)
        job[0] += cost[path]
        job[2].append(path)
    deselects = sorted({d for entry in entries for d in entry.get("deselect", ())})
    return [
        {
            "shard": f"{prefix}-{i + 1}",
            "files": " ".join(files),
            "deselect": " ".join(
                f"--deselect {d}" for d in deselects if d.partition("::")[0] in files
            ),
        }
        for _, i, files in sorted(jobs, key = lambda job: job[1])
    ]


def affected(data: dict, git: Git, current: dict, base: str, head: str, suite: str) -> tuple:
    """(tests the change can affect, tests without a current record); current: {name in the record: test file}."""
    of = git.tree(head)
    text = {path: set(re.findall(r"\w+", git.text(of[path]))) for path in set(current.values())}
    record = Record(data, {name: text[path] for name, path in current.items()})
    moved = {
        path
        for path, blob in data["blobs"].items()
        if git.layout.test(path) and of.get(path) != blob
    }
    stale = {name for name, path in current.items() if name not in record.files or path in moved}
    tests = git.layout.select(git, base, head, record, suite = suite)
    for path in moved:
        stale |= git.layout.moved(path, record)
    return tests, stale


def plan(
    event: str,
    record_path: str,
    suite: str = "distributed",
    base: str = "HEAD^1",
    head: str = "HEAD",
) -> dict:
    everything = {"all": "true", "jobs": "[]", "floor": "[]"}
    data = None
    if os.path.isfile(record_path):
        with gzip.open(record_path, "rt", encoding = "utf-8") as f:
            data = json.load(f)
    if event != "pull_request":
        if suite == "core":
            # The jobs that record every test file in a process of its own, as a pull request runs them.
            legs, files = shards(suite), (data or {}).get("files", {})
            seconds = {name: value["seconds"] for name, value in files.items()}
            tests = {path for entry in legs["main"] for path in entry["files"]}
            jobs = pack_files(tests, legs["main"], seconds, RECORD_JOB_MINUTES, "record")
            everything["jobs"] = json.dumps(jobs)
        return everything
    if data is None:
        print("no record", file = sys.stderr)
        return everything
    age = (time.time() - data.get("time", 0)) / 86400
    if data.get("format") != FORMAT or age > OLDEST_DAYS:
        print(f"record of format {data.get('format')}, {age:.1f} days old", file = sys.stderr)
        return everything
    legs = shards(suite)
    current = {
        prefix + path: path
        for leg, prefix in (("main", ""), ("floor", "floor:"))
        for entry in legs.get(leg, ())
        for path in entry["files"]
    }
    try:
        tests, stale = affected(data, Git(), current, base, head, suite)
    except Everything as e:
        print(f"every test: {e}", file = sys.stderr)
        return everything
    print(f"record of {data['commit'][:10]}, {age * 24:.0f} hours old", file = sys.stderr)
    print(
        f"{len(tests & current.keys())} affected, {len((stale - tests) & current.keys())} without a current record, of {len(current)}",
        file = sys.stderr,
    )
    tests = (tests | stale) & current.keys()
    if len(tests) > 0.85 * len(current):
        return everything
    seconds = {name: value["seconds"] for name, value in data["files"].items()}
    if (
        suite == "core"
    ):  # never more jobs than its shards: longer ones, up to the shards' own length
        most = len(legs["main"])
        jobs = pack_files(tests, legs["main"], seconds, JOB_MINUTES[suite], most = most)
        for path in sorted(tests):
            print("  " + path, file = sys.stderr)
        return {"all": "false", "jobs": json.dumps(jobs), "floor": "[]"}
    jobs = pack({t for t in tests if ":" not in t}, legs["main"], seconds)
    floor = {t.partition(":")[2] for t in tests if ":" in t}
    entry = [{"files": legs["floor"][0]["files"], "workers": 2}] if floor else []
    pinned = pack(floor, entry, {n[6:]: s for n, s in seconds.items() if n.startswith("floor:")})
    limit = sum(map(len, legs.values()))
    if len(jobs) + len(pinned) >= limit:
        return everything
    for path in sorted(tests):
        print("  " + path, file = sys.stderr)
    return {"all": "false", "jobs": json.dumps(jobs), "floor": json.dumps(pinned)}


def merge(
    folder: str,
    out: str,
    layout = None,
) -> None:
    """A test file counts only when all of it ran and passed in every part, in jobs whose recorder had no error."""
    packs = []
    for path in sorted(glob.glob(f"{folder}/**/*.json.gz", recursive = True)):
        with gzip.open(path, "rt", encoding = "utf-8") as f:
            packs.append(json.load(f))
    names, table, imports, loads = {}, [], {}, {}

    def index(name):
        if name not in names:
            names[name] = len(table)
            table.append(name)
        return names[name]

    files, seen, bad = {}, collections.Counter(), set()
    git = Git(layout = layout)
    kinds = ("ran", "modules", "reads", "lists", "source", "programs", *git.layout.kinds, "imports")
    for p in packs:
        prefix = "floor:" if p["leg"] == "floor" else ""
        parts = int(p["part"].partition("/")[2] or 1)
        for path in p["collected"]:
            seen[prefix + path] += 1 / parts
        for i, lines in p["imports"].items():
            imports.setdefault(i, sorted(map(index, lines)))
        for module, functions in p["loads"].items():
            loads.setdefault(module, set()).update(map(index, functions))
        for path, r in p["files"].items():
            name = "-" if path == "-" else prefix + path
            errors = p["errors"]
            if (
                git.layout.own_errors
            ):  # a sandboxed child process may not start it, nor know its test
                errors = [e for e in r["errors"] if path != "-" or not e.startswith("start: ")]
            if errors or r["failed"] or r["done"] != r["tests"]:
                bad.add(name)
            mine = files.setdefault(name, {**{k: set() for k in kinds}, "seconds": 0})
            mine["seconds"] += r["seconds"]
            for k in kinds:
                mine[k].update(r[k] if k == "imports" else map(index, r.get(k, ())))
    whole = {n for n, share in seen.items() if abs(share - 1) < 1e-6} - bad
    keep = {n: r for n, r in files.items() if n in whole or n == "-"}
    number = {i: str(k) for k, i in enumerate(sorted(imports))}
    tree = git.tree("HEAD")
    data = {
        "format": FORMAT,
        "commit": git.run("rev-parse", "HEAD").strip(),
        "time": time.time(),
        "names": table,
        "files": {
            n: {
                **{k: sorted(r[k]) for k in kinds[:-1]},
                "imports": sorted(number[i] for i in r["imports"]),
                "seconds": round(r["seconds"], 1),
            }
            for n, r in keep.items()
        },
        "imports": {number[i]: v for i, v in imports.items()},
        "loads": {m: sorted(v) for m, v in loads.items()},
        "blobs": tree,
        "units": {
            p: {k: u[0] for k, u in git.units(b).items()}
            for p, b in tree.items()
            if git.layout.recorded(p) and p.endswith(".py")
        },
    }
    with gzip.open(out, "wt", encoding = "utf-8") as f:
        json.dump(data, f, separators = (",", ":"))
    print(
        f"{len(keep)} test files recorded from {len(packs)} jobs; not whole or red: {sorted((seen.keys() | bad) - whole)}"
    )


def main(argv: list) -> int:
    if len(argv) == 4 and argv[1] == "merge":
        merge(argv[2], argv[3])
        return 0
    if len(argv) not in (4, 5) or argv[1] != "plan" or argv[4:] and argv[4] not in SUITES:
        print(
            "usage: distributed_ci_plan.py plan EVENT RECORD [SUITE] | merge FOLDER OUT",
            file = sys.stderr,
        )
        return 2
    try:
        with contextlib.redirect_stdout(sys.stderr):  # stdout is the job's output
            out = plan(*argv[2:])
    except Exception as e:  # noqa: BLE001 - any failure runs every test
        print(f"::warning::running every test: {type(e).__name__}: {e}", file = sys.stderr)
        out = {"all": "true", "jobs": "[]", "floor": "[]"}
    for name, value in out.items():
        print(f"{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
