#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Finds Python installs in code, and submits them with the `pip` branch to Dependabot.

Dependabot alerts read only the manifests of the default branch. This makes one dependency
snapshot of what they miss: the `pip` branch (PyPI releases come from it) and packages our own
code installs. The scanned trees are only parsed, never imported or run.

    python3 scripts/dependency_snapshot.py find [--tree DIR]           # list installs, exit 1 on unreadable ones
    python3 scripts/dependency_snapshot.py build --pip-tree DIR --output snapshot.json
    python3 scripts/dependency_snapshot.py submit snapshot.json        # needs GITHUB_TOKEN
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEWED_FILE = Path(__file__).resolve().parent / "dependency_snapshot_reviewed.json"

SKIP_DIRS = {
    ".git", ".github", "node_modules", "tests", "test", "__pycache__", "images",
    "frontend", "src-tauri",
}  # fmt: skip
# Build and CI helpers run on our machines with their own pins; users never run them.
SKIP_FILES = {"scripts/dependency_snapshot.py", "docker/test_locally-rocm.sh"}

# Options of pip / uv followed by a value that is not a package.
VALUE_FLAGS = {
    "--python", "-p", "--index-url", "-i", "--default-index", "--extra-index-url", "--index",
    "--find-links", "-f", "--target", "-t", "--prefix", "--root", "--overrides", "--override",
    "--constraint", "-c", "--constraints", "--index-strategy", "--torch-backend", "--only-binary",
    "--no-binary", "--reinstall-package", "--upgrade-package", "-P", "--no-build-isolation-package",
    "--no-build-package", "--refresh-package", "--resolution", "--prerelease", "--cache-dir",
    "--timeout", "--retries", "--link-mode", "--exclude-newer", "--config-settings", "-C",
    "--log", "--proxy", "--trusted-host", "--platform", "--python-version", "--python-platform",
    "--abi", "--implementation", "--progress-bar", "--report", "--upgrade-strategy", "--group",
    "--config-file", "--keyring-provider", "--build-constraint", "--build-constraints", "--excludes",
    "--exclude", "--extra",
}  # fmt: skip
FILE_FLAGS = {"-r", "--requirement", "--requirements", "-e", "--editable"}

NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
REQUIREMENT = re.compile(
    rf"^({NAME})\s*(\[[\w\s,.-]*\])?\s*((?:===|==|~=|!=|<=|>=|<|>)[^;@]+)?\s*(;.*)?$"
)
DIRECT_URL = re.compile(rf"^({NAME})\s*(\[[\w\s,.-]*\])?\s*@\s*(\S+)")
WHEEL = re.compile(rf"([A-Za-z0-9_.]+?)-(\d[^-/]*)-[^/\s]*\.whl(?:[#?].*)?$")
OWN_PACKAGES = {"unsloth", "unsloth-zoo"}
MAX_DEPTH = 25
MAX_CHOICES = 128


# Words in an expression that make a path, an address or a log text, never a package.
NOT_A_PACKAGE = re.compile(
    r"os\.environ|os\.path|shutil\.which|tempfile|Path\(|Path\.home|\bparent\b|\.txt'"
    r"|_WHL_BASE|^str\(|^bool\(|rstrip\('/'\)|_DIR / '|^f?[\"']unsloth(-zoo)?\b|^unsloth(\[|$)"
)


# A requirement file, or the same words again in a retry callback.
NO_WORD = re.compile(r"'-r', |^\*retry$")


def without_flag_values(nodes: list) -> list:
    """Drops the value after `--index-url` and the like, whatever expression it is."""
    out, skip = [], False
    for node in nodes:
        if skip:
            skip = False
            continue
        out.append(node)
        skip = isinstance(node, ast.Constant) and node.value in VALUE_FLAGS | FILE_FLAGS
    return [
        n for n in out if not (isinstance(n, ast.Constant) and n.value in VALUE_FLAGS | FILE_FLAGS)
    ]


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen = True)
class Unread:
    """A part of an install command that is known only when the code runs."""

    text: str


@dataclass(frozen = True)
class Param:
    """A parameter of the enclosing function: its callers decide."""

    name: str


@dataclass
class Site:
    """One place that installs packages."""

    file: str
    line: int
    where: str
    specs: list = field(default_factory = list)
    unread: list = field(default_factory = list)
    no_deps: bool = False

    def key(self, text: str) -> str:
        return f"{self.file}::{self.where}::{text}"


def base_name(spec: str) -> str:
    return canonical(re.split(r"[\s\[=<>!~;@]", spec.strip(), maxsplit = 1)[0])


_reviewed: dict = {}


def reviewed() -> dict:
    """The reviewed list: installs only a human can read, and names without a version."""
    if not _reviewed:
        _reviewed.update(json.loads(REVIEWED_FILE.read_text(encoding = "utf-8")))
    return _reviewed


def read_tokens(tokens: list) -> tuple[list, list, list, bool]:
    """Splits the words after `install` into (specs, unread, params, no_deps)."""
    specs, unread, params, no_deps = [], [], [], False
    dropped = []
    skip = False
    names = reviewed()["unpinned_packages"]
    # The command itself, when it was read as part of a variable.
    while "install" in tokens and tokens[tokens.index("install") - 1] == "pip":
        at = tokens.index("install")
        tokens = tokens[: at - (2 if tokens[at - 2 : at - 1] == ["uv"] else 1)] + tokens[at + 1 :]
    for token in tokens:
        if skip:
            skip = False
            continue
        if isinstance(token, Unread):
            (dropped if NOT_A_PACKAGE.search(token.text) else unread).append(token.text)
            continue
        if isinstance(token, Param):
            params.append(token.name)
            continue
        word = token.strip()
        if word.startswith("-"):
            no_deps = no_deps or word == "--no-deps"
            skip = word in VALUE_FLAGS or word in FILE_FLAGS
            continue
        if not word:
            continue
        wheel = WHEEL.search(word)
        direct = DIRECT_URL.match(word)
        if wheel:
            local = wheel.group(2).replace("%2B", "+").split("+")[0]
            specs.append(f"{canonical(wheel.group(1))}=={local}")
        elif direct or word.startswith("git+"):
            specs.append(word)
        elif REQUIREMENT.match(word) and (re.search("[=<>~]", word) or base_name(word) in names):
            specs.append(word)
        elif word.startswith((".", "/", "~", "http")) or word.endswith((".txt", ".in")):
            continue  # a local path, a requirement file or an index
        else:
            unread.append(word)
    if not (specs or unread or params):
        # Nothing is left of this command: say so, unless it was a requirement file or our own package.
        unread = [t for t in dropped if not re.search(r"\.txt'|^f?[\"']?unsloth", t)]
    return list(dict.fromkeys(specs)), list(dict.fromkeys(unread)), params, no_deps


# ---------------------------------------------------------------- Python


class Scope:
    """Names of one function (or the module) and how to reach the module below it."""

    def __init__(
        self,
        module: "Module",
        node: ast.AST | None,
        bindings: dict | None = None,
    ):
        self.module = module
        self.node = node
        self.bindings = bindings or {}
        self.params: dict = {}
        self.vararg = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            positional = [*a.posonlyargs, *a.args]
            defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
            self.params = {p.arg: d for p, d in zip(positional, defaults)}
            self.params.update({p.arg: d for p, d in zip(a.kwonlyargs, a.kw_defaults)})
            self.positional = [p.arg for p in positional]
            if a.vararg:
                self.vararg = a.vararg.arg
                self.params[self.vararg] = None

    def assigned(self, name: str) -> list:
        return self.module.assigned(self.node).get(name, [])


class Module:
    """One parsed Python file."""

    def __init__(self, tree: "Tree", rel: str, source: str):
        self.tree, self.rel = tree, rel
        self.ast = ast.parse(source)
        self.functions: dict = {}
        self.imports: dict = {}
        self._assigned: dict = {}
        self.parent: dict = {}
        self.owner: dict = {}
        self.by_owner: dict = {}
        self.calls: dict = {}
        self._walk(self.ast, None)

    def _walk(self, node, owner):
        for child in ast.iter_child_nodes(node):
            self.parent[child] = node
            self.owner[child] = owner
            inner = owner
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions.setdefault(child.name, child)
                inner = child
            elif isinstance(child, ast.ImportFrom):
                for alias in child.names:
                    self.imports[alias.asname or alias.name] = (child.module or "", alias.name)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    self.imports[alias.asname or alias.name] = ("", alias.name)
            elif isinstance(child, ast.Call):
                func = child.func
                name = getattr(func, "id", None) or getattr(func, "attr", None)
                self.calls.setdefault(name, []).append(child)
            self.by_owner.setdefault(owner, []).append(child)
            self._walk(child, inner)

    def assigned(self, owner) -> dict:
        """name -> value expressions given to it in this function (or at module level)."""
        if owner in self._assigned:
            return self._assigned[owner]
        out: dict = {}
        for node in self.by_owner.get(owner, []):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    self._bind(out, target, node.value)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value:
                self._bind(out, node.target, node.value)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                self._bind(out, node.target, ("each", node.iter))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("append", "extend", "insert")
                and isinstance(node.func.value, ast.Name)
                and node.args
            ):
                out.setdefault(node.func.value.id, []).append(node.args[-1])
        self._assigned[owner] = out
        return out

    @staticmethod
    def _bind(out: dict, target, value):
        if isinstance(target, ast.Name):
            out.setdefault(target.id, []).append(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for i, item in enumerate(target.elts):
                if isinstance(item, ast.Name):
                    out.setdefault(item.id, []).append(("item", i, value))

    def imported_module(self, name: str):
        """The scanned module a name stands for after `import a.b as name` or `from . import name`."""
        if name not in self.imports:
            return None
        dotted, original = self.imports[name]
        return self.tree.module_named(f"{dotted}.{original}".strip(".")) or (
            self.tree.module_named(original) if not dotted else None
        )

    def resolve_import(self, name: str):
        if name not in self.imports:
            return None, None
        dotted, original = self.imports[name]
        return self.tree.module_named(dotted), original


class Reader:
    """Reads the strings an expression can produce, without running it."""

    def __init__(self):
        self.stack: list = []

    def read(self, node, scope: Scope) -> list:
        key = (id(node) if isinstance(node, ast.AST) else repr(node), id(scope.node))
        if key in self.stack:
            return []
        if len(self.stack) > MAX_DEPTH:
            return [Unread(self._text(node))]
        self.stack.append(key)
        try:
            return self._read(node, scope)
        finally:
            self.stack.pop()

    @staticmethod
    def _text(node) -> str:
        if isinstance(node, tuple):
            node = node[-1]
        return " ".join(ast.unparse(node).split())[:160]

    def _read(self, node, scope: Scope) -> list:
        if isinstance(node, tuple):
            return self._read_special(node, scope)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return [node.value]
            return [] if node.value is None or isinstance(node.value, bool) else [str(node.value)]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return [t for e in without_flag_values(node.elts) for t in self.read(e, scope)]
        if isinstance(node, ast.Starred):
            return self.read(node.value, scope)
        if isinstance(node, ast.IfExp):
            return self.read(node.body, scope) + self.read(node.orelse, scope)
        if isinstance(node, ast.BoolOp):
            return [t for v in node.values for t in self.read(v, scope)]
        if isinstance(node, ast.NamedExpr):
            return self.read(node.value, scope)
        if isinstance(node, ast.Dict):
            return [t for v in node.values for t in self.read(v, scope)]
        if isinstance(node, ast.JoinedStr):
            return self._join([self._piece(v) for v in node.values], node, scope)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                texts = (ast.JoinedStr, ast.Constant)
                if isinstance(node.left, texts) or isinstance(node.right, texts):
                    return self._join([node.left, node.right], node, scope)
                return self.read(node.left, scope) + self.read(node.right, scope)
            return [Unread(self._text(node))]
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            inner = Scope(scope.module, scope.node, dict(scope.bindings))
            for gen in node.generators:
                bound: dict = {}
                Module._bind(bound, gen.target, ("each", gen.iter))
                for name, values in bound.items():
                    inner.bindings[name] = (values, scope)
            return self.read(node.elt, inner)
        if isinstance(node, ast.Name):
            return self._name(node, scope)
        if isinstance(node, ast.Subscript):
            return self._subscript(node, scope)
        if isinstance(node, ast.Call):
            return self._call(node, scope)
        if isinstance(node, ast.Attribute):
            if ast.unparse(node) == "sys.executable":
                return []
            if isinstance(node.value, ast.Name):
                other = scope.module.imported_module(node.value.id)
                values = other.assigned(None).get(node.attr) if other else None
                if values:
                    return [t for v in values for t in self.read(v, Scope(other, None))]
            return [Unread(self._text(node))]
        return [Unread(self._text(node))]

    @staticmethod
    def _piece(value):
        return value.value if isinstance(value, ast.FormattedValue) else value

    def _join(self, parts: list, node, scope: Scope) -> list:
        if isinstance(parts[0], ast.Constant) and str(parts[0].value).startswith("-"):
            return [str(parts[0].value)]
        choices = []
        for part in parts:
            got = self.read(part, scope)
            words = [t for t in got if isinstance(t, str)]
            if not words:
                params = [t for t in got if isinstance(t, Param)]
                # A callers' value inside a longer string: only the callers can complete it.
                if params and len(parts) == 1:
                    return params
                return [Unread(self._text(node))]
            choices.append(list(dict.fromkeys(words)))
        out = ["".join(c) for c in itertools.islice(itertools.product(*choices), MAX_CHOICES + 1)]
        return out if len(out) <= MAX_CHOICES else [Unread(self._text(node))]

    def _read_special(self, node: tuple, scope: Scope) -> list:
        value = node[-1]
        if node[0] == "each":
            return self.read(value, scope)
        index = node[1]
        source = value
        if isinstance(source, tuple):
            source = source[-1]
        rows = self._rows(source, scope)
        if rows is None:
            return [Unread(self._text(value))]
        out = []
        for row, row_scope in rows:
            if index < len(row.elts):
                out += self.read(row.elts[index], row_scope)
        return out

    def _rows(
        self,
        node,
        scope: Scope,
        depth: int = 0,
    ):
        """The literal tuples an expression can be (or contain), for `a, b = ...` and loops."""
        if depth > 6:
            return None
        if isinstance(node, (ast.Tuple, ast.List)):
            if node.elts and all(isinstance(e, (ast.Tuple, ast.List)) for e in node.elts):
                return [(e, scope) for e in node.elts]
            return [(node, scope)]
        if isinstance(node, ast.IfExp):
            a, b = (self._rows(n, scope, depth + 1) for n in (node.body, node.orelse))
            return None if a is None or b is None else a + b
        if isinstance(node, ast.Name):
            values, where = self._values(node.id, scope)
            rows = [self._rows(v, where, depth + 1) for v in values if isinstance(v, ast.AST)]
            if rows and all(r is not None for r in rows):
                return [r for group in rows for r in group]
            return None
        if isinstance(node, ast.Subscript):
            return self._rows(node.value, scope, depth + 1)
        if isinstance(node, ast.Dict):
            rows = [self._rows(v, scope, depth + 1) for v in node.values]
            return None if any(r is None for r in rows) else [r for g in rows for r in g]
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in (
                "values",
                "get",
                "items",
            ):
                return self._rows(node.func.value, scope, depth + 1)
            target = self._function(node, scope)
            if target:
                fn, fn_scope = target
                rows = [
                    self._rows(r.value, fn_scope, depth + 1)
                    for r in self._returns(fn, fn_scope.module)
                    if not (isinstance(r.value, ast.Constant) and r.value.value is None)
                ]
                if rows and all(r is not None for r in rows):
                    return [r for g in rows for r in g]
        return None

    def _values(self, name: str, scope: Scope):
        if name in scope.bindings:
            values, where = scope.bindings[name]
            return values, where
        local = scope.assigned(name) if scope.node is not None else []
        if local:
            return local, scope
        if name in scope.params:
            return [], scope
        # An enclosing function, then the module, then the module it was imported from.
        owner = scope.module.owner.get(scope.node) if scope.node is not None else None
        while owner is not None:
            values = scope.module.assigned(owner).get(name)
            if values:
                return values, Scope(scope.module, owner)
            owner = scope.module.owner.get(owner)
        top = Scope(scope.module, None)
        values = top.assigned(name)
        if values:
            return values, top
        other, original = scope.module.resolve_import(name)
        if other is not None:
            return self._values(original, Scope(other, None))
        return [], scope

    def _name(self, node: ast.Name, scope: Scope) -> list:
        above = scope.module.parent.get(node)
        while above is not None and above is not scope.node:
            if isinstance(above, ast.Lambda):
                a = above.args
                if node.id in [p.arg for p in (*a.args, *a.kwonlyargs, a.vararg) if p]:
                    return []  # a retry callback: it gets the same words again
            above = scope.module.parent.get(above)
        values, where = self._values(node.id, scope)
        out = [t for v in values for t in self.read(v, where)]
        if node.id in scope.params and node.id not in scope.bindings:
            out.append(Param(node.id))
        elif not values:
            out.append(Unread(node.id))
        return out

    def _subscript(self, node: ast.Subscript, scope: Scope) -> list:
        source = node.value
        if isinstance(node.slice, ast.Constant):
            values = [source]
            if isinstance(source, ast.Name):
                values, scope = self._values(source.id, scope)
            picked = []
            for value in values:
                if isinstance(value, ast.Dict):
                    for k, v in zip(value.keys, value.values):
                        if isinstance(k, ast.Constant) and k.value == node.slice.value:
                            picked.append(v)
                elif isinstance(value, (ast.Tuple, ast.List)) and isinstance(node.slice.value, int):
                    picked += value.elts[node.slice.value : node.slice.value + 1 or None][:1]
            if picked:
                return [t for v in picked for t in self.read(v, scope)]
        return self.read(source, scope)

    @staticmethod
    def _returns(fn, module: Module) -> list:
        return [
            n
            for n in module.by_owner.get(fn, [])
            if isinstance(n, ast.Return) and n.value is not None
        ]

    def _function(self, node: ast.Call, scope: Scope):
        """(definition, scope with the arguments bound) of a call to a function we can read."""
        if not isinstance(node.func, ast.Name):
            return None
        module, name = scope.module, node.func.id
        if name not in module.functions:
            module, name = module.resolve_import(name)
        if module is None or name not in module.functions:
            return None
        fn = module.functions[name]
        fn_scope = Scope(module, fn)
        fn_scope.bindings = {k: (v, scope) for k, v in bind_call(node, fn_scope).items()}
        return fn, fn_scope

    def _call(self, node: ast.Call, scope: Scope) -> list:
        target = self._function(node, scope)
        if target:
            fn, fn_scope = target
            return [
                t for r in self._returns(fn, fn_scope.module) for t in self.read(r.value, fn_scope)
            ]
        if isinstance(node.func, ast.Name):
            if node.func.id in ("list", "tuple", "sorted", "str", "set", "reversed") and node.args:
                return self.read(node.args[0], scope)
        if isinstance(node.func, ast.Attribute):
            if node.func.attr in ("strip", "rstrip", "lstrip", "copy", "values"):
                return self.read(node.func.value, scope)
            if node.func.attr == "get" and node.args:
                if ast.unparse(node.func.value) != "os.environ":
                    return self.read(node.func.value, scope)
            if node.func.attr == "fromkeys" and node.args:
                return self.read(node.args[0], scope)
        return [Unread(self._text(node))]


def bind_call(node: ast.Call, fn_scope: Scope) -> dict:
    """parameter -> argument expressions of one call (defaults included)."""
    bound: dict = {}
    names = [n for n in fn_scope.positional if n not in ("self", "cls")]
    starred = False
    args = without_flag_values(node.args) if fn_scope.vararg else node.args
    for i, arg in enumerate(args):
        starred = starred or isinstance(arg, ast.Starred)
        if not starred and i < len(names):
            bound[names[i]] = [arg]
        elif fn_scope.vararg:
            bound.setdefault(fn_scope.vararg, []).append(arg)
        elif starred and names:
            bound.setdefault(names[-1], []).append(arg)
    for kw in node.keywords:
        if kw.arg:
            bound[kw.arg] = [kw.value]
    for name, default in fn_scope.params.items():
        if name not in bound:
            bound[name] = [default] if default is not None else []
    return bound


class Tree:
    """All Python files below one directory; a file is parsed when something needs it."""

    def __init__(self, root: Path):
        self.sources = {
            rel: (root / rel).read_text(encoding = "utf-8") for rel in list_files(root, (".py",))
        }
        self._modules: dict = {}
        self._named: dict = {}

    def module(self, rel: str) -> Module:
        if rel not in self._modules:
            try:
                self._modules[rel] = Module(self, rel, self.sources[rel])
            except SyntaxError as exc:
                raise SystemExit(f"cannot parse {rel}: {exc}") from exc
        return self._modules[rel]

    def modules_that_install(self) -> list:
        """Every file that names an installer and `install`, parsed."""
        tool = re.compile(r"\b(pip3?|pipx|uv)\b")
        return [
            self.module(rel)
            for rel, text in self.sources.items()
            if "install" in text and tool.search(text)
        ]

    def modules_with(self, *words: str) -> list:
        """Every file whose text has all the words, parsed."""
        found = [re.compile(rf"\b{re.escape(w)}\b") for w in words]
        return [
            self.module(rel)
            for rel, text in self.sources.items()
            if all(w in text for w in words) and all(f.search(text) for f in found)
        ]

    def module_named(self, dotted: str):
        if dotted not in self._named:
            self._named[dotted] = self._module_named(dotted)
        return self._named[dotted]

    def _module_named(self, dotted: str):
        tail = dotted.replace(".", "/") + ".py"
        for rel in self.sources:
            if rel == tail or rel.endswith("/" + tail):
                return self.module(rel)
        return None


def list_files(root: Path, suffixes: tuple) -> list:
    out = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("wt_"))
        for name in sorted(files):
            rel = (Path(folder) / name).relative_to(root).as_posix()
            if rel in SKIP_FILES or name.startswith("test_"):
                continue
            if name.endswith(suffixes) or (".sh" in suffixes and "Dockerfile" in name):
                out.append(rel)
    return out


def _install_index(elts: list):
    """Position after `install` when a list literal is a pip / uv install command, else None."""
    words = [e.value if isinstance(e, ast.Constant) else None for e in elts]
    if "install" not in words:
        return None
    at = words.index("install")
    before = [w for w in words[:at] if isinstance(w, str)]
    return at + 1 if {"pip", "pip3", "pipx", "uv", "tool"} & set(before) else None


SHELL_CALLS = {"system", "popen", "run", "Popen", "call", "check_call", "check_output"}


def python_sites(tree: Tree) -> list:
    reader = Reader()
    sites: list = []
    # Work list of (module, install expression, tokens read from it).
    pending: list = []
    for module in tree.modules_that_install():
        for node in module.owner:
            if isinstance(node, (ast.List, ast.Tuple)):
                at = _install_index(node.elts)
                if at is not None:
                    pending.append((module, node, without_flag_values(node.elts[at:]), True))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, (ast.Attribute, ast.Name))
                and (getattr(node.func, "attr", None) or getattr(node.func, "id", ""))
                in SHELL_CALLS
                and node.args
                and isinstance(node.args[0], (ast.Constant, ast.JoinedStr))
            ):
                for text in reader.read(node.args[0], Scope(module, module.owner[node])):
                    if isinstance(text, str) and SHELL_INSTALL.search(text):
                        for tokens in shell_installs(text, None):
                            sites.append(_site(module, node, tokens)[0])
    wrappers: dict = {}
    seen: set = set()
    while pending:
        module, node, first, is_command = pending.pop()
        if (module.rel, id(node)) in seen:
            continue
        seen.add((module.rel, id(node)))
        owner = module.owner[node]
        scope = Scope(module, owner)
        tokens = [t for e in first for t in reader.read(e, scope)]
        extra, returned = _follow(reader, module, node, scope) if is_command else ([], False)
        if not returned and all(isinstance(t, str) and t.startswith("-") for t in tokens + extra):
            # Only options were read: a word that led nowhere must not look like an empty install.
            words = [e for e in first if not isinstance(e, ast.Constant)]
            tokens += [Unread(t) for t in map(reader._text, words) if not NO_WORD.search(t)]
        site, params = _site(module, node, tokens + extra)
        if site.specs or site.unread:
            sites.append(site)
        if owner is None or not (params or returned):
            continue
        # The callers choose the packages: read each call of this function.
        wrapped = wrappers.setdefault((module.rel, owner.name), set())
        new = set(params) - wrapped
        if wrapped and not new:
            continue
        wrapped |= set(params)
        calls = list(_calls(tree, module, owner.name))
        if new and not calls:
            unread = [f"parameter {p} of a function nothing here calls" for p in sorted(new)]
            sites.append(Site(module.rel, node.lineno, owner.name, [], unread))
        for caller_module, call in calls:
            bound = bind_call(call, Scope(module, owner))
            chosen = [e for p in params for e in bound.get(p, [])]
            pending.append((caller_module, call, chosen, returned))
    return _merge(sites)


def _calls(tree: Tree, home: Module, name: str):
    for module in dict.fromkeys([home, *tree.modules_with(name, Path(home.rel).stem)]):
        imported = module.imports.get(name)
        near = module is home or (imported and tree.module_named(imported[0]) is home)
        stem = Path(home.rel).stem
        for node in module.calls.get(name, []):
            func = node.func
            if near and isinstance(func, ast.Name) and func.id == name:
                yield module, node
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == name
                and ast.unparse(func.value).split(".")[-1].lstrip("_") in (stem, "self")
                and (module is home or stem in ast.unparse(func.value))
            ):
                yield module, node


def _follow(reader: Reader, module: Module, node, scope: Scope) -> tuple[list, bool]:
    """Words added to an install command after its first list: `cmd + pkgs`, `cmd += pkgs`."""
    top = node
    returned = False
    while isinstance(
        module.parent.get(top), (ast.BinOp, ast.List, ast.Starred, ast.IfExp, ast.Tuple, ast.BoolOp)
    ):
        top = module.parent[top]
    tokens = _without(reader, top, node, scope) if top is not node else []
    holder = module.parent.get(top)
    if isinstance(holder, ast.Return):
        returned = True
    names = []
    if isinstance(holder, ast.Assign):
        names = [t.id for t in holder.targets if isinstance(t, ast.Name)]
    elif isinstance(holder, (ast.AnnAssign, ast.NamedExpr)) and isinstance(holder.target, ast.Name):
        names = [holder.target.id]
    for name in names:
        for value in scope.assigned(name):
            if isinstance(value, ast.AST) and node not in set(ast.walk(value)):
                if not any(
                    isinstance(n, (ast.List, ast.Tuple)) and _install_index(n.elts) is not None
                    for n in ast.walk(value)
                ):
                    tokens += reader.read(value, scope)
        for use in module.by_owner.get(scope.node, []):
            if not isinstance(use, ast.Name) or use.id != name:
                continue
            if not isinstance(use.ctx, ast.Load):
                continue
            outer = use
            while isinstance(
                module.parent.get(outer), (ast.BinOp, ast.List, ast.Starred, ast.IfExp)
            ):
                outer = module.parent[outer]
            if isinstance(module.parent.get(outer), ast.Return):
                returned = True
            if outer is not use:
                tokens += _without(reader, outer, use, scope)
    return tokens, returned


def _without(reader: Reader, top, node, scope: Scope) -> list:
    """Reads the list parts of an expression except the command itself."""
    if top is node:
        return []
    if isinstance(top, ast.BinOp):
        parts = [top.left, top.right]
    elif isinstance(top, (ast.List, ast.Tuple)):
        parts = top.elts
    elif isinstance(top, ast.Starred):
        parts = [top.value]
    elif isinstance(top, ast.IfExp):
        parts = [top.body, top.orelse]
    elif isinstance(top, ast.BoolOp):
        parts = top.values
    else:
        return reader.read(top, scope)
    if isinstance(top, (ast.IfExp, ast.BoolOp)) or any(
        isinstance(p, ast.List) and _install_index(p.elts) is not None and p is not node
        for p in parts
    ):
        parts = [p for p in parts if node in set(ast.walk(p))]
    return [t for p in parts for t in _without(reader, p, node, scope)]


def _site(module: Module, node, tokens: list) -> tuple[Site, list]:
    specs, unread, params, no_deps = read_tokens(tokens)
    owner = module.owner[node]
    where = owner.name if owner is not None else "<module>"
    return Site(module.rel, node.lineno, where, specs, unread, no_deps), list(dict.fromkeys(params))


# ---------------------------------------------------------------- shell, PowerShell, Dockerfile

SHELL_INSTALL = re.compile(
    r"(?:\bpip3?|\buv|\bpipx|\}|UvExe|_xfUv)[\"']?((?:\s+-\S+)*)\s+(?:(?:pip|tool)\s+)?install\b"
)
SHELL_FUNCTION = re.compile(
    r"^\s*(?:function\s+([\w-]+)\s*(?:\([^)]*\))?\s*\{|([A-Za-z_]\w*)\s*\(\)\s*[({])", re.I
)
SHELL_ASSIGN = re.compile(
    r"(?:^|[;{(]|\b(?:local|export|then|else|do|ARG|ENV)\s|&&|\|\|)\s*"
    r"(?:\$(?:script:|global:)?(\w+)\s*\+?=\s*|(\w+)\+?=)(?=\S)(.*)",
    re.I,
)
ALL_ARGUMENTS = {"$@", "${@}", "@Args_", "@args", "@pipArgs", "$*"}


def logical_lines(text: str) -> list:
    """(line number, text) with continuations joined and comment lines dropped."""
    out, buffer, start, block = [], "", 0, False
    for number, line in enumerate(text.splitlines(), 1):
        if "<#" in line:
            block = True
        if block or line.lstrip().startswith("#"):
            block = block and "#>" not in line
            continue
        line = re.sub(r"`#[^`]*`", " ", line)
        if not buffer:
            start = number
        if line.rstrip().endswith(("\\", "`")):
            buffer += line.rstrip()[:-1] + " "
            continue
        out.append((start, buffer + line))
        buffer = ""
    if buffer:
        out.append((start, buffer))
    return out


def _quoted(text: str, end: int) -> bool:
    """Whether position `end` of a line is inside a quoted string (a message, not a command)."""
    quote = None
    i = 0
    while i < end:
        c = text[i]
        if c in "\\`" and quote != "'":
            i += 2
            continue
        if quote:
            quote = None if c == quote else quote
        elif c in "\"'":
            quote = c
        i += 1
    return quote is not None


def shell_words(text: str) -> list:
    """Words of one command, up to the first operator outside quotes."""
    words, word, quote, depth, braces, started = [], "", None, 0, 0, False
    i = 0
    while i < len(text):
        c = text[i]
        if quote == "'":
            if c == "'":
                quote = None
            else:
                word += c
        elif c == "$" and text[i + 1 : i + 2] == "(":
            depth += 1
            word += "$("
            started = True
            i += 1
        elif depth:
            depth += {"(": 1, ")": -1}.get(c, 0)
            word += c
        elif text.startswith("${", i):
            braces += 1
            word += "${"
            i += 1
        elif braces:
            braces -= c == "}"
            word += c
        elif quote == '"':
            if c == '"':
                quote = None
            else:
                word += c
        elif c in "\"'":
            quote, started = c, True
        elif c.isspace():
            if word or started:
                words.append(word)
            word, started = "", False
        elif c in "|;&)" or c == "}":
            break
        elif c in "<>" and (not word or word.isdigit()):
            word = ""
            break
        elif c == "#" and not word:
            break
        else:
            word += c
        i += 1
    if word or started:
        words.append(word)
    return [w for w in words if w]


def _assignments(lines: list) -> dict:
    out: dict = {}
    for _, line in lines:
        for match in SHELL_ASSIGN.finditer(line):
            name = (match.group(1) or match.group(2)).lower()
            out.setdefault(name, []).append((bool(match.group(1)), match.group(3)))
        for name, items in re.findall(r"\bfor\s+(\w+)\s+in\s+([^;]+);", line):
            out.setdefault(name.lower(), []).extend((False, item) for item in items.split())
        for name, items in re.findall(r"\bforeach\s*\(\$(\w+)\s+in\s+(.+?)\)\s*\{", line, re.I):
            out.setdefault(name.lower(), []).append((True, items))
    return out


SHELL_VARIABLE = re.compile(r"[$@]\{?(?:script:|global:)?(\w+)(?::?-([^}]*))?\}?")


def _expand(
    word: str,
    names: dict,
    depth: int = 0,
) -> list:
    """Every value a shell word can have; Unread when one is known only at run time."""
    if word in ALL_ARGUMENTS:
        return [Param("@")]
    helper = re.fullmatch(r"\$\(\s*_\w*spec_with_extra\s+\"?([^\")]+)\"?\s*\)", word)
    if helper:
        return _expand(helper.group(1), names, depth + 1)
    if "$(" in word:
        return [Unread(word)]
    optional = re.fullmatch(r"\$\{(\w+):?\+(.*)\}", word)
    if optional:
        return [t for w in shell_words(optional.group(2)) for t in _expand(w, names, depth + 1)]
    match = SHELL_VARIABLE.search(word)
    if not match or (word[match.start()] == "@" and match.start()):
        return [word]
    if depth > 6:
        return [Unread(word)]
    values = []
    if match.group(2):
        values += _expand(match.group(2), names, depth + 1)
    for powershell, raw in names.get(match.group(1).lower(), []):
        if f"${match.group(1)}".lower() in raw.lower():
            continue
        if powershell:
            strings = re.findall(r"\"((?:[^\"`]|`.)*)\"|'([^']*)'", raw)
            found = [a or b for a, b in strings]
            calls = re.sub(r"\"(?:[^\"`]|`.)*\"|'[^']*'", "", raw)
            inner = SHELL_VARIABLE.findall(calls)
            if re.match(r"^\s*(@\(|\"|'|if\b|\$)", raw) and (found or inner):
                for text in found + [f"${n}" for n, _ in inner]:
                    values += _expand(text, names, depth + 1)
            else:
                values.append(Unread(word))
        else:
            first = shell_words(raw)
            for text in first[:1]:
                values += _expand(text, names, depth + 1)
    out = []
    for value in values:
        if isinstance(value, str):
            full = word[: match.start()] + value + word[match.end() :]
            out += _expand(full, names, depth + 1) if SHELL_VARIABLE.search(full) else [full]
    out = list(dict.fromkeys(out))[:MAX_CHOICES]
    # A list in one string (`PINS="a==1 b==2"`) is several packages.
    out = [
        w
        for t in out
        for w in (
            t.split() if isinstance(t, str) and re.search(r"\d \w", t) and "@" not in t else [t]
        )
    ]
    if depth:
        return out or [Unread(word)]
    # Other values of a variable are often tests or messages: keep what reads as a requirement.
    plausible = [t for t in out if isinstance(t, str) and not t.startswith("-") and _plausible(t)]
    flags = [t for t in out if isinstance(t, str) and re.fullmatch(r"--?[a-z][\w-]*(=.*)?", t)]
    if plausible or flags:
        return list(dict.fromkeys(plausible or flags[:1]))
    return [] if _is_place(out) else [Unread(word)]


def _plausible(text: str) -> bool:
    if WHEEL.search(text) or DIRECT_URL.match(text) or text.startswith("git+"):
        return True
    match = REQUIREMENT.match(text)
    if not match:
        return False
    if match.group(3):
        return bool(re.search(r"\d", match.group(3))) and "|" not in text
    return base_name(text) in reviewed()["unpinned_packages"]


def _is_place(values: list) -> bool:
    """A variable that only ever holds paths or index addresses."""
    texts = [v for v in values if isinstance(v, str)]
    return bool(texts) and all(
        re.match(r"(https?:|[./~])", t) and not WHEEL.search(t) for t in texts
    )


def shell_installs(
    line: str,
    names: dict | None,
    command = SHELL_INSTALL,
) -> list:
    """Token lists of every install command in one logical line (names None: a line Python runs)."""
    out = []
    for match in command.finditer(line):
        if names is not None and _quoted(line, match.end() - 1):
            continue
        tokens: list = []
        skip = False
        for word in shell_words(line[match.end() :]):
            if skip:
                skip = False
                continue
            if word in VALUE_FLAGS | FILE_FLAGS:
                skip = True
                continue
            tokens += [word] if word.startswith("-") else _expand(word, names or {})
        out.append(tokens)
    return out


def shell_sites(root: Path) -> list:
    sites = []
    for rel in list_files(root, (".sh", ".ps1")):
        lines = logical_lines((root / rel).read_text(encoding = "utf-8-sig"))
        names = _assignments(lines)
        owners, stack = [], []
        for number, line in lines:
            indent = len(line) - len(line.lstrip())
            match = SHELL_FUNCTION.match(line)
            if match:
                stack.append((indent, match.group(1) or match.group(2)))
            owners.append((number, line, stack[-1][1] if stack else "<script>"))
            one_line = match and re.search(r"[})]\s*$", line)
            if stack and (
                one_line or (indent == stack[-1][0] and line.lstrip().startswith(("}", ")")))
            ):
                stack.pop()
        pending, done = [(SHELL_INSTALL, "install")], set()
        while pending:
            command, word = pending.pop()
            for number, line, where in owners:
                if word not in line:
                    continue
                if SHELL_FUNCTION.match(line) and command is not SHELL_INSTALL:
                    continue
                for tokens in shell_installs(line, names, command):
                    specs, unread, params, no_deps = read_tokens(tokens)
                    if specs or unread:
                        sites.append(Site(rel, number, where, specs, unread, no_deps))
                    if params and where != "<script>" and where not in done:
                        done.add(where)
                        caller = re.compile(rf"(?<![\w-]){re.escape(where)}(?![\w-])")
                        pending.append((caller, where))
        # Python embedded in a script: the reader above does not parse it.
        for number, line, where in owners:
            if re.search(r"[\"']pip[\"'],\s*[\"']install[\"']", line):
                sites.append(Site(rel, number, where, [], ["embedded Python install"]))
    return _merge(sites)


def _merge(sites: list) -> list:
    """One entry per (file, function, line)."""
    out: dict = {}
    for site in sites:
        key = (site.file, site.where, site.line)
        if key not in out:
            out[key] = site
            continue
        old = out[key]
        old.specs = list(dict.fromkeys(old.specs + site.specs))
        old.unread = list(dict.fromkeys(old.unread + site.unread))
        old.no_deps = old.no_deps and site.no_deps
    return sorted(out.values(), key = lambda s: (s.file, s.line))


def find_installs(root: Path) -> list:
    return _merge(python_sites(Tree(root)) + shell_sites(root))


def same_quotes(text: str) -> str:
    """`ast.unparse` picks other quotes for a string inside an f-string on Python 3.12."""
    return re.sub(r"['\"]+", "'", text)


def apply_review(sites: list, root: Path) -> tuple[list, list, list]:
    """(sites with the reviewed packages filled in, unreadable installs, unused review entries)."""
    entries = {(e["file"], same_quotes(e["code"])): e for e in reviewed()["installs"]}
    used, unknown = set(), []
    for site in sites:
        for text in site.unread:
            key = (site.file, same_quotes(text))
            entry = entries.get(key)
            if entry is None:
                unknown.append(f"{site.file}:{site.line} ({site.where}): {text}")
                continue
            used.add(key)
            site.specs = list(dict.fromkeys([*site.specs, *entry.get("packages", [])]))
    # Tools a script downloads as a pinned file, without pip.
    for entry in reviewed()["downloads"]:
        if (root / entry["file"]).exists():
            sites.append(Site(entry["file"], 1, "download", list(entry["packages"]), [], True))
    return sites, unknown, sorted(f"{f}: {t}" for f, t in set(entries) - used)


def stale_versions(root: Path) -> list:
    """Reviewed versions that their source file no longer has: the pin moved, so move the entry."""
    out = []
    for entry in [*reviewed()["installs"], *reviewed()["downloads"]]:
        path = root / entry.get("versions_from", entry["file"])
        text = path.read_text(encoding = "utf-8-sig") if path.exists() else ""
        for spec in entry.get("packages", []):
            for version in re.findall(r"[=<>]=?\s*(\d[\w.]*)", spec):
                if version not in text:
                    out.append(
                        f"{spec}: {version} is not in {entry.get('versions_from', entry['file'])}"
                    )
    return out


# ---------------------------------------------------------------- resolution

PLATFORMS = {
    "linux": "x86_64-unknown-linux-gnu",
    "windows": "x86_64-pc-windows-msvc",
    "macos": "aarch64-apple-darwin",
}
# What install.sh and install.ps1 create first; the others only for pins without a 3.13 wheel.
PYTHONS = ("3.13", "3.12", "3.10")
NO_WHEEL = re.compile(rf"({NAME})(?:\{{[^}}]*\}})?(?:[=<>!~][^\s]*)? (?:has|have) no usable wheels")


def platforms_of(file: str) -> list:
    if file.endswith(".ps1"):
        return ["windows"]
    if file.startswith("docker/") or "rocm" in file:
        return ["linux"]
    return (
        ["macos"]
        if "mlx" in file
        else ["macos", "linux"]
        if file.endswith(".sh")
        else list(PLATFORMS)
    )


def normalize(spec: str) -> str | None:
    """One requirement as PyPI knows it; None for a source checkout, which has no version there."""
    if "@" in spec or spec.startswith("git+"):
        return None
    spec = re.sub(r"\[device-[^\]]*\]", "", spec.strip().rstrip(","))
    spec = re.sub(r"(==\s*[\w.]+)\+[\w.]+", r"\1", spec)
    return None if base_name(spec) in OWN_PACKAGES else spec


def pin_pairs(text: str) -> set:
    """(name, version) of every `name==version` line; a local part (+cu130) names no release. A name
    can have several versions, one per Python version."""
    found = re.findall(rf"^({NAME})(?:\[[^\]]*\])?==([^\s;\\]+)", text, re.M)
    return {(canonical(name), version.split("+")[0]) for name, version in found}


def parse_pins(text: str) -> dict:
    """name -> version, for the output of one resolution."""
    return dict(pin_pairs(text))


class Resolver:
    """`uv pip compile` without building or installing anything."""

    def __init__(self):
        self.failed: list = []

    def compile(self, specs: list, platform: str, python: str, no_deps: bool, constraints) -> dict:
        """name -> version for one platform. A package without wheels is taken as itself: reading
        its dependencies would run its setup.py."""
        no_wheel: list = []
        while True:
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "requirements.in"
                source.write_text("\n".join(specs) + "\n", encoding = "utf-8")
                # uv never builds a package whose metadata it is given.
                config = Path(tmp) / "uv.toml"
                config.write_text(
                    "".join(
                        f'[[dependency-metadata]]\nname = "{n}"\nrequires-dist = []\n'
                        for n in no_wheel
                    ),
                    encoding = "utf-8",
                )
                command = ["uv", "pip", "compile", str(source), "--quiet"]
                command += ["--config-file", str(config), "--only-binary", ":all:"]
                command += [w for n in no_wheel for w in ("--no-binary", n)]
                command += ["--python-platform", PLATFORMS[platform], "--python-version", python]
                command += ["--no-header", "--no-annotate"]
                command += ["--no-deps"] if no_deps else []
                command += ["--constraint", str(constraints)] if constraints else []
                env = {
                    **os.environ,
                    "MACOSX_DEPLOYMENT_TARGET": "15.0",
                    # Any Python can resolve for another one; the workflow's egress block refuses the download.
                    "UV_PYTHON_DOWNLOADS": "never",
                }
                done = subprocess.run(command, capture_output = True, text = True, env = env, cwd = tmp)
            if done.returncode == 0:
                pins = parse_pins(done.stdout)
                # NVIDIA's 0.0.1.dev5 placeholder: the real releases have no wheel for this platform.
                if any(".dev" in pins.get(n, "") for n in no_wheel):
                    raise LookupError(f"No solution found: only a placeholder of {no_wheel}")
                return pins
            problem = " ".join(done.stderr.split())
            missing = NO_WHEEL.search(problem)
            name = canonical(missing.group(1)) if missing else None
            if not name or name in no_wheel:
                raise LookupError(problem)
            no_wheel.append(name)

    def resolve(
        self,
        specs: list,
        platforms: list,
        no_deps: bool,
        constraints = None,
    ) -> set:
        """Every (name, version) a user of one of the platforms gets."""
        found: set = set()
        for python in PYTHONS:
            problems = []
            for platform in platforms:
                for attempt in range(3):
                    try:
                        found |= set(
                            self.compile(specs, platform, python, no_deps, constraints).items()
                        )
                        break
                    except (LookupError, OSError) as exc:
                        problem = str(exc)
                        # An answer about the packages is final, anything else may be the network.
                        if "No solution found" in problem:
                            problems.append(f"{platform}: {problem[-600:]}")
                            break
                else:
                    # Never found by the others: without this the platform would just be missing.
                    self.failed.append(f"{specs}: {platform}: {problem[-600:]}")
                    return found
            if (
                found or not problems
            ):  # nothing found, no problem: its markers name no platform here
                return found
        exact = parse_pins("\n".join(specs))
        if len(exact) == len(specs):
            return set(exact.items())  # a pin that is not on PyPI
        self.failed.append(f"{specs}: {problems[0]}")
        return found


def resolve_sites(sites: list, resolver: Resolver) -> dict:
    """file -> {(name, version): (direct, [places])}"""
    jobs: dict = {}
    for site in sites:
        for spec in site.specs:
            clean = normalize(spec)
            if clean:
                key = (clean, tuple(platforms_of(site.file)), site.no_deps)
                jobs.setdefault(key, []).append(site)
    with ThreadPoolExecutor(8) as pool:
        results = pool.map(lambda k: resolver.resolve([k[0]], list(k[1]), k[2]), jobs)
    out: dict = {}
    for (spec, _, _), places, found in zip(jobs, jobs.values(), results):
        for site in places:
            rows = out.setdefault(site.file, {})
            for name, version in found:
                direct = name == base_name(spec)
                was, lines = rows.get((name, version), (False, []))
                rows[(name, version)] = (was or direct, sorted({*lines, site.line}))
    return out


# ---------------------------------------------------------------- the pip branch

# Extras users install by name. The cuXXX rows only repeat torch pins, which main's own
# pyproject.toml has too.
PIP_BRANCH_EXTRAS = (
    "studio", "s3", "gguf", "triton", "huggingface", "huggingfacenotorch", "base", "eval",
    "windows", "amd", "intel-gpu-torch",
)  # fmt: skip


def pyproject_groups(text: str) -> dict:
    """group name -> requirements: the core list alone, and with each extra people install."""
    import tomllib

    project = tomllib.loads(text)["project"]
    extras = project.get("optional-dependencies", {})
    core = project.get("dependencies", [])

    def expand(items: list, seen: tuple = ()) -> list:
        out = []
        for item in items:
            own = re.match(
                rf"^{canonical(project['name'])}\s*\[([^\]]+)\]", canonical_name_only(item)
            )
            if not own:
                out.append(item)
                continue
            for extra in own.group(1).split(","):
                if extra.strip() not in seen:
                    out += expand(extras.get(extra.strip(), []), (*seen, extra.strip()))
        return out

    groups = {"core": expand(core)}
    for name in extras:
        if name in PIP_BRANCH_EXTRAS or name.startswith(("audio-torch", "intel")):
            groups[name] = expand(core) + expand(extras[name])
    return groups


def canonical_name_only(item: str) -> str:
    match = re.match(rf"^({NAME})(.*)$", item, re.S)
    return canonical(match.group(1)) + match.group(2) if match else item


def requirement_lines(text: str) -> list:
    """The PyPI requirements of a file; options, links and source checkouts are left out."""
    lines = [
        re.sub(r"(^|\s)#.*", "", line).strip() for line in text.replace("\\\n", " ").splitlines()
    ]
    lines = [re.sub(r"\s--hash.*", "", line) for line in lines]
    return [
        s for line in lines if line and not line.startswith("-") for s in [normalize(line)] if s
    ]


def pip_branch_files(tree: Path) -> tuple[dict, dict]:
    """(files to resolve, exact lock files) of the branch's Studio requirements."""
    folder = tree / "studio" / "backend" / "requirements"
    resolve, locks = {}, {}
    for path in sorted(folder.rglob("*.txt")):
        rel = path.relative_to(tree).as_posix()
        text = path.read_text(encoding = "utf-8")
        if "--hash" in text or path.parent.name == "engines":
            locks[rel] = pin_pairs(text)
        elif path.name != "constraints.txt":
            resolve[rel] = requirement_lines(text)
    return resolve, locks


def is_no_deps(rel: str) -> bool:
    """Files the installer passes with --no-deps or as overrides."""
    return any(
        w in rel
        for w in ("no-deps", "no-torch", "overrides", "triton-kernels", "data-designer.txt")
    )


def main_requirement_pins(root: Path) -> set:
    """Exact pins of main's own requirement files, which Dependabot reads itself."""
    pins: set = set()
    for path in [*(root / "studio" / "backend" / "requirements").rglob("*.txt")]:
        pins |= pin_pairs(path.read_text(encoding = "utf-8"))
    return pins


# ---------------------------------------------------------------- the snapshot


def manifest(name: str, source: str, rows: dict, note: dict) -> dict:
    resolved = {}
    for (package, version), (direct, places) in sorted(rows.items()):
        entry = {
            "package_url": f"pkg:pypi/{package}@{version}",
            "relationship": "direct" if direct else "indirect",
            "scope": "runtime",
        }
        if places:
            entry["metadata"] = {"installed_at": ", ".join(str(p) for p in places)[:200]}
        resolved[f"{package}@{version}"] = entry
    return {
        "name": name,
        "file": {"source_location": source},
        "metadata": note,
        "resolved": resolved,
    }


def tree_installs(root: Path) -> tuple[list, list]:
    sites, unknown, _ = apply_review(find_installs(root), root)
    return sites, unknown


def build_manifests(
    main_tree: Path, pip_tree: Path | None, resolver: Resolver
) -> tuple[dict, list]:
    manifests: dict = {}
    unknown_all = []

    def add(
        name: str,
        source: str,
        rows: dict,
        branch: str,
        leave_out = frozenset(),
    ):
        if rows:
            # The size before duplicates go: refusal() must not mistake a clean branch for a hole.
            note = {"branch": branch, "packages_read": len(rows)}
            rest = {key: value for key, value in rows.items() if key not in leave_out}
            manifests[name] = manifest(name, source, rest, note)

    sites, unknown = tree_installs(main_tree)
    unknown_all += [f"main: {u}" for u in unknown]
    covered = main_requirement_pins(main_tree)
    # What an alert on main already names. The same version on `pip` needs no second alert: once
    # main moves on, the version is `pip`'s alone and is listed there.
    on_main = set(covered)
    listed: set = set()
    for file, rows in resolve_sites(sites, resolver).items():
        on_main |= set(rows)
        # One entry per version on main: a package only pulled in by others is listed once.
        skip = {k for k, v in rows.items() if k in covered or (not v[0] and k in listed)}
        listed |= set(rows)
        add(f"{file} (packages this file installs)", file, rows, "main", skip)
    if pip_tree is None:
        return manifests, unknown_all

    groups = pyproject_groups((pip_tree / "pyproject.toml").read_text(encoding = "utf-8"))
    requirements, locks = pip_branch_files(pip_tree)
    constraints = pip_tree.resolve() / "studio/backend/requirements/single-env/constraints.txt"
    constraints = constraints if constraints.exists() else None
    jobs = [("pyproject", specs, False, None) for specs in groups.values()]
    jobs += [
        ("studio", specs, is_no_deps(rel), constraints)
        for rel, specs in requirements.items()
        if specs
    ]

    def run(job):
        kind, specs, no_deps, limit = job
        specs = [s for s in map(normalize, specs) if s]
        if not no_deps:
            return kind, specs, resolver.resolve(specs, list(PLATFORMS), False, limit)
        # Pins for different platforms may exclude each other: read them one by one.
        found = [resolver.resolve([s], list(PLATFORMS), True) for s in specs]
        return kind, specs, set().union(*found)

    merged: dict = {"pyproject": {}, "studio": {}, "engines": {}}
    with ThreadPoolExecutor(4) as pool:
        for kind, specs, found in pool.map(run, jobs):
            names = {base_name(s) for s in specs}
            for name, version in found:
                was = merged[kind].get((name, version), (False, []))[0]
                merged[kind][(name, version)] = (was or name in names, [])
    for rel, pins in locks.items():
        for item in pins:
            merged["engines"].setdefault(item, (False, []))[1].append(Path(rel).stem)
    folder = "studio/backend/requirements"
    add(
        "pip branch (PyPI releases): pyproject.toml",
        "pyproject.toml",
        merged["pyproject"],
        "pip",
    )
    studio = f"{folder}/studio.txt"
    add("pip branch: Studio requirements", studio, merged["studio"], "pip", on_main)
    if merged["engines"]:
        first = next(iter(locks))
        add("pip branch: Studio engine locks", first, merged["engines"], "pip", on_main)

    sites, unknown = tree_installs(pip_tree)
    unknown_all += [f"pip: {u}" for u in unknown]
    rows: dict = {}
    for file, found in resolve_sites(sites, resolver).items():
        for key, (direct, _) in found.items():
            was, places = rows.get(key, (False, []))
            rows[key] = (was or direct, [*places, file])
    listed = on_main.union(*(set(m) for m in merged.values()))
    add(
        "pip branch: packages the code installs",
        "studio/install_python_stack.py",
        rows,
        "pip",
        listed,
    )
    return manifests, unknown_all


def snapshot(manifests: dict, sha: str, ref: str, repository: str) -> dict:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    run = os.environ.get("GITHUB_RUN_ID", "local")
    return {
        "version": 0,
        "sha": sha,
        "ref": ref,
        # The newest snapshot of one correlator and detector replaces the older one: keep both fixed.
        "job": {
            "correlator": "dependency-snapshot",
            "id": run,
            "html_url": f"{server}/{repository}/actions/runs/{run}",
        },
        "detector": {
            "name": "unsloth-dependency-snapshot",
            "version": "1",
            "url": f"{server}/{repository}/blob/main/scripts/dependency_snapshot.py",
        },
        "scanned": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifests": manifests,
    }


def refusal(data: dict) -> str | None:
    """Why a snapshot must not be sent: it replaces the last one, so a hole in it closes alerts."""
    limits = reviewed()["minimum"]
    if not re.fullmatch(r"[0-9a-f]{40}", data.get("sha", "")) or not data.get("ref", "").startswith(
        "refs/heads/"
    ):
        return "no commit or branch to attach the snapshot to"
    counts = {n: m["metadata"]["packages_read"] for n, m in data.get("manifests", {}).items()}
    if len(counts) < limits["manifests"]:
        return f"{len(counts)} manifests, expected at least {limits['manifests']}"
    for name, least in limits["packages"].items():
        if counts.get(name, 0) < least:
            return f"{name}: {counts.get(name, 0)} packages, expected at least {least}"
    if not any(m["resolved"] for m in data["manifests"].values()):
        return "no packages"
    if sum(counts.values()) < limits["total"]:
        return f"{sum(counts.values())} packages, expected at least {limits['total']}"
    return None


def submit(data: dict, repository: str, token: str) -> str:
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{api}/repos/{repository}/dependency-graph/snapshots",
        data = json.dumps(data).encode(),
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method = "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout = 120) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            f"GitHub refused the snapshot: {exc.code} {exc.read().decode()[:500]}"
        ) from exc
    said = f"{answer.get('result')}: {answer.get('message')}"
    if answer.get("result") not in ("SUCCESS", "ACCEPTED"):  # a malformed one is a 201 too
        raise SystemExit(f"GitHub refused the snapshot: {said}")
    return said


def _head(root: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output = True, text = True
    )
    return done.stdout.strip()


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    commands = parser.add_subparsers(dest = "command", required = True)
    find = commands.add_parser("find", help = "list the installs in the code")
    find.add_argument("--tree", type = Path, default = REPO_ROOT)
    build = commands.add_parser("build", help = "resolve and write the snapshot")
    build.add_argument("--tree", type = Path, default = REPO_ROOT)
    build.add_argument("--pip-tree", type = Path, help = "a checkout of the pip branch")
    build.add_argument("--output", type = Path, required = True)
    build.add_argument("--sha")
    build.add_argument("--ref", default = "refs/heads/main")
    build.add_argument(
        "--repository", default = os.environ.get("GITHUB_REPOSITORY", "unslothai/unsloth")
    )
    send = commands.add_parser("submit", help = "send a snapshot to GitHub")
    send.add_argument("snapshot", type = Path)
    send.add_argument(
        "--repository", default = os.environ.get("GITHUB_REPOSITORY", "unslothai/unsloth")
    )
    args = parser.parse_args(argv)

    if args.command == "find":
        sites, unknown = tree_installs(args.tree)
        for site in sites:
            print(
                f"{site.file}:{site.line} ({site.where}): {', '.join(site.specs) or 'nothing by name'}"
            )
        for line in unknown:
            print(f"UNREADABLE {line}", file = sys.stderr)
        print(
            f"{len(sites)} installs in {len({s.file for s in sites})} files, {len(unknown)} unreadable"
        )
        return 1 if unknown else 0

    if args.command == "build":
        resolver = Resolver()
        manifests, unknown = build_manifests(args.tree, args.pip_tree, resolver)
        data = snapshot(manifests, args.sha or _head(args.tree), args.ref, args.repository)
        args.output.write_text(json.dumps(data, indent = 1), encoding = "utf-8")
        for name, item in manifests.items():
            print(f"{len(item['resolved']):5d}  {name}")
        for line in unknown:
            print(f"::warning::install not read, so not covered: {line}")
        for line in resolver.failed:
            print(f"::error::not resolved: {line}")
        # A snapshot with a hole would close the alerts of what is missing: keep the last one.
        return 1 if resolver.failed else 0

    data = json.loads(args.snapshot.read_text(encoding = "utf-8"))
    problem = refusal(data)
    if problem:
        print(f"::error::snapshot not sent, the last one stays: {problem}")
        return 1
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print("::error::GITHUB_TOKEN is not set")
        return 1
    print(submit(data, args.repository, token))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
