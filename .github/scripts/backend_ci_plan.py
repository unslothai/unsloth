#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Picks the backend test files that a pull request can affect, from a record of what each file runs, loads and reads.

A nightly run of studio-backend-ci.yml makes the record. Without one, or when a change cannot be followed, all files run."""

from __future__ import annotations

import ast
import collections
import contextlib
import functools
import gzip
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distributed_ci_plan as shared  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import ci_lock_untriggered_paths as lock  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "studio" / "backend"
WORKFLOW = REPO / ".github" / "workflows" / "studio-backend-ci.yml"
CONFTEST = "studio/backend/tests/conftest.py"
AREAS = {
    "frontend": ("studio/frontend/", "studio/src-tauri/"),
    "unsloth": ("unsloth/",),
    "tests": ("tests/",),
}
# studio/backend/tests/conftest.py loads tests/_shared for every file.
EVERY_FILE = ("tests/_shared/",)
NAMES = {
    "frontend": re.compile(r"frontend[\"'/]|src-tauri|src_tauri"),
    "unsloth": re.compile(
        r"/\s*[\"']unsloth[\"']|\b(?:import|from) unsloth\b|unsloth/(?:\w+/)*\w+\.py|spec\w*\([\"']unsloth[\"']"
    ),
    "tests": re.compile(
        r"tests/(?:studio|sh|python|_zoo)|[\"']tests[\"']\s*/\s*[\"'](?!_shared)|_zoo_aggressive|_en_catalog"
    ),
}
# Tests that read an area without naming it; the nightly run (tests/_shared/backend_reads.py) finds new ones.
UNNAMED = {
    "frontend": ("tests/test_studio_core_option_wiring.py", "tests/test_vendored_truststore.py"),
    "unsloth": (),
    "tests": ("tests/multi_account/test_perf_gate.py",),
}
# The backend loads these through other files, so a change to one runs every shard.
LOADED_THROUGH_OTHERS = frozenset(
    f"unsloth/{name}.py"
    for name in (
        "_chat_template_repairs",
        "_cpu_allocator_env",
        "_fsspec_reference_guard",
        "_gpu_init",
        "_import_gc",
        "_linux_cc",
        "_triton_off",
        "_version",
        "bnb_shim/__init__",
        "fsdp2_launch",
        "models/fsdp2_row_embedding",
        "models/gguf_packed_archs",
        "models/loader_utils",
        "models/mapper",
        "parallel_auto",
        "parallel_capabilities",
        "parallel_env",
    )
)


def loaded_by_the_backend() -> frozenset[str]:
    found = set(LOADED_THROUGH_OTHERS)
    for path in BACKEND.rglob("*.py"):
        if "tests" in path.relative_to(BACKEND).parts:
            continue
        text = path.read_text(encoding = "utf-8")
        if re.search(r"spec\w*\(\s*[\"']unsloth[\"']", text):
            named = re.findall(r"[\"']((?:\w+/)*\w+\.py)[\"']", text)
            # Also when it does not exist: a pull request may delete a file the backend still loads.
            found |= {f"unsloth/{name}" for name in named}
    return frozenset(found)


def areas(changed: list[str]) -> set[str] | None:
    found, loaded = set(), loaded_by_the_backend()
    for path in changed:
        area = next((name for name, prefixes in AREAS.items() if path.startswith(prefixes)), None)
        if area is None or path.startswith(EVERY_FILE) or path in loaded:
            return None
        found.add(area)
    return found or None


def test_files() -> list[str]:
    paths = {
        *BACKEND.glob("tests/**/test_*.py"),
        *BACKEND.glob("tests/**/*_test.py"),
    }
    return sorted(p.relative_to(BACKEND).as_posix() for p in paths)


def readers(found: set[str]) -> list[str]:
    out = []
    for path in test_files():
        text = (BACKEND / path).read_text(encoding = "utf-8")
        if any(NAMES[a].search(text) or path in UNNAMED[a] for a in found):
            out.append(path)
    return out


def step_files(name: str) -> list[str]:
    step = WORKFLOW.read_text(encoding = "utf-8").split(f"- name: {name}")[1]
    return re.findall(r"^\s+(tests/\S+\.py)", step.split("- name:")[0], re.M)


def serial_files() -> list[str]:
    return step_files("Backend tests that cannot share a worker")


def floor_files() -> list[str]:
    return step_files("Pre-3.12 branches")


def run_elsewhere() -> set[str]:
    ignored = re.findall(r"--ignore=(tests/\S+\.py)", WORKFLOW.read_text(encoding = "utf-8"))
    return set(ignored) - set(serial_files())


def hub_files() -> list[str]:
    return sorted(p.relative_to(BACKEND).as_posix() for p in BACKEND.glob("hub/tests/**/test_*.py"))


EVERYTHING = (
    "pyproject.toml",
    "studio/backend/requirements/",
    "studio/backend/tests/conftest.py",
    "studio/backend/tests/__init__.py",
    "studio/backend/hub/tests/conftest.py",
    "tests/_shared/ran_record.py",
    "tests/_shared/file_processes.py",
    ".github/scripts/backend_ci_plan.py",
    ".github/scripts/distributed_ci_plan.py",
    ".github/scripts/retry-with-apt-lock.sh",
    ".github/actions/",
    ".github/workflows/studio-backend-ci.yml",
    "scripts/ci_lock_untriggered_paths.py",
)
DEFINITION = re.compile(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)", re.M)
FAKE_SERVERS = ("llama-", "sd-cli", "sd-server")  # written by the tests
# Programs that read nothing of the checkout.
HARMLESS_PROGRAMS = {
    "nvidia-smi",
    "openssl",
    "ps",
    "lsb_release",
    "git rev-parse",
    "git describe",
    "git version",
}
PACKAGES = frozenset(
    p.stem
    for p in BACKEND.iterdir()
    if p.stem != "tests" and (p.suffix == ".py" or (p / "__init__.py").is_file())
)
MAIN = "studio/backend/main.py"
# How a changed name can be used elsewhere: from its module, as an attribute of any object, not at all.
NAME, ATTRIBUTE, LIBRARY = "name", "attribute", "library"
# Data that tests compare with or pick by name: a version merged after the record does not change what they run.
EXPECTED = (
    "studio/backend/tests/fixtures/launch_plan/",
    "studio/backend/tests/data/refactor_guard/",
)
DATACLASS = re.compile(r"(dataclasses\.)?dataclass(\(.*\))?")
PLAIN_BASES = re.compile(
    r"(\w+\.)?(ABC|Enum|IntEnum|StrEnum|str|int|dict|list|tuple|object|Protocol|NamedTuple|TypedDict"
    r"|\w*Error|\w*Exception|Warning)(\[.*\])?"
)


def harmless_at_load(rule, node) -> bool:
    """Beyond the shared rules: what can only fail at load, which any test that loads the module shows."""
    if rule is shared._plain_type:
        return True  # an annotation
    if rule is shared._plain_base:
        return bool(PLAIN_BASES.fullmatch(ast.unparse(node)))
    if rule is shared._pure:
        return _only_value(node)
    if rule is shared._pure_decorator:
        return bool(DATACLASS.fullmatch(ast.unparse(node)))
    return False


METHODS = set(
    "split splitlines join strip lstrip rstrip lower upper title format replace encode decode startswith endswith "
    "removeprefix removesuffix union intersection difference keys values items get copy fromkeys count index hex "
    "with_name with_suffix resolve joinpath exists is_file is_dir".split()
)
BUILTINS = set(
    "abs all any bool bytes dict enumerate filter float frozenset int isinstance len list map max min object "
    "range repr reversed round set sorted str sum tuple zip getattr hasattr type field Path".split()
)


PURE = re.compile(
    r"(re|math|itertools|functools|operator|collections|types|enum|dataclasses|contextvars|threading|textwrap|string"
    r"|struct|hashlib|base64|uuid|secrets|datetime|time|platform|pathlib|weakref|inspect|ast|os\.path|importlib\.util"
    r"|importlib\.metadata)\.\w+(\.\w+)?|json\.(loads|dumps)|logging\.getLogger|os\.(getenv|environ\.get|getpid|cpu_count|fspath)"
    r"|asyncio\.(Lock|Event|Semaphore|Condition|Queue)|sys\.(getsizeof|getfilesystemencoding|intern)"
)


def _reads(call) -> bool:
    """Whether a call only makes a value: a built-in function, or a method that changes nothing."""
    if isinstance(call.func, ast.Name):
        return call.func.id in BUILTINS
    name = ast.unparse(call.func)
    return (
        bool(PURE.fullmatch(name))
        or name in shared.CALLS
        or (isinstance(call.func, ast.Attribute) and call.func.attr in METHODS)
    )


def _only_value(n) -> bool:
    if isinstance(n, (ast.Assign, ast.AnnAssign)):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target]
        return all(isinstance(t, ast.Name) for t in targets) and (
            n.value is None or _only_value(n.value)
        )
    if isinstance(n, ast.Call):
        if not _reads(n):
            return False
    elif not isinstance(
        n,
        (
            ast.Name,
            ast.Attribute,
            ast.Constant,
            ast.Tuple,
            ast.List,
            ast.Set,
            ast.Dict,
            ast.BinOp,
            ast.UnaryOp,
            ast.BoolOp,
            ast.Compare,
            ast.IfExp,
            ast.Subscript,
            ast.Slice,
            ast.Starred,
            ast.JoinedStr,
            ast.FormattedValue,
            ast.Lambda,
            ast.keyword,
            ast.ListComp,
            ast.SetComp,
            ast.DictComp,
            ast.GeneratorExp,
            ast.comprehension,
            ast.expr_context,
            ast.operator,
            ast.unaryop,
            ast.boolop,
            ast.cmpop,
        ),
    ):
        return False
    return isinstance(n, ast.Lambda) or all(map(_only_value, ast.iter_child_nodes(n)))


class Layout(shared.Layout):
    folders = ("studio/backend/", "tests/")
    conftest = CONFTEST
    helpers = ("tests/_", "studio/backend/tests/_")
    kinds = ("called",)
    own_errors = True
    harmless_at_load = staticmethod(harmless_at_load)

    def source(self, path: str) -> bool:
        return path.startswith("studio/backend/") and "/tests/" not in path

    def test(self, path: str) -> bool:
        return path.startswith("tests/") or "/tests/" in path and path.startswith("studio/backend/")

    def loads(self, word: str) -> bool:
        return not word.startswith("test_")  # conftest lists test files by name

    def recorded(self, path: str) -> bool:
        return self.source(path) or helper(path)

    def moved(self, path: str, record) -> set:
        if helper(path) or path.startswith(EXPECTED):
            return set()  # Selection.follow_newer() follows what its new functions call
        return self.takers(path, record)

    def takers(self, path: str, record) -> set:
        return (
            {path} & record.files | record.modules.get(path, set()) | record.reads.get(path, set())
        )

    def select(self, git, base, head, record, suite) -> set:
        return Selection(git, base, head, record).tests


def own_name(name: str) -> bool:
    """Not a common word, which other code uses for something else."""
    return "_" in name or bool(re.search(r".[A-Z]", name))


def _uses(node, name: str) -> list[str]:
    """The simple statements and headers of a function that hold a name, each with what it is under."""
    found = []

    def holds(n) -> bool:
        return any(
            name
            in (
                getattr(x, "id", ""),
                getattr(x, "attr", ""),
                getattr(x, "value", ""),
                getattr(x, "name", ""),
                getattr(x, "arg", ""),
            )
            for x in ast.walk(n)
            if isinstance(getattr(x, "value", ""), (str, ast.AST, type(None)))
        )

    def visit(n, above: str) -> None:
        if not isinstance(n, ast.stmt) or not hasattr(n, "body"):
            if holds(n):
                found.append(above + ast.unparse(n))
            return
        head = type(n).__name__ + ":"
        for field, value in ast.iter_fields(n):
            if field not in ("body", "orelse", "handlers", "finalbody", "cases"):
                for x in value if isinstance(value, list) else [value]:
                    if isinstance(x, ast.AST):
                        head += ast.unparse(x) + ";"
                        if holds(x):
                            found.append(above + head)
        for field in ("body", "orelse", "handlers", "finalbody", "cases"):
            for x in getattr(n, field, ()):
                if isinstance(x, (ast.ExceptHandler, ast.match_case)):
                    test = ast.unparse(x)
                    for y in x.body:
                        visit(y, f"{above}{head}{field}:{test.splitlines()[0]}>")
                else:
                    visit(x, f"{above}{head}{field}>")

    for n in node.body:
        visit(n, "")
    return found


def own_words(path: str) -> list[str]:
    """The words by which a file that does not load a module can name it."""
    *folder, stem = path.removesuffix(".py").split("/")
    return [stem] if own_name(stem) else [*folder, stem]


@functools.lru_cache(maxsize = None)
def helper(path: str) -> bool:
    """A Python file that test files share, whose functions the record keeps."""
    backend = path.startswith("studio/backend/") and "/tests/" in path
    return (
        path.endswith(".py")
        and (backend or path.startswith("tests/_"))
        and not re.search(r"/(test_[^/]*|[^/]*_test)\.py$", path)
    )


def words_of(path: str) -> set[str]:
    return set(re.findall(r"\w+", shared._module(path)))


def loaded_by_conftest(path: str, record) -> bool:
    return path == CONFTEST or path.endswith(".py") and words_of(path) <= record.conftest


class Selection:
    """The test files that a change can affect, from what each of them ran, loaded and read in the record.

    A changed function takes the tests that ran it. A changed name takes the functions that use it, and through
    module statements the names made from it. What acts while its module loads takes every test that loads it."""

    def __init__(self, git, base: str, head: str, record):
        self.git, self.base, self.head, self.record = git, base, head, record
        self.old, self.tree = (
            {p: b for p, b in git.tree(c).items() if self.is_source(p)} for c in (base, head)
        )
        self.tests: set[str] = set()
        self.why: list[str] = []
        self.touched: set[tuple[str, str]] = set()  # (file, function)
        self.names: list[tuple[str, str, str]] = []
        self.acted: set[tuple[str, str]] = set()
        self.statements: dict[str, dict] = {}
        self.definitions: dict[str, dict] = {}
        self.serving: dict[str, set[str]] = {}
        self.assigned: dict[str, set[str]] = {}
        self.closure: dict[str, list[str]] = {}
        self.bound: dict[str, set[str]] = {}
        self.spans: dict[str, dict] = {}
        self.patterns = shared._trigger_paths("backend")
        shared._with_helpers(git, head, record)
        self.helpers = {
            path: blob
            for path, blob in git.tree(head).items()
            if helper(path) and path in record.of_module and not loaded_by_conftest(path, record)
        }
        text = git.text(git.tree(head)[CONFTEST])
        self.conftest = [set(re.findall(r"\w+", line)) for line in text.splitlines()]
        for name, ran in record.programs.items():
            if name not in HARMLESS_PROGRAMS and not name.startswith(FAKE_SERVERS):
                self.tests |= ran
        changed = git.changed(base, head)
        self.users = collections.defaultdict(list)
        if any(self.is_source(path) for path, *_ in changed):
            for path, blob in self.tree.items():
                for key, unit in git.units(blob).items():
                    for name in unit[1]:
                        self.users[name].append((path, key, unit))
        code = [row for row in changed if self.is_source(row[0])]
        for path, before, after in changed:
            if (path, before, after) not in code:
                self.file(path, before, after)
        others, self.tests = self.tests, set()
        for path, before, after in code:
            self.file(path, before, after)
        self.follow_names()
        # Whatever a change reaches, a test that neither loads nor names a changed module does not see it.
        self.tests &= set().union(*(self.near(path) for path, *_ in code))
        self.tests |= others
        if self.touched:
            self.follow_newer()

    def is_source(self, path: str) -> bool:
        return self.git.layout.source(path) and path.endswith(".py")

    def file(self, path: str, before, after) -> None:
        record, layout = self.record, self.git.layout
        if path.startswith(EVERYTHING):
            raise shared.Everything(path)
        ours = layout.source(path) or layout.test(path)
        if not ours and not lock.triggers(path, self.patterns):
            return  # no test can read it (ci_lock_untriggered_paths.py)
        self.tests |= record.reads.get(path, set())
        if before is None or after is None:
            self.tests |= self.listing(path)
        if layout.test(path):
            if loaded_by_conftest(path, record):
                raise shared.Everything(path)
            self.tests |= layout.takers(path, record)
        elif self.is_source(path):
            self.source(path, before, after)
        elif path.endswith(".md"):
            return
        elif path in record.of_module:
            # What loads it is recorded, also for the conftest: here the tests that write its name.
            self.tests |= record.of_module[path] | self.texts(*own_words(path))
        elif path not in record.reads:
            raise shared.Everything(path)

    def near(self, path: str) -> set:
        """The tests that load a file, read it, or name it in their own text or in a helper's."""
        record, stem = self.record, shared._module(path)
        if own_name(stem):
            naming = self.texts(stem)
        else:  # main, video: only where the word stands for a file or a module
            name = re.compile(
                rf"""\b{stem}\.py\b|\bimport\s[^\n]*\b{stem}\b|\bfrom\s+(?:[\w.]*\.)?{stem}\s+import|["'](?:[\w.]*\.)?{stem}["'.]"""
            )
            naming = set()
            for file, blob in self.git.tree(self.head).items():
                if file in record.files or file in self.helpers:
                    if name.search(self.git.text(blob)):
                        naming |= {file} & record.files | record.of_module.get(file, set())
        return naming.union(
            record.of_module.get(path, set()),
            record.reads.get(path, set()),
            self.listing(path),
            *(tests for name, tests in record.source.items() if name.startswith(path + ":")),
        )

    def listing(self, path: str) -> set:
        """The tests that list the folder of a new or removed file; a new folder is an entry of the one above."""
        folder = os.path.dirname(path)
        found = set(self.record.lists.get(folder or "./", set()))
        while folder and not self.git.has(self.base, folder) & self.git.has(self.head, folder):
            folder = os.path.dirname(folder)
            found |= self.record.lists.get(folder or "./", set())
        return found

    def loads(self, path: str, why: str) -> None:
        self.why.append(f"{path} acts at load: {why}")
        self.tests |= self.record.of_module.get(path, set())

    def ran(self, path: str, name: str) -> None:
        full, record = f"{path}:{name}", self.record
        if (path, name) in self.touched:
            return
        self.touched.add((path, name))
        self.tests |= record.sourced(path, name) | record.imported.get(full, set())
        if full not in record.at_load:
            self.tests |= record.ran.get(full, set())
            return
        # It also runs while a module loads: the tests that call it later, and what was made with it.
        self.tests |= record.called.get(full, set())
        owner, _, last = name.rpartition(".")
        owner = owner.rpartition(".")[2]
        found = last[:2] != "__" and self.used_at_load(path, last, bool(owner))
        if not found and owner and owner != "<locals>":  # Python or a base class calls it
            found = self.used_at_load(path, owner, False)
        if not found and name in self.functions(path):
            self.tests |= record.ran.get(full, set())

    def used_at_load(self, path: str, name: str, method: bool) -> bool:
        found = False
        for user, key, unit in self.users[name]:
            if user != path and not (
                self.mentions(user, key, name) if method else self.takes(user, name, path)
            ):
                continue
            kind, used_by = key[0], key[2:]
            if kind == "f" and f"{user}:{used_by}" in self.record.at_load:
                self.ran(user, used_by)
                found = True
            elif kind in "sab":
                found = True
                if (
                    kind != "s" or used_by[:1] in "!@" or "!load" in unit[1]
                ):  # else only named there
                    self.use(user, key, unit, name, NAME)
        return found

    def mentions(self, user: str, key: str, name: str) -> bool:
        """Whether a function of another file uses a common word as an attribute, a keyword or a string, not as a variable."""
        if own_name(name) or key[0] != "f":
            return True
        blob = self.tree[user]
        spans = self.definition(blob, key[2:])
        if not spans:
            return True
        lines = self.git.text(blob).splitlines()
        used = re.compile(
            rf"""\.\s*{name}\b|["']{name}["']|[(,]\s*{name}\s*=[^=]|^\s*{name}\s*=[^=].*,$""", re.M
        )
        return any(used.search("\n".join(lines[n.lineno - 1 : n.end_lineno])) for n in spans)

    def definition(self, blob: str, name: str) -> list:
        """The functions and classes of a file with this qualified name."""
        if blob not in self.spans:
            found = self.spans[blob] = {}
            todo = [("", ast.parse(self.git.text(blob)))]
            while todo:
                prefix, node = todo.pop()
                for n in ast.iter_child_nodes(node):
                    inner = prefix
                    if isinstance(n, (*shared.FUNCTION, ast.ClassDef)):
                        full = prefix + n.name
                        found.setdefault(full, []).append(n)
                        inner = full + ("." if isinstance(n, ast.ClassDef) else ".<locals>.")
                    todo.append((inner, n))
        return self.spans[blob].get(name, [])

    def same_use(self, user: str, key: str, name: str) -> bool:
        """Whether a function used a name in the record as it does now: the same statements under the same conditions."""
        if key[0] != "f":
            return False
        found = []
        for blob in (self.record.blobs.get(user), self.git.tree(self.base)[user]):
            try:
                nodes = self.definition(blob, key[2:])
            except Exception:  # noqa: BLE001 - the commit of the record was not fetched
                return False
            found.append([_uses(node, name) for node in nodes])
        return bool(found[0]) and found[0] == found[1]

    def functions(self, path: str) -> set:
        return {key[2:] for units in self.versions(path) for key in units if key[0] == "f"}

    def of_class(self, path: str, name: str) -> None:
        full = f"{path}:{name}"
        self.tests |= self.record.sourced(path, name)
        for method in self.record.methods.get(full, ()):
            self.tests |= self.record.ran[method]

    def served(self, path: str) -> set:
        """The tests that can send requests to the routes of a module: a bad one gets its answer before any function runs.
        They name the module, themselves or in a helper, or load the whole app."""
        if path in self.serving:
            return self.serving[path]
        dotted = path.removeprefix("studio/backend/").removesuffix(".py").removesuffix("/__init__")
        package, _, stem = dotted.rpartition("/")
        if not package:  # main
            self.serving[path] = self.near(path)
            return self.serving[path]
        name = re.compile(
            rf"{dotted.replace('/', '[./]')}\b|from {package.replace('/', '.') or '[.]'} import\b[^\n(]*(\([^)]*)?\b{stem}\b"
        )
        found = set(self.record.of_module.get(MAIN, set()))
        for file, blob in self.git.tree(self.head).items():
            if file in self.record.files:
                if name.search(self.git.text(blob)):
                    found.add(file)
            elif file in self.helpers and name.search(self.git.text(blob)):
                found |= self.record.of_module.get(file, set())
        self.serving[path] = found
        return found

    def texts(self, *words: str) -> set:
        """The tests with all these words in their own file or in one helper that they load."""
        record = self.record
        found = {test for test, own in record.own.items() if own.issuperset(words)}
        for path, blob in self.helpers.items():
            if self.git.words(blob).issuperset(words):
                found |= record.of_module.get(path, set())
        return found

    def named(self, name: str, path: str) -> set:
        """The tests that can use a changed name themselves: patch it, read it, compare with it."""
        stem = shared._module(path)
        own = own_name(name)
        near = own and any(stem in line for line in self.conftest)
        if any(name in line and (near or stem in line) for line in self.conftest):
            return self.record.files
        found = self.texts(name, stem)
        if own:
            found |= {test for test, own in self.record.own.items() if name in own}
        return found

    def source(self, path: str, before, after) -> None:
        self.tests |= self.record.source.get(f"{path}:*", set())
        old, new = self.git.units(before), self.git.units(after)
        for key in old.keys() | new.keys():
            one, two = old.get(key), new.get(key)
            if one and two and one[0] == two[0]:
                continue
            kind, name = key[0], key[2:]
            owner, _, last = name.rpartition(".")
            if kind == "f":
                self.ran(path, name)
                if one and two:
                    continue
                if not owner:
                    self.names.append((path, name, NAME))
                elif not owner.endswith("<locals>"):
                    self.tests |= self.record.sourced(path, owner)
                    if last.startswith("__"):
                        self.of_class(path, owner)
                        self.names.append((path, owner.rpartition(".")[2], NAME))
                    else:
                        self.names.append((path, last, ATTRIBUTE))
            elif kind == "a":
                self.tests |= self.record.sourced(path, owner)
                self.names.append((path, last, ATTRIBUTE))
            elif kind == "b":
                self.body(path, name, (one or two)[2] or (two or one)[2])
            elif kind == "i":
                for unit, others, added in ((one, new, False), (two, old, True)):
                    self.imports(path, unit, others, added)
                ours = any(self.origins(unit) for unit in (one, two) if unit)
                self.names += [
                    (path, bound, NAME if ours else LIBRARY) for bound in (one or two)[2]
                ]
            elif kind == "s":
                self.statement(path, name, one, two)
        if before and after:
            if self.git.moved(before, after):
                self.loads(path, "other order")
            self.seen_from_outside(path, before, after)
        if after is None:
            self.tests |= self.record.of_module.get(path, set())
        if before is None or after is None:
            self.names.append((path, shared._module(path), NAME))

    def seen_from_outside(self, path: str, before: str, after: str) -> None:
        """Parameters and docstrings, which a test or a decorator can read without running the function."""
        old, new = ({}, {})
        for blob, found in ((before, old), (after, new)):
            todo = [("", ast.parse(self.git.text(blob)))]
            while todo:
                prefix, node = todo.pop()
                for n in node.body:
                    if isinstance(n, (*shared.FUNCTION, ast.ClassDef)):
                        arguments = "" if isinstance(n, ast.ClassDef) else ast.unparse(n.args)
                        found[prefix + n.name] = (arguments, ast.get_docstring(n), n)
                        if isinstance(n, ast.ClassDef):
                            todo.append((prefix + n.name + ".", n))
        for name in old.keys() & new.keys():
            (arguments, text, _), (arguments_now, text_now, node) = old[name], new[name]
            owner, _, last = name.rpartition(".")
            if last[:2] == "__" and owner:
                last = owner.rpartition(".")[2]
            if arguments != arguments_now:
                self.tests |= self.named(last, path)
            if text != text_now:
                self.tests |= self.texts("__doc__", last) | self.texts("getdoc", last)
                bases = getattr(node, "bases", ())
                if not all(shared._pure_decorator(d) for d in node.decorator_list) or not all(
                    shared._plain_base(b) or harmless_at_load(shared._plain_base, b) for b in bases
                ):
                    self.ran(path, name)
                    self.tests |= self.named(last, path) | self.served(path)

    def body(self, path: str, name: str, fields) -> None:
        """A class whose own statements changed; fields: its base or decorator reads them (pydantic)."""
        self.of_class(path, name)
        self.names.append((path, name.rpartition(".")[2], NAME))
        if fields:
            self.tests |= self.served(path)

    def statement(self, path: str, name: str, one, two) -> None:
        if name[:1] in "@&" or name.startswith("!def "):
            function = name.lstrip("@&").removeprefix("!def ")
            self.ran(path, function)
            self.names.append((path, function, NAME))
            decorators = [units.get("s:@" + function) for units in self.versions(path)]
            if any("!load" in unit[1] for unit in decorators if unit):
                self.tests |= self.served(path)  # the parameters or the address of a route
                return
        elif name.startswith("!class "):
            return  # b: and a: take the tests of a class
        if name[:1] == "!" or any("!load" in unit[1] for unit in (one, two) if unit):
            self.act(path, name)
        for bound in {*(one or two)[2], *(two or one)[2]}:
            self.names.append((path, bound, NAME))

    def act(self, path: str, name: str) -> None:
        """What a module statement that calls something can change beside the names it sets."""
        if (path, name) in self.acted:
            return
        self.acted.add((path, name))
        found = False
        for tree in (self.old, self.tree):
            if path in tree:
                for node in self.nodes(tree[path], name):
                    found = True
                    if not self.effects(path, node):
                        self.loads(path, name)
                        return
        if not found:
            self.loads(path, name)

    def nodes(self, blob: str, name: str) -> list:
        """The module statements of a key of units()."""
        if blob not in self.statements:
            known = collections.defaultdict(list)
            todo = list(ast.parse(self.git.text(blob)).body)
            while todo:
                n = todo.pop()
                if isinstance(n, ast.If):
                    known["!if " + ast.unparse(n.test)].append(ast.Expr(n.test))
                    todo += n.body + n.orelse
                elif isinstance(n, (ast.Try, ast.TryStar)):
                    todo += n.body + n.orelse + n.finalbody
                    todo += [x for handler in n.handlers for x in handler.body]
                elif not isinstance(
                    n, (*shared.FUNCTION, ast.ClassDef, ast.Import, ast.ImportFrom)
                ):
                    bound = shared._binds(n)
                    known[",".join(bound) if bound else "!" + ast.unparse(n)[:200]].append(n)
            self.statements[blob] = known
        return self.statements[blob].get(name, [])

    def effects(self, path: str, node) -> bool:
        """Follows what a statement changes by name; False when that is not known, so every test that loads it runs."""
        if isinstance(node, (ast.For, ast.If, ast.With)):
            head = [node.iter] if isinstance(node, ast.For) else []
            head += [node.test] if isinstance(node, ast.If) else []
            head += [item.context_expr for item in node.items] if isinstance(node, ast.With) else []
            inner = [*(ast.Expr(x) for x in head), *node.body, *getattr(node, "orelse", ())]
            return all(self.effects(path, n) for n in inner)
        if isinstance(node, (ast.Assert, ast.Raise, ast.Pass)):
            return True
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for target in getattr(node, "targets", None) or [node.target]:
                for part in target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]:
                    if not isinstance(part, ast.Name) and not self.change(path, part):
                        return False
            result = True
        elif isinstance(node, ast.Expr):
            result = False
        else:
            return False
        value = node.value
        if value is None:
            return True
        calls, todo = [], [value]
        while todo:
            n = todo.pop()
            if isinstance(n, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)):
                return False
            if isinstance(n, ast.Call):
                calls.append(n)
            if not isinstance(n, ast.Lambda):
                todo += ast.iter_child_nodes(n)
        for call in calls:
            callee = self.callee(path, call.func)
            if callee:
                if not self.state(*callee, set()):
                    return False
            elif result or call is not value and _reads(call):
                continue  # its result has a name, which is followed
            elif isinstance(call.func, ast.Attribute) and self.change(path, call.func.value):
                continue
            elif not _reads(call):
                return False
        return True

    def change(self, path: str, node) -> bool:
        """Follows a change inside an object by the name it has in this file."""
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        if not isinstance(node, ast.Name):
            return False
        owned = any(node.id in self.variables(tree.get(path)) for tree in (self.old, self.tree))
        if owned:
            self.names.append((path, node.id, NAME))
            if node.id in ("router", "app"):
                self.tests |= self.served(path)
        return owned

    def variables(self, blob) -> set:
        """The names that the module statements of a file set."""
        if blob not in self.assigned:
            units = self.git.units(blob)
            self.assigned[blob] = {
                n for key, unit in units.items() if key[0] == "s" for n in unit[2]
            }
        return self.assigned[blob]

    def callee(self, path: str, func) -> tuple[str, str] | None:
        """(file, name) of a function or class of the backend."""
        units = self.git.units(self.tree.get(path) or self.old.get(path))
        if isinstance(func, ast.Name):
            if "f:" + func.id in units or "c:" + func.id in units:
                return path, func.id
            unit = units.get("i:" + func.id)
            for origin in self.origins(unit) if unit else ():
                name = next(n.partition(":")[2] for n in unit[1] if n.startswith(f"?{origin}:"))
                for target in self.targets(path, unit, origin):
                    if target in self.tree and self.has(target, name):
                        return target, name
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            unit = units.get("i:" + func.value.id)
            for origin in self.origins(unit) if unit else ():
                for target in self.targets(path, unit, origin):
                    if target in self.tree and self.has(target, func.attr):
                        return target, func.attr
        return None

    def has(self, path: str, name: str) -> bool:
        units = self.git.units(self.tree[path])
        return "f:" + name in units or "c:" + name in units

    def state(self, path: str, name: str, seen: set) -> bool:
        """Follows the module variables that a function called at load changes, itself or in the functions it calls.
        False when it changes something of another module."""
        if (path, name) in seen or path not in self.tree:
            return True
        seen.add((path, name))
        blob = self.tree[path]
        if blob not in self.definitions:
            known = self.definitions[blob] = {}
            for n in ast.walk(ast.parse(self.git.text(blob))):
                if isinstance(n, shared.FUNCTION):
                    known.setdefault(n.name, n)
                elif isinstance(n, ast.ClassDef):
                    known.update(
                        {n.name: m for m in n.body if getattr(m, "name", "") == "__init__"}
                    )
        function = self.definitions[blob].get(name)
        if function is None:
            return True
        units, own = self.git.units(blob), self.variables(blob)
        shared_names = {n for x in ast.walk(function) if isinstance(x, ast.Global) for n in x.names}
        for n in ast.walk(function):
            changed = []
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                changed = getattr(n, "targets", None) or [n.target]
            elif isinstance(n, ast.Call):
                target = self.callee(path, n.func)
                if target:
                    if not self.state(*target, seen):
                        return False
                elif isinstance(n.func, ast.Attribute) and not _reads(n):
                    changed = [n.func]
            for target in changed:
                whole = target
                while isinstance(target, (ast.Attribute, ast.Subscript, ast.Call)):
                    target = target.func if isinstance(target, ast.Call) else target.value
                if (
                    not isinstance(target, ast.Name)
                    or target is whole
                    and target.id not in shared_names
                ):
                    continue
                if target.id in own:
                    self.names.append((path, target.id, NAME))
                elif isinstance(whole, (ast.Attribute, ast.Subscript)) and not isinstance(
                    n, ast.Call
                ):
                    unit = units.get("i:" + target.id)
                    if unit and self.origins(unit):
                        return False
        return True

    def versions(self, path: str) -> list[dict]:
        return [self.git.units(tree.get(path)) for tree in (self.old, self.tree)]

    def origins(self, unit) -> list[str]:
        """The modules of the backend that an import takes, as written."""
        found = [name[1:] for name in unit[1] if name[0] == "!"]
        return [name for name in found if not name.split(".")[0] or name.split(".")[0] in PACKAGES]

    def imports(self, path: str, unit, others: dict, added: bool) -> None:
        """What loading other modules than before can change; names that are gone are followed by name."""
        if not unit:
            return
        for origin in (name[1:] for name in unit[1] if name[0] == "!"):
            if any("!" + origin in u[1] for key, u in others.items() if key[0] == "i"):
                continue
            targets = self.targets(path, unit, origin)
            if not targets:
                if added and not shared._in_stdlib(origin, ""):
                    self.loads(path, f"imports {origin}")
            elif added:
                loading = self.record.of_module.get(path, set())
                found = self.newly_loading(path, targets, loading, set())
                if found:
                    self.why.append(f"{path} newly loads {origin}")
                self.tests |= found
            elif any(self.acts(target) for target in targets):
                self.loads(path, f"no longer imports {origin}")

    def targets(self, path: str, unit, origin: str) -> list[str]:
        """The files of the backend that an import loads."""
        level = len(origin) - len(origin.lstrip("."))
        base = "studio/backend"
        if level:
            base = path
            for _ in range(level):
                base = os.path.dirname(base)
        elif origin.split(".")[0] not in PACKAGES:
            return []
        stem = "/".join([base, *filter(None, origin.split("."))])
        names = [n.partition(":")[2] for n in unit[1] if n.startswith(f"?{origin}:")]
        found = [f"{stem}{end}" for end in (".py", "/__init__.py")]
        found += [f"{stem}/{name}{end}" for name in names for end in (".py", "/__init__.py")]
        return [target for target in found if target in self.tree or target in self.old]

    def imported(self, user: str) -> set[str]:
        """The files that the imports of a file name, also those inside its functions."""
        blob, found = self.git.tree(self.base)[user], set()
        for key, unit in self.git.units(blob).items():
            for origin in self.origins(unit):
                found.update(self.targets(user, unit, origin))
        return found

    def imported_by(self, path: str) -> list[str]:
        if path not in self.closure:
            units = self.git.units(self.tree.get(path) or self.old.get(path))
            self.closure[path] = [
                target
                for key, unit in units.items()
                if key[0] == "i"
                for origin in (name[1:] for name in unit[1] if name[0] == "!")
                for target in self.targets(path, unit, origin)
            ]
        return self.closure[path]

    def acts(self, path: str) -> bool:
        units = self.git.units(self.tree.get(path) or self.old.get(path))
        return any(
            key[0] == "s"
            and not key.startswith(("s:!if", "s:!class", "s:!def", "s:@"))
            and (key[2] == "!" or "!load" in unit[1])
            for key, unit in units.items()
        )

    def newly_loading(self, path: str, targets: list[str], tests: set, seen: set) -> set:
        """The tests for which an added import loads a module that they did not load; all of them for an import cycle."""
        found = set()
        for target in targets:
            if target in seen:
                continue
            seen.add(target)
            if self.reaches(target, path):
                return tests
            if target in self.old:
                found |= tests - self.record.of_module.get(target, set())
            else:  # a new file: what it does itself
                units = self.git.units(self.tree[target])
                outside = [
                    n[1:]
                    for key, u in units.items()
                    if key[0] == "i"
                    for n in u[1]
                    if n[0] == "!" and not self.targets(target, u, n[1:])
                ]
                if self.acts(target) or not all(shared._in_stdlib(o, "") for o in outside):
                    return tests
                found |= self.newly_loading(path, self.imported_by(target), tests, seen)
        return found

    def reaches(self, start: str, goal: str) -> bool:
        todo, seen = [start], set()
        while todo:
            path = todo.pop()
            if path == goal:
                return True
            if path not in seen:
                seen.add(path)
                todo += self.imported_by(path)
        return False

    def follow_names(self) -> None:
        """Every unit that uses a changed name in its own file, or in one that can take it from there."""
        done = set()
        while self.names:
            path, name, how = self.names.pop()
            if (path, name) in done or name == "__all__":
                continue
            done.add((path, name))
            if how != LIBRARY:
                self.tests |= self.named(name, path)
            for user, key, unit in self.users[name]:
                if user != path and (
                    how == LIBRARY or how == NAME and not self.takes(user, name, path)
                ):
                    continue
                if (
                    key[0] == "s"
                    and how == ATTRIBUTE
                    and user != path
                    and not self.takes(user, name, path)
                ):
                    continue
                if how == ATTRIBUTE and user != path and not self.mentions(user, key, name):
                    continue
                self.use(user, key, unit, name, how, user != path)

    def use(
        self,
        user: str,
        key: str,
        unit,
        name: str,
        how: str,
        other: bool = False,
    ) -> None:
        """A statement, function or class of ``user`` uses a changed name."""
        kind, used_by = key[0], key[2:]
        if kind == "f":
            self.ran(user, used_by)
        elif kind == "a":
            self.names.append((user, used_by.rpartition(".")[2], ATTRIBUTE))
        elif kind == "b":
            if how != ATTRIBUTE:
                self.body(user, used_by, unit[2])
        elif kind == "i":
            if other and how == NAME:
                self.names.append((user, name, NAME))
        elif kind == "s":
            self.statement(user, used_by, unit, unit)

    def takes(self, user: str, name: str, path: str) -> bool:
        """Whether a name in another file can be the one of ``path``: imported from it, or an attribute or string beside its module's name."""
        if shared._module(path) not in self.git.names(self.tree[user]):
            return False
        units = self.git.units(self.tree[user])
        own = units.get("i:" + name)
        if own:
            return any(path in self.targets(user, own, o) for o in self.origins(own))
        if user not in self.bound:
            self.bound[user] = shared._bound(units)
        return name not in self.bound[user]

    def follow_newer(self) -> None:
        """A function merged after the record may call what changes here, and the record does not show it."""
        git, record = self.git, self.record
        newer = {}
        for path, blob in git.tree(self.base).items():
            if not git.layout.recorded(path) or not path.endswith(".py"):
                continue
            if record.blobs.get(path) == blob:
                continue
            known = record.units.get(path, {})
            for key, unit in git.units(blob).items():
                if known.get(key) != unit[0] and key[0] != "i":
                    newer.setdefault(path, {})[key] = unit
        if not newer:
            return
        by_name = collections.defaultdict(list)
        for path, units in newer.items():
            for key, unit in units.items():
                for name in unit[1]:
                    by_name[name].append((path, key))
        definers = collections.defaultdict(list)
        for blob in self.tree.values():
            for name in DEFINITION.findall(git.text(blob)):
                definers[name].append(blob)

        def defined_once(name: str) -> bool:
            if len(definers[name]) < 2:
                return True
            found = [
                key
                for blob in set(definers[name])
                for key in git.units(blob)
                if key[0] in "fc" and key[2:].rpartition(".")[2] == name
            ]
            return len(found) == 1

        tree = git.tree(self.base)
        todo, done = [(path, name) for path, name in self.touched], set()
        while todo:
            path, name = todo.pop()
            # A method is used by its own name, what Python calls itself by the name of the class.
            parts = [part for part in name.partition(".<locals>")[0].split(".") if part[:2] != "__"]
            part = parts[-1] if parts else ""
            if not part or (path, part) in done:
                continue
            done.add((path, part))
            for user, key in by_name[part]:
                if self.same_use(user, key, part):
                    continue
                if not self.is_source(user):
                    if not own_name(part) and shared._module(path) not in git.words(tree[user]):
                        continue
                    if loaded_by_conftest(user, record):
                        raise shared.Everything(f"{user} uses {part} since the record")
                    self.tests |= record.of_module.get(user, set())
                    continue
                near = user == path or shared._module(path) in git.names(tree[user])
                if near and user != path and not own_name(part):
                    near = path in self.imported(user)
                if key[0] == "f" and (near or defined_once(part)):
                    used_by = key[2:]
                    self.tests |= record.ran.get(f"{user}:{used_by}", set())
                    todo.append((user, used_by))


shared.SUITES["backend"] = (".github/workflows/studio-backend-ci.yml", {})
WORKERS = 4
JOB_MINUTES = 15
RECORD_JOB_MINUTES = 20
MOST_JOBS = 7  # the shards of a full run, whose jobs share the rest evenly
# What a test file costs a worker beside its tests: every worker imports every file of its job.
FILE_SECONDS = 0.35
UNKNOWN_SECONDS = 20
RECORD_FILE_SECONDS = 4
MOST_FILES = 0.85


def job(
    shard: str,
    tests,
    serial = (),
    hub: bool = False,
) -> dict:
    for path in (*tests, *serial):
        if not re.fullmatch(r"[\w./-]+", path):
            raise ValueError(f"a test file name the shell would split: {path}")
    # Sorted: pytest loses a folder's fixtures when files of another folder come between its files.
    return {
        "python": "3.13",
        "scope": "affected",
        "shard": shard,
        "tests": " ".join(sorted(tests)),
        "serial": " ".join(sorted(serial)),
        "hub": "true" if hub else "",
    }


def pack(tests: set[str], seconds: dict) -> list[dict]:
    """Jobs of equal length; the serial files and the hub tests, which take one process, share the first."""
    hub = bool(tests & set(hub_files()))
    serial = tests & set(serial_files())
    rest = tests - serial - set(hub_files())
    cost = {path: seconds.get(path, UNKNOWN_SECONDS) for path in rest}
    alone = sum(seconds.get(path, UNKNOWN_SECONDS) for path in serial) + 60 * hub
    whole = alone + sum(cost.values()) / WORKERS + FILE_SECONDS * len(cost)
    count = min(max(1, math.ceil(whole / 60 / JOB_MINUTES - 0.25)), MOST_JOBS)
    jobs = [[alone if i == 0 else 0.0, i, []] for i in range(count)]
    for path in sorted(cost, key = lambda path: (-cost[path], path)):
        target = min(jobs)
        target[0] += cost[path] / WORKERS + FILE_SECONDS
        target[2].append(path)
    out = [
        job(f"affected-{i + 1}", files, serial if i == 0 else (), hub and i == 0)
        for _, i, files in sorted(jobs, key = lambda job: job[1])
        if files or i == 0
    ]
    if tests & set(floor_files()):
        out.append({"python": "3.11", "scope": "floor-spot-check", "shard": "floor"})
    return out


def affected_files(
    data: dict,
    base: str,
    head: str,
    git = None,
) -> tuple[set[str], set[str]]:
    git = git or shared.Git(layout = Layout())
    prefix = "studio/backend/"
    names = {*test_files(), *hub_files()} - run_elsewhere()
    current = {prefix + name: prefix + name for name in names}
    tests, stale = shared.affected(data, git, current, base, head, "backend")
    cut = lambda found: {path.removeprefix(prefix) for path in found & current.keys()}
    return cut(tests), cut(stale)


def record_jobs(seconds: dict) -> list[dict]:
    """Every test file in a process of its own; the hub tests load their own conftest."""
    files = {*test_files()} - run_elsewhere()
    cost = {path: seconds.get(path, UNKNOWN_SECONDS) + RECORD_FILE_SECONDS for path in files}
    count = math.ceil(sum(cost.values()) / 60 / WORKERS / RECORD_JOB_MINUTES)
    jobs = [[0.0, i, []] for i in range(count)]
    for path in sorted(cost, key = lambda path: (-cost[path], path)):
        target = min(jobs)
        target[0] += cost[path]
        target[2].append(path)
    groups = [("tests/conftest.py", files) for _, _, files in sorted(jobs, key = lambda job: job[1])]
    groups.append(("hub/tests/conftest.py", hub_files()))
    return [
        {**job(f"record-{i + 1}", files), "scope": "record", "conftest": conftest}
        for i, (conftest, files) in enumerate(groups)
    ]


def plan(
    event: str,
    record_path: str,
    base: str = "HEAD^1",
    head: str = "HEAD",
) -> dict[str, str]:
    everything = {"all": "true", "jobs": "[]"}
    data, seconds = None, {}
    if Path(record_path).is_file():
        with gzip.open(record_path, "rt", encoding = "utf-8") as f:
            data = json.load(f)
        seconds = {
            name.removeprefix("studio/backend/"): value["seconds"]
            for name, value in data["files"].items()
        }
    if event != "pull_request":
        return {**everything, "jobs": json.dumps(record_jobs(seconds))}
    age = (time.time() - data["time"]) / 86400 if data else 0
    if data is None or data["format"] != shared.FORMAT or age > shared.OLDEST_DAYS:
        print(f"no record of the last {shared.OLDEST_DAYS} days", file = sys.stderr)
        changed = [path for path, *_ in shared.Git().changed(base, head)]
        found = areas(changed)
        if found is None:
            return everything
        tests, stale = set(readers(found)) - run_elsewhere(), set()
        if not tests:
            raise ValueError("no test file reads what changed: the scan is wrong")
    else:
        print(f"record of {data['commit'][:10]}, {age * 24:.0f} hours old", file = sys.stderr)
        # Its files show what functions merged since then use now and did not before; without it, all they name counts.
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run(
                ["git", "-C", REPO, "fetch", "-q", "--depth=1", "origin", data["commit"]],
                capture_output = True, timeout = 120,
            )  # fmt: skip
        try:
            tests, stale = affected_files(data, base, head)
        except shared.Everything as e:
            print(f"every test: {e}", file = sys.stderr)
            return everything
    known = len({*test_files(), *hub_files()} - run_elsewhere())
    print(
        f"{len(tests)} affected, {len(stale - tests)} without a current record, of {known}",
        file = sys.stderr,
    )
    tests |= stale
    if len(tests) > MOST_FILES * known:
        return everything
    for path in sorted(tests):
        print("  " + path, file = sys.stderr)
    return {"all": "false", "jobs": json.dumps(pack(tests, seconds))}


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[0] not in ("plan", "merge"):
        print(
            "usage: backend_ci_plan.py plan EVENT RECORD | merge FOLDER OUT",
            file = sys.stderr,
        )
        return 2
    if argv[0] == "merge":
        shared.merge(argv[1], argv[2], Layout())
        return 0
    try:
        out = plan(*argv[1:])
    except Exception as e:  # noqa: BLE001 - any failure runs every backend test
        print(f"::warning::running every backend test: {type(e).__name__}: {e}", file = sys.stderr)
        out = {"all": "true", "jobs": "[]"}
    for key, value in out.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
