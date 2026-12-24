#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which multi-rank test files a pull request can affect, and the fewest jobs that run them.

The nightly and main runs of distributed-cpu-ci.yml record which functions of unsloth/ every test file runs, in every
rank (tests/_shared/ran_record.py). `merge` joins those records, `plan` compares a pull request with them. Anything
the record does not cover, and any error here, runs the test file or everything."""

from __future__ import annotations

import ast
import collections
import glob
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = ".github/workflows/distributed-cpu-ci.yml"
LEGS = {"main": "distributed-cpu-tests", "floor": "cp-floor-pins"}
FORMAT = 1
OLDEST_DAYS = 4
# They decide how every test runs. Shared helpers need no entry: what the conftest loads or reads counts for all.
EVERYTHING = (
    "pyproject.toml",
    "tests/conftest.py",
    "tests/__init__.py",
    "tests/_shared/ran_record.py",
    "tests/_shared/rank_zygote.py",
    "tests/_shared/shard_split.py",
    ".github/scripts/distributed_ci_plan.py",
    ".github/actions/merge-ref-age/",
    WORKFLOW,
)
REQUIREMENTS = "studio/backend/requirements/"
# These two write the source of the trainers in unsloth_compiled_cache/, whose functions the record lists too.
TRAINER_WRITERS = ("unsloth/models/rl.py", "unsloth/models/rl_replacements.py")
TRAINERS = r"unsloth_compiled_cache/Unsloth\w+Trainer\.py"
# Packing: checkout and install of a job, the tests a job should hold, and what an unmeasured file counts.
SETUP_MINUTES = 1.7
JOB_MINUTES = 9
UNKNOWN_SECONDS = 40
SMALL_MINUTES = 5

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


class Everything(Exception):
    """The change can affect any test."""


# What a source file defines


def units(source: str) -> dict:
    """{key: (hash, names it uses, names it binds)}; "f:" a function, "c:" a class body, "i:" an import, "s:" another
    module statement ("s:!" one that binds no name). Comments, docstrings and positions do not count, and a nested
    function is a unit of its own."""
    out = {}

    def put(
        key,
        parts,
        names,
        binds = (),
    ):
        digest = hashlib.sha256("\0".join(parts).encode("utf-8", "replace")).hexdigest()[:12]
        if key in out:  # the same name twice, for example under if / else
            old = out[key]
            digest, names, binds = old[0] + digest, old[1] | names, (*old[2], *binds)
        out[key] = (digest, names, tuple(binds))

    def walk(node, parts, names, prefix):
        todo = [node]
        while todo:
            n = todo.pop()
            if isinstance(n, FUNCTION):
                parts.append(f"def {n.name}")
                for d in (*n.decorator_list, n.args):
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
            elif isinstance(n, ast.keyword) and n.arg:
                names.add(n.arg)
            elif (
                isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier()
            ):
                names.add(n.value)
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
        for x in (*n.decorator_list, n.args, *_without_docstring(n.body)):
            walk(x, parts, names, name + ".<locals>.")
        put("f:" + name, parts, names)

    def klass(n, prefix):
        name = prefix + n.name
        parts, names = ["class"], set()
        for x in (*n.decorator_list, *n.bases, *n.keywords, *_without_docstring(n.body)):
            walk(x, parts, names, name + ".")
        put("c:" + name, parts, names)

    def statements(body):
        for n in body:
            parts, names = [], set()
            if isinstance(n, FUNCTION):
                function(n, "")
                if n.decorator_list:
                    for d in n.decorator_list:
                        walk(d, parts, names, "")
                    put("s:@" + n.name, parts, names, (n.name,))
            elif isinstance(n, ast.ClassDef):
                klass(n, "")
            elif isinstance(n, ast.If):
                walk(n.test, parts, names, "")
                put("s:!if " + ast.unparse(n.test), parts, names)
                statements(n.body)
                statements(n.orelse)
            elif isinstance(n, ast.Try):
                for part in (n.body, *(h.body for h in n.handlers), n.orelse, n.finalbody):
                    statements(part)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    bound = a.asname or a.name.split(".")[0]
                    of = [str(getattr(n, "module", "")), str(getattr(n, "level", 0)), a.name]
                    put("i:" + bound, of, {bound, *a.name.split(".")}, (bound,))
            elif not isinstance(n, ast.Pass) and not (
                isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
            ):
                walk(n, parts, names, "")
                bound = _binds(n)
                put(
                    "s:" + (",".join(bound) if bound else "!" + ast.unparse(n)[:200]),
                    parts,
                    names,
                    bound,
                )

    statements(_without_docstring(ast.parse(source).body))
    return out


def _without_docstring(body: list) -> list:
    first = body[0] if body else None
    text = (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    )
    return body[1:] if text else body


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


# Two commits


class Git:
    def __init__(self, repo = None):
        self.repo, self._units, self._names, self._trees = str(repo or REPO), {}, {}, {}

    def run(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", self.repo, *args],
            check = True,
            capture_output = True,
            text = True,
            errors = "replace",
        ).stdout

    def tree(self, commit: str) -> dict:
        """{path: blob} of unsloth/ and tests/."""
        if commit not in self._trees:
            rows = self.run("ls-tree", "-r", "-z", commit, "unsloth/", "tests/").split("\0")
            self._trees[commit] = {row.split("\t", 1)[1]: row.split()[2] for row in rows if row}
        return self._trees[commit]

    def units(self, blob) -> dict:
        if blob is None:
            return {}
        if blob not in self._units:
            self._units[blob] = units(self.run("cat-file", "blob", blob))
        return self._units[blob]

    def names(self, blob) -> set:
        """Every name the file uses."""
        if blob not in self._names:
            self._names[blob] = set().union(*(unit[1] for unit in self.units(blob).values()))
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


# The record


class Record:
    """What each test file ran, turned around: function -> the test files that ran it. A test file of the floor pins
    is "floor:tests/x.py"."""

    def __init__(self, data: dict, words: dict):
        self.units, self.blobs = data["units"], data["blobs"]
        self.files, self.words, self.helpers = (
            {name for name in data["files"] if name != "-"},
            words,
            {},
        )
        table = data["names"]
        kinds = ("ran", "modules", "reads", "lists", "source")
        for kind in (*kinds, "imported"):
            setattr(self, kind, collections.defaultdict(set))
        for name, record in data["files"].items():
            # "-": what ran before any test did, so for all of them.
            tests = self.files if name == "-" else {name}
            for kind in kinds:
                for i in record[kind]:
                    getattr(self, kind)[table[i]] |= tests
            for i in record["imports"]:
                for j in data["imports"][str(i)]:
                    self.imported[table[j]] |= tests
        self.trainers = set()
        self.copied = collections.defaultdict(
            set
        )  # name of a function in a generated trainer -> tests that ran it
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
        for path, functions in data["loads"].items():
            for i in functions:
                self.ran[table[i]] |= self.of_module[path]
        self.methods = collections.defaultdict(set)
        for name in self.ran:
            path, function = name.split(":", 1)
            while "." in function:
                function = function.rpartition(".")[0]
                self.methods[f"{path}:{function}"].add(name)

    def named(self, name: str) -> set:
        return (
            {test for test in self.files if name in self.words.get(test, ())}
            if len(name) > 3
            else set()
        )


def select(git: Git, base: str, head: str, record: Record) -> set:
    """The recorded test files a change from base to head can affect."""
    changed, tests = git.changed(base, head), set()
    queue = []  # (path, unit key, before, after)
    for path, before, after in changed:
        if path.startswith(EVERYTHING) or path in _requirements():
            raise Everything(path)
        tests |= record.reads.get(path, set())
        if before is None or after is None:
            tests |= record.lists.get(os.path.dirname(path) or "./", set())
        if path.startswith("tests/"):
            tests |= _loaders(git, head, path, record)
        elif path.startswith("unsloth/") and path.endswith(".py"):
            old, new = git.units(before), git.units(after)
            queue += [
                (path, k, old.get(k), new.get(k))
                for k in old.keys() | new.keys()
                if old.get(k, "")[0:1] != new.get(k, "")[0:1]
            ]
        elif path.startswith("unsloth/") and not path.endswith(".md"):
            raise Everything(path)
    if not queue:
        return tests
    tree = {
        p: b for p, b in git.tree(head).items() if p.startswith("unsloth/") and p.endswith(".py")
    }
    # Merged after the record: such a function may call what this change touches, and no test is known to run it.
    newer = {
        (path, key)
        for path, blob in tree.items()
        if git.tree(base).get(path) != record.blobs.get(path)
        for key, unit in git.units(blob).items()
        if record.units.get(path, {}).get(key) != unit[0]
    }
    done, names = set(), collections.defaultdict(set)  # changed name -> the files that define it

    def uses(
        name,
        paths,
        only = None,
    ):
        """Queues every unit that uses a changed name, in its own file or in one that names that module."""
        stems = {Path(p).stem for p in paths} - {"__init__"}
        for path, blob in tree.items():
            words = git.names(blob)
            if (
                name not in words
                or only is None
                and path not in paths
                and stems
                and not stems & words
            ):
                continue
            for key, unit in git.units(blob).items():
                if name in unit[1] and key[2:] != name and (only is None or (path, key) in only):
                    queue.append((path, key, unit, unit))

    while queue or names:
        if not queue:
            name, paths = names.popitem()
            if ("name", name) not in done:
                done.add(("name", name))
                uses(name, paths)
            continue
        path, key, before, after = queue.pop()
        if (path, key) in done:
            continue
        done.add((path, key))
        kind, name = key[0], key[2:]
        full, last = f"{path}:{name}", name.rpartition(".")[2]
        if kind == "f":
            tests |= record.ran.get(full, set()) | record.source.get(full, set())
            if full in record.imported:
                tests |= record.trainers if path in TRAINER_WRITERS else record.imported[full]
            if path in TRAINER_WRITERS:
                tests |= record.copied.get(last, set())
            owner = name.rpartition(".")[0]
            if before is None or after is None:
                if owner and not owner.endswith("<locals>"):
                    # A new or removed method: the class, who names it, or when no test runs any of it, whatever
                    # it overrides.
                    names[owner.rpartition(".")[2]].add(path)
                    tests |= record.named(owner.rpartition(".")[2])
                    of_class = set().union(
                        *(record.ran[n] for n in record.methods.get(f"{path}:{owner}", ()))
                    )
                    tests |= of_class
                    if not of_class and not last.startswith("__"):
                        tests |= set().union(
                            *(t for n, t in record.ran.items() if n.endswith("." + last))
                        )
                elif not owner and after is None:
                    names[last].add(path)
                if after is None:
                    tests |= record.named(last)
        elif kind == "c":
            tests |= record.ran.get(full, set()) | record.named(last)
            tests |= set().union(*(record.ran[n] for n in record.methods.get(full, ())))
            names[last].add(path)
        elif kind == "i" and before is None:
            # A new import: only its own module can see it.
            queue += [
                (path, k, u, u)
                for k, u in git.units(tree.get(path)).items()
                if name in u[1] and k != key
            ]
        elif name.startswith("!"):
            if path == TRAINER_WRITERS[1]:
                tests |= record.trainers
            else:
                # It can do anything where the module loads: in `import unsloth`, or in a function that names it.
                tests |= record.imported.get(f"{path}:<module>", set()) | record.of_module.get(
                    path, set()
                )
                names[Path(path).stem].add(path)
        else:
            for bound in (after or before)[2]:
                names[bound].add(path)
                tests |= record.named(bound)
        if newer and kind in "fc" and len(last) > 3:
            uses(last, {path}, newer)
    return tests


def _loaders(git: Git, commit: str, changed: str, record: Record) -> set:
    """The test files that name a changed file of tests/, themselves or through a helper that does."""
    if not changed.endswith(".py"):
        return record.reads.get(changed, set())
    words = record.helpers
    if not words:
        for path, blob in git.tree(commit).items():
            if path.startswith(("tests/_", "tests/conftest.py")) and path.endswith(".py"):
                words[path] = set(re.findall(r"\w+", git.run("cat-file", "blob", blob)))
    found, todo, seen = set(), [changed], set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        stem = Path(path).stem
        if stem in words.get("tests/conftest.py", ()):
            raise Everything(path)
        found |= {
            t
            for t in record.files
            if t.rpartition(":")[2] == path or stem in record.words.get(t, ())
        }
        todo += [helper for helper, used in words.items() if stem in used]
    return found


def _requirements() -> set:
    """The requirement files the install step reads."""
    found, todo = set(), [REQUIREMENTS + "studio.txt"]
    while todo:
        path = todo.pop()
        if path not in found:
            found.add(path)
            text = (REPO / path).read_text(encoding = "utf-8") if (REPO / path).is_file() else ""
            for name in re.findall(r"^\s*-(?:r|c|-requirement|-constraint)[ =]*(\S+)", text, re.M):
                todo.append(os.path.normpath(os.path.join(os.path.dirname(path), name)))
    return found


# The workflow's own shards


def shards() -> dict:
    """{leg: [matrix entry with its files]}"""
    import yaml

    jobs = yaml.safe_load((REPO / WORKFLOW).read_text(encoding = "utf-8"))["jobs"]
    found = lambda text: sorted(
        {f for word in re.findall(r"tests/[^\s'\"]+", text) for f in glob.glob(word, root_dir = REPO)}
    )
    main = [
        dict(e, files = found(e["selection"]))
        for e in jobs[LEGS["main"]]["strategy"]["matrix"]["include"]
    ]
    run = next(
        s["run"] for s in jobs[LEGS["floor"]]["steps"] if "python -m pytest" in s.get("run", "")
    )
    parts = jobs[LEGS["floor"]]["strategy"]["matrix"]["part"]
    return {"main": main, "floor": [{"files": found(run), "split": part} for part in parts]}


# Jobs


def pack(tests: set, entries: list, seconds: dict) -> list:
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
        parts = max(1, math.ceil(minutes(files, workers) / JOB_MINUTES - 0.25))
        jobs += [job(files, workers, zygote, k + 1, parts) for k in range(parts)]
    return [{"shard": f"affected-{i + 1}", **job} for i, job in enumerate(jobs)]


def plan(
    event: str,
    record_path: str,
    base: str = "HEAD^1",
    head: str = "HEAD",
) -> dict:
    everything = {"all": "true", "jobs": "[]", "floor": "[]"}
    if event != "pull_request":
        return everything
    if not os.path.isfile(record_path):
        print("no record", file = sys.stderr)
        return everything
    with gzip.open(record_path, "rt", encoding = "utf-8") as f:
        data = json.load(f)
    age = (time.time() - data.get("time", 0)) / 86400
    if data.get("format") != FORMAT or age > OLDEST_DAYS:
        print(f"record of format {data.get('format')}, {age:.1f} days old", file = sys.stderr)
        return everything
    git, legs = Git(), shards()
    current = {
        prefix + path: path
        for leg, prefix in (("main", ""), ("floor", "floor:"))
        for entry in legs[leg]
        for path in entry["files"]
    }
    text = {
        path: set(re.findall(r"\w+", (REPO / path).read_text(encoding = "utf-8")))
        for path in set(current.values())
    }
    record = Record(data, {name: text[path] for name, path in current.items()})
    try:
        tests = select(git, base, head, record)
    except Everything as e:
        print(f"every test: {e}", file = sys.stderr)
        return everything
    # Not recorded, or changed since: the test file itself or a helper it loads.
    now = git.tree(head)
    moved = {
        path
        for path, blob in data["blobs"].items()
        if path.startswith("tests/") and now.get(path) != blob
    }
    stale = {name for name, path in current.items() if name not in record.files or path in moved}
    for path in moved:
        try:
            stale |= _loaders(git, head, path, record)
        except Everything:
            pass  # merged, so the run on main tests it: which functions a test runs hardly moves with the conftest
    print(f"record of {data['commit'][:10]}, {age * 24:.0f} hours old", file = sys.stderr)
    print(
        f"{len(tests & current.keys())} affected, {len((stale - tests) & current.keys())} without a current record, of {len(current)}",
        file = sys.stderr,
    )
    tests = (tests | stale) & current.keys()
    if len(tests) > 0.85 * len(current):
        return everything
    seconds = {name: value["seconds"] for name, value in data["files"].items()}
    jobs = pack({t for t in tests if ":" not in t}, legs["main"], seconds)
    floor = {t.partition(":")[2] for t in tests if ":" in t}
    entry = [{"files": legs["floor"][0]["files"], "workers": 2}]
    pinned = pack(floor, entry, {n[6:]: s for n, s in seconds.items() if n.startswith("floor:")})
    limit = len(legs["main"]) + len(legs["floor"])
    if len(jobs) + len(pinned) >= limit:
        return everything
    for path in sorted(tests):
        print("  " + path, file = sys.stderr)
    return {"all": "false", "jobs": json.dumps(jobs), "floor": json.dumps(pinned)}


# The record of a full run


def merge(folder: str, out: str) -> None:
    """Joins the shards' records. A test file counts only when all of it ran and passed in every part."""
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
    kinds = ("ran", "modules", "reads", "lists", "source", "imports")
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
            if path != "-" and (r["failed"] or r["done"] != r["tests"]):
                bad.add(name)
            mine = files.setdefault(name, {**{k: set() for k in kinds}, "seconds": 0})
            mine["seconds"] += r["seconds"]
            for k in kinds:
                mine[k].update(r[k] if k == "imports" else map(index, r[k]))
    whole = {n for n, share in seen.items() if abs(share - 1) < 1e-6} - bad
    keep = {n: r for n, r in files.items() if n in whole or n == "-"}
    number = {i: str(k) for k, i in enumerate(sorted(imports))}
    git = Git()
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
            if p.startswith("unsloth/") and p.endswith(".py")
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
    if len(argv) != 4 or argv[1] != "plan":
        print("usage: distributed_ci_plan.py plan EVENT RECORD | merge FOLDER OUT", file = sys.stderr)
        return 2
    try:
        out = plan(argv[2], argv[3])
    except Exception as e:  # noqa: BLE001 - any failure runs every test
        print(f"::warning::running every multi-rank test: {type(e).__name__}: {e}", file = sys.stderr)
        out = {"all": "true", "jobs": "[]", "floor": "[]"}
    for name, value in out.items():
        print(f"{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
