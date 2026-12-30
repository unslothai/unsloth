#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Plans the unsloth_zoo test files a change of unsloth/ can affect, for each version setup by itself.

The rules are those of distributed_ci_plan.py. What the record does not cover, or any error, runs everything."""

from __future__ import annotations

import collections
import contextlib
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_ci_plan  # noqa: E402
import distributed_ci_plan as shared  # noqa: E402

WORKERS = 4
START_SECONDS = 60  # pytest and its workers import torch, transformers, TRL and unsloth
UNKNOWN_SECONDS = 60
INSIDE_MINUTES = 8  # up to this the Core job of the same setup runs them; it has the environment
SHARDS = 2  # the full suite's
JOB_MINUTES = 40
MOST = 0.6  # of the suite's time; above it the full shards run
SERIAL = re.compile(
    r"tests/test_(mlx_.*|moe_bnb4bit_per_expert_conversions|hf_xet_fallback|gemma3_forced_float32_boundary_dtype)\.py"
)
KINDS = ("ran", "modules", "reads", "lists", "source", "programs")
SKIPPED = "skipped on this host"  # zoo_ran_record.py writes it
# Also in a string that is code. Not f"unsloth.models.{name}": the record has that load.
START = r"(?:^|\\n|[\"'])[ \t]*"
IMPORT = re.compile(START + r"from\s+unsloth((?:\.\w+)*)\s+import\s+(\([^)]*\)|[^\n#]+)", re.M)
NAMED = re.compile(START + r"(?:import\s+)?unsloth((?:\.\w+)+)(?=[ \t]*(?:[\"'#\\]|$|as\s))", re.M)


class Git(shared.Git):
    """unsloth/ from this repository, tests/ from the unsloth_zoo checkout at both commits."""

    def __init__(self, zoo):
        super().__init__()
        self.zoo, self._tests = Path(zoo), None

    def tests(self) -> dict:
        if self._tests is None:
            rows = subprocess.run(
                ["git", "-C", str(self.zoo), "ls-tree", "-r", "-z", "HEAD", "tests/"],
                check = True,
                capture_output = True,
                text = True,
            ).stdout.split("\0")
            self._tests = {row.split("\t", 1)[1]: row.split()[2] for row in rows if row}
            self._paths = {blob: path for path, blob in self._tests.items()}
        return self._tests

    def tree(self, commit: str) -> dict:
        if commit not in self._trees:
            ours = super().tree(commit).items()
            self._trees[commit] = {
                **{path: blob for path, blob in ours if path.startswith("unsloth/")},
                **self.tests(),
            }
        return self._trees[commit]

    def run(self, *args: str) -> str:
        if args[0] == "cat-file" and self.tests() and args[2] in self._paths:
            return (self.zoo / self._paths[args[2]]).read_text(encoding = "utf-8", errors = "replace")
        return super().run(*args)

    def changed(self, base: str, head: str) -> list:
        # core_ci_plan.ZOO_SUITE_INPUTS answers for everything outside unsloth/.
        return [row for row in super().changed(base, head) if row[0].startswith("unsloth/")]


def mentions(zoo, tree: dict) -> dict:
    """{file of unsloth/: {file of the unsloth_zoo package that names it: (the names it can take from there, those it imports, a hash of its text)}}"""
    modules = {}
    for path in tree:
        if path.startswith("unsloth/") and path.endswith(".py"):
            modules[path[:-3].removesuffix("/__init__").replace("/", ".")] = path
    found = {}
    for path in sorted(Path(zoo, "unsloth_zoo").rglob("*.py")):
        text = path.read_text(encoding = "utf-8")
        digest = hashlib.sha256(text.encode()).hexdigest()[:12]
        attributes = {a or b for a, b in re.findall(r"\.\s*(\w+)|[\"'](\w+)[\"']", text)}
        named, imported = collections.defaultdict(set), collections.defaultdict(set)
        whole = [(dotted, "") for dotted in NAMED.findall(text)]
        for dotted, names in (*whole, *IMPORT.findall(text)):
            module, rest = "unsloth" + dotted, ""
            while module not in modules and "." in module:
                module, _, rest = module.rpartition(".")
            for name in re.findall(r"\w+", f"{names} {rest}"):
                if f"{module}.{name}" in modules:
                    named[f"{module}.{name}"] |= attributes
                named[module].add(name)
                imported[module].add(name)
            if not names and not rest:
                named[module] |= attributes
        for module in named.keys() & modules.keys():
            source = path.relative_to(zoo).as_posix()
            found.setdefault(modules[module], {})[source] = (
                named[module],
                imported[module],
                digest,
            )
    return found


def _uses(by_zoo: dict) -> dict:
    """With the hash: code that is changed may call another of the names it imported before."""
    return {
        path: {
            f"{source}@{digest} {name}"
            for source, (_, names, digest) in by.items()
            for name in names or [""]
        }
        for path, by in by_zoo.items()
    }


class Record(shared.Record):
    def __init__(self, data: dict, words: dict, by_zoo: dict, imports):
        super().__init__(data, words)
        self.by_zoo, self.imports = by_zoo, imports

    def named(self, name: str, path: str) -> set:
        """A value that unsloth_zoo itself reads from a module of unsloth shows in no recording; a load does."""
        for source, (names, *_) in self.by_zoo.get(path, {}).items():
            if name in names and not self.imports(path, name):
                raise shared.Everything(f"{source} uses {name} of {path}")
        return super().named(name, path)


def affected(git: Git, base: str, head: str, data: dict) -> set:
    """The test files to run in the setup of the record, or shared.Everything."""
    now = git.tests()
    current = {path for path in now if re.search(r"/test_[^/]*\.py$", path)}
    words = {
        path: set(re.findall(r"\w+", git.run("cat-file", "blob", now[path]))) for path in current
    }
    by_zoo = mentions(git.zoo, {**git.tree(base), **git.tree(head)})
    stems = {shared._module(path) for path in git.tree(head) if path.startswith("unsloth/")}

    def imports(path, name):
        """Whether the name is a module there, not a value: the record shows who loads a module."""
        units = [git.units(git.tree(commit).get(path)) for commit in (base, head)]
        return name in stems and not any(
            kind + name in unit for unit in units for kind in ("f:", "c:", "s:")
        )

    record = Record(data, words, by_zoo, imports)
    for path, _, _ in git.changed(base, head):
        new = _uses(by_zoo).get(path, set()) - set(data["uses"].get(path, ()))
        if new:
            raise shared.Everything(f"{sorted(new)} use {path} and are not in the record")
    tests = shared.select(git, base, head, record, "core")
    then = {path: blob for path, blob in data["blobs"].items() if path.startswith("tests/")}
    moved = {path for path in then.keys() | now.keys() if then.get(path) != now.get(path)}
    stale = {path for path in current if path not in record.files or path in moved}
    for path in moved:
        if path.startswith(shared.EVERYTHING):
            raise shared.Everything(f"{path} of unsloth_zoo changed since the record")
        stale |= shared._loaders(path, record)
    print(
        f"{len(tests & current)} affected, {len((stale - tests) & current)} without a current record, of {len(current)}"
    )
    return (tests | stale) & current


def minutes(files, seconds: dict) -> float:
    cost = {path: seconds.get(path, UNKNOWN_SECONDS) for path in files}
    alone = [s for path, s in cost.items() if SERIAL.fullmatch(path)]
    beside = [s for path, s in cost.items() if not SERIAL.fullmatch(path)]
    parallel = START_SECONDS + max(sum(beside) / WORKERS, *beside, 0) if beside else 0
    return (parallel + (START_SECONDS + sum(alone) if alone else 0)) / 60


def split(files: set, seconds: dict) -> list:
    """Whole files, the longest first, in as few jobs as JOB_MINUTES allows and no more than the full suite's."""
    count = min(SHARDS, max(1, math.ceil(minutes(files, seconds) / JOB_MINUTES - 0.25)))
    jobs = [[0.0, i, []] for i in range(count)]
    for path in sorted(files, key = lambda path: (-seconds.get(path, UNKNOWN_SECONDS), path)):
        job = min(jobs)
        job[0] += seconds.get(path, UNKNOWN_SECONDS)
        job[2].append(path)
    return [sorted(paths) for _, _, paths in sorted(jobs, key = lambda job: job[1])]


def combos(exclude: str) -> list:
    import yaml

    workflow = yaml.safe_load(core_ci_plan.WORKFLOW.read_text(encoding = "utf-8"))
    out = {entry["combo"]["id"] for entry in json.loads(exclude or "[]")}
    matrix = workflow["jobs"]["consolidated-zoo"]["strategy"]["matrix"]
    return [combo for combo in matrix["combo"] if combo["id"] not in out]


def load(path: Path, versions: dict) -> dict:
    """The record, if it may be used."""
    if not path.is_file():
        raise shared.Everything("no record")
    with gzip.open(path, "rt", encoding = "utf-8") as f:
        data = json.load(f)
    age = (time.time() - data["time"]) / 86400
    if data["format"] != shared.FORMAT or age > shared.OLDEST_DAYS:
        raise shared.Everything(f"record of format {data['format']}, {age:.1f} days old")
    if data["versions"] != versions:
        raise shared.Everything(f"recorded with {data['versions']}, now {versions}")
    print(f"record of {data['commit'][:10]}, {age * 24:.0f} hours old")
    return data


def plan(
    folder: str,
    zoo: str,
    exclude: str,
    base: str = "HEAD^1",
    head: str = "HEAD",
    versions_of = None,
) -> dict:
    """zoo_suite: "true" runs the full shards; "affected" what `inside` (per setup) and `jobs` name."""
    git, inside, jobs, whole = Git(zoo), {}, [], 0
    setups = combos(exclude)
    versions = versions_of or _versions()
    for combo in setups:
        print(f"::group::{combo['label']}")
        try:
            data = load(Path(folder, f"{combo['id']}.json.gz"), versions(combo["id"]))
            files = affected(git, base, head, data)
            seconds = {path: value["seconds"] for path, value in data["files"].items()}
            if minutes(files, seconds) > MOST * minutes(seconds.keys() - {"-"}, seconds):
                raise shared.Everything(f"{len(files)} files are most of the suite")
        except shared.Everything as e:
            print(f"::endgroup::\n{combo['label']}, every test: {e}")
            whole += 1
            jobs += [
                {"combo": combo, "shard": k, "part": f"{k}/{SHARDS}", "files": ""}
                for k in range(1, SHARDS + 1)
            ]
            continue
        length = minutes(files, seconds)
        for path in sorted(files):
            print("  " + path)
        print(
            f"::endgroup::\n{combo['label']}: {len(files)} test files, about {length:.1f} minutes"
        )
        if length <= INSIDE_MINUTES:
            inside[combo["id"]] = " ".join(sorted(files))
            continue
        parts = split(files, seconds)
        jobs += [
            {
                "combo": combo,
                "shard": k,
                "part": f"affected {k}/{len(parts)}",
                "files": " ".join(paths),
            }
            for k, paths in enumerate(parts, 1)
        ]
    if whole == len(setups):
        return {"zoo_suite": "true", "inside": "{}", "jobs": "[]"}
    return {"zoo_suite": "affected", "inside": json.dumps(inside), "jobs": json.dumps(jobs)}


def _versions():
    releases = {p: core_ci_plan._releases(p) for p in core_ci_plan.PACKAGES}
    known = core_ci_plan.legs(core_ci_plan.WORKFLOW.read_text(encoding = "utf-8"))
    pyproject = shared.Git().run("show", "HEAD:pyproject.toml")
    return lambda setup: {
        p: core_ci_plan.newest(spec, releases[p])
        for p, spec in core_ci_plan.resolved(known[setup], pyproject).items()
    }


def join(setups: list) -> None:
    """Each setup ran on another machine, so a test file needs what it needed in any of them."""
    seen = {}
    for data in setups:
        for path, record in data["files"].items():
            if path != "-":
                names = {kind: {data["names"][i] for i in record[kind]} for kind in KINDS}
                seen.setdefault(path, []).append(names)
    for data in setups:
        table = {name: i for i, name in enumerate(data["names"])}
        for path, record in data["files"].items():
            for kind in KINDS if path != "-" else ():
                names = set().union(*(one[kind] for one in seen[path]))
                if any(SKIPPED not in one["programs"] for one in seen[path]):
                    names.discard(SKIPPED)
                record[kind] = sorted(table.setdefault(name, len(table)) for name in names)
        data["names"] = list(table)


def merge(folder: str, zoo: str, out: str) -> None:
    """Joins FOLDER/<setup>/*.json.gz, one of each shard, with its *.versions.json."""
    shared.Git = lambda: Git(zoo)
    Path(out).mkdir(parents = True, exist_ok = True)
    git = Git(zoo)
    uses = {path: sorted(by) for path, by in _uses(mentions(zoo, git.tree("HEAD"))).items()}
    setups = {}
    for parts in sorted(path for path in Path(folder).iterdir() if path.is_dir()):
        versions = [json.loads(path.read_text()) for path in sorted(parts.glob("*.versions.json"))]
        if not versions or any(v != versions[0] for v in versions):
            print(f"::warning::{parts.name}: no record from {versions}")
            continue
        target = Path(out, f"{parts.name}.json.gz")
        shared.merge(str(parts), str(target))
        with gzip.open(target, "rt", encoding = "utf-8") as f:
            setups[target] = {**json.load(f), "versions": versions[0], "uses": uses}
    join(list(setups.values()))
    for target, data in setups.items():
        with gzip.open(target, "wt", encoding = "utf-8") as f:
            json.dump(data, f, separators = (",", ":"))


def main(argv: list) -> int:
    if len(argv) == 5 and argv[1] == "merge":
        merge(*argv[2:])
        return 0
    if len(argv) != 5 or argv[1] != "plan":
        print(
            "usage: zoo_ci_plan.py plan RECORDS ZOO EXCLUDE | merge PARTS ZOO OUT", file = sys.stderr
        )
        return 2
    try:
        with contextlib.redirect_stdout(sys.stderr):  # stdout is the job's output
            out = plan(*argv[2:])
    except Exception as e:  # noqa: BLE001 - any failure runs every test
        print(
            f"::warning::running the whole unsloth_zoo suite: {type(e).__name__}: {e}",
            file = sys.stderr,
        )
        out = {"zoo_suite": "true", "inside": "{}", "jobs": "[]"}
    for name, value in out.items():
        print(f"{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
