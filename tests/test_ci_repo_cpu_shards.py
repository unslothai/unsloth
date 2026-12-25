# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import fnmatch
import re
import sys
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]

_CORE_CI = REPO_ROOT / ".github" / "workflows" / "core-repo-tests-ci.yml"
_DISTRIBUTED_CI = _CORE_CI.with_name("distributed-cpu-ci.yml")
_SHARD_JOBS = ((_CORE_CI, "core-repo-tests"), (_DISTRIBUTED_CI, "distributed-cpu-tests"))
_TESTS_DIR = REPO_ROOT / "tests"
_CROSS_CI = _CORE_CI.with_name("studio-cross-tests-ci.yml")
_WHOLE_DIRECTORY_JOBS = (
    (_CORE_CI.with_name("studio-contract-tests-ci.yml"), "studio-contract-tests"),
    (_CORE_CI.with_name("studio-installer-tests-ci.yml"), "studio-installer-tests"),
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from ci_run_elsewhere import ALSO_HERE, named_paths  # noqa: E402

# Directories under tests/ that no shard runs, and what runs them instead.
_NOT_IN_ANY_SHARD = {
    "tests/qlora": "GPU-bound: needs real weights",
    "tests/saving/gpt-oss-merge": "scripts that train a real model, no test functions",
    "tests/saving/language_models": "scripts that train real models, no test functions",
    "tests/saving/non_peft": "scripts that train real models, no test functions",
    "tests/saving/text_to_speech_models": "scripts that train real models, no test functions",
    "tests/saving/vision_models": "scripts that train real models, no test functions",
    "tests/saving/test_unsloth_save.py": "needs a GPU and real weights",
    "tests/utils/test_qat.py": "needs a GPU and real weights",
    "tests/sh": "the shell suite, run by studio-installer-tests-ci.yml",
    "tests/vllm_compat": "multi-version drift canary, run by version-compat-ci.yml",
    "tests/version_compat": "multi-version drift canary, run by version-compat-ci.yml",
}


def _workflow(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding = "utf-8"))


def _shard_entries() -> list:
    return [
        entry
        for path, job in _SHARD_JOBS
        for entry in _workflow(path)["jobs"][job]["strategy"]["matrix"]["include"]
    ]


def _parse(selection: str) -> tuple:
    roots, ignores = [], []
    tokens = selection.split()
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith(("--ignore=", "--ignore-glob=")):
            ignores.append(token.split("=", 1)[1].rstrip("/"))
        elif token == "--deselect":
            index += 1  # a test id, or a file another shard runs
            if tokens[index].endswith(".py"):
                ignores.append("deselect:" + tokens[index])
        elif token.startswith("-"):
            pass
        else:
            roots.append(token.rstrip("/"))
        index += 1
    return roots, ignores


def _studio_jobs() -> dict:
    def steps(path, job):
        for step in _workflow(path)["jobs"][job]["steps"]:
            run = str(step.get("run", ""))
            if "python -m pytest" in run and step.get("working-directory") != "studio/backend":
                yield re.sub(r"\\\n", " ", run).split("python -m pytest", 1)[1]

    named = named_paths()
    jobs = {
        "workflow-trigger-lint": (
            [path for path, workflow in named.items() if workflow == "workflow-trigger-lint.yml"],
            [],
        )
    }
    cross = [token for run in steps(_CROSS_CI, "studio-cross-tests") for token in run.split()]
    jobs["studio-cross-tests"] = ([t for t in cross if t.startswith("tests/")], [])
    for path, job in _WHOLE_DIRECTORY_JOBS:
        (run,) = steps(path, job)
        assert "$elsewhere" in run, f"{job} no longer leaves out what other workflows run"
        roots, ignores = _parse(run)
        jobs[job] = (
            [root for root in roots if root.startswith("tests/")],
            ignores + sorted(set(named) - ALSO_HERE),
        )
    return jobs


def _shards() -> dict:
    """{shard name: (roots, ignores)}; the parts of a split shard count as one."""
    shards, names = _studio_jobs(), set()
    for entry in _shard_entries():
        assert entry["shard"] not in names, f"shard {entry['shard']} is defined twice"
        names.add(entry["shard"])
        name = entry["shard"]
        if entry.get("split"):
            name = "split: " + " ".join(entry["selection"].split())
            if name in shards:
                continue
        shards[name] = _parse(entry["selection"])
    return shards


def _covers(prefix: str, path: str) -> bool:
    if "*" in prefix:  # a shell-expanded root or an --ignore-glob, matched like pytest does
        return fnmatch.fnmatch(path, prefix)
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def _claiming_shards(path: str, shards: dict) -> list:
    """Which shards would collect `path`, by pytest's own root-and-ignore rules."""
    claiming = []
    for name, (roots, ignores) in shards.items():
        # --deselect drops a file however it was collected, also one named by a glob root.
        if f"deselect:{path}" in ignores:
            continue
        # --ignore only prunes while recursing into dirs, so a file root is collected anyway.
        if any(root.endswith(".py") and _covers(root, path) for root in roots):
            claiming.append(name)
            continue
        if any(_covers(ignore, path) for ignore in ignores):
            continue
        if any(_covers(root, path) for root in roots):
            claiming.append(name)
    return sorted(claiming)


def _isolated_paths() -> list:
    paths = []
    steps = [step for path, job in _SHARD_JOBS for step in _workflow(path)["jobs"][job]["steps"]]
    for step in steps:
        run = str(step.get("run", ""))
        if "${{ matrix.selection }}" in run or "pytest" not in run:
            continue
        paths.extend(token for token in run.split() if token.startswith("tests/"))
    return paths


def _test_files() -> list:
    return sorted(str(path.relative_to(REPO_ROOT)) for path in _TESTS_DIR.rglob("test_*.py"))


class TestEveryTestFileLandsInExactlyOneShard:
    def test_no_file_is_dropped_or_run_twice(self):
        shards = _shards()
        isolated = _isolated_paths()
        dropped, doubled = [], []
        for path in _test_files():
            if any(_covers(excluded, path) for excluded in _NOT_IN_ANY_SHARD):
                continue
            if any(_covers(named, path) for named in isolated):
                continue
            claiming = _claiming_shards(path, shards)
            if not claiming:
                dropped.append(path)
            elif len(claiming) > 1 and path not in ALSO_HERE:
                doubled.append((path, claiming))
        assert not dropped, (
            "these files are collected by no shard, so Repo tests (CPU) no longer runs "
            f"them: {dropped}"
        )
        assert not doubled, f"these files are collected by more than one shard: {doubled}"

    def test_no_file_root_sits_under_a_directory_root_of_its_shard(self):
        """pytest folds a file argument into an overlapping directory argument, whose --ignore-glob then
        drops it, so "a file root is collected anyway" holds only outside the shard's directory roots."""
        nested = [
            (name, root, parent)
            for name, (roots, _) in _shards().items()
            for root in roots
            if root.endswith(".py")
            for parent in roots
            if not parent.endswith(".py") and _covers(parent, root)
        ]
        assert not nested, f"pytest may drop these file roots: {nested}"

    def test_a_brand_new_top_level_directory_is_claimed(self):
        """The catch-all lets a new directory under tests/ run without a workflow edit."""
        claiming = _claiming_shards("tests/a_directory_added_tomorrow/test_new.py", _shards())
        assert claiming == ["rest"], (
            "a new directory under tests/ must land in the catch-all shard, and only there; "
            f"got {claiming}"
        )

    @pytest.mark.parametrize(
        "path, job",
        [
            ("tests/studio/test_new.py", "studio-contract-tests"),
            ("tests/studio/a_new_directory/test_new.py", "studio-contract-tests"),
            ("tests/studio/install/test_new.py", "studio-installer-tests"),
            ("tests/python/test_new.py", "studio-installer-tests"),
        ],
    )
    def test_a_brand_new_studio_file_runs_without_a_workflow_edit(self, path, job):
        assert _claiming_shards(path, _shards()) == [job]

    @pytest.mark.parametrize("excluded", sorted(_NOT_IN_ANY_SHARD))
    def test_the_directories_no_shard_runs_are_the_expected_ones(self, excluded):
        """Excluded on purpose, and still excluded from every shard rather than from one."""
        path = excluded if excluded.endswith(".py") else f"{excluded}/test_anything.py"
        claiming = _claiming_shards(path, _shards())
        assert claiming == [], (
            f"{excluded} is {_NOT_IN_ANY_SHARD[excluded]}, but shard(s) {claiming} now "
            "collect it"
        )


class TestEveryGlobRootMatchesAFile:
    def test_no_shard_hands_pytest_an_unexpanded_pattern(self):
        """Unmatched glob reaches pytest as is and fails the shard; no split may empty a glob."""
        files = _test_files()
        empty = [
            (name, root)
            for name, (roots, _) in _shards().items()
            for root in roots
            if "*" in root and not any(fnmatch.fnmatch(path, root) for path in files)
        ]
        assert not empty, f"these shard globs match no test file: {empty}"

    def test_an_empty_glob_is_reported(self):
        assert not any(
            fnmatch.fnmatch(path, "tests/test_no_such_prefix_*.py") for path in _test_files()
        )


class TestTheSplitKeepsTheSelectionItInherited:
    def test_the_deselected_hub_tests_stay_deselected(self):
        """Both hit huggingface_hub live; the deselect acts only in the file's own shard."""
        owners = _claiming_shards("tests/test_model_registry.py", _shards())
        assert len(owners) == 1, f"tests/test_model_registry.py is collected by {owners}"
        selection = _selection_text(owners[0])
        for test_id in (
            "tests/test_model_registry.py::test_model_registration",
            "tests/test_model_registry.py::test_all_model_registration",
        ):
            assert f"--deselect {test_id}" in selection, (
                f"{test_id} reaches the network and must stay deselected in {owners[0]}, the "
                "shard that runs its file"
            )

    def test_every_shard_keeps_the_marker_filter(self):
        """`server` needs studio venv, `e2e` the network; the filter sits on the shared step."""
        step = _shard_pytest_step()
        assert "-m 'not server and not e2e'" in step["run"]
        for path, job in (*_WHOLE_DIRECTORY_JOBS, (_CROSS_CI, "studio-cross-tests")):
            runs = [str(s.get("run", "")) for s in _workflow(path)["jobs"][job]["steps"]]
            parallel = [run for run in runs if " -n 4 " in run and "tests/studio" in run]
            assert len(parallel) == 1 and "-m 'not server and not e2e'" in parallel[0], job
            for kept in ("--timeout=330", "--timeout-method=thread", "timeout --signal=INT"):
                assert kept in parallel[0], (job, kept)

    def test_every_shard_keeps_the_timeouts(self):
        """A shard that loses these reports "cancelled" and names nothing, which is what
        #9515 / #9530 were about."""
        run = _shard_pytest_step()["run"]
        assert "--timeout=330" in run
        assert "timeout --signal=INT --kill-after=60" in run
        # SIGALRM cannot interrupt a test blocked in C code; only the thread method names it.
        assert "--timeout-method=thread" in run

    def test_the_split_out_shards_run_the_same_step_and_install(self):
        """Multi-rank shards moved workflows only: same pytest step, install and environment."""

        def named(path, job):
            return {
                step.get("name"): step
                for step in _workflow(path)["jobs"][job]["steps"]
                if step.get("name")
            }

        core, distributed = (named(*shard_job) for shard_job in _SHARD_JOBS)
        for name in (
            "Repo tests (CPU, auto-discovered)",
            "Install deps (shared shape with backend pytest job)",
        ):
            assert name in distributed, f"distributed-cpu-ci.yml lost the {name!r} step"
            for field in ("run", "env"):
                ours, theirs = core[name].get(field), distributed[name].get(field)
                if field == "run" and name.startswith("Install deps"):
                    ours = _without_sentence_transformers(ours)
                assert ours == theirs, f"{name!r} differs between the two workflows in {field!r}"
        jobs = [_workflow(path)["jobs"][job] for path, job in _SHARD_JOBS]
        for field in ("runs-on", "timeout-minutes", "name"):
            assert len({str(job[field]) for job in jobs}) == 1, f"the jobs differ in {field!r}"

    def test_the_split_out_shards_skip_what_only_backend_tests_use(self):
        """Every distributed job paid for a pip cache restore (uv installs without it), node and the
        pinned ruff-unsloth, which only other jobs' suites use. Bringing one back must come with a
        multi-rank test that needs it."""
        steps = _workflow(_DISTRIBUTED_CI)["jobs"]["distributed-cpu-tests"]["steps"]
        uses = [str(step.get("uses", "")) for step in steps]
        runs = "\n".join(str(step.get("run", "")) for step in steps)
        assert not any(u.endswith("pip-cache-restore") or "setup-node" in u for u in uses), uses
        assert "ruff-unsloth" not in runs and "run_ruff_format" not in runs
        selected = TestTheDistributedWorkflowSeesWhatItsTestsRead()._shard_files()
        assert selected and "tests/test_formatter_fixed_point.py" not in selected
        for path in selected:
            text = (REPO_ROOT / path).read_text(encoding = "utf-8")
            assert not re.search(r"shutil\.which\(\s*[\'\"](?:node|npm|ruff)", text), path


def _without_sentence_transformers(run: str) -> str:
    """The core shards' install as the distributed shards run it: the same, minus sentence-transformers.

    It pulls in scikit-learn and scipy, which transformers then imports in every process (about 2.7 of
    13.5 CPU s per `import unsloth`, paid by every rank), and only the core shards'
    tests/test_st_modules_json_trust_gate.py uses it."""
    lines = run.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("# sentence-transformers rides the transformers pin"):
            i += 2  # the comment's second line
            continue
        out.append(line.replace(" sentence-transformers", ""))
        i += 1
    return "\n".join(out)


class TestTheDistributedInstallLeavesOutSentenceTransformers:
    def test_no_shard_test_imports_what_it_brought(self):
        """Dropping sentence-transformers also drops scikit-learn and scipy; a multi-rank test importing
        one of them would skip or fail here instead of running."""
        import ast

        selected = TestTheDistributedWorkflowSeesWhatItsTestsRead()._shard_files()
        assert selected
        banned = {"sentence_transformers", "sklearn", "scipy"}
        for path in selected:
            tree = ast.parse((REPO_ROOT / path).read_text(encoding = "utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names = [node.module]
                else:
                    continue
                hit = {name.split(".", 1)[0] for name in names} & banned
                assert (
                    not hit
                ), f"{path} imports {sorted(hit)}, which distributed-cpu-ci.yml no longer installs"

    def test_the_install_has_no_sentence_transformers(self):
        steps = _workflow(_DISTRIBUTED_CI)["jobs"]["distributed-cpu-tests"]["steps"]
        runs = "\n".join(str(step.get("run", "")) for step in steps)
        assert "sentence-transformers" not in runs and "sentence_transformers" not in runs


class TestTheDistributedShardsForkTheirRanks:
    """Job-level env, so the shared pytest step stays byte-identical."""

    def _env(self, path, job):
        return _workflow(path)["jobs"][job].get("env") or {}

    def test_the_distributed_job_turns_the_zygote_on(self):
        env = self._env(*_SHARD_JOBS[1])
        assert env.get("UNSLOTH_TEST_RANK_ZYGOTE") == "${{ matrix.rank_zygote || '1' }}"
        entries = _workflow(_DISTRIBUTED_CI)["jobs"]["distributed-cpu-tests"]["strategy"]["matrix"][
            "include"
        ]
        assert all(entry.get("rank_zygote", "1") in ("0", "1") for entry in entries)
        assert any("rank_zygote" not in entry for entry in entries)
        assert env.get("UNSLOTH_TEST_RANK_ZYGOTE_STATS"), "the summary step reads this directory"
        for name, job in _workflow(_DISTRIBUTED_CI)["jobs"].items():
            stats = (job.get("env") or {}).get("UNSLOTH_TEST_RANK_ZYGOTE_STATS")
            if stats is None:
                continue
            summary = [
                s for s in job["steps"] if "rank_zygote.py --summary" in (s.get("run") or "")
            ]
            assert summary and summary[0].get("if") == "always()", name
            assert stats in summary[0]["run"], name

    def test_the_core_shards_do_not(self):
        assert "UNSLOTH_TEST_RANK_ZYGOTE" not in self._env(*_SHARD_JOBS[0])
        assert "UNSLOTH_TEST_RANK_ZYGOTE" not in str(_shard_pytest_step().get("env"))

    def test_the_conftest_installs_it_only_under_the_flag(self):
        text = (_TESTS_DIR / "conftest.py").read_text(encoding = "utf-8")
        assert 'if os.environ.get("UNSLOTH_TEST_RANK_ZYGOTE") == "1":' in text
        assert "rank_zygote.install()" in text


class TestTheDistributedWorkflowSeesWhatItsTestsRead:
    """distributed-cpu-ci.yml runs only when its paths change, so its paths must cover every
    tests/ file its shards import, directly or through a sibling test module or helper."""

    def _paths(self, event: str) -> list:
        on = _workflow(_DISTRIBUTED_CI).get(True) or _workflow(_DISTRIBUTED_CI).get("on")
        return on[event]["paths"]

    def _shard_files(self) -> list:
        files = _test_files()
        roots = [
            root
            for entry in _workflow(_DISTRIBUTED_CI)["jobs"]["distributed-cpu-tests"]["strategy"][
                "matrix"
            ]["include"]
            for root in entry["selection"].split()
            if not root.startswith("-")
        ]
        return sorted({path for path in files for root in roots if fnmatch.fnmatch(path, root)})

    def _local_imports(self, start: list) -> set:
        import ast

        def resolve(module: str):
            parts = module.split(".")
            if parts[0] == "tests":
                parts = parts[1:]
            for base in (_TESTS_DIR, _TESTS_DIR / "_shared"):
                candidate = base.joinpath(*parts)
                for found in (candidate.with_suffix(".py"), candidate / "__init__.py"):
                    if parts and found.is_file():
                        return str(found.relative_to(REPO_ROOT))
            return None

        seen, queue = set(), list(start)
        while queue:
            path = queue.pop()
            if path in seen:
                continue
            seen.add(path)
            try:
                tree = ast.parse((REPO_ROOT / path).read_text(encoding = "utf-8"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
                for name in names:
                    found = resolve(name)
                    if found and found not in seen:
                        queue.append(found)
        return seen

    def test_the_shards_select_files(self):
        assert len(self._shard_files()) > 100, "the distributed shards select almost nothing"

    def test_every_imported_test_file_triggers_the_workflow(self):
        start = self._shard_files() + ["tests/conftest.py"]
        paths = self._paths("pull_request")
        missed = sorted(
            path
            for path in self._local_imports(start)
            if not any(fnmatch.fnmatch(path, pattern.replace("**", "*")) for pattern in paths)
        )
        assert not missed, (
            "distributed-cpu-ci.yml runs these files (or imports them from its tests) but no "
            f"path in its pull_request filter matches them, so editing them skips it: {missed}"
        )

    def test_push_and_pull_request_paths_match(self):
        assert self._paths("push") == self._paths("pull_request")

    def test_unsloth_and_the_conftest_trigger_it(self):
        paths = self._paths("pull_request")
        for needed in ("unsloth/**", "tests/conftest.py", "tests/_shared/**", "pyproject.toml"):
            assert needed in paths, f"{needed} must trigger distributed-cpu-ci.yml"

    def test_a_nightly_run_catches_unsloth_zoo_drift(self):
        """The shards install unsloth_zoo from git main, which no path here can see."""
        on = _workflow(_DISTRIBUTED_CI).get(True) or _workflow(_DISTRIBUTED_CI).get("on")
        assert on.get("schedule"), "distributed-cpu-ci.yml needs its nightly schedule"


class TestTheGuardIsNotVacuous:
    def test_a_gap_is_reported(self):
        broken = {"one": (["tests/studio"], []), "two": (["tests/python"], [])}
        assert _claiming_shards("tests/test_orphan.py", broken) == []

    def test_an_overlap_is_reported(self):
        broken = {"one": (["tests/"], []), "two": (["tests/studio"], [])}
        assert _claiming_shards("tests/studio/test_two_owners.py", broken) == ["one", "two"]


def _selection_text(shard: str | None = None) -> str:
    return " ".join(
        " ".join(entry["selection"].split())
        for entry in _shard_entries()
        if shard is None
        or entry["shard"] == shard
        or (entry.get("split") and shard == "split: " + " ".join(entry["selection"].split()))
    )


def _shard_pytest_step() -> dict:
    for step in _workflow(_CORE_CI)["jobs"]["core-repo-tests"]["steps"]:
        if "${{ matrix.selection }}" in str(step.get("run", "")):
            return step
    raise AssertionError("the sharded pytest step is gone from core-repo-tests")


class TestASplitShardRunsEveryPartOnce:
    def _groups(self):
        groups = {}
        for entry in _workflow(_DISTRIBUTED_CI)["jobs"]["distributed-cpu-tests"]["strategy"][
            "matrix"
        ]["include"]:
            if entry.get("split"):
                groups.setdefault(" ".join(entry["selection"].split()), []).append(entry)
        return groups

    def test_every_part_of_each_split_shard_is_there_once(self):
        groups = self._groups()
        assert groups, "no shard is split any more; drop this class with the mechanism"
        for selection, entries in groups.items():
            specs = sorted(entry["split"] for entry in entries)
            n = len(entries)
            assert specs == sorted(f"{k}/{n}" for k in range(1, n + 1)), (selection, specs)
            assert len({entry.get("workers", 4) for entry in entries}) == 1, selection

    def test_the_job_passes_the_part_to_pytest(self):
        env = _workflow(_DISTRIBUTED_CI)["jobs"]["distributed-cpu-tests"].get("env") or {}
        assert env.get("UNSLOTH_TEST_SPLIT") == "${{ matrix.split || '' }}"
        # Only a pull request's jobs split a core shard's files (.github/scripts/distributed_ci_plan.py).
        core = _workflow(_SHARD_JOBS[0][0])["jobs"][_SHARD_JOBS[0][1]]
        assert not any("split" in entry for entry in core["strategy"]["matrix"]["include"])

    def test_the_conftest_applies_the_split(self):
        text = (_TESTS_DIR / "conftest.py").read_text(encoding = "utf-8")
        assert "from shard_split import select" in text and "select(config, items)" in text
