# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""zoo_ci_plan.py must name every unsloth_zoo test file a change can affect, and all when it cannot tell."""

import gzip
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".github" / "scripts"))
import zoo_ci_plan as plan  # noqa: E402

shared = plan.shared
OLD, NEW = "t4576-trl0latest", "pyproject"
VERSIONS = {"transformers": "5.0", "trl": "1.0"}
UNSLOTH = {
    "unsloth/__init__.py": "from .fixes import patch\npatch()\n",
    "unsloth/fixes.py": "def patch():\n    return 1\n\ndef lazy(x):\n    return x\n",
    "unsloth/save.py": "LIMIT = 4\n\ndef save(x):\n    return x\n\ndef other(x):\n    return LIMIT\n",
}
ZOO = {
    "unsloth_zoo/core.py": "import sys\nfixes = sys.modules.get('unsloth.fixes')\nif fixes: fixes.lazy(1)\n",
    "tests/conftest.py": "import unsloth\nimport _helper\n",
    "tests/_helper.py": "x = 1\n",
    "tests/_other.py": "x = 1\n",
    "tests/test_saves.py": "from unsloth.save import save\n",
    "tests/test_fixes.py": "import _other\n",
    "tests/test_alone.py": "def test_it(): pass\n",
}
SAVES, FIXES, ALONE = "tests/test_saves.py", "tests/test_fixes.py", "tests/test_alone.py"
RAN = {SAVES: ["unsloth/save.py:save"], FIXES: ["unsloth/fixes.py:lazy"], ALONE: []}


def _git(repo, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    who = ("-c", "user.name=t", "-c", "user.email=t@t")
    subprocess.run(["git", "-C", str(repo), *who, *args], check = True, capture_output = True, env = env)


def _commit(repo, files):
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(text, encoding = "utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "x")


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(change, zoo_change, **record) plans a pull request; the record is of the state before both."""
    repo, zoo, parts, records = (tmp_path / n for n in ("repo", "zoo", "parts", "records"))
    for folder, files in ((repo, UNSLOTH), (zoo, ZOO)):
        folder.mkdir()
        _git(folder, "init", "-q")
        _commit(folder, files)
    monkeypatch.setattr(shared, "REPO", repo)
    monkeypatch.setattr(shared, "Git", shared.Git)  # merge() replaces it
    monkeypatch.setattr(plan, "MOST", 1.1)  # three files are soon most of the suite
    monkeypatch.setattr(shared, "_trigger_paths", lambda suite: ["unsloth/**"])
    empty = {k: [] for k in ("ran", "modules", "reads", "lists", "source", "imports")}
    for setup in (OLD, NEW):
        (parts / setup).mkdir(parents = True)
        for k, names in ((1, (SAVES, FIXES)), (2, (ALONE,))):
            files = {
                name: {
                    **empty,
                    "ran": RAN[name],
                    "imports": ["import-1"],
                    "tests": 1,
                    "done": 1,
                    "failed": 0,
                    "seconds": 100.0,
                }
                for name in names
            }
            pack = {
                "leg": "main",
                "part": "",
                "collected": list(names),
                "errors": 0,
                "files": {
                    **files,
                    "-": {**empty, "tests": 0, "done": 0, "failed": 0, "seconds": 0},
                },
                "imports": {"import-1": ["unsloth/__init__.py:<module>", "unsloth/fixes.py:patch"]},
                "loads": {},
            }
            with gzip.open(parts / setup / f"{k}.json.gz", "wt") as f:
                json.dump(pack, f)
            (parts / setup / f"{k}.versions.json").write_text(json.dumps(VERSIONS))

    def record(zoo_files):
        _commit(zoo, zoo_files)
        plan.merge(str(parts), str(zoo), str(records))

    record({})

    def edit(setup, change):
        path = records / f"{setup}.json.gz"
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        change(data)
        with gzip.open(path, "wt") as f:
            json.dump(data, f)

    def planned(
        change,
        zoo_change = None,
        versions = VERSIONS,
        exclude = "tlatest5-trl1latest",
    ):
        _commit(repo, change)
        _commit(zoo, zoo_change or {})
        return plan.plan(
            str(records),
            str(zoo),
            json.dumps([{"combo": {"id": exclude}}]),
            "HEAD^",
            "HEAD",
            lambda setup: versions,
        )

    planned.edit, planned.records, planned.record = edit, records, record
    return planned


def _named(out):
    assert out["zoo_suite"] == "affected" and out["jobs"] == "[]"
    inside = json.loads(out["inside"])
    assert set(inside) == {OLD, NEW} and inside[OLD] == inside[NEW]
    return set(inside[NEW].split())


def _save(body):
    return {"unsloth/save.py": UNSLOTH["unsloth/save.py"].replace("return x", body)}


def test_a_function_runs_the_files_that_ran_it(run):
    assert _named(run(_save("return x + 1"))) == {SAVES}


def test_a_function_no_test_ran_runs_nothing(run):
    change = UNSLOTH["unsloth/save.py"].replace("def other(x):", "def other(x, y = 1):")
    assert _named(run({"unsloth/save.py": change})) == set()


@pytest.mark.parametrize(
    "change",
    [
        {"unsloth/fixes.py": UNSLOTH["unsloth/fixes.py"].replace("return 1", "return 2")},
        {"unsloth/__init__.py": UNSLOTH["unsloth/__init__.py"] + "import missing\n"},
        {"unsloth/data.json": "{}"},
        # unsloth_zoo reads it by name.
        {"unsloth/fixes.py": UNSLOTH["unsloth/fixes.py"].replace("def lazy", "def lazy2")},
    ],
    ids = ["run by import", "import statement", "not python", "used by the package"],
)
def test_what_every_test_depends_on_runs_the_full_suite(run, change):
    out = run(change)
    if out["zoo_suite"] == "affected":  # MOST is off here
        assert _named(out) == {SAVES, FIXES, ALONE}
    else:
        assert out == {"zoo_suite": "true", "inside": "{}", "jobs": "[]"}


def test_a_new_or_changed_test_file_has_no_record_and_runs(run):
    zoo = {"tests/test_new.py": "", ALONE: "def test_it(): assert 1\n"}
    assert _named(run(_save("return x + 1"), zoo)) == {SAVES, ALONE, "tests/test_new.py"}


def test_a_changed_helper_runs_the_files_that_name_it(run):
    assert _named(run(_save("return x + 1"), {"tests/_other.py": "x = 2\n"})) == {SAVES, FIXES}


@pytest.mark.parametrize("path", ["tests/_helper.py", "tests/conftest.py"])
def test_a_changed_conftest_or_what_it_imports_runs_the_full_suite(run, path):
    assert run(_save("return x + 1"), {path: ZOO[path] + "y = 1\n"})["zoo_suite"] == "true"


def test_a_new_use_of_the_changed_module_in_the_package_runs_the_full_suite(run):
    use = "def f():\n    from unsloth.save import other\n"
    assert run({}, {"unsloth_zoo/more.py": use})["zoo_suite"] == "affected"
    assert run(_save("return x + 1"))["zoo_suite"] == "true"


def test_a_changed_package_file_that_uses_the_changed_module_runs_the_full_suite(run):
    use = "from unsloth.save import other, save\ndef f():\n    return other(1)\n"
    run.record({"unsloth_zoo/more.py": use, "unsloth_zoo/far.py": "def g(): pass\n"})
    calls = {"unsloth_zoo/far.py": "def g(): return 1\n"}
    assert _named(run(_save("return x + 1"), calls)) == {SAVES}
    calls = {"unsloth_zoo/more.py": use.replace("other(1)", "save(1)")}
    assert run(_save("return x + 2"), calls)["zoo_suite"] == "true"


def test_a_file_that_was_red_or_only_partly_recorded_runs(run):
    run.edit(NEW, lambda data: data["files"].pop(ALONE))
    out = run(_save("return x + 1"))
    inside = json.loads(out["inside"])
    assert set(inside[NEW].split()) == {SAVES, ALONE} and set(inside[OLD].split()) == {SAVES}


def test_a_record_that_does_not_fit_runs_its_setup_in_full(run):
    def old(data):
        data["time"] = time.time() - (shared.OLDEST_DAYS + 1) * 86400

    run.edit(NEW, old)
    out = run(_save("return x + 1"))
    assert json.loads(out["inside"]) == {OLD: SAVES}
    jobs = json.loads(out["jobs"])
    assert [(j["combo"]["id"], j["shard"], j["files"]) for j in jobs] == [
        (NEW, 1, ""),
        (NEW, 2, ""),
    ]
    (run.records / f"{OLD}.json.gz").unlink()
    assert run(_save("return x + 2"))["zoo_suite"] == "true"


def test_other_transformers_or_trl_versions_than_recorded_run_the_full_suite(run):
    newer = {**VERSIONS, "trl": "1.1"}
    assert run(_save("return x + 1"), versions = newer)["zoo_suite"] == "true"


def test_a_long_selection_gets_jobs_of_its_own(run, monkeypatch):
    monkeypatch.setattr(plan, "INSIDE_MINUTES", 0.1)
    out = run(_save("return x + 1"))
    assert json.loads(out["inside"]) == {}
    assert [(j["shard"], j["files"]) for j in json.loads(out["jobs"])] == [(1, SAVES)] * 2


def test_a_selection_of_most_of_the_suite_is_the_full_suite(run, monkeypatch):
    monkeypatch.setattr(plan, "MOST", 0.6)
    assert run(_save("return x + 1"))["zoo_suite"] == "true"


def test_the_split_keeps_every_file_once_and_never_adds_shards():
    seconds = {f"tests/test_{i}.py": 30.0 * i for i in range(200)}
    jobs = plan.split(set(seconds), seconds)
    assert len(jobs) == plan.SHARDS and sorted(sum(jobs, [])) == sorted(seconds)
    assert len(plan.split({"tests/test_1.py"}, seconds)) == 1


@pytest.mark.parametrize("codes, code", [((0, 1), 1), ((1, 0), 1), ((0, 0), 0)])
def test_a_file_that_measures_times_runs_after_the_others_alone(tmp_path, monkeypatch, codes, code):
    monkeypatch.setattr(sys, "path", [*sys.path])
    import zoo_files

    for name in ("tests/test_a.py", "tests/test_b.py", "tests/test_hf_xet_fallback.py"):
        (tmp_path / name).parent.mkdir(exist_ok = True)
        (tmp_path / name).write_text("")
    calls, left = [], list(codes)
    runner = types.SimpleNamespace(main = lambda argv: calls.append(argv) or left.pop(0))
    monkeypatch.setattr(zoo_files, "file_processes", runner)
    monkeypatch.chdir(tmp_path)
    assert zoo_files.main(["x", "--shard", "1/1"]) == code
    runs = [argv[: argv.index("--")] for argv in calls]
    conftest = ["--conftest", str((tmp_path / "tests" / "conftest.py").resolve())]
    assert runs == [
        ["-n", "4", *conftest, "tests/test_a.py", "tests/test_b.py"],
        ["-n", "1", *conftest, "tests/test_hf_xet_fallback.py"],
    ]


@pytest.mark.skipif(os.name == "nt", reason = "forks each test file")
def test_the_files_of_a_checkout_really_run_after_its_own_conftest(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "conftest.py").write_text("import sys\nsys.zoo_conftest = True\n")
    ran = "import sys\ndef test_it():\n    assert sys.zoo_conftest\n"
    (tests / "test_a.py").write_text(ran)
    (tests / "test_b.py").write_text(ran + "def test_bad():\n    assert 0, 'the reason'\n")
    cmd = [sys.executable, str(ROOT / ".github" / "scripts" / "zoo_files.py")]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST")}
    run = lambda *files: subprocess.run(
        [*cmd, *files], cwd = tmp_path, env = env, capture_output = True, text = True, timeout = 300
    )
    good = run("tests/test_a.py")
    assert good.returncode == 0 and "1 of 1 files passed" in good.stdout, good.stdout + good.stderr
    bad = run("--shard", "1/1")
    assert bad.returncode == 1 and "1 of 2 files passed" in bad.stdout, bad.stdout + bad.stderr
    assert "the reason" in bad.stdout


def _setup(ran, programs = ()):
    names = [*ran, *programs]
    record = {kind: [] for kind in plan.KINDS}
    record.update(ran = list(range(len(ran))), programs = list(range(len(ran), len(names))))
    return {"names": names, "files": {ALONE: record}}


def test_a_file_needs_what_it_ran_in_any_setup():
    skipped, ran = _setup(["a:f"], [plan.SKIPPED]), _setup(["a:g"], ["git"])
    plan.join([skipped, ran])
    for data in (skipped, ran):
        named = lambda kind: {data["names"][i] for i in data["files"][ALONE][kind]}
        assert named("ran") == {"a:f", "a:g"} and named("programs") == {"git"}
    alone = _setup(["a:f"], [plan.SKIPPED])
    plan.join([alone])
    assert alone["names"][alone["files"][ALONE]["programs"][0]] == plan.SKIPPED


def test_an_error_runs_the_full_suite(tmp_path, capsys):
    assert plan.main(["x", "plan", str(tmp_path), str(tmp_path / "none"), "not json"]) == 0
    assert "zoo_suite=true" in capsys.readouterr().out.splitlines()


@pytest.mark.skipif(sys.version_info < (3, 12), reason = "sys.monitoring")
def test_the_recorder_names_a_test_file_outside_the_recorded_checkout(tmp_path):
    repo, zoo, out = tmp_path / "repo", tmp_path / "zoo", tmp_path / "out"
    for folder, files in (
        (repo, {"unsloth/__init__.py": "", "unsloth/a.py": "def f(): pass\ndef g(): pass\n"}),
        (
            zoo,
            {
                "tests/test_a.py": "import unsloth\nfrom unsloth.a import f, g\ng()\ndef test_a(): f()\n",
                "tests/test_b.py": "def test_b(): pass\n",
                "tests/test_c.py": "import pytest\n@pytest.mark.parametrize('why', ['no native bfloat16', 'needs CUDA bf16'])\ndef test_c(why): pytest.skip(why)\n",
                "tests/test_d.py": "import pytest\ndef test_d(): pytest.skip('needs CUDA bf16')\n",
            },
        ),
    ):
        for name, text in files.items():
            (folder / name).parent.mkdir(parents = True, exist_ok = True)
            (folder / name).write_text(text)
    start = f"import ran_record; ran_record.start({str(out)!r}, {str(repo)!r}); import pytest; raise SystemExit(pytest.main(['-q', '-p', 'zoo_ran_record', '-p', 'no:cacheprovider', 'tests']))"
    paths = (repo, ROOT / "tests" / "_shared", ROOT / ".github" / "scripts")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "PYTEST_ADDOPTS": ""}
    env.pop("PYTEST_CURRENT_TEST", None)
    subprocess.run([sys.executable, "-c", start], cwd = zoo, env = env, check = True)
    sys.path.insert(0, str(ROOT / "tests" / "_shared"))
    import ran_record

    files = ran_record.pack(str(out), "main", "")["files"]
    assert files["tests/test_a.py"]["ran"] == ["unsloth/a.py:f", "unsloth/a.py:g"]
    marked = [name for name, record in files.items() if record["programs"]]
    assert marked == ["tests/test_c.py"] and files[marked[0]]["programs"] == [plan.SKIPPED]
    assert files["tests/test_b.py"]["ran"] == [] and files.get("-", {}).get("ran", []) == []
