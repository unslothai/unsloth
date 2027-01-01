# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import gzip
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / ".github" / "scripts"))
import backend_ci_plan as plan  # noqa: E402

DOCUMENT = yaml.safe_load(plan.WORKFLOW.read_text(encoding = "utf-8"))
JOB = DOCUMENT["jobs"]["pytest"]
SHARDS = [entry["shard"] for entry in JOB["strategy"]["matrix"]["include"]]
AFFECTED, RECORD = (DOCUMENT["jobs"][name] for name in ("affected-pytest", "record-pytest"))
STEPS = {step.get("name", str(step.get("uses"))): step for step in JOB["steps"]}


CONFTEST, HARNESS = plan.CONFTEST, "studio/backend/tests/_harness.py"
ONE, TWO, THREE = (f"studio/backend/tests/test_{name}.py" for name in ("one", "two", "three"))
MODULE, ROUTES = "studio/backend/core/module.py", "studio/backend/routes/things.py"
BASE = {
    MODULE: '''"""Doc."""
from os import path
from core.names import KIND
LIMIT = 4
TABLE = {}

def used(x):
    # a comment
    return helper(x) + LIMIT

def helper(x):
    return x

def register(name):
    TABLE[name] = 1

def lookup(name):
    return TABLE.get(name)

register("a")

class Engine:
    size = 1

    def start(self):
        return self.size

    def stop(self):
        return 0
''',
    "studio/backend/core/__init__.py": "",
    "studio/backend/core/names.py": "KIND = 1\n",
    "studio/backend/core/lonely.py": "def alone():\n    return 1\n",
    ROUTES: """from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()

class Body(BaseModel):
    text: str

@router.post("/things")
async def add(body: Body):
    return body.text
""",
    "studio/backend/main.py": "from core import module\nfrom routes import things\n",
    CONFTEST: "import pytest\nNAMES = ['test_one']\n",
    HARNESS: "def run():\n    return 1\n",
    "studio/backend/tests/data/table.json": "{}",
    ONE: "from core import module\n",
    TWO: "import _harness\n",
    THREE: "from routes import things\nEngine = None\n",
    "studio/backend/requirements/studio.txt": "",
    "studio/frontend/src/config/training.ts": "",
    "pyproject.toml": "",
}
RAN = {
    ONE: [f"{MODULE}:used", f"{MODULE}:helper"],
    TWO: [f"{MODULE}:Engine.start", f"{MODULE}:lookup"],
    THREE: [],
}


def _git(repo, *args):
    who = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
    return subprocess.run(
        ["git", "-C", str(repo), *who, *args], check = True, capture_output = True, text = True
    ).stdout


def _commit(repo, files):
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(text, encoding = "utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--no-verify", "--allow-empty", "-m", "x")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, BASE)
    patterns = plan.shared._trigger_paths("backend")
    monkeypatch.setattr(plan.shared, "REPO", root)
    monkeypatch.setattr(plan.shared, "_trigger_paths", lambda suite: patterns)
    monkeypatch.setattr(plan, "REPO", root)
    monkeypatch.setattr(plan, "BACKEND", root / "studio" / "backend")
    return root


def _record(repo, extra = None):
    kinds = (
        "ran",
        "called",
        "modules",
        "reads",
        "lists",
        "source",
        "imports",
        "programs",
        "errors",
    )
    empty = {kind: [] for kind in kinds}
    files = {
        name: {**empty, "ran": ran, "called": ran, "modules": [MODULE], "tests": 1, "done": 1, "failed": 0, "seconds": 60.0}
        for name, ran in RAN.items()
    }  # fmt: skip
    files[TWO]["modules"] = [MODULE, HARNESS]
    files[THREE]["modules"] = [MODULE, ROUTES]
    for name, fields in (extra or {}).items():
        files.setdefault(name, {**empty, "tests": 0, "done": 0, "failed": 0, "seconds": 0.0})
        files[name].update(fields)
    loads = {MODULE: [f"{MODULE}:register", f"{MODULE}:Engine"]}
    pack = {
        "leg": "main", "part": "", "collected": [n for n in files if files[n]["tests"]], "errors": 1, "files": files, "loads": loads, "imports": {},
    }  # fmt: skip
    folder = repo.parent / "ran"
    folder.mkdir(exist_ok = True)
    with gzip.open(folder / "a.json.gz", "wt", encoding = "utf-8") as f:
        json.dump(pack, f)
    out = repo.parent / "record.json.gz"
    assert plan.main(["merge", str(folder), str(out)]) == 0
    return out


def _plan(record, event = "pull_request"):
    return plan.plan(event, str(record), "HEAD^", "HEAD")


def _selected(repo, record):
    with gzip.open(record, "rt", encoding = "utf-8") as f:
        tests, stale = plan.affected_files(
            json.load(f), "HEAD^", "HEAD", plan.shared.Git(repo, plan.Layout())
        )
    return {f"studio/backend/{name}" for name in tests | stale}


def _change(
    repo,
    old,
    new,
    path = MODULE,
    extra = None,
):
    record = _record(repo, extra)
    text = (repo / path).read_text(encoding = "utf-8")
    assert old in text
    _commit(repo, {path: text.replace(old, new, 1)})
    return _selected(repo, record)


ALL = {ONE, TWO, THREE}


@pytest.mark.parametrize(
    "old, new, tests",
    [
        ("# a comment", "# another", set()),
        ("def helper(x):\n    return x", "def helper(x):\n    return x + 1", {ONE}),
        ("LIMIT = 4", "LIMIT = 5", {ONE}),
        ("def helper(x):\n    return x\n", "", {ONE}),
        ("return self.size", "return 2", {TWO}),
        ("size = 1", "size = 2", {TWO}),
        ("return 0", "return 1", set()),
        ("    def stop", "    def extra(self):\n        return 1\n\n    def stop", ALL),
        ('register("a")', 'register("b")', {TWO}),
        ("TABLE[name] = 1", "TABLE[name] = 2", {TWO}),
        ('register("a")', "path.exists.__dict__.clear()", ALL),
        ("from os import path", "import torch\nfrom os import path", ALL),
        ("from os import path", "from os import path, sep", ALL),
        ("TABLE = {}\n", "TABLE = {}\nassert 1 == 2\n", ALL),
        ("def helper(x):", "def helper(x: Nothing):", {ONE}),
        ("from os import path", "from core import lonely", ALL),
        ("class Engine:", "class Engine(dict):", {TWO}),
    ],
)  # fmt: skip
def test_a_change_takes_the_tests_that_it_can_affect(repo, old, new, tests):
    assert _change(repo, old, new) == tests


@pytest.mark.parametrize(
    "old, new",
    [("text: str", "text: int"), ("body: Body", "body: dict"), ('"/things"', '"/thing"')],
)
def test_a_route_that_answers_before_it_runs(repo, old, new):
    assert _change(repo, old, new, ROUTES) == {THREE}


def test_a_changed_constant_is_followed_into_other_files(repo):
    names = "studio/backend/core/names.py"
    text = BASE[MODULE].replace("LIMIT = 4", "LIMIT = KIND + 3")
    _commit(repo, {MODULE: text})
    assert _change(repo, "KIND = 1", "KIND = 2", names, {ONE: {"modules": [MODULE, names]}}) == {
        ONE
    }
    assert _change(repo, "KIND = 2", "KIND = 3", names) == set()


def test_a_name_imported_under_another_name_is_followed(repo):
    names = "studio/backend/core/names.py"
    text = BASE[MODULE].replace("import KIND", "import KIND as _KIND, tell as _tell")
    text = text.replace("LIMIT = 4", "LIMIT = _KIND + 3")
    _commit(repo, {MODULE: text, names: "KIND = 1\ndef tell():\n    return 1\n"})
    loads = {name: {"modules": [MODULE, names]} for name in ALL}
    assert _change(repo, "KIND = 1", "KIND = 2", names, loads) == {ONE}
    record = _record(repo, loads)
    _commit(repo, {MODULE: text.replace("return self.size", "return _tell()")})
    source = (repo / names).read_text(encoding = "utf-8")
    _commit(repo, {names: source.replace("return 1", "return 2")})
    assert _selected(repo, record) == {TWO}


def test_a_name_that_is_imported_as_the_users_own_name_is_followed(repo):
    names, other = "studio/backend/core/names.py", "studio/backend/core/other.py"
    text = BASE[MODULE].replace("import KIND", "import KIND as _KIND\nKIND = _KIND + 1")
    _commit(repo, {MODULE: text.replace("LIMIT = 4", "LIMIT = KIND"), other: "KIND = 1\n"})
    loads = {name: {"modules": [MODULE, names, other]} for name in ALL}
    assert _change(repo, "KIND = 1", "KIND = 2", names, loads) == {ONE}
    text = BASE[MODULE].replace(
        "import KIND", "import KIND as _A\nfrom core.other import KIND as _B"
    )
    text = text.replace("LIMIT = 4", "LIMIT = _A").replace("size = 1", "size = _B")
    _commit(repo, {MODULE: text})
    assert _change(repo, "KIND = 2", "KIND = 3", names, loads) == {ONE}
    assert _change(repo, "KIND = 1", "KIND = 2", other, loads) == {TWO}


def test_a_constant_and_an_attribute_of_one_name_are_both_followed(repo):
    names = "studio/backend/core/names.py"
    text = BASE[MODULE].replace("import KIND", "import limit")
    text = text.replace("def helper(x):\n    return x", "def helper(x):\n    return x + limit")
    _commit(repo, {MODULE: text, names: "limit = 1\nclass Box:\n    limit = 1\n"})
    record = _record(repo, {name: {"modules": [MODULE, names]} for name in ALL})
    _commit(repo, {names: "limit = 2\nclass Box:\n    limit = 2\n"})
    assert _selected(repo, record) == {ONE}


def test_a_function_that_two_modules_call_at_load(repo):
    names, other = "studio/backend/core/names.py", "studio/backend/core/other.py"
    text = BASE[MODULE].replace("import KIND", "import tell as _tell\nfrom core.other import MOST")
    text = text.replace("size = 1", "size = MOST")
    _commit(
        repo,
        {
            MODULE: text.replace("LIMIT = 4", "LIMIT = _tell()"),
            names: "def tell():\n    return 1\n",
            other: "from core.names import tell\nMOST = tell()\n",
        },
    )
    loads = {name: {"modules": [MODULE, names, other]} for name in ALL}
    record = _record(repo, loads)
    with gzip.open(record, "rt", encoding = "utf-8") as f:
        data = json.load(f)
    data["names"].append(f"{names}:tell")
    data["loads"][names] = [len(data["names"]) - 1]
    with gzip.open(record, "wt", encoding = "utf-8") as f:
        json.dump(data, f)
    _commit(repo, {names: "def tell():\n    return 2\n"})
    assert _selected(repo, record) == {ONE, TWO}


def test_a_constant_of_a_module_that_is_newer_than_the_record(repo):
    record, new = _record(repo), "studio/backend/core/new.py"
    text = BASE[MODULE].replace("LIMIT = 4", "from core.new import MOST\nLIMIT = MOST")
    _commit(repo, {MODULE: text, new: "MOST = 4\n"})
    _commit(repo, {new: "MOST = 5\n"})
    assert _selected(repo, record) == {ONE}
    newest = "studio/backend/core/newest.py"
    _commit(repo, {new: "from core.newest import MANY\nMOST = MANY\n", newest: "MANY = 5\n"})
    _commit(repo, {newest: "MANY = 6\n"})
    assert _selected(repo, record) == {ONE}
    lazy = "def helper(x):\n    from core.newest import MANY\n    return MANY"
    _commit(repo, {MODULE: BASE[MODULE].replace("def helper(x):\n    return x", lazy)})
    _commit(repo, {newest: "MANY = 7\n"})
    assert _selected(repo, record) == {ONE}


def test_an_import_from_a_package_already_used_is_followed(repo):
    _commit(
        repo, {MODULE: BASE[MODULE].replace("import KIND", "import KIND\nfrom core import names")}
    )
    more = "from core import names, lonely"
    with_lonely = {ONE: {"modules": [MODULE, "studio/backend/core/lonely.py"]}}
    assert _change(repo, "from core import names", more, extra = with_lonely) == {TWO, THREE}


def test_a_function_that_runs_while_its_module_loads_can_stop_it(repo):
    _commit(repo, {MODULE: BASE[MODULE] + "\nUNUSED = register('b')\n"})
    extra = {TWO: {"ran": [], "called": []}}
    assert _change(repo, "TABLE[name] = 1", "raise OSError", extra = extra) == ALL


def test_a_change_at_load_takes_the_three_fastest_test_files_that_load_it(repo):
    slow = {f"studio/backend/tests/test_slow{i}.py": f"# {i}\n" for i in range(4)}
    _commit(repo, slow)
    ran = {"modules": [MODULE], "tests": 1, "done": 1, "seconds": 90.0}
    assert (
        _change(repo, "TABLE = {}\n", "TABLE = {}\nassert 0\n", extra = dict.fromkeys(slow, ran))
        == ALL
    )


def test_a_common_word_is_followed_only_where_it_is_an_attribute(repo):
    names = "studio/backend/core/names.py"
    text = (
        BASE[MODULE]
        .replace("return x\n", "return x.kind\n")
        .replace("return TABLE.get(name)", "kind = 1\n    return kind")
    )
    _commit(repo, {MODULE: text, names: "KIND = 1\nclass Row:\n    kind = 1\n"})
    extra = {name: {"modules": [MODULE, names]} for name in (ONE, TWO)}
    assert _change(repo, "kind = 1", "kind = 2", names, extra) == {ONE}


def test_a_test_that_reads_or_lists_the_source(repo):
    record = _record(repo, {TWO: {"reads": [MODULE]}, THREE: {"lists": ["studio/backend/core"]}})
    text = BASE[MODULE].replace("# a comment", "# new")
    _commit(repo, {MODULE: text, "studio/backend/core/new.py": ""})
    assert _selected(repo, record) == {TWO, THREE}
    record = _record(repo, {ONE: {"source": [f"{MODULE}:Engine"]}})
    _commit(repo, {MODULE: text.replace("return 0", "return 1")})
    assert _selected(repo, record) == {ONE}


def test_a_test_that_starts_another_program_always_runs(repo):
    extra = {ONE: {"programs": ["node"]}, TWO: {"programs": ["nvidia-smi", "llama-server-old"]}}
    assert _change(repo, "# a comment", "# another", extra = extra) == {ONE}


def test_helpers_data_and_files_of_other_folders(repo):
    training = "studio/frontend/src/config/training.ts"
    extra = {
        ONE: {"reads": ["studio/backend/tests/data/table.json"]},
        THREE: {"reads": [training]},
    }
    assert _change(repo, "return 1", "return 2", HARNESS) == {TWO}
    record = _record(repo, extra)
    _commit(repo, {"studio/backend/tests/data/table.json": "[]"})
    assert _selected(repo, record) == {ONE}
    record = _record(repo, extra)
    _commit(repo, {training: "x", "studio/frontend/src/not_read.tsx": "x"})
    assert _selected(repo, record) == {THREE}


@pytest.mark.parametrize(
    "path",
    [
        CONFTEST,
        "pyproject.toml",
        "studio/backend/requirements/studio.txt",
        "studio/backend/assets/unknown.json",
        "studio/setup.sh",
        "unsloth/_new.py",
        ".github/workflows/studio-backend-ci.yml",
        ".github/scripts/backend_ci_plan.py",
        ".github/scripts/distributed_ci_plan.py",
    ],
)
def test_what_the_record_does_not_cover_runs_everything(repo, path, monkeypatch):
    monkeypatch.setattr(plan, "run_elsewhere", set)
    record = _record(repo)
    _commit(repo, {path: BASE.get(path, "") + "\n# new\n"})
    assert _plan(record) == {"all": "true", "jobs": "[]"}


def test_a_new_changed_or_red_test_file_runs(repo):
    red = _record(repo, {TWO: {"failed": 1}, THREE: {"errors": ["RuntimeError x"]}})
    _commit(repo, {ONE: "from core import module\nx = 1\n"})
    _commit(repo, {"studio/backend/tests/test_new.py": ""})
    with gzip.open(red, "rt", encoding = "utf-8") as f:
        tests, stale = plan.affected_files(
            json.load(f), "HEAD^", "HEAD", plan.shared.Git(repo, plan.Layout())
        )
    assert tests | stale == {f"tests/test_{name}.py" for name in ("one", "two", "three", "new")}


def test_code_merged_after_the_record_that_calls_the_changed_function(repo):
    record = _record(repo)
    text = BASE[MODULE].replace("return self.size", "return helper(self.size)")
    _commit(repo, {MODULE: text})
    _commit(
        repo, {MODULE: text.replace("def helper(x):\n    return x", "def helper(x):\n    return 2")}
    )
    assert _selected(repo, record) == {ONE, TWO}
    record = _record(repo)
    later = text.replace("def start(self):", "def start(self):\n        print(1)")
    _commit(repo, {MODULE: later})
    _commit(
        repo,
        {MODULE: later.replace("def helper(x):\n    return x", "def helper(x):\n    return 2")},
    )
    assert _selected(repo, record) == {ONE}
    record = _record(repo)
    _commit(repo, {CONFTEST: BASE[CONFTEST] + "def always():\n    module.Engine\n", MODULE: text})
    _commit(repo, {MODULE: text.replace("return 0", "return 1")})
    assert _selected(repo, record) == set()
    _commit(repo, {CONFTEST: BASE[CONFTEST] + "def always():\n    module.stop()\n", MODULE: text})
    _commit(repo, {MODULE: text.replace("return 0", "return 1")})
    with pytest.raises(plan.shared.Everything):
        _selected(repo, record)


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_other_events_run_everything_and_record_every_file_once(event):
    out = plan.plan(event, "none")
    jobs = json.loads(out["jobs"])
    assert out["all"] == "true"
    recorded = [name for job in jobs for name in job["tests"].split()]
    assert sorted(recorded) == sorted(
        {*plan.test_files(), *plan.hub_files()} - plan.run_elsewhere()
    )
    for job in jobs:
        assert job["shard"].startswith("record-")
        assert (job["conftest"] == "hub/tests/conftest.py") == ("hub/tests/" in job["tests"])


def test_a_record_that_is_old_or_missing_leaves_the_rule_by_folder(repo, monkeypatch):
    record = _record(repo)
    _commit(repo, {MODULE: BASE[MODULE].replace("return x", "return 2")})
    now = plan.time.time()
    monkeypatch.setattr(plan.time, "time", lambda: now + 86400 * (plan.shared.OLDEST_DAYS + 1))
    assert _plan(record) == _plan(repo / "none") == {"all": "true", "jobs": "[]"}
    monkeypatch.setattr(plan, "test_files", lambda: ["tests/test_one.py", "tests/test_two.py"])
    _commit(repo, {ONE: "unsloth/save.py", "unsloth/save.py": ""})
    _commit(repo, {"unsloth/save.py": "x"})
    (job,) = json.loads(_plan(record)["jobs"])
    assert job["tests"] == "tests/test_one.py"


def test_an_error_runs_everything(monkeypatch, capsys):
    def broken(*_):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(plan, "plan", broken)
    assert plan.main(["plan", "pull_request", "none"]) == 0
    assert capsys.readouterr().out == "all=true\njobs=[]\n"


def test_few_files_share_a_job_and_many_never_take_more_than_a_full_run():
    serial, hub, floor = plan.serial_files(), plan.hub_files(), plan.floor_files()
    names = [name for name in plan.test_files() if name not in plan.run_elsewhere()]
    (job,) = plan.pack({"tests/test_new.py"}, {})
    assert (job["tests"], job["serial"], job["hub"]) == ("tests/test_new.py", "", "")
    (job, last) = plan.pack({serial[0], hub[0], floor[0]}, dict.fromkeys(names, 1.0))
    assert (job["tests"], job["serial"], job["hub"]) == (floor[0], serial[0], "true")
    assert (last["scope"], last["python"]) == ("floor-spot-check", "3.11")
    jobs = plan.pack({*names}, dict.fromkeys(names, 60.0))
    assert len(jobs) == plan.MOST_JOBS + 1 == len(SHARDS)
    packed = [name for job in jobs[:-1] for name in f"{job['tests']} {job['serial']}".split()]
    assert sorted(packed) == sorted(names)


def _shell_words(run):
    return " ".join(run.replace("\\\n", " ").split())


@pytest.mark.parametrize(
    "changed, found",
    [
        (["studio/frontend/src/a.tsx", "studio/src-tauri/src/main.rs"], {"frontend"}),
        (["unsloth/save.py", "tests/test_a.py"], {"unsloth", "tests"}),
        (["unsloth/save.py", "unsloth/import_fixes.py"], None),
        (["studio/frontend/src/a.tsx", "studio/backend/main.py"], None),
        (["unsloth/save.py", "pyproject.toml"], None),
        (["unsloth/save.py", "tests/_shared/growth.py"], None),
        (["unsloth_cli/a.py"], None),
        (["studio/install_manifest.py"], None),
        ([".github/workflows/studio-backend-ci.yml"], None),
        ([], None),
    ],
)
def test_only_a_change_limited_to_the_areas_is_narrow(changed, found):
    assert plan.areas(changed) == found


def test_the_lists_name_files_that_exist():
    assert set(plan.UNNAMED) == set(plan.AREAS)
    listed = {f"studio/backend/{path}" for paths in plan.UNNAMED.values() for path in paths}
    gone = [
        path for path in sorted(listed | plan.LOADED_THROUGH_OTHERS) if not (REPO / path).is_file()
    ]
    assert not gone, f"renamed or deleted, update .github/scripts/backend_ci_plan.py: {gone}"


def test_unsloth_files_the_backend_names_by_path_run_every_shard(tmp_path, monkeypatch):
    found = plan.loaded_by_the_backend()
    by_path = {
        "unsloth/import_fixes.py",
        "unsloth/models/_large_file_maps.py",
        "unsloth/nccl_env.py",
        "unsloth/torch_native_fallback.py",
    }
    assert by_path <= found - plan.LOADED_THROUGH_OTHERS, "the scan is wrong"
    assert all(plan.areas([path]) is None for path in found)
    for name in (
        "unsloth/new.py",
        "unsloth/other.py",
        "backend/utils/new.py",
        "backend/tests/test_a.py",
    ):
        (tmp_path / name).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / name).touch()
    (tmp_path / "backend/utils/new.py").write_text(
        'find_spec("unsloth")\nos.path.join(root, "new.py")\n"gone.py"\n'
        'os.path.join(root, "models", "deep.py")\nroot / "unsloth" / "models" / "slash.py"'
    )
    (tmp_path / "backend/tests/test_a.py").write_text('find_spec("unsloth")\n"other.py"')
    monkeypatch.setattr(plan, "REPO", tmp_path)
    monkeypatch.setattr(plan, "BACKEND", tmp_path / "backend")
    assert plan.loaded_by_the_backend() - plan.LOADED_THROUGH_OTHERS == {
        "unsloth/new.py",
        "unsloth/gone.py",
        "unsloth/models/deep.py",
        "unsloth/models/slash.py",
    }
    assert plan.areas(["unsloth/new.py"]) is None and plan.areas(["unsloth/gone.py"]) is None
    assert plan.areas(["unsloth/other.py"]) == {"unsloth"}


def test_a_test_that_names_an_area_is_picked_up_by_itself(tmp_path, monkeypatch):
    tests = tmp_path / "tests"
    tests.mkdir()
    for name, text in {
        "test_a.py": 'ROOT / "studio" / "frontend" / "src"',
        "test_b.py": "from unsloth.models import loader",
        "test_c.py": 'PACKAGE = REPO / "unsloth"',
        "test_d.py": 'REPO / "tests" / "studio"',
        "test_e.py": 'model = "unsloth/Qwen3-0.6B"; the = "tests/_shared/growth.py"',
    }.items():
        (tests / name).write_text(text)
    monkeypatch.setattr(plan, "BACKEND", tmp_path)
    assert plan.readers({"frontend"}) == ["tests/test_a.py"]
    assert plan.readers({"unsloth"}) == ["tests/test_b.py", "tests/test_c.py"]
    assert plan.readers({"tests"}) == ["tests/test_d.py"]


def test_the_hub_tests_read_none_of_the_areas():
    known = {"test_model_services.py"}
    found = {
        path.name
        for path in (plan.BACKEND / "hub" / "tests").rglob("test_*.py")
        for pattern in plan.NAMES.values()
        if pattern.search(path.read_text(encoding = "utf-8"))
    }
    assert found <= known, "run the hub step in a narrow run too, or name the file here"


def test_the_planned_jobs_run_the_steps_of_the_shards():
    needs = "needs.backend-plan.outputs"
    jobs = DOCUMENT["jobs"]
    outputs = jobs["backend-plan"]["outputs"]
    assert outputs == {name: f"${{{{ steps.plan.outputs.{name} }}}}" for name in ("all", "jobs")}
    (checkout,) = [
        s for s in jobs["backend-plan"]["steps"] if "actions/checkout" in str(s.get("uses"))
    ]
    assert checkout["with"]["fetch-depth"] == 2, "the pull request's parents must be there"
    assert JOB["if"] == f"${{{{ !cancelled() && {needs}.all != 'false' }}}}", "an error runs all"
    assert f"{needs}.all == 'false'" in AFFECTED["if"]
    assert "github.event_name != 'pull_request'" in RECORD["if"]
    for job in (AFFECTED, RECORD):
        assert job["steps"] == JOB["steps"] and job["env"] == JOB["env"]
        assert job["needs"] == "backend-plan" and job["name"] == JOB["name"]
        assert job["strategy"]["matrix"]["include"] == f"${{{{ fromJSON({needs}.jobs || '[]') }}}}"
    install, wait = (step for name, step in STEPS.items() if "bubblewrap" in name)
    assert wait["wait"] == install["id"] and "if" not in wait


def test_the_record_step_loads_what_the_plan_measures():
    step = STEPS["Backend tests, each file in a process of its own"]
    assert "file_processes.py" in step["run"] and "${{ matrix.tests }}" in step["run"]
    assert "('studio/backend/',)" in STEPS["Record what each test file runs"]["run"]
    assert "record-" in JOB["env"]["PYTEST_ADDOPTS"]
    save = DOCUMENT["jobs"]["backend-record"]["steps"][-1]
    assert save["if"] == "github.ref == 'refs/heads/main'"


def test_the_affected_step_runs_the_commands_of_the_full_run():
    parallel = _shell_words(STEPS["Backend tests"]["run"])
    ignored = re.findall(r"--ignore=(\S+)", parallel)
    serial = _shell_words(STEPS["Backend tests that cannot share a worker"]["run"])
    files = plan.serial_files()
    cross = yaml.safe_load(
        plan.WORKFLOW.with_name("studio-cross-tests-ci.yml").read_text(encoding = "utf-8")
    )["jobs"]["studio-cross-tests"]["steps"]
    (cross,) = [
        s["run"] for s in cross if s.get("name") == "Backend tests that read unsloth or the CLI"
    ]
    elsewhere = {*re.findall(r"tests/\S+\.py", cross), "tests/test_studio_api.py"}
    assert files and plan.run_elsewhere() == elsewhere == set(ignored) - set(files)
    narrow = _shell_words(STEPS["Backend tests that this pull request can affect"]["run"])
    parallel = re.sub(r" --ignore=\S+", "", parallel).replace("${{ matrix.selection }}", "$TESTS")
    serial = serial.replace(" ".join(files), "$SERIAL")
    assert narrow == (
        f'if [ -n "$TESTS" ]; then {parallel} fi if [ -n "$SERIAL" ]; then {serial} fi'
    )


def test_an_area_starts_the_workflow_on_main_and_every_night():
    # A pull request starts it only for the files the shards read (tests/studio/test_ci_path_gates.py).
    assert {"studio/**", "unsloth/**", "tests/**"} <= set(DOCUMENT[True]["push"]["paths"])
    assert ".github/scripts/backend_ci_plan.py" in DOCUMENT[True]["pull_request"]["paths"]
    assert DOCUMENT[True]["schedule"] and "github.event_name" in DOCUMENT["concurrency"]["group"]
    checked = [
        name for name, step in STEPS.items() if "UNSLOTH_BACKEND_READS" in step.get("env", {})
    ]
    assert checked == ["Backend tests"]
    assert "'schedule'" in STEPS["Backend tests"]["env"]["UNSLOTH_BACKEND_READS"]


def test_the_nightly_check_names_a_test_that_is_not_on_the_list(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "backend_reads", REPO / "tests" / "_shared" / "backend_reads.py"
    )
    reads = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reads)
    recorder = reads.Recorder()
    listed = plan.readers({"unsloth"})[0]
    for name in ("tests/test_not_on_the_list.py", listed):
        recorder.current = name
        for path in (
            "unsloth/import_fixes.py",
            "unsloth/__pycache__/import_fixes.cpython-313.pyc",
            "unsloth/save.py",
            "tests/_shared/growth.py",
            "studio/backend/main.py",
        ):
            recorder.hook("open", (str(REPO / path), "r", 0))
        recorder.hook("open", (str(tmp_path / "unsloth" / "save.py"), "r", 0))
        recorder.hook("open", (3, "r", 0))
    assert recorder.missing("tests/test_not_on_the_list.py") == {
        "unsloth": str(REPO / "unsloth/save.py")
    }
    assert recorder.missing(listed) == {}
