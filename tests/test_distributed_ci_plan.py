# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""distributed_ci_plan.py must start every multi-rank test a change can affect, and everything when it cannot tell."""

import gzip
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
yaml = pytest.importorskip("yaml")


def _load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = _load(".github/scripts/distributed_ci_plan.py")
ran = _load("tests/_shared/ran_record.py")

BASE = {
    "unsloth/__init__.py": "from .a import setup\nsetup()\n",
    "unsloth/a.py": '''"""Doc."""
from os import path
LIMIT = 4
TABLE = {}
TABLE["x"] = 1

def setup():
    return 1

def used(x):
    # a comment
    return helper(x) + LIMIT

def helper(x):
    return x

def nobody(x):
    return x

class Model:
    size = 1

    def forward(self, x):
        def inner(y):
            return y
        return inner(x)

    def save(self):
        return 0
''',
    "unsloth/lazy.py": "import unsloth\nunsloth.patched = True\n\ndef go():\n    return 1\n",
    "unsloth/models/rl.py": "def patch():\n    return 1\n",
    "unsloth/models/rl_replacements.py": "def _copied(x):\n    return x\n",
    "tests/conftest.py": "from _shared import always\n",
    "tests/_shared/always.py": "x = 1\n",
    "tests/_worker.py": "from _deeper import y\n",
    "tests/_deeper.py": "y = 1\n",
    "tests/test_one_gloo.py": "import _worker\n",
    "tests/test_two_gloo.py": "def test_it(): pass\n",
    "tests/test_three_gloo.py": "Model = None\n",
    "pyproject.toml": "",
}
ONE, TWO, THREE = "tests/test_one_gloo.py", "tests/test_two_gloo.py", "tests/test_three_gloo.py"
RAN = {
    ONE: ["unsloth/a.py:used", "unsloth/a.py:helper"],
    TWO: [
        "unsloth/a.py:Model.forward",
        "unsloth/a.py:Model.forward.<locals>.inner",
        "unsloth/lazy.py:go",
    ],
    THREE: ["unsloth_compiled_cache/UnslothSFTTrainer.py:_copied"],
}


def _git(repo, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    who = ("-c", "user.name=t", "-c", "user.email=t@t")
    return subprocess.run(
        ["git", "-C", str(repo), *who, *args], check = True, capture_output = True, text = True, env = env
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
    _git(repo, "commit", "-q", "--allow-empty", "-m", "x")


def plan_paths(suite):
    text = (ROOT / plan.SUITES[suite][0]).read_text(encoding = "utf-8")
    return yaml.safe_load(text)[True]["pull_request"]["paths"]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, BASE)
    monkeypatch.setattr(plan, "REPO", tmp_path)
    paths = {suite: plan_paths(suite) for suite in plan.SUITES}
    monkeypatch.setattr(plan, "_trigger_paths", paths.get)
    return tmp_path


def _record(repo, extra = None):
    """The record of a full run at HEAD, through pack's format and merge()."""
    empty = {k: [] for k in ("ran", "modules", "reads", "lists", "source", "imports")}
    files = {
        name: {
            **empty,
            "ran": functions,
            "imports": ["import-1"],
            "tests": 1,
            "done": 1,
            "failed": 0,
            "seconds": 60.0,
        }
        for name, functions in RAN.items()
    }
    for name, fields in (extra or {}).items():
        files.setdefault(
            name, {**empty, "tests": 1, "done": 1, "failed": 0, "seconds": 1.0}
        ).update(fields)
    pack = {
        "leg": "main", "part": "", "collected": [n for n in files if n != "-"], "errors": 0, "files": files, "loads": {},
        "imports": {"import-1": ["unsloth/__init__.py:<module>", "unsloth/a.py:<module>", "unsloth/a.py:setup", "unsloth/models/rl.py:patch"]},
    }  # fmt: skip
    folder = repo.parent / f"{repo.name}_ran"
    folder.mkdir(exist_ok = True)
    with gzip.open(folder / "a.json.gz", "wt", encoding = "utf-8") as f:
        json.dump(pack, f)
    out = folder / "record.gz"
    plan.merge(str(folder), str(out))
    with gzip.open(out, "rt", encoding = "utf-8") as f:
        return out, json.load(f)


def _select(
    repo,
    data,
    base = "HEAD^",
    head = "HEAD",
):
    words = {
        n: set(plan.re.findall(r"\w+", (repo / n).read_text(encoding = "utf-8")))
        for n in data["files"]
        if n != "-"
    }
    return plan.select(plan.Git(repo), base, head, plan.Record(data, words))


def _change(
    repo,
    old,
    new,
    path = "unsloth/a.py",
    extra = None,
):
    _, data = _record(repo, extra)
    text = (repo / path).read_text(encoding = "utf-8")
    assert old in text
    _commit(repo, {path: text.replace(old, new)})
    return _select(repo, data)


@pytest.mark.parametrize(
    "old, new, tests",
    [
        ("# a comment", "# another", set()),
        ("def helper(x):\n    return x", "def helper(x):\n    return x + 1", {ONE}),
        ("def nobody(x):\n    return x", "def nobody(x):\n    return x + 1", set()),
        ("return y", "return y + 1", {TWO}),
        ("return inner(x)", "return inner(x) + 1", {TWO}),
        # A constant: the functions that read it.
        ("LIMIT = 4", "LIMIT = 5", {ONE}),
        # A class attribute and a new method: every test that runs the class or names it.
        ("size = 1", "size = 2", {TWO, THREE}),
        ("    def save", "    def extra(self):\n        return 1\n\n    def save", {TWO, THREE}),
        # What `import unsloth` runs, and a statement that can do anything.
        ("def setup():\n    return 1", "def setup():\n    return 2", {ONE, TWO, THREE}),
        ("def setup", "print(1)\n\ndef setup", {ONE, TWO, THREE}),
        # A new import and a new function change nothing until something uses them.
        ("from os import path", "from os import path, sep", set()),
        ("def nobody", "def fresh(x):\n    return x\n\ndef nobody", set()),
        (
            "def nobody(x)",
            "def nobody(x: dict[str, int], y = 4, *, z = None) -> list[int]",
            set(),
        ),
        # What cannot fail or act.
        *(
            ("def nobody", f"{new}\n\ndef nobody", set())
            for new in (
                "NEW = {'a': (1, 2 ** 20), 'b': [-1.5]}",
                "NEW, OTHER = 1, 2",
                "import re\nWORD = re.compile(r'\\w+', re.M | re.S)",
                "import os\nON = os.environ.get('ON', '1').strip().lower() not in ('0', 'no')",
            )
        ),
    ],
)
def test_a_change_starts_the_tests_that_run_it(repo, old, new, tests):
    assert _change(repo, old, new) == tests


def test_a_removed_function_starts_what_ran_or_used_it(repo):
    assert _change(repo, "def helper(x):\n    return x\n", "") == {ONE}


def test_a_statement_of_a_lazily_loaded_module(repo):
    assert _change(repo, "patched = True", "patched = False", "unsloth/lazy.py") == {TWO}


def test_a_function_copied_into_the_generated_trainers(repo):
    assert _change(repo, "return x", "return -x", "unsloth/models/rl_replacements.py") == {THREE}
    assert _change(repo, "return 1", "return 2", "unsloth/models/rl.py") == {THREE}


def test_code_that_ran_before_the_first_test_counts_for_all(repo):
    extra = {"-": {"ran": ["unsloth/a.py:nobody"]}}
    assert _change(
        repo, "def nobody(x):\n    return x", "def nobody(x):\n    return 2", extra = extra
    ) == {ONE, TWO, THREE}


def test_a_test_that_reads_or_lists_the_source(repo):
    extra = {TWO: {"reads": ["unsloth/a.py"]}, THREE: {"lists": ["unsloth"]}}
    _, data = _record(repo, extra)
    _commit(
        repo,
        {
            "unsloth/a.py": BASE["unsloth/a.py"].replace("# a comment", "# new"),
            "unsloth/new.py": "",
        },
    )
    assert _select(repo, data) == {TWO, THREE}


def test_a_helper_starts_the_tests_that_load_it(repo):
    assert _change(repo, "y = 1", "y = 2", "tests/_deeper.py") == {ONE}


@pytest.mark.parametrize(
    "path", ["pyproject.toml", "tests/conftest.py", "tests/_shared/always.py", "unsloth/data.json"]
)
def test_what_every_test_depends_on_starts_everything(repo, path):
    _, data = _record(repo)
    _commit(repo, {path: "z = 2\n"})
    with pytest.raises(plan.Everything):
        _select(repo, data)


def test_a_function_merged_after_the_record_leads_to_its_tests(repo):
    _, data = _record(repo)
    # Merged since: Model.forward now calls nobody(), which the record has no test for.
    _commit(
        repo,
        {
            "unsloth/a.py": BASE["unsloth/a.py"].replace(
                "return inner(x)", "return nobody(inner(x))"
            )
        },
    )
    text = (repo / "unsloth/a.py").read_text(encoding = "utf-8")
    _commit(
        repo,
        {
            "unsloth/a.py": text.replace(
                "def nobody(x):\n    return x", "def nobody(x):\n    return 2"
            )
        },
    )
    assert _select(repo, data) == {TWO}


K, USER = "unsloth/k.py", "unsloth/user.py"
TAKES_LIMIT = "from .p import LIMIT_K\ndef g():\n    return LIMIT_K\n"
G = {ONE: {"ran": [f"{USER}:g"]}}
A = BASE["unsloth/a.py"]


@pytest.mark.parametrize(
    "files, changed, new",
    [
        (
            {K: "LIMIT_K = 1\n", USER: TAKES_LIMIT.replace(".p", ".k")},
            K,
            "LIMIT_K = 2\n",
        ),
        *(
            (
                {
                    "unsloth/p/__init__.py": f"from .k import {what}\n",
                    "unsloth/p/k.py": "LIMIT_K = 1\n",
                    USER: TAKES_LIMIT,
                },
                "unsloth/p/k.py",
                "LIMIT_K = 2\n",
            )
            for what in ("LIMIT_K", "*")
        ),
        (
            {
                K: "LIMIT_K = 1\n",
                USER: "try:\n    from .k import LIMIT_K\nexcept ImportError:\n    from trl import LIMIT_K\n"
                "def g():\n    return LIMIT_K\n",
            },
            K,
            "LIMIT_K = 2\n",
        ),
    ],
    ids = ["import", "re-export", "star import", "try and except"],
)
def test_a_constant_of_another_module(repo, files, changed, new):
    _commit(repo, files)
    assert ONE in _change(repo, files[changed], new, changed, G)


@pytest.mark.parametrize(
    "extra, old, new",
    [
        ("", "from os import path", "from os import path\nfrom . import lazy"),
        ("", "from os import path", "from os import path\nfrom trl import Gone"),
        ("", "LIMIT = 4", "LIMIT = 4\n_DONE = setup()"),
        ("", "def nobody", "@register('x')\ndef fresh(x):\n    return x\n\ndef nobody"),
        ("", "    size = 1", "    size = setup()"),
        ("", "from os import path", "from os import path, definitely_missing"),
        ("", "LIMIT = 4", "LIMIT = 1 / 0"),
        ("", "LIMIT = 4", "LIMIT = TABLE['none']"),
        ("", "LIMIT = 4", "LIMIT = {[]: 1}"),
        ("", "LIMIT = 4", "LIMIT, OTHER = 4, 5, 6"),
        ("", "LIMIT = 4", "LIMIT = 4\nimport re\nWORD = re.compile('(')"),
        ("@dataclass\nclass D:\n    a: int\n", "    a: int", "    b: int = 1\n    a: int"),
        ("def late():\n    return 1\nlate()\n", "def late():\n    return 1\nlate()", "late()\ndef late():\n    return 1"),
        ("", "LIMIT = 4", "LIMIT = LATER\nLATER = 4"),
        ("", "def nobody(x)", "def nobody(x = missing)"),
        ("import functools\n@functools.lru_cache(maxsize = 4)\ndef c(): pass\n", "= 4)\ndef c", "= int('invalid'))\ndef c"),
        ("import weakref\nUNUSED = weakref.WeakKeyDictionary()\n", "Dictionary()", "Dictionary({1: 2})"),
        ("", "LIMIT = 4", "LIMIT = 4\nLOCK = threading.Lock()"),
        ("", "def nobody(x)", "def nobody(x = int('invalid'))"),
        ("", "def save(self)", "def save(self, x = setup())"),
        ("", "class Model:", "class Unused(int('invalid')):\n    pass\n\nclass Model:"),
        ("", "def nobody(x)", "def nobody(x: trl.Gone)"),
        ("try:\n    import q\nexcept ImportError:\n    q = 1\n", "except ImportError", "except KeyError"),
        ("if path:\n    Q = 9\nelse:\n    pass\n", "    Q = 9\nelse:\n    pass", "    pass\nelse:\n    Q = 9"),
        ("setup()\nprint(1)\n", "setup()\nprint(1)", "print(1)\nsetup()"),
    ],
    ids = ["module", "library", "call", "decorator", "class body", "missing name", "division", "subscript", "unhashable", "unpacking", "pattern", "dataclass", "definition", "too early", "undefined default", "decorator argument", "call argument", "no import", "default", "method default", "base", "annotation", "except", "else", "order"],
)  # fmt: skip
def test_what_can_fail_or_act_where_the_module_loads(repo, extra, old, new):
    _commit(repo, {"unsloth/a.py": A + extra})
    assert _change(repo, old, new) == {ONE, TWO, THREE}


@pytest.mark.parametrize(
    "gone, by",
    [
        ("def nobody(x):\n    return x\n", "from .a import nobody"),
        ("def nobody(x):\n    return x\n", "from .star import nobody"),
        ('TABLE = {}\nTABLE["x"] = 1\n', "from .a import TABLE as T"),
        ("def nobody(x):\n    return x\n", "from . import a\nUSED = a.nobody"),
        ("def nobody(x):\n    return x\n", "from . import a\ndef f(x = a.nobody): pass"),
        (None, "from . import a"),
    ],
    ids = ["function", "through a star import", "constant", "attribute", "default", "module"],
)
def test_a_name_that_is_gone_where_a_module_loads(repo, gone, by):
    start = BASE["unsloth/__init__.py"] if gone else ""
    _commit(
        repo, {"unsloth/__init__.py": f"{start}{by}\n", "unsloth/star.py": "from .a import *\n"}
    )
    _, data = _record(repo)
    _commit(repo, {"unsloth/a.py": A.replace(gone, "") if gone else None})
    assert _select(repo, data) == {ONE, TWO, THREE}


@pytest.mark.parametrize(
    "name, tests", [("definitely_missing", {ONE, TWO, THREE}), ("nobody", {ONE, TWO, THREE})]
)
def test_another_name_from_a_module_already_imported(repo, name, tests):
    path = "unsloth/__init__.py"
    assert _change(repo, "import setup", f"import setup, {name}", path) == tests


def test_functions_change_places(repo):
    first, second = "def first(): return 1\n", "def second(x = first): return x\n"
    _commit(repo, {"unsloth/a.py": A + first + second})
    assert _change(repo, first + second, second + first) == {ONE, TWO, THREE}


def test_an_annotation_of_a_nested_function(repo):
    old = "def used(x):\n    # a comment"
    nested = "\n    def uncalled(y) -> int:\n        return y"
    _commit(repo, {"unsloth/a.py": A.replace(old, old + nested)})
    assert _change(repo, "-> int", "-> int('invalid')") == {ONE}


def test_an_import_that_is_gone_but_named_in_an_annotation(repo):
    _commit(
        repo, {"unsloth/a.py": "import torch\n" + A.replace("nobody(x)", "nobody(x: torch.Tensor)")}
    )
    assert _change(repo, "import torch\n", "") == {ONE, TWO, THREE}


def test_a_new_function_that_takes_the_place_of_an_import(repo):
    text = "from .o import other\n\ndef used(x):\n    return other(x)\n"
    _commit(repo, {"unsloth/a.py": text, "unsloth/o.py": "def other(x):\n    return x\n"})
    assert _change(repo, text, text + "\ndef other(x):\n    return 0\n") == {ONE}


@pytest.mark.parametrize("name", ["*", "Model", "Model.save"])
def test_a_test_that_reads_the_source_of_a_function_or_what_it_is_in(repo, name):
    extra = {ONE: {"source": [f"unsloth/a.py:{name}"]}}
    assert ONE in _change(repo, "return 0", "return 5", extra = extra)


def test_a_helper_of_another_test_file(repo):
    _commit(repo, {"tests/test_plain.py": "from _worker import z\n", TWO: "import test_plain\n"})
    assert _change(repo, "y = 1", "y = 2", "tests/_deeper.py") == {ONE, TWO}


def test_a_function_merged_after_the_record_that_calls_through_an_older_one(repo):
    text = A.replace("def nobody(x):\n    return x", "def nobody(x):\n    return deep(x)")
    text += "\ndef deep(x):\n    return x\n"
    _commit(repo, {"unsloth/a.py": text})
    _, data = _record(repo)
    text = text.replace("return inner(x)", "return nobody(inner(x))")
    _commit(repo, {"unsloth/a.py": text})
    _commit(
        repo,
        {"unsloth/a.py": text.replace("def deep(x):\n    return x", "def deep(x):\n    return 2")},
    )
    assert _select(repo, data) == {TWO}


DEEP = """class Runner:
    def prepare(self, on):
        return on and deep()

def middle():
    return Runner().prepare(True)

def outer():
    return middle()

def run_outer():
    return middle()

def deep():
    return 1
"""


@pytest.mark.parametrize(
    "before, after, other, tests",
    [
        ("m", "m.prepare(True)", "", {ONE, TWO}),
        ("m", "Runner().prepare(True)", "", {ONE, TWO}),
        ("m", "outer()", "", {ONE, TWO}),
        ("m and outer()", "outer()", "", {ONE, TWO}),
        ("Runner().prepare(False)", "Runner().prepare(True)", "", {ONE, TWO}),
        ("m", "m.run_outer()", "", {ONE, TWO}),
        ("m", "m.run_outer()", "def run_outer():\n    return 0\n", {ONE}),
        ("m", "m.outer()", "", {ONE}),
    ],
    ids = [
        "a method of an object it is given",
        "a method",
        "through older functions",
        "a condition is gone",
        "another argument",
        "a name one file defines",
        "a name several files define",
        "a name of one word",
    ],
)
def test_a_function_merged_after_the_record_that_calls_what_leads_to_the_change(
    repo, before, after, other, tests
):
    imports = "" if "m." in after else "from .deep import Runner, outer\n"
    start = imports + "\ndef start(m):\n    return "
    files = {"unsloth/deep.py": DEEP, "unsloth/other.py": other}
    _commit(repo, {**files, "unsloth/start.py": start + before})
    ran = {
        ONE: {"ran": ["unsloth/deep.py:Runner.prepare", "unsloth/deep.py:deep"]},
        TWO: {"ran": ["unsloth/start.py:start", "unsloth/deep.py:Runner.prepare"]},
    }
    _, data = _record(repo, ran)
    _commit(repo, {"unsloth/start.py": start + after})
    _commit(repo, {"unsloth/deep.py": DEEP.replace("return 1", "return 2")})
    assert _select(repo, data) == tests


def test_a_new_file_starts_the_tests_that_read_the_whole_tree(repo):
    many = [f"unsloth/f{i}.py" for i in range(plan.SCANS_FROM_FILES)]
    _, data = _record(repo, {TWO: {"reads": many}, THREE: {"reads": many[:3]}})
    _commit(repo, {"unsloth/new.py": ""})
    assert _select(repo, data) == {TWO}


def test_a_new_folder_starts_the_tests_that_list_the_one_above(repo):
    _, data = _record(repo, {TWO: {"lists": ["unsloth"]}, THREE: {"lists": ["unsloth/models"]}})
    _commit(repo, {"unsloth/fresh/deep/new.py": ""})
    assert _select(repo, data) == {TWO}
    _commit(repo, {"unsloth/models/other.py": ""})
    assert _select(repo, data) == {THREE}


def test_a_helper_no_test_names_starts_the_tests_that_loaded_it(repo):
    path = "tests/_deeper.py"
    assert _change(repo, "y = 1", "y = 2", path, {TWO: {"modules": [path]}}) == {ONE, TWO}


def test_a_test_that_runs_another_program_on_the_checkout_always_runs(repo):
    assert _change(repo, "# a comment", "# b", extra = {TWO: {"programs": ["git"]}}) == {TWO}


# Files and jobs


@pytest.fixture
def workflow(repo, monkeypatch):
    entry = lambda *files, **more: {"files": list(files), "selection": "", **more}
    legs = {"main": [entry(ONE, TWO, THREE)] * 30, "floor": [entry(ONE)] * 3}
    monkeypatch.setattr(plan, "shards", lambda suite: legs)
    return repo


def _plan(
    repo,
    record,
    event = "pull_request",
):
    out = plan.plan(event, str(record), "distributed", "HEAD^", "HEAD")
    return (
        out["all"],
        [j["selection"] for j in json.loads(out["jobs"])],
        [j["selection"] for j in json.loads(out["floor"])],
    )


def test_only_a_pull_request_with_a_fresh_record_is_narrowed(workflow):
    record, data = _record(workflow)
    _commit(workflow, {"unsloth/a.py": BASE["unsloth/a.py"].replace("LIMIT = 4", "LIMIT = 5")})
    # The floor pins have no record here, so their file runs too.
    assert _plan(workflow, record) == ("false", [ONE], [ONE])
    assert _plan(workflow, record, "push")[0] == "true"
    assert _plan(workflow, workflow / "none")[0] == "true"
    for change in ({"time": time.time() - 9 * 86400}, {"format": 0}):
        with gzip.open(record, "wt", encoding = "utf-8") as f:
            json.dump({**data, **change}, f)
        assert _plan(workflow, record)[0] == "true"


@pytest.mark.parametrize("red", [{"failed": 1}, {"done": 0}])
def test_a_red_or_unfinished_test_file_always_runs(workflow, red):
    record, _ = _record(workflow, {TWO: red})
    _commit(workflow, {"unsloth/a.py": BASE["unsloth/a.py"].replace("# a comment", "")})
    assert _plan(workflow, record)[1] == [TWO]


def test_a_test_file_changed_since_the_record_runs(workflow):
    record, _ = _record(workflow)
    _commit(workflow, {"tests/_deeper.py": "y = 3\n"})
    _commit(workflow, {"unsloth/a.py": BASE["unsloth/a.py"].replace("# a comment", "")})
    assert _plan(workflow, record)[1] == [ONE]


def test_a_conftest_merged_after_the_record_runs_everything(workflow):
    record, _ = _record(workflow)
    _commit(workflow, {"tests/conftest.py": "from _shared import always\nz = 1\n"})
    _commit(workflow, {"unsloth/a.py": A.replace("# a comment", "")})
    assert _plan(workflow, record)[0] == "true"


def test_a_file_recorded_with_recorder_errors_always_runs(workflow):
    record, _ = _record(workflow)
    folder = record.parent
    with gzip.open(folder / "a.json.gz", "rt", encoding = "utf-8") as f:
        pack = json.load(f)
    with gzip.open(folder / "a.json.gz", "wt", encoding = "utf-8") as f:
        json.dump({**pack, "errors": 1}, f)
    record.unlink()
    plan.merge(str(folder), str(record))
    _commit(workflow, {"unsloth/a.py": A.replace("# a comment", "")})
    assert _plan(workflow, record)[0] == "true"


def test_an_error_runs_everything(monkeypatch, capsys):
    monkeypatch.setattr(plan, "plan", lambda *a: 1 / 0)
    assert plan.main(["x", "plan", "pull_request", "none"]) == 0
    assert "all=true" in capsys.readouterr().out


def test_a_missing_part_of_a_split_shard_is_not_a_whole_record(repo):
    folder = repo.parent / f"{repo.name}_parts"
    folder.mkdir()
    r = {
        "ran": [],
        "modules": [],
        "reads": [],
        "lists": [],
        "source": [],
        "imports": [],
        "tests": 1,
        "done": 1,
        "failed": 0,
        "seconds": 1,
    }
    for part, files in (("1/2", [ONE, TWO]), ("2/2", [ONE])):
        pack = {
            "leg": "main",
            "part": part,
            "collected": files,
            "errors": 0,
            "files": {f: r for f in files},
            "loads": {},
            "imports": {},
        }
        with gzip.open(folder / f"{part[0]}.json.gz", "wt", encoding = "utf-8") as f:
            json.dump(pack, f)
    plan.merge(str(folder), str(folder / "out"))
    with gzip.open(folder / "out", "rt", encoding = "utf-8") as f:
        assert set(json.load(f)["files"]) == {ONE}


def test_jobs_hold_every_file_once_with_the_settings_of_its_shard():
    entries = [
        {"files": [f"tests/a{i}.py" for i in range(40)]},
        {"files": ["tests/spawned.py"], "rank_zygote": "0"},
        {"files": ["tests/wide.py"], "workers": 2},
    ]
    names = {f for e in entries for f in e["files"]}
    jobs = plan.pack(names, entries, dict.fromkeys(names, 100))
    of = {}
    for job in jobs:
        of.setdefault((job["workers"], job["rank_zygote"], job["selection"]), []).append(
            job["split"]
        )
    assert sorted(f for _, _, files in of for f in files.split()) == sorted(names)
    assert {k[:2] for k in of} == {(4, "1"), (4, "0"), (2, "1")}
    assert all(
        sorted(v) == ([""] if len(v) == 1 else [f"{k + 1}/{len(v)}" for k in range(len(v))])
        for v in of.values()
    )
    # A few short files share one job, with spawned ranks and two workers.
    (job,) = plan.pack(
        {"tests/a1.py", "tests/spawned.py", "tests/wide.py"}, entries, dict.fromkeys(names, 20)
    )
    assert (job["workers"], job["rank_zygote"], job["split"]) == (2, "0", "")


def test_the_workflow_runs_everything_unless_the_plan_says_otherwise():
    jobs = yaml.safe_load((ROOT / plan.SUITES["distributed"][0]).read_text(encoding = "utf-8"))[
        "jobs"
    ]
    for full, some, output in (
        ("distributed-cpu-tests", "affected-cpu-tests", "jobs"),
        ("cp-floor-pins", "affected-cp-floor-pins", "floor"),
    ):
        assert jobs[full]["if"] == "${{ !cancelled() && needs.plan.outputs.all != 'false' }}"
        assert (
            f"needs.plan.outputs.all == 'false' && needs.plan.outputs.{output} != '[]'"
            in jobs[some]["if"]
        )
        assert jobs[some]["steps"] == jobs[full]["steps"] and jobs[some]["env"] == jobs[full]["env"]
    assert set(jobs["record"]["needs"]) == {"distributed-cpu-tests", "cp-floor-pins"}
    core = yaml.safe_load((ROOT / plan.SUITES["core"][0]).read_text(encoding = "utf-8"))["jobs"]
    assert core["core-repo-tests"]["if"] == jobs["distributed-cpu-tests"]["if"].replace(
        "needs.plan", "needs.core-plan"
    )
    for some in ("affected-core-repo-tests", "record-core-repo-tests"):
        assert core[some]["steps"] == core["core-repo-tests"]["steps"]
    run = {s.get("name"): s for s in core["core-repo-tests"]["steps"]}
    full, single = (
        run[f"Repo tests (CPU, {x})"]
        for x in ("auto-discovered", "each file in a process of its own")
    )
    assert (
        full["env"] == single["env"]
        and full["if"] == "${{ !matrix.files }}"
        and single["if"] == "matrix.files"
    )
    for option in ("--timeout=330", "-m 'not server and not e2e'", "faulthandler_timeout=300"):
        assert option in full["run"] and option in single["run"]
    legs = plan.shards()
    assert (
        len({f for e in legs["main"] for f in e["files"]}) > 300
        and len(legs["floor"][0]["files"]) > 50
    )


def test_the_core_shards_and_their_deselected_tests():
    legs = plan.shards("core")["main"]
    files = [f for e in legs for f in e["files"]]
    assert len(files) == len(set(files)) > 1500 and "tests/test_distributed_ci_plan.py" in files
    left_out = "tests/test_model_registry.py::test_model_registration"
    (entry,) = [e for e in legs if "tests/test_model_registry.py" in e["files"]]
    assert left_out in entry["deselect"]
    (job,) = plan.pack_files({"tests/test_model_registry.py"}, legs, {}, 15)
    assert job["files"] == "tests/test_model_registry.py"
    assert job["deselect"].startswith("--deselect ") and left_out in job["deselect"]


def test_core_jobs_hold_whole_files_the_longest_first():
    seconds = {f"tests/a{i}.py": float(i * 10) for i in range(1, 41)}
    jobs = plan.pack_files({*seconds, "tests/new.py"}, [{}], seconds, 5)
    parts = [job["files"].split() for job in jobs]
    assert len(jobs) == 7 and sorted(sum(parts, [])) == sorted({*seconds, "tests/new.py"})
    length = [sum(seconds.get(f, 40) for f in part) for part in parts]
    assert max(length) - min(length) <= 60
    for part in parts:
        assert [seconds.get(f, 40) for f in part] == sorted(
            (seconds.get(f, 40) for f in part), reverse = True
        )
    assert plan.pack_files(set(), [{}], seconds, 5) == []
    assert len(plan.pack_files({*seconds}, [{}], seconds, 5, most = 3)) == 3


def test_the_nightly_records_every_core_file(tmp_path):
    out = plan.plan("schedule", str(tmp_path / "none"), "core")
    files = [f for job in json.loads(out["jobs"]) for f in job["files"].split()]
    assert out["all"] == "true" and len(files) == len(set(files)) > 1500
    assert all(job["shard"].startswith("record-") for job in json.loads(out["jobs"]))
    assert plan.plan("schedule", str(tmp_path / "none")) == {
        "all": "true",
        "jobs": "[]",
        "floor": "[]",
    }


def test_a_core_change_outside_unsloth_and_tests_runs_everything(repo):
    _, data = _record(repo)
    git = plan.Git(repo)
    record = plan.Record(data, {})
    paths = {
        "scripts/x.py": True,
        "install.sh": True,
        "studio/frontend/a.ts": False,
        "tests/studio/test_x.py": False,
    }
    for path, everything in paths.items():
        _commit(repo, {path: str(time.time())})
        if everything:
            with pytest.raises(plan.Everything):
                plan.select(git, "HEAD^", "HEAD", record, "core")
        else:
            assert plan.select(git, "HEAD^", "HEAD", record, "core") == set()
        git._trees.clear()


# The recorder


@pytest.mark.skipif(sys.version_info < (3, 12), reason = "sys.monitoring")
def test_the_recorder_sees_children_with_any_environment(tmp_path):
    root, out, site = tmp_path / "repo", tmp_path / "raw", tmp_path / "site"
    for folder in (root / "unsloth", root / "tests", site):
        folder.mkdir(parents = True)
    (root / "unsloth/__init__.py").write_text(
        "def at_import(): pass\nat_import()\n", encoding = "utf-8"
    )
    (root / "unsloth/m.py").write_text(
        "".join(f"def {name}(): pass\n" for name in ("one", "two", "three", "four", "five"))
        + "def inlined(x): return x + 1\ndef compiled(x): return inlined(x)\n",
        encoding = "utf-8",
    )
    (site / "sitecustomize.py").write_text(
        f"import sys; sys.path.insert(0, {str(ROOT / 'tests/_shared')!r})\n"
        # A run that records already has a recorder in every process: this one takes its place.
        "if sys.modules.pop('ran_record', None):\n    sys.monitoring.free_tool_id(3)\n"
        f"import ran_record; ran_record.start({str(out)!r}, {str(root)!r})\n",
        encoding = "utf-8",
    )
    (root / "tests/test_a.py").write_text(
        "import os, subprocess, sys\nfrom unsloth import m\n"
        "def test_child():\n    env = {k: os.environ[k] for k in ('PATH', 'PYTHONPATH')}\n"
        "    subprocess.run([sys.executable, '-c', 'from unsloth import m; m.two()'], env = env, check = True)\n"
        "def test_by_path():\n    import importlib.util as u\n"
        "    path = os.path.join(os.path.dirname(__file__), '..', 'unsloth', 'm.py')\n"
        "    spec = u.spec_from_file_location('by_path', path); mod = u.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod); mod.five()\n"
        "def test_pytest():\n    import pytest\n"
        "    subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'ran_record', '-p', 'no:cacheprovider', 'tests/inner.py'], check = True)\n"
        "def test_fork():\n    pid = os.fork()\n    if pid == 0:\n        m.three(); os._exit(0)\n    os.waitpid(pid, 0)\n",
        encoding = "utf-8",
    )
    (root / "tests/test_b.py").write_text(
        "from unsloth import m\ndef test_b():\n    m.one(); open(m.__file__).read()\n    run = __import__('subprocess').run; run(['true']); run(['uname'])\n    run(['cc', '--version']); run(['gcc', '-fsyntax-only', 'unsloth/m.py'])\n",
        encoding = "utf-8",
    )
    (root / "tests/test_d.py").write_text(
        "import torch\nfrom unsloth import m\n"
        "def test_d(): torch.compile(m.compiled, backend = 'eager')(torch.ones(1))\n",
        encoding = "utf-8",
    )
    (root / "tests/inner.py").write_text(
        "from unsloth import m\ndef test_i(): m.four()\n", encoding = "utf-8"
    )
    (root / "tests/test_c.py").write_text(
        "import pytest\npytest.skip('no', allow_module_level = True)\n", encoding = "utf-8"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "COV", "UNSLOTH"))}
    env["PYTHONPATH"] = os.pathsep.join([str(site), str(root)])
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "ran_record",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:xdist",
        "tests",
    ]
    run = subprocess.run(cmd, cwd = root, env = env, capture_output = True, text = True, timeout = 300)
    assert run.returncode == 0, run.stdout + run.stderr
    packed = ran.pack(str(out), "main", "")
    files = packed["files"]
    assert packed["errors"] == 0 and packed["collected"] == [
        "tests/test_a.py",
        "tests/test_b.py",
        "tests/test_c.py",
        "tests/test_d.py",
    ]
    assert files["tests/test_d.py"]["ran"] == ["unsloth/m.py:compiled", "unsloth/m.py:inlined"]
    assert files["tests/test_a.py"]["ran"] == [
        "unsloth/m.py:five",
        "unsloth/m.py:four",
        "unsloth/m.py:three",
        "unsloth/m.py:two",
    ]
    assert files["tests/test_b.py"]["ran"] == ["unsloth/m.py:one"]
    # A pytest plugin may read the test file itself too.
    assert set(files["tests/test_b.py"]["reads"]) - {"tests/test_b.py"} == {"unsloth/m.py"}
    assert files["tests/test_b.py"]["programs"] == ["gcc", "true"]
    assert [files[f"tests/test_{x}.py"]["done"] for x in "abc"] == [4, 1, 0]
    assert any("unsloth/__init__.py:at_import" in names for names in packed["imports"].values())


@pytest.mark.skipif(sys.version_info < (3, 12), reason = "sys.monitoring")
def test_the_backend_recorder_names_calls_and_what_each_file_does_before_its_tests(tmp_path):
    root, out, site = tmp_path / "repo", tmp_path / "raw", tmp_path / "site"
    backend = root / "studio/backend"
    for folder in (backend / "core", backend / "tests", site):
        folder.mkdir(parents = True)
    files = {
        root / "pytest.ini": "[pytest]\n",
        backend / "core/m.py": "def make(): return 1\nMADE = make()\ndef fixture(): pass\n",
        backend
        / "tests/conftest.py": "import sys\nsys.path.insert(0, '.')\nfrom core import m\nm.fixture()\n",
        backend / "tests/helper.py": "def shared(): pass\n",
        backend
        / "tests/test_a.py": "from core import m\nfrom tests import helper\ndef test_a(): m.make(); helper.shared()\n",
        backend / "tests/test_b.py": "import subprocess, sys\ndef test_b():\n"
        "    subprocess.run([sys.executable, '-S', '-c', 'pass'], check = True)\n"
        "    subprocess.run(['git', 'version', '--build-options'], check = True)\n",
        backend
        / "tests/test_c.py": "import subprocess, sys\ndef test_c(): subprocess.run([sys.executable, '-S', 'core/m.py'], check = True)\n",
        site
        / "sitecustomize.py": f"import sys; sys.path.insert(0, {str(ROOT / 'tests/_shared')!r})\n"
        "if sys.modules.pop('ran_record', None):\n    sys.monitoring.free_tool_id(3)\n"
        f"import ran_record; ran_record.start({str(out)!r}, {str(root)!r}, ('studio/backend/',))\n",
    }
    for path, text in files.items():
        path.write_text(text, encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "COV", "UNSLOTH"))}
    env["PYTHONPATH"] = str(site)
    tests = [f"tests/test_{x}.py" for x in "abc"]
    cmd = [sys.executable, str(ROOT / "tests/_shared/file_processes.py"), "-n", "1"]
    cmd += ["--conftest", "tests/conftest.py", *tests]
    cmd += ["--", "-q", "-p", "ran_record", "-p", "no:cacheprovider"]
    run = subprocess.run(cmd, cwd = backend, env = env, capture_output = True, text = True, timeout = 300)
    assert run.returncode == 0, run.stdout + run.stderr
    packed = ran.pack(str(out), "main", "")
    a, b, c = (packed["files"][f"studio/backend/{name}"] for name in tests)
    module = "studio/backend/core/m.py"
    assert packed["errors"] == 0 and [x["done"] for x in (a, b, c)] == [1, 1, 1]
    assert f"{module}:make" in a["called"] and f"{module}:make" not in b["called"]
    # The conftest of the folder runs again in the process of each file.
    assert all(f"{module}:fixture" in x["called"] for x in (a, b, c))
    assert "studio/backend/tests/helper.py" in a["modules"]
    assert not any("/tests/" in name for name in a["ran"])
    assert (b["programs"], c["programs"]) == (["git version"], ["python -S"])
