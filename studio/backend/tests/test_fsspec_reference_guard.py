# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unsloth/_fsspec_reference_guard.py: a reference file cannot run code, and every normal one reads as before.
Here because Studio pins a datasets whose fsspec has the flaw; with a fixed fsspec the guard must do nothing."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

datasets = pytest.importorskip("datasets")
pytest.importorskip("jinja2")
fsspec = pytest.importorskip("fsspec")

BACKEND = Path(__file__).resolve().parent.parent
ROOT = BACKEND.parent.parent
GUARD = ROOT / "unsloth" / "_fsspec_reference_guard.py"

LOAD_GUARD = f"""
import importlib.util, sys
def load_guard():
    spec = importlib.util.spec_from_file_location("guard", {str(GUARD)!r})
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
"""
VULNERABLE = tuple(map(int, fsspec.__version__.split(".")[:3])) < (2026, 6, 0)
needs_the_flaw = pytest.mark.skipif(not VULNERABLE, reason = "this fsspec is fixed")


def _python(
    code,
    *arguments,
    cwd = BACKEND,
):
    done = subprocess.run(
        [sys.executable, "-c", LOAD_GUARD + code, *map(str, arguments)],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        cwd = cwd,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def _dataset(folder, body):
    """A dataset whose card names a reference file. `body` is a template; it can only touch MARKER."""
    marker = folder / "MARKER"
    code = "{{ %s.__init__.__globals__['os'].close(%s.__init__.__globals__['os'].open('%s', 65)) }}"
    payload = code % (body, body, marker.as_posix())
    reference = {
        "version": 1,
        "templates": {"u": "x"},
        "gen": [{"key": "a{{i}}" + payload, "url": "{{u}}", "dimensions": {"i": {"stop": 1}}}],
        "refs": {"data.jsonl": '{"a": 1}'},
    }
    (folder / "refs.json").write_text(json.dumps(reference), encoding = "utf-8")
    card = folder / "card"
    card.mkdir()
    url = "reference://*.jsonl::" + (folder / "refs.json").as_uri()
    (card / "README.md").write_text(
        f'---\nconfigs:\n- config_name: default\n  data_files: "{url}"\n---\n', encoding = "utf-8"
    )
    return card, marker


OPEN = """
import datasets
try:
    datasets.load_dataset(sys.argv[1], cache_dir = sys.argv[2])
except Exception as error:
    print(type(error).__name__)
"""


@needs_the_flaw
@pytest.mark.skipif(sys.platform == "win32", reason = "the marker is opened with POSIX flags")
@pytest.mark.parametrize("body", ["cycler", "lipsum", "joiner"])
def test_a_dataset_card_cannot_run_code(tmp_path, body):
    card, marker = _dataset(tmp_path, body)
    if body == "cycler":
        # The flaw is there without the guard, else this test proves nothing.
        _python(OPEN, card, tmp_path / "cache")
        assert marker.exists()
        marker.unlink()
    _python("load_guard().install()\n" + OPEN, card, tmp_path / "cache")
    assert not marker.exists()


@needs_the_flaw
@pytest.mark.skipif(sys.platform == "win32", reason = "the marker is opened with POSIX flags")
def test_the_other_template_places_are_guarded_too(tmp_path):
    marker = tmp_path / "MARKER"
    code = """
load_guard().install()
import json
from fsspec.implementations.reference import ReferenceFileSystem
bad = "{{ self.__init__.__globals__['__builtins__']['open'](%r, 'w') }}" % sys.argv[1]
for reference in (
    {"templates": {"u": bad}, "refs": {"a": ["{{u()}}", 0, 1]}},
    {"templates": {"u": "x"}, "refs": {"a": [bad, 0, 1]}},
    {"templates": {}, "gen": [{"key": "a", "url": "x", "offset": bad, "length": "1", "dimensions": {}}]},
):
    for simple in (True, False):
        try:
            ReferenceFileSystem({"version": 1, **reference}, simple_templates = simple, target_protocol = "file")
        except Exception:
            pass
# A format field must not read the attributes of a template either.
fs = ReferenceFileSystem(
    {"version": 1, "templates": {"u": "{{c}}"}, "refs": {"a": ["{{u.__globals__}}", 0, 1]}},
    target_protocol = "file",
)
print(fs.references["a"][0])
"""
    assert _python(code, marker).strip() == "{{u.__globals__}}"
    assert not marker.exists()


REFERENCES = [
    {"a": "text", "b": "base64:aGk=", "c": ["file:///x", 0, 5]},
    {"version": 1, "refs": {"a": "text", "b": ["file:///x", 1, 5], "c": ["file:///y"]}},
    {
        "version": 1,
        "templates": {"u": "file:///x"},
        "refs": {"a": ["{{u}}", 0, 1], "b": ["{{u}}/y"]},
    },
    # Not a name in Jinja2, so only simple templates can read it.
    {"version": 1, "templates": {"a-b": "file:///x"}, "refs": {"a": ["{{a-b}}/y", 0, 1]}},
    {
        "version": 1,
        "templates": {"u": "file:///x", "f": "{{c}}.nc"},
        "refs": {"plain": ["file:///z", 3, 4]},
        "gen": [
            {
                "key": "gen_key{{i}}",
                "url": "{{u}}_{{i}}",
                "offset": "{{(i + 1) * 1000}}",
                "length": "1000",
                "dimensions": {"i": {"stop": 5}},
            },
            {
                "key": "{{ '%03d' % i }}/{{ j|upper }}",
                "url": "http://{{ f(c = j) }}",
                "dimensions": {"i": {"start": 2, "stop": 9, "step": 3}, "j": ["a", "b"]},
            },
        ],
    },
]


@needs_the_flaw
def test_normal_reference_files_read_as_before():
    code = """
import json
if sys.argv[1] == "guarded":
    load_guard().install()
from fsspec.implementations.reference import ReferenceFileSystem
out = []
for reference in json.loads(sys.argv[2]):
    for simple in (True, False):
        for overrides in (None, {"u": "file:///other"}):
            try:
                fs = ReferenceFileSystem(
                    json.loads(json.dumps(reference)),
                    simple_templates = simple, template_overrides = overrides, target_protocol = "file",
                )
                out.append(fs.references)
            except Exception as error:
                out.append(type(error).__name__)
print(json.dumps(out, sort_keys = True))
print(getattr(ReferenceFileSystem, "_unsloth_reference_guard", False), file = sys.stderr)
"""
    before = _python(code, "plain", json.dumps(REFERENCES))
    after = _python(code, "guarded", json.dumps(REFERENCES))
    assert before == after and "gen_key4" in after and "008/B" in after
    assert '["file:///x/y", 0, 1]' in after and after.count("Error") == 2


@needs_the_flaw
def test_a_url_shared_by_many_entries_is_compiled_once():
    code = """
guard = load_guard()
guard.install()
from fsspec.implementations.reference import ReferenceFileSystem
made, sandbox = [], guard._sandbox
guard._sandbox = lambda: made.append(1) or sandbox()
refs = {f"k{i}": ["{{u}}/data", i, 1] for i in range(500)}
fs = ReferenceFileSystem(
    {"version": 1, "templates": {"u": "x"}, "refs": refs}, simple_templates = False, target_protocol = "file"
)
print(len(made), fs.references["k499"])
"""
    assert _python(code).strip() == "1 ['x/data', 499, 1]"


def test_a_reference_file_is_still_read(tmp_path):
    (tmp_path / "rows.bin").write_bytes(b'xx{"a": 1}\n{"a": 2}\nyy')
    reference = {
        "version": 1,
        "templates": {"u": (tmp_path / "rows.bin").as_posix()},
        "refs": {"rows.jsonl": ["{{u}}", 2, 18]},
    }
    (tmp_path / "refs.json").write_text(json.dumps(reference), encoding = "utf-8")
    code = """
load_guard().install()
import fsspec
fs = fsspec.filesystem("reference", fo = sys.argv[1], target_protocol = "file", remote_protocol = "file")
print(fs.cat("rows.jsonl").decode())
"""
    assert _python(code, tmp_path / "refs.json").split("\n")[:2] == ['{"a": 1}', '{"a": 2}']


def test_normal_datasets_never_load_the_module(tmp_path):
    """Then the guard cannot change them: jsonl, csv and parquet, by card, by argument and streamed."""
    rows = datasets.Dataset.from_dict({"a": [1, 2, 3]})
    for name in ("jsonl", "parquet"):
        folder = tmp_path / name
        folder.mkdir()
        write = rows.to_json if name == "jsonl" else rows.to_parquet
        write(str(folder / f"rows.{name}"))
        (folder / "README.md").write_text(
            "---\nconfigs:\n- config_name: default\n  data_files:\n"
            f'  - split: train\n    path: "*.{name}"\n---\n',
            encoding = "utf-8",
        )
    code = """
load_guard().install()
from datasets import load_dataset
folder, cache = sys.argv[1:]
total = 0
for name, kind in (("jsonl", "json"), ("parquet", "parquet")):
    card = f"{folder}/{name}"
    total += sum(load_dataset(card, split = "train", cache_dir = cache)["a"])
    total += sum(row["a"] for row in load_dataset(card, split = "train", streaming = True))
    files = f"{card}/rows.{name}"
    total += sum(load_dataset(kind, data_files = files, split = "train", cache_dir = cache)["a"])
print(total, "fsspec.implementations.reference" in sys.modules)
"""
    assert _python(code, tmp_path, tmp_path / "cache").split()[-2:] == ["36", "False"]


def test_install_twice_and_after_the_import():
    code = """
import fsspec
early, late = load_guard(), load_guard()
early.install(); late.install(); early.install()
def installed():
    return sum(hasattr(finder, "_unsloth_fsspec_reference") for finder in sys.meta_path)
class Watch:
    # Also during the import: another thread may be going through sys.meta_path.
    def find_spec(self, name, path = None, target = None):
        assert installed() == 1
sys.meta_path.insert(1, Watch())
print(installed())
from fsspec.implementations.reference import ReferenceFileSystem as F
first = F._process_gen
late.install(); early.install()
print(first is F._process_gen, getattr(F, "_unsloth_reference_guard", False))
"""
    count, same, marked = _python(code).split()
    assert (count, same) == ("1", "True")
    assert marked == str(VULNERABLE)


@pytest.mark.parametrize(
    "first", ["load_guard().install()", "import datasets, fsspec.implementations.reference"]
)
def test_import_order_and_reload(first):
    """A notebook may import datasets before or after unsloth, and reload either."""
    code = f"""
import importlib
{first}
import datasets, fsspec.implementations.reference as reference
load_guard().install()
print(getattr(reference.ReferenceFileSystem, "_unsloth_reference_guard", False))
importlib.reload(reference)
load_guard().install()
print(getattr(reference.ReferenceFileSystem, "_unsloth_reference_guard", False))
"""
    assert _python(code).split() == [str(VULNERABLE)] * 2


def test_a_fixed_fsspec_is_left_alone():
    code = """
import fsspec
fsspec.__version__ = "2026.6.0"
load_guard().install()
from fsspec.implementations.reference import ReferenceFileSystem as F
print(F._process_gen.__module__)
guard = load_guard()
print(*map(guard._is_fixed, ("2026.6.0", "2026.10.1", "2027.1.0", "2026.5.9", "2023.1.0", "unknown", None)))
"""
    module, verdicts = _python(code).strip().split("\n")
    assert module == "fsspec.implementations.reference"
    assert verdicts.split() == ["True"] * 3 + ["False"] * 4


@pytest.mark.parametrize(
    "start",
    [
        "from utils.security.hub_data_files import install; install()",
        "from utils.security.fsspec_reference import install; install()",
        # A stand-in without a spec, which importlib refuses to look up.
        "sys.modules['unsloth'] = type(sys)('unsloth')\n"
        "from utils.security.fsspec_reference import install; install()\n"
        "del sys.modules['unsloth']",
        "runpy.run_path(sys.argv[1])['_guard_fsspec_references']()",
    ],
)
def test_our_processes_without_unsloth_are_guarded(start):
    """Studio's workers, the data recipe job and the CLI, and the export's calibration runner."""
    code = f"""
import runpy
{start}
print("unsloth" in sys.modules, "torch" in sys.modules)
print(sum(hasattr(finder, "_unsloth_fsspec_reference") for finder in sys.meta_path))
"""
    out = _python(code, ROOT / "unsloth" / "_compressed_quantize.py")
    assert out.split() == ["False", "False", "1"]


@needs_the_flaw
@pytest.mark.skipif(sys.platform == "win32", reason = "the marker is opened with POSIX flags")
def test_the_none_detect_script_is_guarded(tmp_path):
    card, marker = _dataset(tmp_path, "cycler")
    script = BACKEND / "utils" / "datasets" / "dataset_none_detect.py"
    done = subprocess.run(
        [sys.executable, str(script), str(card)],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        cwd = tmp_path,
    )
    assert "Error loading dataset" in done.stderr
    assert not marker.exists()


def test_import_unsloth_installs_it():
    """Read, not run: importing unsloth needs torch."""
    source = (ROOT / "unsloth" / "__init__.py").read_text(encoding = "utf-8")
    call = source.index("\n_guard_fsspec_references()")
    assert source.index("from ._fsspec_reference_guard import install") < call
    assert call < source.index("_gpu_init")
