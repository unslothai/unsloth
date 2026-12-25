# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Records what of this repository each pytest file runs and reads, in every process it starts.

distributed-cpu-ci.yml and core-repo-tests-ci.yml copy this module into site-packages with a .pth that calls start(), so ranks, their zygote
and other child processes record too, whatever environment they get; ``-p ran_record`` tells it which test file runs.
Every function reports once per test file (sys.monitoring), so a run takes as long as without it.
``python -S ran_record.py pack DIR LEG PART OUT.json.gz`` makes one record per test file of the raw files, which
.github/scripts/distributed_ci_plan.py reads."""

from __future__ import annotations

import os
import sys

OUT = None  # the folder of the raw files, once start() ran
ROOT = None  # the checkout, with a final /
TOOL = 3
_out = None  # (pid, fd)
_key = None  # the test file the last written line belongs to
_collecting = None
_parent = None
_outer = None  # a pytest run started by a test: that test's file
_import = None  # the functions that ran, while `import unsloth` runs
_imported = None  # the file that lists what the import ran
_paths = {}
_noted = set()
_busy = False
_SKIP = (".git/", "unsloth_compiled_cache/__pycache__")
_TRACER = "InstructionTranslatorBase.__init__"


def _who() -> str:
    """The test file this process works for; "-" (every test file) when nothing tells."""
    if _outer:
        return _outer
    # Not os.environ[...]: rank_zygote.py records those reads.
    test = os.environ._data.get(b"PYTEST_CURRENT_TEST")
    if test:
        return test.decode("utf-8", "replace").split("::", 1)[0]
    return _collecting or _parents_test() or "-"


def _parents_test():
    """For a child started without PYTEST_CURRENT_TEST: what the pytest process above it is running."""
    global _parent
    if _parent is None:
        _parent, pid = "", os.getppid()
        while pid > 1 and not _parent:
            try:
                now = os.path.join(OUT, f"now-{pid}")
                if os.path.exists(now):
                    with open(now, encoding = "utf-8") as f:
                        _parent = f.read()
                with open(f"/proc/{pid}/stat", encoding = "utf-8") as f:
                    pid = int(f.read().rpartition(")")[2].split()[1])
            except (OSError, ValueError, IndexError):
                break
    return _parent


def _write(text: str) -> None:
    global _out
    if _out is None or _out[0] != os.getpid():
        path = os.path.join(OUT, f"{os.getpid()}-{os.urandom(3).hex()}.tsv")
        _out = (os.getpid(), os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644))
    os.write(_out[1], text.encode("utf-8", "replace"))  # at once: a killed rank keeps what it wrote


def _rel(path: str):
    """The path inside the checkout, or None."""
    found = _paths.get(path, 0)
    if found == 0:
        # A test that loads a module by path names it tests/../unsloth/x.py.
        whole = path if path.startswith("<") else os.path.abspath(path)
        found = whole[len(ROOT) :] if whole.startswith(ROOT) else None
        if found is not None and (found.startswith(_SKIP) or "__pycache__" in found):
            found = None
        _paths[path] = found
    return found


def _switch() -> None:
    global _key
    who = _who()
    if who != _key:
        _key = who
        _write(f"K\t{who}\n" + (f"I\t{_imported}\n" if _imported else ""))


def _loading() -> str:
    """The module of unsloth/ whose top level is running up the stack, or ''."""
    frame = sys._getframe(2)
    while frame is not None:
        code = frame.f_code
        if code.co_name == "<module>":
            rel = _rel(code.co_filename)
            if rel is not None and rel.startswith("unsloth/"):
                return rel
        frame = frame.f_back
    return ""


def _on_start(code, offset):
    global _import
    # torch.compile traces an inlined function instead of running it.
    traced = code.co_qualname == _TRACER and code.co_filename.endswith(
        "/_dynamo/symbolic_convert.py"
    )
    if traced:
        code = sys._getframe(1).f_locals.get("f_code", code)
    rel = _rel(code.co_filename)
    if rel is None:
        return None if traced else M.DISABLE
    try:
        if _import is not None and "unsloth" not in sys.modules:
            _import_ended()  # it raised, so it never returned
        name = code.co_qualname
        if name == "<module>":
            if rel == "unsloth/__init__.py" and _import is None:
                _import = set()
                M.set_local_events(TOOL, code, M.events.PY_RETURN)
            if _import is not None:
                _import.add(f"{rel}:<module>")
            else:
                _switch()
                _write(f"M\t{rel}\n")
        elif rel.startswith(("unsloth/", "unsloth_compiled_cache/")):
            if _import is not None:
                _import.add(f"{rel}:{name}")
            else:
                _switch()
                _write(f"F\t{rel}:{name}\t{_loading()}\n")
    except Exception as e:  # noqa: BLE001 - a recorder must not fail a test
        _failed(e)
    return None if traced else M.DISABLE


def _on_end(code, *_):
    if code.co_name == "<module>":
        _import_ended()


def _import_ended() -> None:
    """Keeps what `import unsloth` ran, once per distinct set, then reports every function afresh."""
    global _import, _imported
    if _import is None:
        return
    import hashlib

    text, _import = "".join(f"{name}\n" for name in sorted(_import)), None
    _imported = f"import-{hashlib.sha256(text.encode()).hexdigest()[:12]}"
    try:
        with open(os.path.join(OUT, _imported), "x", encoding = "utf-8") as f:
            f.write(text)
    except FileExistsError:
        pass
    _switch()
    _write(f"I\t{_imported}\n")
    M.restart_events()


def _forked() -> None:
    global _key, _out, _parent
    _key = _out = _parent = None
    _noted.clear()
    try:
        M.restart_events()
    except Exception:  # noqa: BLE001
        pass


def _failed(e: Exception) -> None:
    try:
        _write(f"E\t{type(e).__name__} {e}".replace("\n", " ") + "\n")
    except Exception:  # noqa: BLE001
        pass


_LOADERS = ("importlib._bootstrap", "importlib/metadata", "importlib/resources")
_REPORTERS = (
    "/traceback.py",
    "/warnings.py",
    "/faulthandler",
    "/inspect.py",
    "/_pytest/",
    "/coverage/",
)
_PLUMBING = (
    "/linecache.py",
    "/tokenize.py",
    "/pathlib.py",
    "/glob.py",
    "/os.py",
    "/fnmatch.py",
    "<frozen",
    "/ran_record.py",
    "/shutil.py",
)


def _reader() -> bool:
    """Whether the code that opens a file is code under test, not an import, a traceback or pytest itself."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if any(x in name for x in _LOADERS) or any(x in name for x in _REPORTERS):
            return False
        if not any(x in name for x in _PLUMBING):
            return True
        frame = frame.f_back
    return True


def _on_audit(event, args):
    global _busy
    if (
        event not in ("open", "os.listdir", "os.scandir", "subprocess.Popen")
        or _busy
        or _import is not None
    ):
        return
    _busy = True
    try:
        if event == "subprocess.Popen":
            _on_program(*args[:3])
            return
        path = args[0]
        path = os.fsdecode(path) if isinstance(path, (str, bytes)) else None
        if path is None:
            return
        if not path.startswith("/"):
            path = os.path.join(os.getcwd(), path)
        path = os.path.normpath(path)
        rel = "./" if path + "/" == ROOT else _rel(path)
        if rel is None or event == "open" and isinstance(args[1], str) and args[1][:1] in "wax":
            return
        note = (_who(), rel)
        if note in _noted or not _reader():
            return
        _noted.add(note)
        _switch()
        _write(f"{'R' if event == 'open' else 'D'}\t{rel}\n")
    except Exception:  # noqa: BLE001
        pass
    finally:
        _busy = False


# They only describe the machine, and imports start them before any test.
_SYSTEM = ("uname", "ldconfig")
# They read what their arguments name and nothing else.
_COMPILERS = ("g++", "gcc", "c++", "cc", "clang", "ptxas", "openssl", "readelf")


def _on_program(executable, args, cwd) -> None:
    """A program other than Python that starts in the checkout or is given a path of it: what it reads is unknown."""
    words = [args] if isinstance(args, (str, bytes)) else list(args or ())
    words = [os.fsdecode(w) if isinstance(w, (str, bytes, os.PathLike)) else str(w) for w in words]
    program = os.path.basename((words or [os.fsdecode(executable or "")])[0].split(" ")[0])
    if program.startswith(("python", *_SYSTEM)):
        return
    where = os.path.realpath(os.fsdecode(cwd) if cwd else os.getcwd()) + "/"
    inside = where.startswith(ROOT)
    named = any(
        ROOT[:-1] in w or inside and w[:1] != "-" and os.path.exists(os.path.join(where, w))
        for w in words[1:]
    )
    if named or inside and not program.startswith(_COMPILERS):
        _switch()
        _write(f"X\t{program}\n")


def _watch_getsource() -> None:
    """inspect.getsource of one function: that function, not the whole file it is in."""
    import inspect

    real = inspect.findsource

    def findsource(object):
        found = real(object)
        try:
            of = inspect.unwrap(object) if callable(object) else object
            of = getattr(of, "__func__", of)
            code = getattr(of, "__code__", of)
            if hasattr(code, "co_qualname"):
                path, name = code.co_filename, code.co_qualname
            else:
                path = inspect.getsourcefile(of) or ""
                name = "*" if inspect.ismodule(of) else getattr(of, "__qualname__", "*")
            rel = _rel(path)
            if rel is not None and rel.startswith("unsloth/") and _import is None:
                note = (_who(), rel, name)
                if note not in _noted:
                    _noted.add(note)
                    _switch()
                    _write(f"S\t{rel}:{name}\n")
        except Exception:  # noqa: BLE001
            pass
        return found

    inspect.findsource = findsource


def start(out: str, root: str) -> None:
    """Called by the .pth in every Python process."""
    global OUT, ROOT, M
    if sys.version_info < (3, 12) or OUT:
        return
    OUT, ROOT, M = out, root.rstrip("/") + "/", sys.monitoring
    try:
        os.makedirs(OUT, exist_ok = True)
        _watch_getsource()
        M.use_tool_id(TOOL, "unsloth_ran")
        M.register_callback(TOOL, M.events.PY_START, _on_start)
        M.register_callback(TOOL, M.events.PY_RETURN, _on_end)
        M.set_events(TOOL, M.events.PY_START)
        os.register_at_fork(after_in_child = _forked)
        sys.addaudithook(_on_audit)
    except Exception as e:  # noqa: BLE001
        _failed(e)


# pytest plugin: which test file runs, and whether all of it ran and passed.


def pytest_configure(config):
    global _outer
    if OUT:
        test = _who()
        _outer = test if test != "-" else None


def pytest_collectstart(collector):
    global _collecting
    path = str(getattr(collector, "path", None) or "")
    if OUT and not _outer and path.endswith(".py"):
        _collecting = _rel(path)
        M.restart_events()


def pytest_collectreport(report):
    if OUT and not _outer and report.skipped and report.nodeid.endswith(".py"):
        _write(f"C\t{report.nodeid}\n")  # the whole file is skipped here: nothing of it to run


def pytest_collection_modifyitems(items):
    # Before shard_split.py keeps one part: a file counts as recorded once every part of it is.
    if OUT and not _outer:
        _write(
            "".join(f"C\t{path}\n" for path in sorted({_file_of(item.nodeid) for item in items}))
        )


# pytest.hookimpl(tryfirst = True) without importing pytest, which every rank would then pay.
pytest_collection_modifyitems.pytest_impl = {"tryfirst": True}


def pytest_collection_finish(session):
    global _collecting
    _collecting = None
    if OUT and not _outer and session.items:
        counts = {}
        for item in session.items:
            counts[_file_of(item.nodeid)] = counts.get(_file_of(item.nodeid), 0) + 1
        _write("".join(f"N\t{path}\t{n}\n" for path, n in counts.items()))


def _file_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


_running = None


def pytest_runtest_logstart(nodeid, location):
    global _running
    if OUT and not _outer and _file_of(nodeid) != _running:
        _running = _file_of(nodeid)
        with open(os.path.join(OUT, f"now-{os.getpid()}"), "w", encoding = "utf-8") as f:
            f.write(_running)
        M.restart_events()  # what the last file ran counts again for this one


_failed_tests = set()


def pytest_runtest_logreport(report):
    # The xdist controller gets every report again; only the process that ran the test writes it.
    if not OUT or _outer or getattr(report, "node", None) is not None:
        return
    if report.failed:
        _failed_tests.add(report.nodeid)
    end = int(report.when == "teardown")
    _write(
        f"T\t{_file_of(report.nodeid)}\t{end}\t{int(end and report.nodeid in _failed_tests)}\t{report.duration:.2f}\n"
    )


def pack(raw: str, leg: str, part: str) -> dict:
    """The raw files of one pytest run as one record per test file; "-" is what ran before the first test."""
    kinds = {
        "F": "ran",
        "M": "modules",
        "R": "reads",
        "D": "lists",
        "S": "source",
        "X": "programs",
        "I": "imports",
    }
    files, imports, loads, collected, errors = {}, {}, {}, set(), 0

    def of(path):
        empty = {kind: set() for kind in kinds.values()}
        return files.setdefault(path, {**empty, "tests": 0, "done": 0, "failed": 0, "seconds": 0.0})

    for name in sorted(os.listdir(raw)):
        if name.startswith("now-"):
            continue
        with open(os.path.join(raw, name), encoding = "utf-8", errors = "replace") as f:
            lines = f.read().splitlines()
        if name.startswith("import-"):
            imports[name] = lines
            continue
        record = of("-")
        for kind, *row in (line.split("\t") for line in lines):
            if kind == "K":
                record = of(row[0])
            elif kind == "C":
                collected.add(row[0])
                of(row[0])
            elif kind == "N":
                of(row[0])["tests"] = int(row[1])
            elif kind == "T":
                test = of(row[0])
                test["done"] += int(row[1])
                test["failed"] += int(row[2])
                test["seconds"] += float(row[3])
            elif kind == "E":
                errors += 1
            elif kind in kinds:
                record[kinds[kind]].add(row[0])
                if kind == "F" and row[1]:
                    loads.setdefault(row[1], set()).add(row[0])
    return _plain(
        {
            "leg": leg,
            "part": part,
            "collected": collected,
            "errors": errors,
            "files": files,
            "imports": imports,
            "loads": loads,
        }
    )


def _plain(value):
    if isinstance(value, set):
        return sorted(value)
    return {k: _plain(v) for k, v in value.items()} if isinstance(value, dict) else value


if __name__ == "__main__":
    import gzip
    import json

    if len(sys.argv) != 6 or sys.argv[1] != "pack":
        raise SystemExit("usage: python -S ran_record.py pack DIR LEG PART OUT.json.gz")
    packed = pack(*sys.argv[2:5])
    with gzip.open(sys.argv[5], "wt", encoding = "utf-8") as f:
        json.dump(packed, f, separators = (",", ":"))
    print(len(packed["files"]), "test files,", packed["errors"], "recorder errors")
