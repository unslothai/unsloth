# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs each pytest file in a process of its own, so that no result depends on which other files run beside it.

``python tests/_shared/file_processes.py [-n 4] [--junit DIR] FILE... -- PYTEST ARGUMENTS`` starts the files in the
given order, N at a time. tests/conftest.py imports unsloth before any test, which takes longer than most files. So
each of the N slots runs it once and forks per file; the file's own pytest runs the conftest again and finds the
imports done. A slot looks like an xdist worker: its share of the CPUs, its own ports and compile caches."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
CONFTEST = os.path.join(os.path.dirname(_HERE), "conftest.py")
# The conftest sets these from the slot's environment, so the file's own run of it must find them as they were.
_SET_AGAIN = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
NOTHING_COLLECTED = 5


def _slug(path: str) -> str:
    return re.sub(r"\W+", "_", path)


def _warm() -> None:
    """The conftest, as a file's pytest would run it first."""
    sys.path.insert(0, _HERE)
    import xdist_cpu_share

    names = (*_SET_AGAIN, *xdist_cpu_share.THREAD_VARS, xdist_cpu_share.MARKER)
    before = {name: os.environ.get(name) for name in names}
    spec = importlib.util.spec_from_file_location("_warm_conftest", CONFTEST)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _test_file(path: str, args: list) -> None:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    sys.argv = ["pytest", *args]
    code = 1
    try:
        import pytest
        code = int(pytest.main([path, *args]))
    except BaseException:  # noqa: BLE001 - the parent prints it
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def _output_to(log: str) -> None:
    out = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(out, 1)
    os.dup2(out, 2)
    os.close(out)


def _end_group(pid: int) -> None:
    """Whatever a file's tests left running."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _slot(number: int, files: list, args: list, junit, logs: str, queue: int, results: int) -> None:
    """Takes the next file from the queue until it is empty. A line of the results pipe is at most 4 KB: atomic."""
    tell = lambda **row: os.write(results, (json.dumps({"slot": number, **row}) + "\n").encode())
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.environ["PYTEST_XDIST_WORKER"] = f"gw{number}"
    log = os.path.join(logs, f"slot{number}.log")
    _output_to(log)
    # pytest empties it when the slot's next file starts.
    args = [*args, "--basetemp", os.path.join(logs, f"tmp{number}")]
    try:
        _warm()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        tell(broken = log)
        return
    tell(warm = True)
    while index := os.read(queue, 4):
        path = files[int.from_bytes(index, "little")]
        log = os.path.join(logs, f"{_slug(path)}.log")
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            os.setsid()
            os.close(queue)
            os.close(results)
            _output_to(log)
            own = ["--junitxml", os.path.join(junit, f"{_slug(path)}.xml")] if junit else []
            _test_file(path, [*args, *own])
        tell(start = path, pid = pid, log = log)
        since = time.time()
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        _end_group(pid)
        tell(end = path, code = code, seconds = time.time() - since, log = log)


def _read(log: str) -> str:
    with open(log, encoding = "utf-8", errors = "replace") as f:
        return f.read()


def run(
    files: list,
    args: list,
    workers: int = 4,
    junit: str | None = None,
) -> int:
    """0 when every file passed. The output of a file that failed is printed, of any other its last line."""
    started, logs = time.time(), tempfile.mkdtemp(prefix = "unsloth_files_")
    if junit:
        os.makedirs(junit, exist_ok = True)
    os.environ["PYTEST_XDIST_WORKER_COUNT"] = str(workers)
    sys.stdout.flush()
    queue, put = os.pipe()
    results, tell = os.pipe()
    slots = []
    for number in range(workers):
        pid = os.fork()
        if pid == 0:
            os.close(put)
            os.close(results)
            code = 1
            try:
                _slot(number, files, args, junit, logs, queue, tell)
                code = 0
            finally:
                os._exit(code)
        slots.append(pid)
    os.close(queue)
    os.close(tell)
    left, running, failed = dict.fromkeys(files), {}, []

    def interrupted(*_):
        # `timeout` signals its child and then the whole group: the second SIGINT would end the report below.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupted)
    try:
        try:
            with os.fdopen(put, "wb") as f:
                for index in range(len(files)):
                    f.write(index.to_bytes(4, "little"))
        except BrokenPipeError:
            pass  # no slot is left: every file is reported below
        with os.fdopen(results, encoding = "utf-8") as lines:
            for row in map(json.loads, lines):
                if "warm" in row:
                    print(
                        f"slot {row['slot']} ready after {time.time() - started:.0f} s", flush = True
                    )
                elif "broken" in row:
                    print(f"slot {row['slot']} did not start:\n{_read(row['broken'])}", flush = True)
                    failed.append((f"slot {row['slot']}", []))
                elif "start" in row:
                    running[row["start"]] = (row["pid"], row["log"], time.time())
                else:
                    path, code, text = row["end"], row["code"], _read(row["log"])
                    os.unlink(row["log"])
                    del running[path], left[path]
                    last = (text.strip().splitlines() or [""])[-1].strip("= ")
                    ok = code in (0, NOTHING_COLLECTED)
                    word = (
                        "passed"
                        if ok
                        else f"FAILED ({'signal' if code < 0 else 'exit'} {abs(code)})"
                    )
                    print(f"{word} {row['seconds']:6.1f} s  {path}  {last}", flush = True)
                    if not ok:
                        names = [x for x in text.splitlines() if re.match(r"(FAILED|ERROR) ", x)]
                        failed.append((path, names))
                        print(f"::group::{path}\n{text}\n::endgroup::", flush = True)
        for path in left:
            failed.append((path, [f"FAILED {path} - it never ran to its end"]))
    except KeyboardInterrupt:
        for path, (pid, log, since) in running.items():
            _end_group(pid)
            print(
                f"stopped after {time.time() - since:.0f} s: {path}\n{_read(log)[-4000:]}",
                flush = True,
            )
        print(f"never started: {[path for path in left if path not in running]}", flush = True)
        return 2
    finally:
        for pid in slots:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        shutil.rmtree(logs, ignore_errors = True)
    print(
        f"{len(files) - len(failed)} of {len(files)} files passed in {time.time() - started:.0f} s"
    )
    for path, names in failed:
        print("\n".join(names or [f"FAILED {path}"]))
    return 1 if failed else 0


def main(argv: list) -> int:
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("-n", type = int, default = 4)
    parser.add_argument("--junit")
    parser.add_argument("files", nargs = "+")
    own = parser.parse_args(argv[:split])
    sys.path[0] = os.getcwd()  # as `python -m pytest`
    return run(list(dict.fromkeys(own.files)), argv[split + 1 :], own.n, own.junit)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
