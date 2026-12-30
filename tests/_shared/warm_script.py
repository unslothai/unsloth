# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs a test's worker script again and again without importing unsloth each time.

A tiny training run is mostly imports. ``WarmScripts.start`` forks each run from a process that has imported
unsloth in the same environment; runs whose environment differs (the rank too) never share one."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time

# Differ in every run and are not read by an import: set in the fork.
PER_RUN = ("MASTER_PORT", "PYTEST_CURRENT_TEST", "UNSLOTH_COMPILE_LOCATION")


class Run:
    """What a test uses of subprocess.Popen."""

    def __init__(self, server, log):
        self.server, self.log, self.pid, self.code = server, log, None, None

    def wait(self, timeout = None):
        end = None if timeout is None else time.monotonic() + timeout
        while self.code is None:
            answer = self.server.read(None if end is None else max(0, end - time.monotonic()))
            if answer is None:
                raise subprocess.TimeoutExpired(self.log, timeout)
            if not answer:
                self.code = self.server.ended(self.log)
                break
            self.pid, self.code = answer.get("pid", self.pid), answer.get("code")
        return self.code

    def poll(self):
        try:
            return self.wait(0)
        except subprocess.TimeoutExpired:
            return None

    def kill(self):
        if self.poll() is not None:
            return
        if self.pid is None:  # still importing
            self.server.process.kill()
        else:
            os.killpg(self.pid, signal.SIGKILL)
        self.wait()


class _Server:
    def __init__(self, imports, env, folder):
        self.log = tempfile.NamedTemporaryFile("w+", dir = folder, suffix = ".warm.log", delete = False)
        self.process = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), *imports],
            env = env,
            cwd = folder,
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            stderr = self.log,
            bufsize = 0,  # select() does not see what a buffer holds
        )

    def send(self, **run):
        self.process.stdin.write(json.dumps(run).encode() + b"\n")
        self.process.stdin.flush()

    def read(self, timeout):
        """None: no answer in time. Empty: the process ended."""
        if timeout is not None and not select.select([self.process.stdout], [], [], timeout)[0]:
            return None
        line = self.process.stdout.readline()
        return json.loads(line) if line else {}

    def ended(self, log):
        """Its exit code, never 0. The run's log then says why."""
        code = self.process.wait() or 1
        with open(self.log.name, encoding = "utf-8", errors = "replace") as f, open(log, "a") as out:
            out.write(f"the warm process ended with {code}:\n{f.read()[-6000:]}")
        return code

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.log.close()


class WarmScripts:
    def __init__(
        self,
        folder,
        imports = ("unsloth",),
    ):
        self.folder, self.imports, self.servers = str(folder), imports, {}

    def start(self, script, args, env, cwd, log):
        """Like Popen([python, script, *args], env, cwd) with its output in the file `log`."""
        key = json.dumps(sorted((k, v) for k, v in env.items() if k not in PER_RUN))
        if key in self.servers and self.servers[key].process.poll() is not None:
            self.servers.pop(key).close()  # killed with an earlier run
        if key not in self.servers:
            self.servers[key] = _Server(self.imports, env, self.folder)
        server = self.servers[key]
        own = {k: env[k] for k in PER_RUN if k in env}
        run = dict(script = str(script), args = list(args), env = own, cwd = str(cwd), log = str(log))
        server.send(**run)
        return Run(server, str(log))

    def close(self):
        for server in self.servers.values():
            server.close()
        self.servers.clear()


def _run(run):
    import runpy
    import traceback

    os.setsid()
    out = os.open(run["log"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.dup2(out, 1)
    os.dup2(out, 2)
    os.chdir(run["cwd"])
    # The import may have changed the rest: unsloth turns UNSLOTH_PARALLEL into its other variables.
    os.environ.update(run["env"])
    script = run["script"]
    sys.argv, sys.path[0] = [script, *run["args"]], os.path.dirname(script)
    code = 0
    try:
        runpy.run_path(script, run_name = "__main__")
    except SystemExit as end:
        code = end.code if isinstance(end.code, int) else int(end.code is not None)
        if end.code is not None and not isinstance(end.code, int):
            print(end.code, file = sys.stderr)
    except BaseException:  # noqa: BLE001 - the test shows it
        traceback.print_exc()
        code = 1
    return code


def _serve(*imports):
    import importlib
    import threading

    from rank_zygote import _leave, _stop_tqdm_monitor

    answers = os.fdopen(os.dup(1), "w", buffering = 1)
    os.dup2(2, 1)
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for name in imports:
        importlib.import_module(name)
    _stop_tqdm_monitor()
    threads = threading.enumerate()
    assert len(threads) == 1, f"a fork would lose the threads these imports started: {threads}"
    for line in sys.stdin:
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            answers.close()
            os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
            _leave(_run(json.loads(line)))
        print(json.dumps({"pid": pid}), file = answers)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        print(json.dumps({"code": code}), file = answers)
    os._exit(0)


if __name__ == "__main__":
    _serve(*sys.argv[1:])
