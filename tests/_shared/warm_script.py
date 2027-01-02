# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Forks each run from a warm process that already imported unsloth, one per environment."""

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
    def __init__(self, server, log):
        self.server, self.log, self.pid, self.code = server, str(log), None, None

    def wait(self, timeout = None):
        end = None if timeout is None else time.monotonic() + timeout
        while self.code is None:
            answer = self.server.read(None if end is None else max(0, end - time.monotonic()))
            if answer is None:
                raise subprocess.TimeoutExpired(self.log, timeout)
            if not answer:
                self.code = self.server.ended(self.log)
                break
        return self.code

    def poll(self):
        try:
            return self.wait(0)
        except subprocess.TimeoutExpired:
            return None

    def kill(self):
        if self.poll() is not None:
            return
        if self.pid is None:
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
        self.runs = []

    def send(self, log, **run):
        self.runs.append(Run(self, log))
        run = dict(run, id = len(self.runs) - 1, log = str(log))
        self.process.stdin.write(json.dumps(run).encode() + b"\n")
        self.process.stdin.flush()
        return self.runs[-1]

    def read(self, timeout):
        """One answer, given to the run it is about, which may be another than the caller's."""
        if timeout is not None and not select.select([self.process.stdout], [], [], timeout)[0]:
            return None
        line = self.process.stdout.readline()
        answer = json.loads(line) if line else {}
        if answer:
            run = self.runs[answer["id"]]
            run.pid, run.code = answer["pid"], answer["code"]
        return answer

    def ended(self, log):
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
        most = None,
        per_run = (),
    ):
        self.folder, self.imports, self.most, self.servers = str(folder), imports, most, {}
        self.per_run = (*PER_RUN, *per_run)

    def start(self, script, args, env, cwd, log):
        key = json.dumps(sorted((k, v) for k, v in env.items() if k not in self.per_run))
        if key in self.servers and self.servers[key].process.poll() is not None:
            self.servers.pop(key).close()
        server = self.servers.pop(key, None)
        if server is None:
            while self.most and len(self.servers) >= self.most:
                self.servers.pop(next(iter(self.servers))).close()  # the one used longest ago
            server = _Server(self.imports, env, self.folder)
        self.servers[key] = server
        own = {k: env[k] for k in self.per_run if k in env}
        return server.send(log, script = str(script), args = list(args), env = own, cwd = str(cwd))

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
    if "torch" in sys.modules:
        # torch replaces its thread pool at the first use after a fork: two loader threads at once would abort.
        sys.modules["torch"].set_num_threads(sys.modules["torch"].get_num_threads())
    script = run["script"]
    sys.argv, sys.path[0] = [script, *run["args"]], os.path.dirname(script)
    code = 0
    try:
        runpy.run_path(script, run_name = "__main__")
    except SystemExit as end:
        code = end.code if isinstance(end.code, int) else int(end.code is not None)
        if end.code is not None and not isinstance(end.code, int):
            print(end.code, file = sys.stderr)
    except BaseException:  # noqa: BLE001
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
    asked = os.fdopen(os.dup(0), "rb", buffering = 0)  # select() does not see what a buffer holds
    running, more = {}, True
    while more or running:
        if more and select.select([asked], [], [], 0.02 if running else None)[0]:
            line = asked.readline()
            more = bool(line)
            if line:
                run = json.loads(line)
                sys.stdout.flush()
                sys.stderr.flush()
                pid = os.fork()
                if pid == 0:
                    answers.close()
                    asked.close()
                    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
                    _leave(_run(run))
                running[pid] = run["id"]
                print(json.dumps({"id": run["id"], "pid": pid, "code": None}), file = answers)
        for pid in list(running):
            # Without further requests nothing else is left to watch.
            done, status = os.waitpid(pid, os.WNOHANG if more else 0)
            if done:
                code = os.waitstatus_to_exitcode(status)
                print(json.dumps({"id": running.pop(pid), "pid": pid, "code": code}), file = answers)
    os._exit(0)


if __name__ == "__main__":
    _serve(*sys.argv[1:])
