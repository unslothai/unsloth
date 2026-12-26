# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""SyntheticDataKit's server ends with the Python process that started it, and only then (a stub stands in for vLLM)."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import unsloth.dataprep.synthetic as synthetic
from unsloth.dataprep.synthetic import SyntheticDataKit

pytestmark = pytest.mark.skipif(os.name == "nt", reason = "the stub server is a POSIX script")
linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "only Linux can tie a process to its parent"
)

# Leader plus one "engine" child, like `vllm serve`. The child writes the pids once its handlers are set.
STUB = """#!{python} -S
import http.server, os, signal, subprocess, sys, time
engine = subprocess.Popen([sys.executable, "-S", "-c", '''
import os, signal, time
if os.environ.get("STUBBORN"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(os.environ["PIDS"] + ".tmp", "w") as f:
    f.write(f"{{os.getppid()}} {{os.getpid()}}")
os.replace(os.environ["PIDS"] + ".tmp", os.environ["PIDS"])
time.sleep(300)
'''])
def stop(*_):
    engine.terminate()
    os._exit(0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if os.environ.get("STUBBORN") == "all" else stop)
while not os.path.exists(os.environ["PIDS"]):
    time.sleep(0.02)
if os.environ.get("NEVER_READY"):
    time.sleep(300)
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()
server = http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler)
print("Starting vLLM API server on", flush = True)
server.serve_forever()
"""

# The real module without the rest of Unsloth, so that a fresh interpreter starts in a few seconds.
PRELUDE = """
import logging, os, signal, sys, threading, time, types
for name, path in {packages!r}.items():
    module = sys.modules[name] = types.ModuleType(name)
    module.__path__ = [path]
class Loaded:
    @staticmethod
    def from_pretrained(*args, **kwargs): return object()
sys.modules["transformers"].AutoConfig = sys.modules["transformers"].AutoTokenizer = Loaded
sys.modules["unsloth_zoo.log"].logger = logging.getLogger("stub")
sys.modules["unsloth.device_type"].clean_gpu_cache = lambda: None
import unsloth.dataprep.synthetic as synthetic
deleted = []
synthetic._load_vllm_utils = lambda: (lambda **k: {{}}, lambda **k: None, lambda **k: deleted.append(1))
def make(): return synthetic.SyntheticDataKit(model_name = "some/model")
"""


def _running(pid):
    import psutil
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _all_end(pids, timeout = 20):
    deadline = time.monotonic() + timeout
    while any(_running(pid) for pid in pids):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.fixture
def run_script(tmp_path, monkeypatch):
    root = Path(synthetic.__file__).resolve().parents[1]
    packages = {
        "unsloth": str(root),
        "unsloth.dataprep": str(root / "dataprep"),
        "unsloth.device_type": "",
        "unsloth_zoo": "",
        "unsloth_zoo.log": "",
        "transformers": "",
    }
    (tmp_path / "vllm").write_text(STUB.format(python = sys.executable))
    (tmp_path / "vllm").chmod(0o755)
    pids_file = tmp_path / "pids"
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PIDS", str(pids_file))

    def _run(code, **env):
        script = PRELUDE.format(packages = packages) + code
        done = subprocess.run(
            [sys.executable, "-c", script],
            env = {**os.environ, **env},
            capture_output = True,
            text = True,
            timeout = 240,
        )
        assert pids_file.exists(), done.stderr
        return [int(pid) for pid in pids_file.read_text().split()], done

    yield _run
    if pids_file.exists():
        for pid in pids_file.read_text().split():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass


@pytest.mark.parametrize(
    "code",
    [
        pytest.param("kit = make(); sys.keep = [kit]", id = "normal-exit-kit-still-referenced"),
        pytest.param("sys.keep = make(); raise ValueError", id = "uncaught-exception"),
        pytest.param(
            "kit = make(); os.kill(os.getpid(), signal.SIGKILL)", id = "kill-9", marks = linux_only
        ),
        pytest.param(
            "kit = make(); os.kill(os.getpid(), signal.SIGTERM)", id = "sigterm", marks = linux_only
        ),
        pytest.param("kit = make(); os._exit(1)", id = "os-exit", marks = linux_only),
    ],
)
def test_no_server_outlives_the_process(run_script, code):
    pids, _ = run_script(code)
    assert _all_end(pids)


def test_an_interrupted_start_stops_the_server_at_once(run_script):
    # As in a notebook, where the kernel lives on and keeps the traceback of the last error.
    pids, done = run_script(
        """
def interrupt():
    while not os.path.exists(os.environ["PIDS"]): time.sleep(0.02)
    time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGINT)
threading.Thread(target = interrupt).start()
try:
    make()
except KeyboardInterrupt as error:
    sys.last_value = error
import subprocess
leader = open(os.environ["PIDS"]).read().split()[0]
state = subprocess.run(["ps", "-o", "stat=", "-p", leader], capture_output = True, text = True).stdout
print("LEADER", state.strip() or "gone", flush = True)
""",
        NEVER_READY = "1",
    )
    assert "LEADER gone" in done.stdout, done.stderr
    assert _all_end(pids)


def test_an_engine_that_ignores_sigterm_ends_with_cleanup(run_script):
    pids, done = run_script("kit = make(); kit.cleanup(); os._exit(0)", STUBBORN = "1")
    assert done.returncode == 0
    assert _all_end(pids)


def test_an_interrupted_cleanup_still_ends_the_server(run_script):
    pids, done = run_script(
        """
kit = make()
threading.Timer(1, os.kill, (os.getpid(), signal.SIGINT)).start()
try:
    kit.cleanup()
except KeyboardInterrupt:
    print("INTERRUPTED", flush = True)
""",
        STUBBORN = "all",
    )
    assert "INTERRUPTED" in done.stdout, done.stderr
    assert _all_end(pids)


def test_a_forked_child_does_not_stop_the_server(run_script):
    _, done = run_script(
        """
kit = make()
pid = os.fork()
if pid == 0: sys.exit(0)
os.waitpid(pid, 0)
time.sleep(0.5)
print("ANSWERS", kit.check_vllm_status(kit.port), kit.vllm_process.poll(), flush = True)
"""
    )
    assert "ANSWERS True None" in done.stdout, done.stderr


def test_a_server_made_in_a_worker_thread_outlives_the_thread(run_script):
    _, done = run_script(
        """
kits = []
thread = threading.Thread(target = lambda: kits.append(make()))
thread.start(); thread.join()
time.sleep(1)
print("ANSWERS", kits[0].check_vllm_status(kits[0].port), kits[0].vllm_process.poll(), flush = True)
"""
    )
    assert "ANSWERS True None" in done.stdout, done.stderr


class _Stopped:
    pid = -1

    def terminate(self): ...

    def wait(self, timeout = None): ...


def test_cleanup_tears_down_vllm_only_once(monkeypatch):
    killed, deleted = [], []
    monkeypatch.setattr(synthetic.os, "killpg", lambda *args: killed.append(args))
    kit = SyntheticDataKit.__new__(SyntheticDataKit)
    kit.vllm_process = _Stopped()
    # delete_vllm ends in torch.distributed.destroy_process_group().
    kit._delete_vllm = lambda llm: deleted.append(llm)
    kit.cleanup()
    kit.cleanup()
    del kit
    assert deleted == [None]
    # A process group of -1 would be every process of the user.
    assert killed == []
