# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import psutil


WRAPPER = Path(__file__).resolve().parents[1] / "core/inference/strata_native_server.py"


class StrataNativeLifecycle(unittest.TestCase):
    def test_close_parent_pipe_after_detach(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = root / "fake strata.py"
            fixture.write_text(
                "import os, pathlib, psutil, socket, subprocess, sys, time\n"
                "root = pathlib.Path(__file__).parent\n"
                "if sys.argv[1] == 'serve':\n"
                "    s = socket.socket(); s.bind(('127.0.0.1', int(sys.argv[2]))); s.listen()\n"
                "    (root / 'pid').write_text(str(os.getpid()))\n"
                "    (root / 'port').write_text(str(s.getsockname()[1]))\n"
                "    while True:\n"
                "        s.accept()[0].close()\n"
                "        (root / 'observed').touch()\n"
                "elif '--stop' in sys.argv:\n"
                "    psutil.Process(int((root / 'pid').read_text())).kill()\n"
                "else:\n"
                "    subprocess.Popen([sys.executable, __file__, 'serve', sys.argv[-1]], stdin=subprocess.DEVNULL)\n"
                "    while not (root / 'port').exists(): time.sleep(.05)\n"
            )
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(WRAPPER),
                    sys.executable,
                    str(fixture),
                    "--",
                    "--port",
                    str(port),
                ],
                stdin = subprocess.PIPE,
            )
            try:
                for _ in range(100):
                    if (root / "observed").exists():
                        break
                    time.sleep(0.05)
                self.assertTrue(
                    (root / "observed").exists(), "wrapper never observed the detached listener"
                )
                child = psutil.Process(int((root / "pid").read_text()))
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout = 10), 0)
                for _ in range(50):
                    if not child.is_running() or child.status() == psutil.STATUS_ZOMBIE:
                        break
                    time.sleep(0.05)
                else:
                    self.fail("detached child survived closing the parent pipe")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if (root / "pid").exists():
                    try:
                        psutil.Process(int((root / "pid").read_text())).kill()
                    except psutil.NoSuchProcess:
                        pass


if __name__ == "__main__":
    unittest.main()
