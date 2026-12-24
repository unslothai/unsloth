# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

state = Path(os.environ["XDG_STATE_HOME"]) / "strata" / "launch"
state.mkdir(parents = True, exist_ok = True)
pidfile = state / "server.pid"
args = sys.argv[2:]
if "--stop" in args:
    time.sleep(float(os.environ.get("FAKE_STRATA_STOP_STALL", "0")))
    try:
        os.kill(int(pidfile.read_text(encoding = "utf-8")), signal.SIGTERM)
    except (OSError, ValueError):
        pass
    sys.exit(0)
port = args[args.index("--port") + 1]
key = os.environ[args[args.index("--api-key-env") + 1]]
(state / "run.engine.log").write_text("loading model\n", encoding = "utf-8")
server = subprocess.Popen(
    [
        sys.executable,
        str(Path(__file__).with_name("fake_engine_server.py")),
        "--port",
        port,
        "--model",
        "strata-model",
        "--requests",
        str(state / "requests.jsonl"),
    ],
    env = {**os.environ, "FAKE_ENGINE_KEY": key},
    start_new_session = True,
    stdout = subprocess.DEVNULL,
    stderr = subprocess.DEVNULL,
)
pidfile.write_text(str(server.pid), encoding = "utf-8")
for _ in range(100):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", int(port))) == 0:
            break
    time.sleep(0.05)
print(f"Serving on http://127.0.0.1:{port}")
