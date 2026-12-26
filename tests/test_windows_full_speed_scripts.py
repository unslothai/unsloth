# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A script or notebook without a visible window keeps the fast cores, and so do its data workers."""

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / "unsloth" / "_windows_full_speed.py"
SPEC = importlib.util.spec_from_file_location("_windows_full_speed_alone", FILE)
W = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(W)

windows = pytest.mark.skipif(sys.platform != "win32", reason = "calls the Windows API")

CODE = """
import json, sys, time
from studio.backend.utils import windows_power as P


def state(_ = None):
    dll = P._kernel32()
    time.sleep(1)  # the parent asks right after the start
    return P._controlled(dll, dll.GetCurrentProcess())


class Rows:
    def __len__(self):
        return 2

    def __getitem__(self, i):
        return int(state())


if __name__ == "__main__":
    import unsloth
    from datasets import Dataset
    from torch.utils.data import DataLoader

    rows = Dataset.from_dict({"x": [0, 1]})
    print("SPEED", json.dumps({
        "battery": P.saving_power(),
        "script": state(),
        "loader": [bool(x) for batch in DataLoader(Rows(), num_workers = 2) for x in batch],
        "map": rows.map(lambda row: {"fast": state()}, num_proc = 2)["fast"][:],
    }))
"""


@windows
@pytest.mark.parametrize("switch", ["", "0"])
def test_import_unsloth_asks_for_the_fast_cores(switch, tmp_path):
    script = tmp_path / "script.py"
    script.write_text(CODE, encoding = "utf-8")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    environment["PYTHONPATH"] = os.getcwd()
    if switch:
        environment["UNSLOTH_WIN_NO_POWER_THROTTLE"] = switch
    run = subprocess.run(
        [sys.executable, str(script)],
        env = environment,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 1500,
        creationflags = subprocess.CREATE_NO_WINDOW,
    )
    line = [x for x in run.stdout.splitlines() if x.startswith("SPEED")]
    assert line, run.stdout[-2000:] + run.stderr[-3000:]
    seen = json.loads(line[0][6:])
    on_battery = seen.pop("battery")
    asked = not switch and not on_battery
    assert seen == {"script": asked, "loader": [asked] * 2, "map": [asked] * 2}


def test_workers_are_asked_for_once(monkeypatch):
    class Popen:
        def __init__(self, process):
            order.append(("started", process))

    order, asked = [], []
    monkeypatch.setitem(
        sys.modules, "multiprocessing.popen_spawn_win32", types.SimpleNamespace(Popen = Popen)
    )
    for _ in range(2):  # a second install does not wrap it again
        W._cover_workers("multiprocessing", asked.append)
    worker = Popen("w")
    assert order == [("started", "w")] and asked == [worker]
    W._cover_workers("no_such_package", asked.append)


def test_a_users_own_studio_module_is_not_run(monkeypatch, tmp_path):
    (tmp_path / "studio.py").write_text("raise SystemExit('ran')", encoding = "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [x for x in sys.modules if x.split(".")[0] == "studio"]:
        monkeypatch.delitem(sys.modules, name)
    covered = []
    monkeypatch.setattr(W, "sys", types.SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(
        W, "_cover_workers", lambda package, ask: covered.append((package, ask.__name__))
    )
    W.install()
    assert covered == [
        (x, "full_speed_without_window") for x in ("multiprocessing", "multiprocess")
    ]


@pytest.mark.skipif(sys.platform == "win32", reason = "other systems")
def test_other_systems_do_nothing(monkeypatch):
    monkeypatch.setattr(W, "_cover_workers", lambda *a: pytest.fail("off Windows"))
    W.install()
