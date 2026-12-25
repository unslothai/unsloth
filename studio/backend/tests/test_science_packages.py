# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import ntpath
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from core.inference import science_packages as science


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(science, "sys", types.SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(science, "_thread", None)
    monkeypatch.setattr(science, "_failed", {})
    monkeypatch.setattr(science, "smart_app_control_is_on", lambda: False)
    present, asked = set(), []
    monkeypatch.setattr(science, "_installed", lambda name: name in present)

    def install(names):
        asked.append(names)
        present.update(names)

    monkeypatch.setattr(science, "_install", install)
    return asked


@pytest.mark.parametrize(
    "code, names",
    [
        ("import scipy.io\nscipy.io.loadmat(path)", {"scipy"}),
        ("def f():\n    from sklearn.linear_model import Ridge", {"sklearn"}),
        ("import numpy as np, scipy as sp; import librosa", {"scipy", "librosa"}),
        ('python -c "import numba"', {"numba"}),
        ("import numpy\nprint('scipy')\n# import scipy", set()),
        ("import sklearnex\nfrom .scipy import x", set()),
        ("print('import scipy is a text')", set()),
        ('doc = """\nimport scipy\n"""\nimport numba', {"numba"}),
        ("import scipy\nprint(", {"scipy"}),
        ("import matplotlib.pyplot as plt\nplt.contourf(x, y, z)", {"contourpy"}),
        ('python -c "import matplotlib.pyplot as plt; plt.contour(x, y, z)"', {"contourpy"}),
        ("ax = plt.axes(projection = '3d')\nax.contour3D(x, y, z, 50)", {"contourpy"}),
        ("from matplotlib.pyplot import *\ncontourf(x, y, z)", {"contourpy"}),
        ("from matplotlib.pyplot import contourf as cf\ncf(x, y, z)", {"contourpy"}),
        (
            "from sklearn.inspection import DecisionBoundaryDisplay as D\nD.from_estimator(model, x)",
            {"sklearn", "contourpy"},
        ),
        ("import matplotlib.pyplot as plt\nplt.tricontourf(x, y, z)", set()),
        ("import win32com.client\nfrom win32api import Beep", {"pythoncom"}),
        ("from win32 import win32gui", {"pythoncom"}),
        ("from mcp.server.mcpserver import MCPServer", {"pythoncom"}),
        ("import cv2\nc, _ = cv2.findContours(a, 1, 2)\ncv2.drawContours(a, c, -1, 0)", set()),
        ("for contour in contours:\n    print(cv2.contourArea(contour))", set()),
    ],
)
def test_what_code_imports(code, names):
    assert science._imported(code) == names


def test_the_chat_gets_the_version_that_studio_fixes_for_windows():
    from packaging.requirements import Requirement

    file = Path(__file__).parents[1] / "requirements" / "single-env" / "constraints.txt"
    fixed = {
        row.name: {spec.version for spec in row.specifier}
        for row in map(Requirement, re.findall(r"(?m)^\S+==.*win32.*$", file.read_text("utf-8")))
    }
    limited = [Requirement(value) for value in science._PACKAGES.values() if "<=" in value]
    assert limited
    for asked in limited:
        assert {spec.version for spec in asked.specifier} == fixed[asked.name]


def test_installs_once_and_only_what_is_missing(windows):
    science.add_what_code_imports("import sklearn, scipy")
    science.add_what_code_imports("import sklearn")
    science.add_what_code_imports("import numpy")
    assert windows == [["scipy", "sklearn"]]


def test_reads_the_script_a_command_runs(windows, tmp_path):
    (tmp_path / "fit.py").write_text("from sklearn import svm\n", encoding = "utf-8")
    science.add_what_code_imports("cd . && python fit.py other.py", str(tmp_path))
    assert windows == [["sklearn"]]


@pytest.mark.parametrize(
    "command, script",
    [
        ('python "my fit.py"', "my fit.py"),
        ("python 'my fit.py' --out x", "my fit.py"),
        ('python "{folder}/fit.py"', "fit.py"),
        ('echo "a" && python "my fit.py"', "my fit.py"),
        ('cmd /c "python fit.py"', "fit.py"),
    ],
)
def test_a_quoted_path_may_have_spaces(windows, tmp_path, command, script):
    folder = tmp_path / "Jane Doe"
    folder.mkdir()
    (folder / script).write_text("import scipy\n", encoding = "utf-8")
    science.add_what_code_imports(command.format(folder = folder), str(folder))
    assert windows == [["scipy"]]


@pytest.mark.parametrize(
    "command, script",
    [
        ("cd analysis && python fit.py", r"analysis\fit.py"),
        ('cd "my analysis"; python fit.py', r"my analysis\fit.py"),
        ("cd a\ncd b\npython fit.py", r"a\b\fit.py"),
        ("cd a && cd .. && python fit.py", "fit.py"),
        ("(cd a && python fit.py)", r"a\fit.py"),
        (r"cd /d C:\Sandbox\chat\a && python fit.py", r"a\fit.py"),
        ("cd /c/Sandbox/chat/a && python fit.py", r"a\fit.py"),
        ("python /c/Sandbox/chat/a/fit.py", r"a\fit.py"),
    ],
)
def test_a_command_may_change_the_folder_first(monkeypatch, command, script):
    monkeypatch.setattr(science, "os", types.SimpleNamespace(path = ntpath))
    paths = science._scripts(command, r"C:\Sandbox\chat")
    assert (r"C:\Sandbox\chat" + "\\" + script).lower() in [path.lower() for path in paths]


@pytest.mark.parametrize("text", ["A", "\n", "cd ", " ", '"'])
def test_a_long_command_is_read_quickly(text):
    start = time.monotonic()
    assert science._scripts("echo " + text * 60_000, "chat") == []
    assert time.monotonic() - start < 5


def test_other_systems_install_nothing(windows, monkeypatch):
    monkeypatch.setattr(science, "sys", types.SimpleNamespace(platform = "linux"))
    science.add_what_code_imports("import scipy")
    assert windows == []


def test_a_cancelled_chat_does_not_wait_and_the_install_goes_on(windows, monkeypatch):
    done, go = threading.Event(), threading.Event()
    monkeypatch.setattr(science, "_install", lambda names: (go.wait(20), done.set()))
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    start = time.monotonic()
    science.add_what_code_imports("import scipy", cancel_event = cancel)
    assert time.monotonic() - start < 10 and not done.is_set()
    go.set()
    assert done.wait(10)


def test_with_smart_app_control_on_the_code_does_not_run(windows, monkeypatch):
    monkeypatch.setattr(science, "smart_app_control_is_on", lambda: True)
    assert "scikit-learn" in science.add_what_code_imports("from sklearn import svm")
    assert science.add_what_code_imports("import numpy") is None
    assert windows == []


def test_with_smart_app_control_on_contour_plots_still_get_their_package(windows, monkeypatch):
    monkeypatch.setattr(science, "smart_app_control_is_on", lambda: True)
    assert science.add_what_code_imports("ax.contour(z)") is None
    assert windows == [["contourpy"]]
    refusal = science.add_what_code_imports("import scipy\nax.contour(z)")
    assert "scipy" in refusal and "contourpy" not in refusal


@pytest.mark.parametrize("fails", ["exit code", "exception"])
def test_a_failed_install_lets_the_code_run_and_waits_before_the_next_try(monkeypatch, fails):
    monkeypatch.setattr(
        science, "sys", types.SimpleNamespace(platform = "win32", executable = sys.executable)
    )
    monkeypatch.setattr(science, "_thread", None)
    monkeypatch.setattr(science, "_failed", {})
    monkeypatch.setattr(science, "_installed", lambda name: False)
    monkeypatch.setattr(science, "smart_app_control_is_on", lambda: False)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if fails == "exception":
            raise OSError("no network")
        return subprocess.CompletedProcess(command, 1, "no network")

    monkeypatch.setattr(science.subprocess, "run", run)
    science.add_what_code_imports("import sklearn")
    science.add_what_code_imports("import sklearn")
    assert len(commands) == 1
    assert commands[0][-1] == "scikit-learn" and "-c" in commands[0]


@pytest.mark.parametrize("why", ["hidden here", "no constraints file"])
def test_an_install_that_changes_nothing_is_not_repeated(monkeypatch, why):
    from core.inference import diffusion_nvfp4_install

    monkeypatch.setattr(
        science, "sys", types.SimpleNamespace(platform = "win32", executable = sys.executable)
    )
    monkeypatch.setattr(science, "_thread", None)
    monkeypatch.setattr(science, "_failed", {})
    monkeypatch.setattr(science, "smart_app_control_is_on", lambda: False)
    monkeypatch.setitem(science._PACKAGES, "not_a_package", "not-a-package")
    monkeypatch.setitem(sys.modules, "not_a_package", None)
    tries = []

    def write(pins):
        tries.append(pins)
        if why == "no constraints file":
            raise OSError(28, "No space left on device")
        return "none.txt"

    monkeypatch.setattr(diffusion_nvfp4_install, "_write_constraints", write)
    monkeypatch.setattr(
        science.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 0, "Audited 1")
    )
    cancel = threading.Event()
    timer = threading.Timer(20, cancel.set)
    timer.start()
    science.add_what_code_imports("import not_a_package", cancel_event = cancel)
    timer.cancel()
    assert not cancel.is_set() and len(tries) == 1


def test_a_package_this_process_hides_counts_as_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert science._installed("numpy")
    assert not science._installed("not_a_package")


def test_studio_opens_only_scripts_of_the_chats_folder(windows, monkeypatch):
    opened = []
    monkeypatch.setattr(science, "os", types.SimpleNamespace(path = ntpath))
    monkeypatch.setattr(
        science, "open", lambda path, **k: opened.append(path) or 1 / 0, raising = False
    )
    folder = r"C:\Sandbox\chat"
    for command in (
        r"python \\server\share\x.py",
        "python //server/share/x.py",
        r"python \\?\UNC\server\share\x.py",
        r"python C:\Users\me\x.py",
        r"python ..\chat2\x.py",
        "python /c/Users/me/x.py",
    ):
        science.add_what_code_imports(command, folder)
    assert opened == []
    for command in (
        r'python "\\server\my share\x.py"',
        r'python "C:\Users\Jane Doe\x.py"',
        r"cd \\server\share && python x.py",
        "cd //server/share && python x.py",
        r"cd C:\Users\me && python x.py",
        "cd a && cd ../../chat2 && python x.py",
    ):
        assert all(path.startswith(folder + "\\") for path in science._scripts(command, folder))
    for command in ("python sub/fit.py", r"python c:\sandbox\CHAT\sub\fit.py"):
        with pytest.raises(ZeroDivisionError):
            science.add_what_code_imports(command, folder)
    assert [path.lower() for path in opened] == [r"c:\sandbox\chat\sub\fit.py"] * 2


def test_both_tools_ask_first():
    from core.inference import tools
    for tool, starts in ((tools._python_exec, "_open_script("), (tools._bash_exec, "_shell_argv(")):
        source = inspect.getsource(tool)
        assert source.index("add_what_code_imports(") < source.index(starts)


_MODEL = {
    "config.json": '{"auto_map": {"AutoModel": "modeling_x.X"}}',
    "modeling_x.py": "from .helper import y\ntry:\n    import numba\nexcept ImportError:\n    pass\nclass X: pass\n",
    "helper.py": "def y():\n    import scipy.signal\n",
    "examples/plot.py": "import sklearn\n",
}


def _decision(tmp_path, monkeypatch, files):
    from utils.security import consent
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / name).write_text(text, encoding = "utf-8")
    return consent.evaluate_remote_code_consent_for_targets([str(tmp_path)], trust_remote_code = True)


def test_the_code_a_model_brings_gets_its_packages(windows, monkeypatch, tmp_path):
    decision = _decision(tmp_path, monkeypatch, _MODEL)
    assert not decision.blocked
    assert science.add_what_model_code_imports(decision) is None
    assert windows == [["numba", "scipy", "sklearn"]]


def test_with_smart_app_control_on_such_a_model_says_why(windows, monkeypatch, tmp_path):
    monkeypatch.setattr(science, "smart_app_control_is_on", lambda: True)
    said = science.add_what_model_code_imports(_decision(tmp_path, monkeypatch, _MODEL))
    assert "needs scipy, which" in said and "Smart App Control" in said and "pip" not in said
    assert windows == []


def test_with_smart_app_control_on_other_models_load(windows, monkeypatch, tmp_path):
    monkeypatch.setattr(science, "smart_app_control_is_on", lambda: True)
    files = {**_MODEL, "helper.py": "import torch\n"}
    assert science.add_what_model_code_imports(_decision(tmp_path, monkeypatch, files)) is None


@pytest.mark.parametrize("why", ["not approved", "no code", "linux"])
def test_nothing_is_installed_for_a_model_that(windows, monkeypatch, tmp_path, why):
    files = (
        {"config.json": "{}", "examples/plot.py": "import sklearn\n"}
        if why == "no code"
        else _MODEL
    )
    decision = _decision(tmp_path, monkeypatch, files)
    decision.blocked = why == "not approved"
    if why == "linux":
        monkeypatch.setattr(science, "sys", types.SimpleNamespace(platform = "linux"))
    assert science.add_what_model_code_imports(decision) is None
    assert windows == []


@pytest.mark.parametrize("worker", ["inference", "export", "training"])
def test_every_worker_asks_after_the_approval_and_reports_the_refusal(monkeypatch, worker):
    import importlib

    from utils import security

    module = importlib.import_module(f"core.{worker}.worker")
    asked = []
    decision = types.SimpleNamespace(blocked = False)
    monkeypatch.setattr(
        security, "evaluate_remote_code_consent_for_targets", lambda *a, **k: decision
    )
    monkeypatch.setattr(
        security, "evaluate_file_security", lambda *a, **k: types.SimpleNamespace(blocked = False)
    )
    monkeypatch.setattr(
        science, "add_what_model_code_imports", lambda d: asked.append(d) or "needs scipy"
    )
    if worker == "training":
        config = {"model_name": "a/b", "trust_remote_code": True, "is_embedding": True}
        assert module._model_load_security_error(config, "a/b", None) == {"error": "needs scipy"}
    else:
        replies = []
        gates = (
            module._run_security_gates
            if worker == "inference"
            else module._run_export_security_gates
        )
        options = {"trust_remote_code": True, "hf_token": None, "approved_fingerprint": None}
        queue = types.SimpleNamespace(put = replies.append)
        assert gates(["a/b"], resp_queue = queue, **options) is False
        assert replies[-1]["success"] is False and replies[-1]["message"] == "needs scipy"
    assert asked == [decision]
