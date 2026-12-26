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


@pytest.mark.parametrize("why", ["not approved", "no code"])
def test_nothing_is_installed_for_a_model_that(windows, monkeypatch, tmp_path, why):
    files = (
        {"config.json": "{}", "examples/plot.py": "import sklearn\n"}
        if why == "no code"
        else _MODEL
    )
    decision = _decision(tmp_path, monkeypatch, files)
    decision.blocked = why == "not approved"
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
        science,
        "add_what_model_code_imports",
        lambda d, status = None: asked.append(d) or "needs scipy",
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


@pytest.fixture(params = ["linux", "darwin"])
def unix(request, monkeypatch, tmp_path):
    """An environment of its own, with an installer that puts files there."""
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UV_OFFLINE"):
        monkeypatch.delenv(name, raising = False)
    site = tmp_path / "site"
    site.mkdir()
    fake = types.SimpleNamespace(
        platform = request.param, prefix = str(tmp_path), executable = sys.executable, modules = {}
    )
    monkeypatch.setattr(science, "sys", fake)
    monkeypatch.setattr(science, "_thread", None)
    monkeypatch.setattr(science, "_failed", {})
    monkeypatch.setattr(science, "_problem", "")

    def find(name):
        whole = not (site / name / "no __init__").exists()
        spec = types.SimpleNamespace(origin = name if whole else None)
        return spec if (site / name).is_dir() else None

    finder = types.SimpleNamespace(find_spec = find)
    machinery = types.SimpleNamespace(PathFinder = finder)
    monkeypatch.setattr(
        science,
        "importlib",
        types.SimpleNamespace(machinery = machinery, invalidate_caches = lambda: None),
    )
    state = types.SimpleNamespace(root = tmp_path, site = site, asked = [], code = 0, says = "")

    def run(command, **kwargs):
        state.asked.append([part for part in command if "==" in part or part in ("scipy", "numba")])
        state.command = command
        for name, package in science._REFUSED.items():
            if any(re.match(rf"{package}\b", part) for part in command) and state.code == 0:
                (site / name).mkdir(exist_ok = True)
        return subprocess.CompletedProcess(command, state.code, state.says)

    monkeypatch.setattr(science.subprocess, "run", run)
    return state


def test_linux_and_mac_get_the_packages_too(unix):
    assert science.add_what_code_imports("import sklearn, librosa, pythoncom") is None
    assert science.add_what_code_imports("import sklearn\nax.contourf(z)") is None
    version = "1.7.1" if sys.version_info < (3, 14) else "1.7.2"
    assert unix.asked == [["librosa==0.11.0", f"scikit-learn=={version}"]]
    assert not (unix.root / science._UNFINISHED).exists()


@pytest.mark.parametrize(
    "code, folders",
    [
        ("from sentence_transformers import SentenceTransformer", {"scipy", "sklearn"}),
        ("import whisper", {"numba"}),
        ("import pandas", set()),
    ],
)
def test_code_that_uses_a_package_through_another_one_gets_it(unix, code, folders):
    science.add_what_code_imports(code)
    assert {path.name for path in unix.site.iterdir()} == folders


@pytest.mark.parametrize(
    "output, folder",
    [
        ("ModuleNotFoundError: No module named 'sklearn'", "sklearn"),
        ("ModuleNotFoundError: No module named 'scipy.stats'", "scipy"),
        ("ImportError: Missing optional dependency 'scipy'.  Use pip or conda", "scipy"),
        ("ParakeetFeatureExtractor requires the librosa library but it was not found", "librosa"),
        ("ParakeetFeatureExtractor requires the librosa library. But that was not", "librosa"),
        (
            "ImportError: sklearn.metrics.f needs scikit-learn, which Unsloth Studio does not install",
            "sklearn",
        ),
    ],
)
def test_after_code_failed_the_model_is_told_to_run_it_again(unix, output, folder):
    hint = science.add_what_a_run_lacked(f"Exit code 1:\n{output}\n")
    assert "installed now. Run the same code again" in hint
    assert [path.name for path in unix.site.iterdir()] == [folder]
    assert (
        science.add_what_a_run_lacked(output) == ""
    ), "the package is there: the fault is another one"


def test_other_failures_install_nothing(unix):
    assert science.add_what_a_run_lacked("No module named 'numbers2'\nscipy is not installed") == ""
    assert unix.asked == []


@pytest.mark.parametrize("how", ["offline", "no network"])
def test_without_a_network_the_message_has_the_command_and_there_is_one_try(unix, monkeypatch, how):
    unix.code, unix.says = 1, "error: Failed to fetch https://pypi.org/simple/scipy/"
    if how == "offline":
        monkeypatch.setenv("UV_OFFLINE", "1")
    for _ in range(3):
        hint = science.add_what_a_run_lacked("No module named 'scipy'")
        assert "or run: " in hint and "install" in hint and "scipy" in hint
        assert ("offline mode is on" if how == "offline" else "Failed to fetch") in hint
        assert "scipy" in science.fetch("scipy")
        assert science.add_what_code_imports("import scipy") is None, "the code still runs"
    assert len(unix.asked) == (0 if how == "offline" else 1)


def test_an_install_that_was_cut_off_is_done_again(unix, monkeypatch):
    from core.inference import diffusion_nvfp4_install

    monkeypatch.setattr(
        diffusion_nvfp4_install, "installed_distributions", lambda: {"joblib": "1.5.3"}
    )
    (unix.root / science._UNFINISHED).write_text("scikit-learn\njoblib")
    for name in ("sklearn", "scipy"):
        (unix.site / name).mkdir()
    assert science._installed("scipy") and not science._installed("sklearn")
    assert science.fetch("scipy") is None and unix.asked == []
    assert science.fetch("sklearn") is None
    if any("uv" in Path(part).name for part in unix.command[:1]):
        assert "--reinstall-package=scikit-learn" in unix.command
        assert "--reinstall-package=joblib" in unix.command
    assert science._installed("sklearn")


def test_a_failed_install_leaves_its_mark_only_on_what_was_absent(unix, monkeypatch):
    from core.inference import diffusion_nvfp4_install

    monkeypatch.setattr(
        diffusion_nvfp4_install, "installed_distributions", lambda: {"scipy": "1.18.1"}
    )
    (unix.site / "scipy").mkdir()

    def half(command, **kwargs):
        (unix.site / "sklearn").mkdir()
        return subprocess.CompletedProcess(command, 1, "No space left on device")

    monkeypatch.setattr(science.subprocess, "run", half)
    assert science.fetch("sklearn")
    assert science._installed("scipy") and not science._installed("sklearn")
    assert science._unfinished() == {"scikit-learn"}


def test_after_a_network_failure_the_command_of_the_message_is_enough(unix, monkeypatch):
    from core.inference import diffusion_nvfp4_install

    monkeypatch.setattr(diffusion_nvfp4_install, "installed_distributions", lambda: {})
    unix.code = 1
    assert "or run: " in science.fetch("librosa")
    (unix.site / "librosa").mkdir()  # the user ran it
    assert science.fetch("librosa") is None


def test_a_later_install_also_repairs_the_others_that_were_cut_off(unix, monkeypatch):
    from core.inference import diffusion_nvfp4_install

    monkeypatch.setattr(
        diffusion_nvfp4_install, "installed_distributions", lambda: {"joblib": "1.5.3"}
    )
    (unix.root / science._UNFINISHED).write_text("joblib\nlibrosa\nnumba\nscipy")
    (unix.site / "librosa").mkdir()
    assert science.fetch("scipy") is None
    assert "librosa==0.11.0" in unix.command
    assert unix.command[-1] == "joblib" and not any("numba" in part for part in unix.command)
    assert science._installed("librosa") and not (unix.root / science._UNFINISHED).exists()


def test_a_folder_that_an_uninstall_left_is_not_a_package(unix):
    (unix.site / "scipy" / "no __init__").mkdir(parents = True)
    assert not science._installed("scipy")


def test_pip_repairs_an_install_that_was_cut_off(unix, monkeypatch):
    """uv has --reinstall-package. pip is content once the metadata is there."""
    from core.inference import cosmos_guardrail_install

    folders = [
        unix.root / name for name in ("scikit_learn-1.7.1.dist-info", "scipy-1.18.1.dist-info")
    ]
    for folder in folders:
        folder.mkdir()
    monkeypatch.setattr(sys, "path", [*sys.path, str(unix.root)])
    monkeypatch.setattr(cosmos_guardrail_install, "_uv", lambda: None)
    (unix.root / science._UNFINISHED).write_text("scikit-learn")
    (unix.site / "sklearn").mkdir()
    assert science.fetch("sklearn") is None and len(unix.asked) == 1
    assert [folder.exists() for folder in folders] == [False, True]


_PROCESS = """
import sys, time, types
from pathlib import Path
from core.inference import science_packages as science
root, site = Path(sys.argv[1]), Path(sys.argv[1]) / "site"
science.sys = types.SimpleNamespace(platform = "linux", prefix = str(root), modules = {})
find = lambda name: types.SimpleNamespace(origin = name) if (site / name).is_dir() else None
science.importlib = types.SimpleNamespace(
    machinery = types.SimpleNamespace(PathFinder = types.SimpleNamespace(find_spec = find)),
    invalidate_caches = lambda: None,
)
def run(names, again = ()):
    with open(root / "log", "a") as log:
        log.write("start\\n")
        log.flush()
        (site / "scipy").mkdir()
        time.sleep(1)
        log.write("end\\n")
    return True, ""
science._run_installer = run
print(science.fetch("scipy"), science._installed("scipy"))
"""


def test_several_processes_install_once(tmp_path):
    import os

    (tmp_path / "site").mkdir()
    backend = str(Path(__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": backend}
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UV_OFFLINE"):
        env.pop(name, None)
    runs = [
        subprocess.Popen(
            [sys.executable, "-c", _PROCESS, str(tmp_path)],
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            text = True,
            env = env,
        )
        for _ in range(4)
    ]
    for run in runs:
        out, err = run.communicate(timeout = 120)
        assert out.split()[-2:] == ["None", "True"], err[-2000:]
    assert (tmp_path / "log").read_text().split() == ["start", "end"]


def _transformers(unix, monkeypatch, model_type):
    models = unix.root / "transformers" / "models"
    (models / "parakeet").mkdir(parents = True)
    (models / "parakeet" / "feature_extraction_parakeet.py").write_text(
        'if is_librosa_available():\n    import librosa\n@requires(backends=("torch", "librosa"))\nclass A: pass\n'
    )
    (models / "maskformer").mkdir()
    (models / "maskformer" / "modeling_maskformer.py").write_text(
        "if is_scipy_available():\n    from scipy.optimize import linear_sum_assignment\n"
    )
    (models / "qwen2_audio").mkdir()
    (models / "qwen2_audio" / "modeling_qwen2_audio.py").write_text(
        '"""\n>>> import librosa\n"""\n'
    )
    find = science.importlib.machinery.PathFinder.find_spec
    folder = types.SimpleNamespace(submodule_search_locations = [str(models.parent)])
    monkeypatch.setattr(
        science.importlib.machinery.PathFinder,
        "find_spec",
        lambda name: folder if name == "transformers" else find(name),
    )
    repo = unix.root / "repo"
    repo.mkdir()
    (repo / "config.json").write_text(f'{{"model_type": "{model_type}"}}')
    return [str(repo), None]


@pytest.mark.parametrize(
    "model_type, folders",
    [
        ("parakeet_ctc", ["librosa"]),
        ("maskformer", ["scipy"]),
        ("qwen2_audio", []),
        ("llama", []),
    ],
)
def test_a_model_of_transformers_gets_what_its_files_import(unix, monkeypatch, model_type, folders):
    targets, said = _transformers(unix, monkeypatch, model_type), []
    assert science.add_what_model_types_import(targets, None, said.append) is None
    assert [path.name for path in unix.site.iterdir()] == folders
    assert bool(said) == bool(folders) and all("Installing" in text for text in said)


def test_transformers_hears_of_a_package_that_another_process_installed(unix, monkeypatch):
    targets = _transformers(unix, monkeypatch, "parakeet_ctc")
    utils = types.ModuleType("u")
    utils._librosa_available = utils._scipy_available = False  # 4.57
    lazy = types.ModuleType("transformers.models.parakeet")
    lazy._object_missing_backend = {"A": ["librosa"], "B": ["librosa", "scipy"]}
    science.sys.modules.update({"transformers.utils.import_utils": utils, "p": lazy})
    (unix.site / "librosa").mkdir()
    assert science.add_what_model_types_import(targets, None) is None and unix.asked == []
    assert lazy._object_missing_backend == {"B": ["scipy"]}
    assert utils._librosa_available and not utils._scipy_available


@pytest.mark.parametrize("model_type, refused", [("parakeet_ctc", True), ("maskformer", False)])
def test_without_a_network_only_a_model_that_cannot_load_is_refused(
    unix, monkeypatch, model_type, refused
):
    targets = _transformers(unix, monkeypatch, model_type)
    unix.code = 1
    refusal = science.add_what_model_types_import(targets, None)
    assert bool(refusal) is refused
    assert not refused or "or run: " in refusal


def test_model_code_on_linux_says_what_is_missing(unix, monkeypatch, tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    decision = _decision(folder, monkeypatch, _MODEL)
    unix.code = 1
    said = science.add_what_model_code_imports(decision)
    assert "scipy" in said and "or run: " in said and "numba" not in said


@pytest.mark.parametrize("worker", ["inference", "export", "training"])
def test_every_worker_looks_at_the_model_type(monkeypatch, worker):
    import importlib
    from utils import security

    module = importlib.import_module(f"core.{worker}.worker")
    allowed = types.SimpleNamespace(blocked = False)
    monkeypatch.setattr(security, "evaluate_file_security", lambda *a, **k: allowed)
    monkeypatch.setattr(science, "add_what_model_types_import", lambda *a, **k: "needs librosa")
    if worker == "training":
        config = {"model_name": "a/b", "is_embedding": True}
        assert module._model_load_security_error(config, "a/b", None) == {"error": "needs librosa"}
        return
    gates = getattr(
        module, "_run_security_gates" if worker == "inference" else "_run_export_security_gates"
    )
    replies = []
    queue = types.SimpleNamespace(put = replies.append)
    options = {"trust_remote_code": False, "hf_token": None, "approved_fingerprint": None}
    assert gates(["a/b"], resp_queue = queue, **options) is False
    assert replies[-1]["message"] == "needs librosa"


def test_both_tools_ask_after_a_failure():
    from core.inference import tools
    for tool in (tools._python_exec, tools._bash_exec):
        source = inspect.getsource(tool)
        assert "if proc.returncode != 0:\n            hint += add_what_a_run_lacked(" in source


def test_every_process_of_studio_gets_the_stand_ins():
    """Loaded by path, as unsloth itself would import torch."""
    import os

    code = (
        "import sys\n"
        "from utils.native_path_leases import run_without_native_path_secret as child\n"
        "child(lambda: None)\n"
        "finder = next(f for f in sys.meta_path if hasattr(f, 'unsloth_without_scipy'))\n"
        "print(finder.fetch_with.__func__.__globals__['_fetch'].__name__, 'torch' in sys.modules)\n"
    )
    backend = Path(__file__).parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(backend), str(backend.parents[1])])}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd = backend, env = env, capture_output = True, text = True
    )
    if sys.platform == "win32":
        pytest.skip("Windows asks before it installs, in the chat only")
    assert done.stdout.split() == ["_fetch_science_package", "False"], done.stderr[-2000:]
