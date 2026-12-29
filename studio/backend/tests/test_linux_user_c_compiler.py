# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import logging
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from core import _linux_cc

_INSTALL_SCRIPT = Path(__file__).resolve().parents[2] / "install_python_stack.py"
_log = logging.getLogger("test_linux_cc")


# The shim path needs os.getuid and /bin/sh; on Windows the product code never reaches it (test_non_linux_is_a_no_op).
posix_shim = pytest.mark.skipif(os.name == "nt", reason = "writes and runs a POSIX shell shim")


def _which_only(monkeypatch, tools: dict):
    monkeypatch.setattr(_linux_cc.shutil, "which", lambda name: tools.get(name))


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("CC", raising = False)
    monkeypatch.delenv(_linux_cc.USER_CC_FALLBACK_ENV, raising = False)
    monkeypatch.setattr(_linux_cc.sys, "platform", "linux")
    monkeypatch.setattr(_linux_cc, "_shim_dirs", lambda: [str(tmp_path / "venv_bin")])
    monkeypatch.setattr(_linux_cc, "_clear_triton_compiler_cache", lambda: None)
    return tmp_path


def _fake_zig(tmp_path: Path) -> str:
    zig = tmp_path / "ziglang" / "zig"
    zig.parent.mkdir(parents = True)
    zig.write_text('#!/bin/sh\necho "zig $*"\n')
    zig.chmod(0o755)
    return str(zig)


@pytest.mark.parametrize("tool", ["gcc", "clang"])
def test_system_compiler_is_left_alone(clean_env, monkeypatch, tool):
    _which_only(monkeypatch, {tool: f"/usr/bin/{tool}", "cc": "/usr/bin/cc"})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) == f"/usr/bin/{tool}"
    assert "CC" not in os.environ


def test_explicit_cc_is_left_alone(clean_env, monkeypatch):
    monkeypatch.setenv("CC", "/opt/my/cc")
    _which_only(monkeypatch, {})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) == "/opt/my/cc"
    assert os.environ["CC"] == "/opt/my/cc"


def test_plain_cc_only_is_named_for_triton(clean_env, monkeypatch):
    _which_only(monkeypatch, {"cc": "/usr/bin/cc"})
    assert _linux_cc.ensure_linux_c_compiler(_log) == "/usr/bin/cc"
    assert os.environ["CC"] == "/usr/bin/cc"


@posix_shim
def test_no_compiler_uses_zig_cc_shim(clean_env, monkeypatch):
    _which_only(monkeypatch, {})
    zig = _fake_zig(clean_env)
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: zig)
    shim = _linux_cc.ensure_linux_c_compiler(_log)
    assert shim == str(clean_env / "venv_bin" / _linux_cc.SHIM_NAME)
    assert os.environ["CC"] == shim
    out = subprocess.run([shim, "-O3", "-shared", "a b.c"], capture_output = True, text = True)
    assert out.returncode == 0
    assert out.stdout.strip() == "zig cc -O3 -shared a b.c"
    mtime = os.stat(shim).st_mtime_ns
    monkeypatch.delenv("CC")
    assert _linux_cc.ensure_linux_c_compiler(_log) == shim
    assert os.stat(shim).st_mtime_ns == mtime


@posix_shim
def test_zig_on_a_headerless_python_warns(clean_env, monkeypatch, caplog):
    _which_only(monkeypatch, {})
    zig = _fake_zig(clean_env)
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: zig)
    monkeypatch.setattr(_linux_cc, "python_headers_present", lambda: False)
    with caplog.at_level(logging.WARNING, logger = "test_linux_cc"):
        assert _linux_cc.ensure_linux_c_compiler(_log)
    assert "Python.h" in caplog.text and "python3-dev" in caplog.text


@posix_shim
def test_shim_quotes_paths_with_quotes(clean_env):
    weird = clean_env / "it's here" / "zig"
    weird.parent.mkdir()
    weird.write_text('#!/bin/sh\necho "ok $*"\n')
    weird.chmod(0o755)
    shim = _linux_cc.write_shim(str(weird), "cc")
    out = subprocess.run([shim, "x"], capture_output = True, text = True)
    assert out.stdout.strip() == "ok cc x"


@posix_shim
def test_unwritable_first_dir_falls_back(clean_env, monkeypatch):
    blocked = clean_env / "blocked"
    blocked.write_text("a file, not a directory")
    monkeypatch.setattr(
        _linux_cc, "_shim_dirs", lambda: [str(blocked / "bin"), str(clean_env / "tmpdir")]
    )
    shim = _linux_cc.write_shim(_fake_zig(clean_env), "cc")
    assert shim == str(clean_env / "tmpdir" / _linux_cc.SHIM_NAME)


@posix_shim
def test_shared_dir_writable_by_others_is_skipped(clean_env, monkeypatch):
    squatted = clean_env / "squatted"
    squatted.mkdir()
    squatted.chmod(0o777)
    monkeypatch.setattr(
        _linux_cc, "_shim_dirs", lambda: [str(squatted), str(clean_env / "private")]
    )
    shim = _linux_cc.write_shim(_fake_zig(clean_env), "cc")
    assert shim == str(clean_env / "private" / _linux_cc.SHIM_NAME)
    assert not (squatted / _linux_cc.SHIM_NAME).exists()


def test_no_compiler_no_zig_warns_with_fix(clean_env, monkeypatch, caplog):
    _which_only(monkeypatch, {})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: None)
    with caplog.at_level(logging.WARNING, logger = "test_linux_cc"):
        assert _linux_cc.ensure_linux_c_compiler(_log) is None
    assert "CC" not in os.environ
    assert "apt install gcc" in caplog.text and "ziglang" in caplog.text


def test_kill_switch(clean_env, monkeypatch):
    monkeypatch.setenv(_linux_cc.USER_CC_FALLBACK_ENV, "0")
    _which_only(monkeypatch, {"cc": "/usr/bin/cc"})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) is None
    assert "CC" not in os.environ


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_non_linux_is_a_no_op(clean_env, monkeypatch, platform):
    monkeypatch.setattr(_linux_cc.sys, "platform", platform)
    _which_only(monkeypatch, {})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) is None
    assert "CC" not in os.environ


def test_ziglang_binary_found_without_import(monkeypatch, tmp_path):
    zig = _fake_zig(tmp_path)
    spec = types.SimpleNamespace(submodule_search_locations = [os.path.dirname(zig)])
    monkeypatch.setattr(_linux_cc.importlib.util, "find_spec", lambda name: spec)
    assert _linux_cc.ziglang_binary() == zig
    monkeypatch.setattr(_linux_cc.importlib.util, "find_spec", lambda name: None)
    assert _linux_cc.ziglang_binary() is None


def test_triton_error_gets_the_fix():
    raw = "Failed to find C compiler. Please specify via CC environment variable"
    explained = _linux_cc.explain_missing_c_compiler(raw)
    assert explained.startswith(raw) and _linux_cc.MISSING_COMPILER_HINT in explained
    assert _linux_cc.explain_missing_c_compiler(explained) == explained
    assert _linux_cc.explain_missing_c_compiler("CUDA error") == "CUDA error"


def test_workers_wire_the_linux_compiler():
    for rel in ("core/training/worker.py", "core/inference/worker.py", "core/export/worker.py"):
        src = Path(_backend, rel).read_text(encoding = "utf-8")
        assert "ensure_linux_c_compiler(logger)" in src, rel
    train = Path(_backend, "core/training/worker.py").read_text(encoding = "utf-8")
    assert '"error": explain_missing_c_compiler(str(exc))' in train


@pytest.fixture
def ips(monkeypatch):
    sys.modules.pop("install_python_stack", None)
    monkeypatch.syspath_prepend(str(_INSTALL_SCRIPT.parent))
    import install_python_stack

    calls = []
    monkeypatch.setattr(install_python_stack, "IS_LINUX", True)
    monkeypatch.setattr(
        install_python_stack, "pip_install_try", lambda *a, **k: calls.append(a) or True
    )
    monkeypatch.setattr(install_python_stack, "_installed_distribution_version", lambda n: None)
    monkeypatch.delenv("CC", raising = False)
    monkeypatch.delenv("UNSLOTH_USER_CC_FALLBACK", raising = False)
    install_python_stack._calls = calls
    return install_python_stack


@pytest.mark.parametrize("tool", ["gcc", "clang", "cc"])
def test_installer_skips_ziglang_with_a_compiler(ips, monkeypatch, tool):
    monkeypatch.setattr(ips.shutil, "which", lambda n: f"/usr/bin/{n}" if n == tool else None)
    ips._ensure_user_c_compiler()
    assert ips._calls == []


def test_installer_leaves_ziglang_to_the_first_kernel(ips, monkeypatch):
    monkeypatch.setattr(ips.shutil, "which", lambda n: None)
    ips._ensure_user_c_compiler()
    assert ips._calls == []


def test_installer_adds_ziglang_when_asked_to(ips, monkeypatch, tmp_path):
    monkeypatch.setattr(ips.shutil, "which", lambda n: None)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_USER_CC_FALLBACK", "1")
    ips._ensure_user_c_compiler()
    assert ips._calls == [("Installing a user-level C compiler", ips.ZIGLANG_SPEC)]
    monkeypatch.delenv("UNSLOTH_USER_CC_FALLBACK")
    monkeypatch.setattr(ips, "_installed_distribution_version", lambda n: "0.17.1")
    monkeypatch.setattr(ips, "_uninstall_distribution", lambda n: pytest.fail("removed"))
    ips._ensure_user_c_compiler()


@pytest.mark.parametrize(
    "used, gcc, cc, removed",
    [
        (False, None, None, True),
        (True, None, None, False),
        (True, None, "/env/bin/unsloth-zig-cc", False),
        (True, "/usr/bin/gcc", None, True),
        (True, None, "/opt/cc", True),
    ],
)
def test_update_removes_a_ziglang_that_nothing_uses(
    ips, monkeypatch, tmp_path, used, gcc, cc, removed
):
    gone = []
    monkeypatch.setattr(ips, "_ensure_python_headers", lambda: None)
    monkeypatch.setattr(ips, "_installed_distribution_version", lambda n: "0.17.1")
    monkeypatch.setattr(ips, "_uninstall_distribution", lambda n: gone.append(n) or True)
    monkeypatch.setattr(ips.shutil, "which", lambda n: gcc if n == "gcc" else None)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    if cc:
        monkeypatch.setenv("CC", cc)
    monkeypatch.delenv("ZIG_GLOBAL_CACHE_DIR", raising = False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / _linux_cc.SHIM_NAME).write_text("")
    if used:
        (tmp_path / "cache" / "zig" / "o").mkdir(parents = True)
    ips._ensure_user_c_compiler()
    assert gone == ["ziglang"] * removed and ips._calls == []


@pytest.mark.parametrize("present", [True, False])
def test_installer_names_the_package_when_the_headers_cannot_be_added(
    ips, monkeypatch, tmp_path, present
):
    import sysconfig

    if present:
        (tmp_path / "Python.h").write_text("")
    notes = []
    monkeypatch.setattr(ips, "_note", lambda text, *a, **k: notes.append(text))
    monkeypatch.setattr(ips.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **k: {"include": str(tmp_path)})
    monkeypatch.setattr(ips, "_probe_installed_torch_version", lambda: "2.14.1+cu130")
    fetched = []
    monkeypatch.setattr(ips, "_fetch_python_headers", lambda *a: fetched.append(a))  # fails
    ips._ensure_user_c_compiler()
    assert ips._calls == [] and len(fetched) == (0 if present else 1)
    assert [("Python.h" in n and "-dev" in n) for n in notes] == ([] if present else [True])


@pytest.fixture
def distro_python(ips, monkeypatch, tmp_path):
    """An environment on a distro Python without Python.h, and a uv that installs its own."""
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"
    folder = tmp_path / "venv" / "include" / f"unsloth-python{version}"
    uv = types.SimpleNamespace(runs = [], rc = 0, version = version, folder = folder, notes = [])

    def run(
        cmd,
        env = None,
        **kwargs,
    ):
        if cmd[:3] == ["uv", "python", "list"]:
            return types.SimpleNamespace(returncode = 0, stdout = uv.offered)
        uv.runs.append((cmd, env))
        if isinstance(uv.rc, Exception):
            raise uv.rc
        root = (
            Path(cmd[cmd.index("--install-dir") + 1]) / f"cpython-{uv.version}.9-linux-x86_64-gnu"
        )
        include = root / "include" / f"python{uv.version}"
        (include / "cpython").mkdir(parents = True)
        (include / "Python.h").write_text("")
        (include / "cpython" / "object.h").write_text("")
        return types.SimpleNamespace(returncode = uv.rc, stdout = b"")

    config = {}
    uv.config = config
    uv.offered = b"cpython-3 <download available>\n"
    monkeypatch.setattr(ips, "USE_UV", True)
    monkeypatch.setattr(ips.subprocess, "run", run)
    monkeypatch.setattr(ips, "_note", lambda text, *a, **k: uv.notes.append(text))
    monkeypatch.setattr(ips, "_probe_installed_torch_version", lambda: "2.14.1+cu130")
    monkeypatch.setattr(ips.sysconfig, "get_paths", lambda *a, **k: {"include": str(tmp_path)})
    monkeypatch.setattr(ips.sysconfig, "get_config_var", config.get)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    return uv


def test_installer_adds_the_headers_and_triton_gets_them(ips, distro_python, monkeypatch):
    monkeypatch.setenv("UV_HTTP_RETRIES", "5")  # install.sh exports this
    monkeypatch.delenv("TRITON_CUDART_PATH", raising = False)
    monkeypatch.delenv("TRITON_CUDACRT_PATH", raising = False)
    ips._ensure_python_headers()
    assert (distro_python.folder / "cpython" / "object.h").is_file()
    assert os.listdir(distro_python.folder.parent) == [distro_python.folder.name]
    assert "added" in distro_python.notes[0]
    env = distro_python.runs[0][1]
    assert env["UV_HTTP_RETRIES"] == "1" and env["UV_PYTHON_INSTALL_BIN"] == "0"
    ips._ensure_python_headers()
    assert len(distro_python.runs) == 1  # once is enough
    monkeypatch.setattr(_linux_cc.sys, "platform", "linux")
    monkeypatch.setattr(_linux_cc, "system_c_compiler", lambda: "/usr/bin/gcc")
    _linux_cc.ensure_linux_c_compiler(_log)
    assert os.environ.pop("TRITON_CUDART_PATH") == str(distro_python.folder)
    assert "TRITON_CUDACRT_PATH" not in os.environ
    assert _linux_cc.python_headers_present()
    # A CUDA container that set the first variable gets them through the second.
    monkeypatch.setenv("TRITON_CUDART_PATH", "/usr/local/cuda/include")
    _linux_cc.ensure_linux_c_compiler(_log)
    assert os.environ["TRITON_CUDART_PATH"] == "/usr/local/cuda/include"
    assert os.environ.pop("TRITON_CUDACRT_PATH") == str(distro_python.folder)


@pytest.mark.parametrize(
    "case",
    [
        "free-threaded",
        "debug",
        "no environment",
        "only-system",
        "uv fails",
        "timeout",
        "other minor",
    ],
)
def test_installer_leaves_the_note_when_it_cannot_add_the_headers(
    ips, distro_python, monkeypatch, case
):
    if case == "free-threaded":
        distro_python.config["Py_GIL_DISABLED"] = 1
    elif case == "debug":
        distro_python.config["Py_DEBUG"] = 1
    elif case == "no environment":
        monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    elif case == "only-system":
        distro_python.offered = b""
    elif case == "uv fails":
        distro_python.rc = 2
    elif case == "timeout":
        distro_python.rc = ips.subprocess.TimeoutExpired("uv", 300)
    else:
        distro_python.version = "3.8"
    ips._ensure_python_headers()
    assert not distro_python.folder.exists()
    assert len(distro_python.notes) == 1 and "-dev" in distro_python.notes[0]
    assert len(distro_python.runs) == (case in ("uv fails", "timeout", "other minor"))


def test_installer_needs_no_headers_for_a_torch_without_gpu(ips, distro_python, monkeypatch):
    monkeypatch.setattr(ips, "_probe_installed_torch_version", lambda: "2.14.1+cpu")
    ips._ensure_python_headers()
    assert distro_python.runs == [] and distro_python.notes == []


def test_a_python_with_its_own_headers_changes_nothing(clean_env, monkeypatch):
    monkeypatch.delenv("TRITON_CUDART_PATH", raising = False)
    _which_only(monkeypatch, {"gcc": "/usr/bin/gcc"})
    own = clean_env / "Python.h"
    own.write_text("")
    import sysconfig

    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **k: {"include": str(clean_env)})
    monkeypatch.setattr(_linux_cc.sys, "prefix", str(clean_env / "venv"))
    _linux_cc.ensure_linux_c_compiler(_log)
    assert "TRITON_CUDART_PATH" not in os.environ


def test_installer_respects_kill_switch_and_existing_install(ips, monkeypatch):
    monkeypatch.setattr(ips.shutil, "which", lambda n: None)
    monkeypatch.setenv("UNSLOTH_USER_CC_FALLBACK", "0")
    ips._ensure_user_c_compiler()
    monkeypatch.delenv("UNSLOTH_USER_CC_FALLBACK")
    monkeypatch.setattr(ips, "_installed_distribution_version", lambda n: "0.15.1")
    ips._ensure_user_c_compiler()
    assert ips._calls == []


def test_installer_step_runs_after_triton_kernels_on_linux_only():
    src = _INSTALL_SCRIPT.read_text(encoding = "utf-8")
    block = src[
        src.index("    if not IS_WINDOWS and not IS_MACOS:\n        _triton_kernels_step()") :
    ]
    assert block.splitlines()[2:4] == [
        "        if not NO_TORCH:",
        "            _ensure_user_c_compiler()",
    ]


@pytest.fixture
def studio_env(clean_env, monkeypatch):
    prefix = clean_env / "venv"
    (prefix / "bin").mkdir(parents = True)
    (prefix / "unsloth_install_manifest.json").write_text("{}")
    log = clean_env / "uv.log"
    zig = clean_env / "site" / "ziglang" / "zig"
    uv = clean_env / "uv"
    uv.write_text(
        f'#!/bin/sh\necho "$UV_CACHE_DIR $*" >> "{log}"\nsleep 0.5\n'
        f'[ -e "{clean_env}/offline" ] && {{ echo "no route to https://me:secret@host/x"; exit 2; }}\n'
        f'mkdir -p "{zig.parent}"\nprintf \'#!/bin/sh\\necho zig "$@"\\n\' > "{zig}"\nchmod +x "{zig}"\n'
    )
    uv.chmod(0o755)
    (clean_env / "cache").mkdir()
    (clean_env / "cache" / "uv-cache-dir").write_text(f"{clean_env}/cache/uv\n")
    python = clean_env / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, runpy, sys\n"
        f"sys.prefix = {str(prefix)!r}\n"
        f"sys.path.insert(0, {str(clean_env / 'site')!r})\n"
        "assert sys.argv[1] == '-I'\n"
        f"os.environ['PATH'] = {str(clean_env)!r} + ':/usr/bin:/bin'\n"
        "os.environ.pop('UV_CACHE_DIR', None)\n"
        "sys.argv = sys.argv[2:]\n"
        "runpy.run_path(sys.argv[0], run_name = '__main__')\n"
    )
    python.chmod(0o755)
    monkeypatch.setattr(_linux_cc.sys, "prefix", str(prefix))
    monkeypatch.setattr(_linux_cc.sys, "executable", str(python))
    monkeypatch.setattr(_linux_cc, "_shim_dirs", lambda: [str(prefix / "bin")])
    monkeypatch.setattr(_linux_cc, "python_headers_present", lambda: True)
    monkeypatch.setattr(
        _linux_cc, "ziglang_binary", lambda: str(zig) if os.access(zig, os.X_OK) else None
    )
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UV_OFFLINE", "UV_NO_INDEX"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("CC", "")
    _which_only(monkeypatch, {})
    return types.SimpleNamespace(root = clean_env, log = log, prefix = prefix)


needs_linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "a Linux shim")


@needs_linux
def test_zig_is_downloaded_by_the_first_compilation_and_once(studio_env):
    shim = _linux_cc.ensure_linux_c_compiler(_log)
    assert os.environ["CC"] == shim and not studio_env.log.exists(), "nothing was compiled yet"
    assert _linux_cc.compiler_is_pending()
    told = []
    _linux_cc.tell_when_downloading(told.append)
    runs = [
        subprocess.Popen([shim, "a b.c"], stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True)
        for _ in range(3)
    ]
    done = [run.communicate(timeout = 60) for run in runs]
    assert [out for out, _ in done] == ["zig cc a b.c\n"] * 3, done
    assert sum(_linux_cc.DOWNLOAD_MESSAGE in err for _, err in done) == 1
    (command,) = studio_env.log.read_text().splitlines()
    assert command.startswith(f"{studio_env.root}/cache/uv pip install --python ")
    assert command.endswith(_linux_cc.ZIGLANG_SPEC)
    assert told in ([], [_linux_cc.DOWNLOAD_MESSAGE])
    assert not _linux_cc.compiler_is_pending()


@needs_linux
def test_the_user_sees_the_download(studio_env):
    import threading

    shim = _linux_cc.ensure_linux_c_compiler(_log)
    told, seen = [], threading.Event()
    uv = studio_env.root / "uv"
    uv.write_text(uv.read_text().replace("sleep 0.5", "sleep 3"))
    run = subprocess.Popen([shim, "x.c"], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    _linux_cc.tell_when_downloading(lambda text: (told.append(text), seen.set()))
    assert seen.wait(20) and told == [_linux_cc.DOWNLOAD_MESSAGE]
    assert run.wait(60) == 0


@needs_linux
def test_a_failed_download_says_what_to_install(studio_env):
    (studio_env.root / "offline").touch()
    shim = _linux_cc.ensure_linux_c_compiler(_log)
    done = subprocess.run([shim, "x.c"], capture_output = True, text = True, timeout = 60)
    assert done.returncode == 1 and "sudo apt install gcc" in done.stderr
    assert "no route to https://host/x" in done.stderr and "secret" not in done.stderr
    from core import _triton_guard

    assert _triton_guard._missing_tool()[0] == "no C compiler was found"
    raw = f"Command '['{shim}', 'driver.c']' returned non-zero exit status 1."
    assert _linux_cc.MISSING_COMPILER_HINT in _linux_cc.explain_missing_c_compiler(raw)


@needs_linux
def test_processes_that_waited_for_a_stalled_download_do_not_try_again(studio_env, monkeypatch):
    import threading

    tries = []

    def stalled(command, **kwargs):
        tries.append(command)
        time.sleep(1)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(_linux_cc.subprocess, "run", stalled)
    got = []
    threads = [
        threading.Thread(target = lambda: got.append(_linux_cc._download_zig())) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert got == [None] * 3 and len(tries) == 1
    assert _linux_cc._download_zig() is None and len(tries) == 2, "a later start tries again"


@needs_linux
@pytest.mark.parametrize("case", ["HF_HUB_OFFLINE", "UV_OFFLINE", "headers", "plain pip", "off"])
def test_no_download_is_offered(studio_env, monkeypatch, caplog, case):
    if case == "headers":
        monkeypatch.setattr(_linux_cc, "python_headers_present", lambda: False)
    elif case == "plain pip":
        (studio_env.prefix / "unsloth_install_manifest.json").unlink()
    elif case == "off":
        monkeypatch.setenv(_linux_cc.USER_CC_FALLBACK_ENV, "0")
    else:
        monkeypatch.setenv(case, "1")
    with caplog.at_level(logging.WARNING, logger = "test_linux_cc"):
        assert _linux_cc.ensure_linux_c_compiler(_log) is None
    assert ("sudo apt install gcc" in caplog.text) == (case != "off")
    assert os.environ["CC"] == ""


@needs_linux
def test_a_caller_that_can_do_without_triton_downloads_nothing(studio_env):
    assert _linux_cc.ensure_linux_c_compiler(_log, warn = False, download = False) is None
    assert os.environ["CC"] == ""


@needs_linux
@pytest.mark.parametrize("now", ["gcc", "download", "nothing"])
def test_an_inherited_shim_without_its_zig_is_not_kept(studio_env, monkeypatch, now):
    shim = _linux_cc.write_shim("/gone/zig", "cc")
    monkeypatch.setenv("CC", shim)
    if now == "gcc":
        _which_only(monkeypatch, {"gcc": "/usr/bin/gcc"})
    found = _linux_cc.ensure_linux_c_compiler(_log, warn = False, download = now != "nothing")
    if now == "download":
        assert found == shim == os.environ["CC"] and "/gone/zig" not in Path(shim).read_text()
        return
    assert found == ("/usr/bin/gcc" if now == "gcc" else None)
    assert "CC" not in os.environ


@needs_linux
def test_the_shim_of_another_environment_is_kept(studio_env, monkeypatch):
    monkeypatch.setenv("CC", "/studio/bin/" + _linux_cc.SHIM_NAME)
    assert _linux_cc.ensure_linux_c_compiler(_log) == "/studio/bin/" + _linux_cc.SHIM_NAME


@needs_linux
def test_vllm_on_amd_accepts_a_compiler_that_can_be_downloaded(studio_env, monkeypatch):
    assert _linux_cc.compiler_can_be_had() and not studio_env.log.exists()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert not _linux_cc.compiler_can_be_had()


def test_the_installer_and_the_shim_agree(ips):
    import install_manifest
    assert _linux_cc._STUDIO_MANIFEST == install_manifest.MANIFEST_NAME
    assert (_linux_cc.SHIM_NAME, _linux_cc.ZIGLANG_SPEC) == (ips._ZIG_SHIM_NAME, ips.ZIGLANG_SPEC)
