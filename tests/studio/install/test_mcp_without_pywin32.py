# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows is installed without pywin32: mcp gets the functions it uses from mcp_without_pywin32."""

import ast
import importlib
import importlib.machinery
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "studio" / "backend"
SOURCE = BACKEND / "utils" / "mcp_without_pywin32.py"
ONLY_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason = "calls Windows")
MODULES = {"pywintypes", "win32api", "win32con", "win32job"}


def _mcp_folder():
    # Not importorskip: without pywin32 this process cannot import mcp, and that is the case to test.
    spec = importlib.util.find_spec("mcp")
    folder = Path(spec.origin).parent if spec else None
    if folder is None or not (folder / "server" / "mcpserver").is_dir():
        pytest.skip("mcp 2 is not installed")
    return folder


def _what_we_offer():
    offered = {}
    for node in ast.walk(ast.parse(SOURCE.read_text(encoding = "utf-8"))):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "contents":
            for module, names in zip(node.value.keys, node.value.values):
                offered[module.value] = {name.value for name in names.keys}
    assert offered.keys() == MODULES
    return offered


def test_every_name_mcp_uses_is_there():
    folder = _mcp_folder()
    offered = _what_we_offer()
    imported = {}
    for path in folder.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding = "utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                continue
            found = {n for n in names if re.match(r"win32|pythoncom|pywintypes|winerror", n)}
            if found:
                assert isinstance(node, ast.Import)
                imported.setdefault(path, set()).update(found)
        used = {
            (node.value.id, node.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in MODULES
        }
        assert all(attr in offered[module] for module, attr in used), path
    assert {p.relative_to(folder).as_posix() for p in imported} == {"os/win32/utilities.py"}
    assert set().union(*imported.values()) == MODULES


def test_windows_requirements_leave_pywin32_out():
    files = BACKEND / "requirements" / "single-env"
    assert 'pywin32; sys_platform == "never"' in (files / "overrides-win32.txt").read_text(
        encoding = "utf-8"
    )
    for path in (BACKEND / "requirements").glob("*.txt"):
        assert not re.search(r"^pywin32", path.read_text(encoding = "utf-8"), re.MULTILINE)


def test_every_process_that_imports_mcp_asks_first():
    for file in ("main.py", "core/data_recipe/jobs/worker.py", "integrations/blender/launcher.py"):
        text = (BACKEND / file).read_text(encoding = "utf-8")
        call = text.index("let_mcp_run_without_pywin32()\n")
        for later in ("from ..service import", "    _alias_fastmcp()\n", "\nfrom auth"):
            assert later not in text or call < text.index(later), file


SERVER_WITH_CHILD = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
print(child.pid, flush = True)
time.sleep(600)
"""

RUN = """
import asyncio, importlib.machinery, os, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
from utils import mcp_without_pywin32 as standin

standin._pywin32_loads = lambda: False
standin.let_mcp_run_without_pywin32()
import mcp.os.win32.utilities as utilities

assert utilities.win32job.__spec__ is None, "the real pywin32"
assert not any(n in sys.modules for n in ("win32job", "win32api", "win32con", "pywintypes"))


def alive(pid):
    listed = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output = True, text = True
    ).stdout
    return str(pid) in listed


async def start():
    process = await utilities.create_windows_process(sys.executable, ["-c", sys.argv[2]])
    assert process in utilities._process_jobs, "not in a job object"
    line = b""
    while not line.endswith(b"\\n"):
        line += await process.stdout.receive()
    child = int(line)
    assert alive(process.pid) and alive(child)
    return process, child


async def gone(*pids):
    for _ in range(100):
        if not any(map(alive, pids)):
            return
        await asyncio.sleep(0.1)
    raise AssertionError("still running")


async def main():
    process, child = await start()
    await utilities.terminate_windows_process_tree(process)
    await gone(process.pid, child)

    process, child = await start()
    utilities.close_process_job(process)
    await gone(process.pid, child)

    process, child = await start()
    pid = process.pid
    utilities._process_jobs.clear()  # nobody stopped it: the handle closes itself
    await gone(pid, child)

    utilities.rebind_std_handle_to_fd(1)
    try:
        utilities.win32api.OpenProcess(1, False, 3)
    except utilities.pywintypes.error as error:
        assert error.winerror == 87 and error.args[1] == "OpenProcess"
    else:
        raise AssertionError("no error for a process that cannot exist")
    print("done")


asyncio.run(main())
"""


@ONLY_WINDOWS
def test_a_server_and_its_children_end(tmp_path):
    _mcp_folder()
    script = tmp_path / "run.py"
    script.write_text(RUN, encoding = "utf-8")
    done = subprocess.run(
        [sys.executable, str(script), str(BACKEND), SERVER_WITH_CHILD],
        capture_output = True,
        text = True,
        timeout = 180,
    )
    assert done.returncode == 0 and "done" in done.stdout, done.stdout + done.stderr


STDIO = """
import asyncio, sys
sys.path.insert(0, sys.argv[1])
from utils import mcp_without_pywin32 as standin

standin._pywin32_loads = lambda: False
standin.let_mcp_run_without_pywin32()
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    params = StdioServerParameters(command = sys.executable, args = [sys.argv[2], sys.argv[1]])
    async with stdio_client(params) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            result = await session.call_tool("double", {"n": 21})
            print(result.content[0].text)


asyncio.run(main())
"""

SERVER = """
import sys
sys.path.insert(0, sys.argv[1])
from utils import mcp_without_pywin32 as standin

standin._pywin32_loads = lambda: False
standin.let_mcp_run_without_pywin32()
from mcp.server import mcpserver

server = mcpserver.MCPServer("test")


@server.tool()
def double(n: int) -> str:
    return str(2 * n)


server.run("stdio")
"""


def test_client_and_server_over_stdio(tmp_path):
    _mcp_folder()
    (tmp_path / "client.py").write_text(STDIO, encoding = "utf-8")
    (tmp_path / "server.py").write_text(SERVER, encoding = "utf-8")
    done = subprocess.run(
        [sys.executable, str(tmp_path / "client.py"), str(BACKEND), str(tmp_path / "server.py")],
        capture_output = True,
        text = True,
        timeout = 180,
    )
    assert done.returncode == 0 and done.stdout.strip() == "42", done.stdout + done.stderr


MCP_REQUIRES = """\
Name: mcp
Version: 2.4.1
Requires-Dist: anyio>=4.10; python_version >= '3.14'
Requires-Dist: pywin32>=311; sys_platform == 'win32' and python_version < '3.15'
Requires-Dist: pywin32>=312; sys_platform == 'win32' and python_version >= '3.15'
Requires-Dist: starlette>=0.27
"""


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("system", ["win32", "linux"])
def test_an_update_does_not_miss_pywin32(tmp_path, monkeypatch, system):
    """Else the step that installs mcp runs again in every update."""
    markers = pytest.importorskip("packaging.markers")
    monkeypatch.setattr(sys, "platform", system)
    environment = {**markers.default_environment(), "sys_platform": system}
    monkeypatch.setattr(markers, "default_environment", lambda: environment)
    patch = _load(BACKEND / "requirements" / "single-env" / "patch_metadata.py")
    manifest = _load(REPO / "studio" / "install_manifest.py")
    (tmp_path / "METADATA").write_text(MCP_REQUIRES, encoding = "utf-8")
    (tmp_path / "studio.txt").write_text("mcp>=2.3", encoding = "utf-8")

    def missing():
        rows = (tmp_path / "METADATA").read_text(encoding = "utf-8").splitlines()
        requires = [row.partition(": ")[2] for row in rows if row.startswith("Requires-Dist")]
        index = {"mcp": ("2.4.1", requires), "anyio": ("4.13.0", []), "starlette": ("1.0.0", [])}
        return manifest.closure_unmet_requirements(tmp_path / "studio.txt", index)

    windows = system == "win32"
    assert missing() == (["pywin32"] if windows else [])
    assert ("mcp" in patch.TARGETS) == windows
    assert patch.patch_file(tmp_path / "METADATA") == windows
    assert missing() == []
    kept = [row for row in MCP_REQUIRES.splitlines() if not (windows and "pywin32" in row)]
    assert (tmp_path / "METADATA").read_text(encoding = "utf-8").splitlines() == kept
    assert patch.patch_file(tmp_path / "METADATA") is False


@pytest.mark.parametrize("state", ["loads", "refused", "absent"])
def test_mcp_gets_pywin32_only_if_it_loads(tmp_path, monkeypatch, state):
    """Smart App Control can refuse the files of an installed one."""
    standin = _load(SOURCE)
    folder = tmp_path / "mcp" / "os" / "win32"
    folder.mkdir(parents = True)
    (folder / "utilities.py").write_text("import pywintypes, win32api, win32con, win32job\n")
    if state != "absent":
        for name in MODULES:
            (tmp_path / f"{name}.py").write_text("real = True\n")
    if state == "refused":
        (tmp_path / "win32job.py").write_text("raise ImportError('DLL load failed')\n")
    for name in [*MODULES, *(n for n in sys.modules if n.partition(".")[0] == "mcp")]:
        monkeypatch.delitem(sys.modules, name, raising = False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    monkeypatch.setattr(sys, "meta_path", [importlib.machinery.PathFinder])
    ours = {name: type(sys)(name) for name in MODULES}
    monkeypatch.setattr(standin, "_modules", lambda: ours)
    standin.let_mcp_run_without_pywin32()
    standin.let_mcp_run_without_pywin32()
    assert len(sys.meta_path) == 2
    try:
        utilities = importlib.import_module("mcp.os.win32.utilities")
        for name in MODULES:
            assert (getattr(utilities, name) is ours[name]) == (state != "loads")
            assert sys.modules.get(name) is not ours[name]
    finally:
        for name in [n for n in sys.modules if n in MODULES or n.partition(".")[0] == "mcp"]:
            del sys.modules[name]
