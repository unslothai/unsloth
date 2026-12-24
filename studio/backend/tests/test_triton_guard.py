# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A machine where Triton cannot build its C helper still renders. Each case runs in its own process: the guard
changes sys.modules and torch's compile switch for good."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import textwrap
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_BACKEND.parents[1] / "tests" / "_shared"))
from real_accelerator import has_real_cuda  # noqa: E402

_PRELUDE = """
import contextlib, json, logging, os, sys, types
sys.path.insert(0, {backend!r})
import torch
import torch._dynamo
records = []
class Keep(logging.Handler):
    def emit(self, record):
        if record.levelno >= logging.WARNING:
            records.append(record.getMessage())
logging.getLogger().addHandler(Keep())
CARD = torch.cuda.is_available()
torch.cuda.is_available = lambda: True
def out(**kw):
    print("RESULT " + json.dumps(kw))
"""

# Without a card: Triton's CUDA driver. The C build is the real one, with whatever CC points at.
_REAL_TRITON = """
import triton
import triton.backends.nvidia.driver as nv
from triton.backends import backends
for name, backend in backends.items() if not CARD else ():
    backend.driver.is_active = staticmethod(lambda name = name: name == "nvidia")
"""

_STUB_TRITON = """
builds = []
class Driver:
    @property
    def active(self):
        builds.append(1)
        return build()
stub = types.ModuleType("triton")
stub.jit = lambda fn = None, **kw: fn
stub.__version__ = "3.9.0"
stub.__path__ = []
runtime = types.ModuleType("triton.runtime")
runtime.driver = Driver()
runtime.__path__ = []
stub.runtime = runtime
for name in [n for n in sys.modules if n == "triton" or n.startswith("triton.")]:
    del sys.modules[name]
sys.modules["triton"], sys.modules["triton.runtime"] = stub, runtime
from core import _linux_cc, _triton_guard as guard
healthy = types.SimpleNamespace(utils = types.SimpleNamespace(launch = 1))
"""


def _run(body: str, env: dict | None = None) -> dict:
    code = _PRELUDE.format(backend = str(_BACKEND)) + textwrap.dedent(body)
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output = True,
        text = True,
        timeout = 600,
        env = {**os.environ, "UNSLOTH_TRITON_GUARD": "1", **(env or {})},
        cwd = str(_BACKEND),
    )
    assert done.returncode == 0, done.stderr[-4000:]
    line = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")][-1]
    # The backends log through structlog, which prints to stdout.
    printed = [x for x in done.stdout.splitlines() if "[warning" in x and "Triton" in x]
    return {**json.loads(line[len("RESULT ") :]), **({"printed": printed} if printed else {})}


def _cc(tmp_path: Path, text: str) -> str:
    path = tmp_path / "cc"
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)
    return str(path)


_LOAD_THEN_RENDER = """
import subprocess, threading
from core.inference import diffusion_nvfp4_bias as bias
if {backend!r} == "image":
    from core.inference import diffusion as mod
    instance = mod.DiffusionBackend()
    mod.detect_family_for_pick = lambda *a, **k: (_ for _ in ()).throw(ValueError("stop here"))
else:
    from core.inference import video as mod
    instance = mod.VideoBackend()
    mod._detect_load_family = lambda *a, **k: (_ for _ in ()).throw(ValueError("stop here"))
load = threading.Thread(target = instance._run_load, kwargs = dict(repo_id = "a/b", _load_token = instance._load_token))
load.start()
load.join()
device = "cuda" if CARD else "cpu"
if not CARD:
    torch.cuda.device = lambda *a: contextlib.nullcontext()
bias._eligible = lambda o, b: bias._HAVE_TRITON
x = torch.ones(4, 8, device = device)
def render(run):
    try:
        return run()
    except Exception as exc:
        return type(exc).__name__
add = render(lambda: bias.fused_bias_add_(x, torch.ones(8, device = device)).sum().item())
compiled = render(lambda: torch.compile(lambda a: (a * 2 + 1).sum())(torch.ones(4, 8, device = device)).item())
y = torch.ones(2, 3, 3, device = device)
bmm = render(lambda: torch.bmm(y, y).sum().item())
from core.inference.diffusion_speed import torch_compile_runtime_available
out(result = [add, compiled, bmm], have_triton = bias._HAVE_TRITON, compile = torch_compile_runtime_available())
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "runs a POSIX shell as the compiler"
)
@pytest.mark.parametrize("backend", ["image", "video"])
def test_a_load_without_python_headers_leaves_no_kernel_to_fail(tmp_path, backend):
    """Real Triton, real load entry, a compiler that fails as it does without Python.h, then what a render runs."""
    pytest.importorskip("triton")
    cc = _cc(
        tmp_path,
        'echo "driver.c:3:10: fatal error: Python.h: No such file or directory" >&2\nexit 1\n',
    )
    got = _run(
        _REAL_TRITON + _LOAD_THEN_RENDER.format(backend = backend),
        {"CC": cc, "TRITON_CACHE_DIR": str(tmp_path / "cache")},
    )
    assert got["result"] == [64.0, 96.0, 54.0]
    assert got["compile"] is False and got["have_triton"] is False
    assert len(got["printed"]) == 1 and "restart Studio" in got["printed"][0]
    assert "Python.h" in got["printed"][0]


@pytest.mark.skipif(not has_real_cuda(), reason = "a kernel that launches needs a real card")
def test_a_card_with_a_working_compiler_keeps_its_kernels(tmp_path):
    pytest.importorskip("triton")
    got = _run(
        _REAL_TRITON + _LOAD_THEN_RENDER.format(backend = "image"),
        {"TRITON_CACHE_DIR": str(tmp_path / "cache")},
    )
    assert got["result"] == [64.0, 96.0, 54.0]
    assert got["compile"] is True and got["have_triton"] is True
    assert "printed" not in got


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not (shutil.which("gcc") or shutil.which("clang")),
    reason = "compiles Triton's helper with the host's compiler",
)
@pytest.mark.parametrize("backend", ["image", "video"])
def test_a_load_builds_with_the_headers_the_installer_added(tmp_path, backend):
    """A Python without Python.h of its own; the installer's copy is in the environment."""
    pytest.importorskip("triton")
    include = Path(sysconfig.get_paths()["include"])
    if not (include / "Python.h").is_file():
        pytest.skip("this Python has no headers to stand in for the installer's copy")
    added = tmp_path / "include" / f"unsloth-python{sys.version_info[0]}.{sys.version_info[1]}"
    added.parent.mkdir()
    added.symlink_to(include)
    env = {"TRITON_CACHE_DIR": str(tmp_path / "cache"), "TRITON_CUDART_PATH": "", "CC": ""}
    got = _run(
        _REAL_TRITON
        + f"""
import sysconfig
del os.environ["TRITON_CUDART_PATH"], os.environ["CC"]
own = sysconfig.get_paths
sysconfig.get_paths = lambda *a, **k: {{**own(*a, **k), "include": {str(tmp_path)!r}}}
sys.prefix = {str(tmp_path)!r}
"""
        + _LOAD_THEN_RENDER.format(backend = backend).rsplit("out(", 1)[0]
        + """
from core import _triton_guard as guard
out(have_triton = bias._HAVE_TRITON, path = os.environ.get("TRITON_CUDART_PATH"), reason = guard.triton_off_reason(),
    missing = guard._missing_tool(), broken = guard._compiler_error(), add = add if CARD else 64.0)
""",
        env,
    )
    if "libcuda" in (got["reason"] or ""):
        pytest.skip("the helper was built, but this host has no GPU driver library to load it with")
    assert got["have_triton"] is True and got["path"] == str(added), got
    assert got["reason"] is None and got["missing"] is None and got["broken"] is None
    assert got["add"] == 64.0 and "printed" not in got


def test_every_holder_of_triton_is_switched_off_and_the_reason_is_logged_once():
    got = _run(
        _STUB_TRITON
        + """
def build():
    raise RuntimeError("no compiler")
_linux_cc.system_c_compiler = lambda: None
_linux_cc.ziglang_binary = lambda: None
import functools
holder = types.ModuleType("core.inference.holder")
holder.triton = stub
holder._HAVE_TRITON = True
def _kernels():
    try:
        import triton
        return "kernels"
    except Exception:
        return None
holder._kernels = functools.lru_cache(_kernels)
before = holder._kernels()
sys.modules["core.inference.holder"] = holder
verdicts = [guard.ensure_triton_builds()]
tries = len(builds)  # Windows tries again after its repair
verdicts.append(guard.ensure_triton_builds())
def imports(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False
try:
    from torch.backends import python_native
    native_off = python_native.is_dsl_disabled("triton")
except ImportError:
    native_off = True  # older than torch 2.12: it has no such kernels
f = torch.compile(lambda x: x + 1, backend = lambda gm, inputs: 1 / 0)
import threading
render = []
def on_render_thread():
    try:
        render.append(torch.compile(lambda x: x + 2, backend = lambda gm, inputs: 1 / 0)(torch.zeros(1)).item())
    except Exception as exc:
        render.append(type(exc).__name__)
thread = threading.Thread(target = on_render_thread)
thread.start()
thread.join()
out(before = before, verdicts = verdicts, retried = len(builds) - tries, held = holder.triton is None, flag = holder._HAVE_TRITON,
    kernels = holder._kernels(), imports = [imports("triton"), imports("triton.runtime")],
    eager = f(torch.zeros(1)).item(), render = render, native_off = native_off, warnings = records, platform = sys.platform)
"""
    )
    assert got["before"] == "kernels"
    assert got["verdicts"] == [False, False] and got["retried"] == 0
    assert got["held"] and got["flag"] is False and got["kernels"] is None
    assert got["imports"] == [False, False]
    assert got["eager"] == 1.0
    assert got["render"] == [2.0], "a compile on the render thread would still build Triton kernels"
    assert got["native_off"] is True, "torch.bmm would import the Triton that is now off"
    assert len(got["warnings"]) == 1
    if got["platform"].startswith("linux"):
        assert "no C compiler was found" in got["warnings"][0]


# Torch and transformers were asked about Triton while it was still there; then the check switches it off.
_ASKED_THEN_OFF = """
import importlib.machinery
stub.__spec__ = importlib.machinery.ModuleSpec("triton", None)
from torch._dynamo import device_interface
card = device_interface.CudaInterface
card.is_available = card.is_triton_capable = staticmethod(lambda *a, **k: True)
def build():
    raise RuntimeError("no compiler")
_linux_cc.system_c_compiler = lambda: None
_linux_cc.ziglang_binary = lambda: None
from torch.utils import _triton as torch_asks
torch_asks.has_triton_package.cache_clear()  # importing torch._dynamo asked before the stub was there
torch_asks.has_triton_package()
"""


def test_torch_and_transformers_forget_that_triton_was_there():
    got = _run(
        _STUB_TRITON
        + _ASKED_THEN_OFF
        + """
from transformers.utils import import_utils
asks = [torch_asks.has_triton_package]
if hasattr(import_utils, "is_triton_available"):
    asks.append(lambda: import_utils.is_triton_available("3.0"))
before = [ask() for ask in asks]
verdict = guard.ensure_triton_builds()
try:
    asked_again = torch_asks.has_triton()
except Exception as exc:
    asked_again = type(exc).__name__
out(before = before, verdict = verdict, after = [ask() for ask in asks], has_triton = asked_again)
"""
    )
    assert all(got["before"]) and got["verdict"] is False
    assert got["has_triton"] is False, "torchao would import the Triton that is now off"
    assert not any(got["after"])


def test_every_pipeline_still_imports_once_triton_is_off():
    """A load is often what imports the model code. torchao then asks torch for Triton on the way."""
    for name in ("diffusers", "torchao"):
        pytest.importorskip(name)
    got = _run(
        _STUB_TRITON
        + _ASKED_THEN_OFF
        + """
verdict = guard.ensure_triton_builds()
import diffusers
failed = {}
for name in ("FluxPipeline", "QwenImagePipeline", "WanPipeline", "LTXPipeline"):
    try:
        getattr(diffusers, name)
    except Exception as exc:
        failed[name] = f"{type(exc).__name__}: {exc}"[:300]
out(verdict = verdict, failed = failed)
"""
    )
    assert got["verdict"] is False
    assert got["failed"] == {}


def test_a_healthy_machine_keeps_triton_and_runs_no_compiler():
    got = _run(
        _STUB_TRITON
        + """
def build():
    return healthy
import subprocess
def refuse(*a, **k):
    raise AssertionError("started a process")
subprocess.run = subprocess.Popen = subprocess.check_call = refuse
verdicts = [guard.ensure_triton_builds(), guard.ensure_triton_builds()]
out(verdicts = verdicts, builds = len(builds), kept = sys.modules["triton"] is stub, disabled = bool(torch._dynamo.config.disable),
    reason = guard.triton_off_reason(), warnings = records)
"""
    )
    assert got == {
        "verdicts": [True, True],
        "builds": 1,
        "kept": True,
        "disabled": False,
        "reason": None,
        "warnings": [],
    }


@pytest.mark.parametrize(
    "error",
    ["MemoryError()", "torch.OutOfMemoryError('CUDA out of memory')", "KeyboardInterrupt()"],
)
def test_out_of_memory_and_an_interrupt_are_raised_and_triton_stays_on(error):
    got = _run(
        _STUB_TRITON
        + f"""
def build():
    raise {error}
try:
    guard.ensure_triton_builds()
    raised = None
except BaseException as exc:
    raised = type(exc).__name__
def build():
    return healthy
out(raised = raised, kept = sys.modules["triton"] is stub, later = guard.ensure_triton_builds(), builds = len(builds))
"""
    )
    assert got["raised"] == error.split("(")[0].split(".")[-1]
    assert got["kept"] and got["later"] and got["builds"] == 2


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "the per-kernel C build is checked on Linux"
)
@pytest.mark.parametrize("shared_launch, expected", [(True, True), (False, False)])
def test_a_cached_helper_is_no_proof_for_a_triton_that_compiles_c_per_kernel(
    shared_launch, expected
):
    got = _run(
        _STUB_TRITON
        + f"""
def build():
    return types.SimpleNamespace(utils = types.SimpleNamespace(**({{"launch": 1}} if {shared_launch} else {{}})))
_linux_cc.python_headers_present = lambda: False
_linux_cc.system_c_compiler = lambda: sys.executable
out(verdict = guard.ensure_triton_builds(), warnings = records)
"""
    )
    assert got["verdict"] is expected
    assert len(got["warnings"]) == (0 if expected else 1)
    if not expected:
        assert "Python.h" in got["warnings"][0] and "-dev" in got["warnings"][0]


@pytest.mark.parametrize(
    "enforced, version, off",
    [
        (True, "3.6.0.post26", True),
        (True, "3.7.0.post26", False),
        (True, None, False),
        (False, "3.6.0.post26", False),
    ],
)
def test_smart_app_control_keeps_a_triton_off_that_compiles_per_kernel(enforced, version, off):
    got = _run(
        _STUB_TRITON
        + f"""
from utils import code_integrity
code_integrity.smart_app_control_is_on = lambda: {enforced}
guard.importlib.metadata.version = lambda name: {{"triton-windows": {version!r}}}[name]
def build():
    return healthy
planned = guard.triton_off_reason() is None  # a load is planned before the check runs
verdicts = [guard.ensure_triton_builds(), guard.ensure_triton_builds()]
out(planned = planned, verdicts = verdicts, off = sys.modules["triton"] is None, builds = len(builds),
    disabled = bool(torch._dynamo.config.disable), warnings = records)
"""
    )
    assert got["verdicts"] == [not off, not off]
    assert got["planned"] is not off
    assert got["off"] is off and got["disabled"] is off
    assert got["builds"] == (0 if off else 1)
    assert len(got["warnings"]) == (1 if off else 0)
    if off:
        assert "Triton 3.6.0.post26" in got["warnings"][0] and "PyTorch 2.12" in got["warnings"][0]


def test_without_a_card_nothing_is_checked_or_remembered():
    got = _run(
        _STUB_TRITON
        + """
def build():
    return healthy
torch.cuda.is_available = lambda: False
first = (guard.ensure_triton_builds(), len(builds))
torch.cuda.is_available = lambda: True
out(first = first, second = (guard.ensure_triton_builds(), len(builds)))
"""
    )
    assert got == {"first": [True, 0], "second": [True, 1]}


def test_the_switch_turns_the_check_off():
    got = _run(
        _STUB_TRITON
        + """
def build():
    raise RuntimeError("no compiler")
out(verdict = guard.ensure_triton_builds(), builds = len(builds), kept = sys.modules["triton"] is stub)
""",
        {"UNSLOTH_TRITON_GUARD": "0"},
    )
    assert got == {"verdict": True, "builds": 0, "kept": True}


_REFUSED = (
    _STUB_TRITON
    + """
import importlib.util, time
folder = os.path.join({root!r}, "unsloth")
spec = importlib.util.spec_from_file_location("_unsloth_windows_refused_libraries", os.path.join(folder, "_windows_refused_libraries.py"))
refusals = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = refusals
spec.loader.exec_module(refusals)
unsloth = types.ModuleType("unsloth")
unsloth.__path__ = [folder]
unsloth.__spec__ = importlib.util.spec_from_file_location("unsloth", os.path.join(folder, "__init__.py"), submodule_search_locations = [folder])
sys.modules["unsloth"] = unsloth
waited = []
refusals.time = types.SimpleNamespace(time = time.time, monotonic = lambda: sum(waited), sleep = waited.append)
said = []
refusals._say = said.append
def refused():
    error = OSError(22, refusals._REFUSED_ENGLISH)
    error.winerror = 4551
    return error
def refused_library(name):
    def load():
        raise ImportError(f"DLL load failed while importing {{name}}: {{refusals._REFUSED_ENGLISH}}")
    try:
        load()
    except ImportError as error:
        open({helper!r}, "w").write(str(len(builds)))
        os.utime({helper!r}, (time.time(), time.time() + len(builds)))  # a new file, whatever the clock's steps
        refusals._try_again(load, error, name, {helper!r})
torch.cuda.device_count = lambda: 1
torch.cuda.get_device_capability = lambda card = 0: (12, 0)
stub.__file__ = os.path.join({cache!r}, "triton", "__init__.py")
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ["XDG_CACHE_HOME"] = {cache!r}
asked = []
def get_ptxas_version(arch = 80):
    asked.append(arch)
    if {ptxas_refused!r}:
        raise refused()
nvidia = types.ModuleType("triton.backends.nvidia")
nvidia.compiler = types.SimpleNamespace(get_ptxas_version = get_ptxas_version)
backends = types.ModuleType("triton.backends")
backends.nvidia = nvidia
"""
)
_REFUSED_END = """
sys.modules["triton.backends"], sys.modules["triton.backends.nvidia"] = backends, nvidia
on = guard.ensure_triton_builds()
guard.ensure_triton_builds()
out(on = on, builds = len(builds), waited = sum(waited), records = records, said = said, asked = asked,
    reason = guard.triton_off_reason(), triton = sys.modules["triton"] is not None,
    told = os.environ.get("UNSLOTH_TRITON_REFUSED"))
"""


def _refused(
    tmp_path: Path,
    body: str,
    ptxas_refused: bool = False,
) -> dict:
    prelude = _REFUSED.format(
        root = str(_BACKEND.parents[1]),
        helper = str(tmp_path / "cuda_utils.pyd"),
        cache = str(tmp_path),
        ptxas_refused = ptxas_refused,
    )
    return _run(prelude + textwrap.dedent(body) + _REFUSED_END)


def test_a_refused_helper_is_replaced_by_python_without_waiting(tmp_path):
    got = _refused(
        tmp_path,
        """
        installed = []
        guard._helper().install = lambda name: installed.append(name) or True
        def build():
            if not installed:
                refused_library("cuda_utils")
            return healthy
        """,
    )
    assert (got["on"], got["triton"], got["reason"]) == (True, True, None)
    assert got["builds"] == 2 and got["waited"] == 0
    assert got["told"] is None  # or every process Studio starts would leave Triton off
    assert got["records"] == [] and len(got["said"]) == 2 and "without that file" in got["said"][1]


def test_a_refused_helper_without_a_replacement_waits_once_and_names_the_reason(tmp_path):
    got = _refused(
        tmp_path,
        """
        guard._helper().install = lambda name: False
        guard._repaired_on_windows = lambda: out(repaired = True) or sys.exit("built a third time")
        def build():
            refused_library("cuda_utils")
        """,
    )
    assert (got["on"], got["triton"]) == (False, False)
    assert got["builds"] == 2 and 0 < got["waited"] <= 30
    (message,) = got["records"]
    assert "Smart App Control blocked" in message and "cuda_utils" in message
    assert "Visual Studio" not in message


def test_a_refused_ptxas_turns_triton_off_and_the_next_start_does_not_wait(tmp_path):
    body = """
    def build():
        return healthy
    """
    first, second = (_refused(tmp_path, body, ptxas_refused = True) for _ in range(2))
    for got in (first, second):
        assert (got["on"], got["triton"]) == (False, False)
        (message,) = got["records"]
        assert "ptxas" in message and "Smart App Control" in message and got["told"] == "1"
    assert 0 < first["waited"] <= 30 and second["waited"] == 0
    allowed = _refused(tmp_path, body)
    assert allowed["on"] and allowed["records"] == [] and allowed["asked"] == [120]
    assert _refused(tmp_path, body, ptxas_refused = True)["waited"] > 0


def test_the_refused_ptxas_of_a_blackwell_card_is_named(tmp_path):
    folder = tmp_path / "triton" / "backends" / "nvidia" / "bin"
    folder.mkdir(parents = True)
    (folder / "ptxas-blackwell.exe").touch()
    body = """
    def build():
        return healthy
    """
    (message,) = _refused(tmp_path, body, ptxas_refused = True)["records"]
    assert "ptxas-blackwell.exe" in message


def test_a_refused_triton_itself_is_reported_once(tmp_path):
    got = _refused(
        tmp_path,
        """
        for name in ("triton", "triton.runtime"):
            del sys.modules[name]
        class Refuse:
            def find_spec(self, name, path = None, target = None):
                if name == "triton":
                    raise ImportError("DLL load failed while importing libtriton: " + refusals._REFUSED_ENGLISH)
        sys.meta_path.insert(0, Refuse())
        """,
    )
    assert (got["on"], got["triton"], got["builds"]) == (False, False, 0)
    assert len(got["records"]) == 1


def test_results_measured_without_triton_are_kept_apart():
    got = _run(
        """
        from core import _triton_guard as guard
        from core.inference import diffusion_probe_cache as cache
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda index: types.SimpleNamespace(uuid = "GPU-1", name = "card", major = 12, minor = 0)
        cache._driver_identity = lambda hip: "580"
        import pathlib, tempfile
        root = pathlib.Path(tempfile.mkdtemp())
        cache._cache_file = lambda: root / "probe.json"
        store = cache.Namespace("race", ())
        store.put("cuda:0", "winner", "triton")
        guard._OFF_REASON = "Windows refused it"
        off = store.get("cuda:0", "winner")
        store.put("cuda:0", "winner", "torch")
        guard._OFF_REASON = None
        out(off = off, on = store.get("cuda:0", "winner"), later = cache.Namespace("race", ()).get("cuda:0", "winner"))
        """
    )
    assert got == {"off": None, "on": "triton", "later": "triton"}


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not (shutil.which("gcc") or shutil.which("clang")),
    reason = "compiles Triton's helper with the host's compiler",
)
def test_studio_itself_goes_on_without_a_refused_helper(tmp_path):
    pytest.importorskip("triton")
    got = _run(
        """
        import importlib.util, time
        from importlib.machinery import ExtensionFileLoader
        import triton
        import triton.backends.nvidia.driver as nv
        from triton.backends import backends
        real, asked = ExtensionFileLoader.create_module, []
        def create_module(self, spec):
            if spec.name == "cuda_utils":
                asked.append(spec.origin)
                raise ImportError("DLL load failed while importing cuda_utils: An Application Control policy has blocked this file.")
            return real(self, spec)
        ExtensionFileLoader.create_module = create_module
        from utils.subprocess_compat import survive_refused_windows_libraries
        platform, sys.platform = sys.platform, "win32"
        survive_refused_windows_libraries()
        sys.platform = platform
        for name, backend in backends.items():
            backend.driver.is_active = staticmethod(lambda name = name: name == "nvidia")
        nv.library_dirs = lambda: []
        nv.libraries = []  # a CI machine has no libcuda to link
        torch.cuda.device_count = lambda: 0
        from core import _triton_guard as guard
        start = time.monotonic()
        on = guard.ensure_triton_builds()
        from triton.runtime import driver
        out(on = on, asked = len(asked) > 0, quick = time.monotonic() - start < 20, records = records,
            python = type(driver.active.utils.launch).__name__)
        """,
        {"TRITON_CACHE_DIR": str(tmp_path), "PYTHONPATH": str(_BACKEND.parents[1])},
    )
    assert got == {"on": True, "asked": True, "quick": True, "records": [], "python": "function"}


_REFUSED_TRITON = (
    _STUB_TRITON
    + """
def build():
    raise ImportError("DLL load failed while importing cuda_utils: Windows Smart App Control blocked cuda_utils.pyd "
        "(or a library it loads).")
"""
)
_WORKER = """
import json, logging, sys, types
sys.path.insert(0, {backend!r})
said = []
log = logging.getLogger("worker")
log.info = log.warning = lambda text, *a: said.append(text % a)
from core import _msvc_env, _triton_guard
sys.platform = "win32"
_msvc_env._torch_is_rocm_build = lambda: False
_msvc_env.crt_headers_reachable = lambda: True
sys.modules["triton"] = types.ModuleType("triton")
_msvc_env.gate_torch_compile_on_windows(log)
print("SAID " + json.dumps([said, sys.modules["triton"] is None]))
"""


def test_a_worker_keeps_what_windows_refused_in_the_main_process():
    """Smart App Control blocks the helper in Studio's process; a worker then said "torch.compile enabled"."""
    worker = _WORKER.format(backend = str(_BACKEND))
    got = _run(
        _REFUSED_TRITON
        + f"""
import subprocess
verdict = guard.ensure_triton_builds()
done = subprocess.run([sys.executable, "-c", {worker!r}], capture_output = True, text = True)
print(done.stderr, file = sys.stderr)
said, hidden = json.loads(done.stdout.split("SAID ")[-1])
out(verdict = verdict, builds = len(builds), warnings = records, said = said, hidden = hidden)
"""
    )
    assert got["verdict"] is False and got["builds"] == 1
    # Nothing to install: the advice for a missing compiler would send the user the wrong way.
    assert len(got["warnings"]) == 1 and "Smart App Control" in got["warnings"][0]
    assert "Visual Studio" not in got["warnings"][0] and "restart Studio" in got["warnings"][0]
    assert got["hidden"] is True and len(got["said"]) == 1
    assert "enabled" not in got["said"][0] and "refused Triton earlier" in got["said"][0]


@pytest.mark.parametrize("first", ["parent", "unsloth"])
def test_a_refusal_found_elsewhere_is_not_asked_again(first):
    found = """
os.environ["UNSLOTH_TRITON_REFUSED"] = "1"
"""
    if first == "unsloth":
        found = """
sys.modules["unsloth._triton_off"] = types.SimpleNamespace(IS_OFF = True)
sys.modules["triton"] = sys.modules["triton.runtime"] = None
"""
    got = _run(
        _REFUSED_TRITON
        + """
held = types.ModuleType("core.inference.held")
held.triton, held._HAVE_TRITON = stub, True
sys.modules[held.__name__] = held
"""
        + found
        + """
verdicts = [guard.ensure_triton_builds(), guard.ensure_triton_builds()]
from core.inference.diffusion_speed import torch_compile_runtime_available
out(verdicts = verdicts, builds = len(builds), held = [held.triton is None, held._HAVE_TRITON],
    compile = torch_compile_runtime_available())
"""
    )
    assert got["verdicts"] == [False, False] and got["builds"] == 0
    assert got["held"] == [True, False] and got["compile"] is False


@pytest.mark.parametrize("text", ["cuda_utils", "libtriton"])
def test_a_refusal_in_windows_own_words_is_one(text):
    raise_it = f"""raise ImportError("DLL load failed while importing {text}: "
        "An Application Control policy has blocked this file.")"""
    refuse = f"def build():\n    {raise_it}\n"
    if text == "libtriton":
        refuse = f"""
class Refuse:
    def find_spec(self, name, path = None, target = None):
        if name == "triton":
            {raise_it}
sys.meta_path.insert(0, Refuse())
del sys.modules["triton"], sys.modules["triton.runtime"]
"""
    got = _run(
        _STUB_TRITON
        + refuse
        + """
out(verdicts = [guard.ensure_triton_builds(), guard.ensure_triton_builds()], warnings = records,
    told = os.environ.get("UNSLOTH_TRITON_REFUSED"), hidden = sys.modules["triton"] is None)
""",
        {"UNSLOTH_TRITON_REFUSED": ""},
    )
    assert got["verdicts"] == [False, False] and got["told"] == "1" and got["hidden"]
    assert len(got["warnings"]) == 1 and "Smart App Control" in got["warnings"][0]
    assert "Visual Studio" not in got["warnings"][0]


def test_image_training_asks_before_its_first_step():
    got = _run(
        _REFUSED_TRITON
        + """
import queue
from core.training import diffusion_lora_trainer as mod
seen = []
mod._config_from_dict = lambda c: types.SimpleNamespace(
    normalized = lambda: types.SimpleNamespace(resolved_family = "sdxl", num_gpus = 1))
mod.get_trainer = lambda family: lambda cfg, **kw: seen.append(
    [sys.modules["triton"] is None, torch._dynamo.config.disable])
events = queue.Queue()
mod.run_diffusion_training_process(event_queue = events, stop_queue = queue.Queue(), config = {})
out(seen = seen, events = [str(events.get()) for _ in range(events.qsize())])
"""
    )
    assert got["seen"] == [[True, True]], got["events"]
