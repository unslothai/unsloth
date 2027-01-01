# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The guard's changes are permanent, so use subprocesses."""

from __future__ import annotations

import importlib.util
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
sys.path.append({root!r})  # the Radeon repair is in unsloth/, which need not be installed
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
    if importlib.util.find_spec("torch") is None:
        pytest.skip("the guard works on PyTorch, which is not installed")
    code = _PRELUDE.format(backend = str(_BACKEND), root = str(_BACKEND.parents[1])) + textwrap.dedent(
        body
    )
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
        {
            "CC": cc,
            "TRITON_CACHE_DIR": str(tmp_path / "cache"),
            "UNSLOTH_TRITON_HELPER": "compiled",
        },
    )
    assert got["result"] == [64.0, 96.0, 54.0]
    assert got["compile"] is False and got["have_triton"] is False
    assert len(got["printed"]) == 1 and "restart Studio" in got["printed"][0]
    assert "Python.h" in got["printed"][0]


@pytest.mark.skipif(
    not has_real_cuda() or not sys.platform.startswith("linux"),
    reason = "launches kernels on a real card, with a POSIX shell as the compiler",
)
@pytest.mark.parametrize("backend", ["image", "video"])
def test_a_card_without_python_headers_keeps_its_kernels(tmp_path, backend):
    triton = pytest.importorskip("triton")
    if tuple(map(int, triton.__version__.split(".")[:2])) < (3, 7):
        pytest.skip("this Triton compiles C for every kernel")
    cc = _cc(tmp_path, "exit 1\n")
    got = _run(
        _REAL_TRITON + _LOAD_THEN_RENDER.format(backend = backend),
        {
            "CC": cc,
            "TRITON_CACHE_DIR": str(tmp_path / "cache"),
            "UNSLOTH_TRITON_HELPER": "",
            "PYTHONPATH": str(_BACKEND.parents[1]),
        },
    )
    assert got["result"] == [64.0, 96.0, 54.0]
    assert got["compile"] is True and got["have_triton"] is True
    assert "printed" not in got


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


_NO_COMPILED_HELPER = """
make = types.ModuleType("triton.runtime.build")
def _compile_so(src, src_path, name, **kw):
    raise {error}
make._compile_so = _compile_so
runtime.build = sys.modules["triton.runtime.build"] = make
def build():
    ours = sys.modules.get("_unsloth_triton_driver_without_cc")
    if ours is not None:
        ours.KNOWN = {{ours._key("source")}}
    utils = make._compile_so("source", "driver.c", "cuda_utils")
    return types.SimpleNamespace(utils = utils, get_current_target = lambda: "cuda:89")
"""


@pytest.mark.skipif(sys.platform == "darwin", reason = "no NVIDIA cards on a Mac")
@pytest.mark.parametrize(
    "error, refused",
    [
        ("RuntimeError('Failed to find C compiler')", False),
        ("ImportError('Windows Smart App Control blocked cuda_utils.pyd')", True),
    ],
)
@pytest.mark.parametrize("check", ["guard.ensure_triton_builds()", "env._triton_driver_builds()"])
@pytest.mark.parametrize("switch", ["", "compiled"])
def test_triton_stays_on_without_its_compiled_helper(error, refused, check, switch):
    """Pictures and videos ask the first, chat and training on Windows the second."""
    got = _run(
        _STUB_TRITON
        + _NO_COMPILED_HELPER.format(error = error)
        + f"""
from core import _msvc_env as env
torch.version.hip = None
out(on = {check}, refused = guard.refused_before(), warnings = records)
""",
        {
            "UNSLOTH_TRITON_HELPER": switch,
            "UNSLOTH_TRITON_REFUSED": "",
            "PYTHONPATH": str(_BACKEND.parents[1]),  # this copy of unsloth, installed or not
        },
    )
    if switch == "compiled":
        assert got["on"] is False and got["refused"] is refused
    else:
        assert got == {"on": True, "refused": False, "warnings": []}


@pytest.mark.parametrize("card", ["amd", "none"])
@pytest.mark.parametrize("check", ["guard.ensure_triton_builds()", "env._triton_driver_builds()"])
def test_only_nvidia_cards_get_the_replacement(card, check):
    got = _run(
        _STUB_TRITON
        + f"""
make = runtime.build = sys.modules["triton.runtime.build"] = types.ModuleType("triton.runtime.build")
own = make._compile_so = lambda *a, **k: None
build = lambda: types.SimpleNamespace(utils = healthy.utils, get_current_target = lambda: "hip:gfx1151")
torch.version.hip = "7.2" if {card!r} == "amd" else None
torch.cuda.is_available = lambda: {card!r} == "amd"
from core import _msvc_env as env
{check}
out(own = make._compile_so is own, loaded = [n for n in sys.modules if n.startswith("_unsloth_t")])
""",
        {"PYTHONPATH": str(_BACKEND.parents[1])},
    )
    assert got == {"own": True, "loaded": []}


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "Studio downloads a compiler on Linux only"
)
def test_the_replacement_waits_for_studios_compiler_download(tmp_path):
    got = _run(
        _STUB_TRITON
        + _NO_COMPILED_HELPER.format(error = "RuntimeError('Failed to find C compiler')")
        + """
torch.version.hip = None
del os.environ["CC"]
_linux_cc.ziglang_binary, _linux_cc._may_download = lambda: None, lambda: True
pending = []
def _compile_so(*a, **kw):
    pending.append(_linux_cc.compiler_is_pending())
    raise RuntimeError("the download failed")
make._compile_so = _compile_so
out(on = guard.ensure_triton_builds(), pending = pending)
""",
        {
            "CC": "",
            "PATH": str(tmp_path),
            "UNSLOTH_STUDIO_HOME": str(tmp_path),
            "UNSLOTH_TRITON_HELPER": "",
            "PYTHONPATH": str(_BACKEND.parents[1]),
        },
    )
    assert got == {"on": True, "pending": [True]}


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
holder._triton_available = lambda: "asked"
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
    asked = holder._triton_available(),
    kernels = holder._kernels(), imports = [imports("triton"), imports("triton.runtime")],
    eager = f(torch.zeros(1)).item(), render = render, native_off = native_off, warnings = records, platform = sys.platform)
"""
    )
    assert got["before"] == "kernels"
    assert got["verdicts"] == [False, False] and got["retried"] == 0
    assert got["held"] and got["flag"] is False and got["kernels"] is None
    assert got["asked"] == "asked", "the function of a core module was overwritten"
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
torch.cuda.is_available = lambda: CARD  # no driver: the imports below must not ask for the pretended card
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


# What torchao and xformers do with an installed mslk, whose quantize modules import Triton at the top.
_MSLK_INSTALLED = """
import importlib.util
folder = {folder!r}
for name, text in {{
    "mslk/__init__.py": "",
    "mslk/quantize/__init__.py": "",
    "mslk/quantize/triton/__init__.py": "",
    "mslk/quantize/triton/fp8_quantize.py": "import triton",
    "asks_like_torchao.py": (
        "import importlib.util" + chr(10) + "HAS = importlib.util.find_spec('mslk') is not None" + chr(10)
        + "if HAS:" + chr(10) + "    from mslk.quantize.triton.fp8_quantize import triton"
    ),
    "xformers/__init__.py": "import mslk",
}}.items():
    path = os.path.join(folder, name)
    os.makedirs(os.path.dirname(path), exist_ok = True)
    open(path, "w").write(text)
sys.path.insert(0, folder)
"""


@pytest.mark.parametrize("loaded_before", [False, True])
def test_no_package_still_reaches_for_triton_through_mslk(tmp_path, loaded_before):
    got = _run(
        _STUB_TRITON
        + _MSLK_INSTALLED.format(folder = str(tmp_path))
        + _CARDS.format(cards = [(6, 1)], hip = None)
        + f"""
from utils import wheel_utils
wheel_utils.xformers_requires_mslk = lambda: True
wheel_utils.xformers_torch_requirement_unmet = lambda: None
if {loaded_before}:
    import mslk
verdict = guard.ensure_triton_builds()
import asks_like_torchao
try:
    import xformers
    xf = "imported"
except ImportError:
    xf = "hidden"
from core._torchao_stub import xformers_hidden_reason
out(verdict = verdict, has_mslk = asks_like_torchao.HAS, xformers = xf, found = importlib.util.find_spec("xformers") is not None,
    reason = xformers_hidden_reason())
"""
    )
    assert got["verdict"] is False and got["has_mslk"] is False
    assert got["xformers"] == "hidden" and got["found"] is False
    assert "Triton" in got["reason"]


_NAMES_A_PIPELINE_NEEDS = """
from core import _triton_guard as guard
from core.inference import diffusion
verdict = guard.ensure_triton_builds()
torch.cuda.is_available = lambda: CARD  # no driver: the imports below must not ask for the pretended card
import transformers, diffusers
failed = {}
for home, name in ((transformers, "PreTrainedModel"), (diffusers, "ZImageTransformer2DModel"), (diffusers, "FluxPipeline"),
                   (diffusers, "WanPipeline"), (diffusers, "AutoencoderKL")):
    try:
        getattr(home, name)
    except Exception as exc:
        failed[name] = f"{type(exc).__name__}: {exc}"[:300]
out(verdict = verdict, failed = failed)
"""


@pytest.mark.parametrize("why", ["no_compiler", "old_card"])
def test_real_torchao_with_mslk_imports_once_triton_is_off(tmp_path, why):
    """A Linux install with a CUDA torch: transformers and diffusers import torchao, and that imports mslk."""
    # mslk links the NVIDIA driver's libraries, so a machine without a driver cannot load it.
    loads = subprocess.run([sys.executable, "-c", "import mslk"], capture_output = True)
    if loads.returncode != 0:
        pytest.skip("mslk is not installed or cannot load here")
    for name in ("triton", "torchao", "diffusers", "transformers"):
        pytest.importorskip(name)
    if why == "old_card":
        got = _run(
            _CARDS.format(cards = [(6, 1)], hip = None).replace("return healthy", "pass")
            + _NAMES_A_PIPELINE_NEEDS
        )
    else:
        cc = _cc(
            tmp_path,
            'echo "driver.c:3:10: fatal error: Python.h: No such file or directory" >&2\nexit 1\n',
        )
        got = _run(
            _REAL_TRITON + _NAMES_A_PIPELINE_NEEDS,
            {
                "CC": cc,
                "TRITON_CACHE_DIR": str(tmp_path / "cache"),
                "UNSLOTH_TRITON_HELPER": "compiled",
            },
        )
    assert got["verdict"] is False
    assert got["failed"] == {}


_NO_TRITON = """
import importlib.machinery
finder = importlib.machinery.PathFinder
found = finder.find_spec
finder.find_spec = staticmethod(
    lambda name, *a, **k: None if name.split(".")[0] == "triton" else found(name, *a, **k))
for name in [n for n in sys.modules if n.split(".")[0] == "triton"]:
    del sys.modules[name]
if {broken}:
    def halfway(name, *a, **k):
        if name == "triton":
            raise ImportError("libtriton.so: undefined symbol")
        return found(name, *a, **k)
    finder.find_spec = staticmethod(halfway)
from torch.utils import _triton as torch_asks
torch_asks.has_triton_package.cache_clear()
if not CARD:  # what torch does for a compile on a card
    from torch._inductor import exc, scheduler
    def create_backend(*a, **k):
        raise exc.TritonMissing(sys._getframe())
    scheduler.Scheduler.create_backend = create_backend
"""


@pytest.mark.parametrize("broken", [False, True], ids = ["not_installed", "broken"])
@pytest.mark.parametrize("backend", ["image", "video"])
def test_a_load_without_the_triton_package_never_compiles(backend, broken):
    """torch.compile on a card raised TritonMissing at the first call, and the picture ended with HTTP 500."""
    pytest.importorskip("torch.utils._triton")
    got = _run(
        _NO_TRITON.format(broken = broken)
        + _LOAD_THEN_RENDER.format(backend = backend).replace(
            "load.join()", "load.join()\ntorch.cuda.is_available = lambda: CARD"
        )
        + "from core import _triton_guard\nout(**json.loads(json.dumps(dict(result = [add, compiled, bmm], "
        "have_triton = bias._HAVE_TRITON, compile = torch_compile_runtime_available(), **_triton_guard.slower_status()))))\n",
        {"TORCHDYNAMO_DISABLE": ""},
    )
    assert got["result"] == [64.0, 96.0, 54.0]
    assert got["have_triton"] is False and got["compile"] is False
    told = [line for line in got.get("printed", []) if "cannot build GPU kernels" in line]
    assert len(told) == 1, got
    assert "pip install" in told[0] and "Pictures and videos still work" in told[0]
    assert ("cannot be imported" if broken else "is not installed") in told[0]
    assert ("cannot be imported" if broken else "is not installed") in got["slower_notice"]
    assert "pip install" in got["slower_command"] and sys.executable in got["slower_command"]
    assert got["slower_command"] in got["slower_notice"]
    assert ("--force-reinstall" in got["slower_command"]) is broken


def test_no_hint_without_a_card():
    pytest.importorskip("torch.utils._triton")
    got = _run(
        _NO_TRITON.format(broken = False) + "torch.cuda.is_available = lambda: False\n"
        "from core import _triton_guard as guard\n"
        "out(builds = guard.ensure_triton_builds(), off = guard.triton_off_reason(), **guard.slower_status())\n"
    )
    assert got == {"builds": True, "off": None, "slower_notice": None, "slower_command": None}


@pytest.mark.parametrize(
    "torch_version, asks, want",
    [
        ("2.14.1", "triton~=3.8.0", ["triton~=3.8.0"]),
        ("2.11.0+cu130", "triton==3.6.0", ["triton==3.6.0"]),
        (
            "2.14.1+rocm7.2",
            "triton-rocm~=3.8.0",
            ["--index-url", "https://download.pytorch.org/whl/rocm7.2", "triton-rocm~=3.8.0"],
        ),
        (
            "2.15.0+rocm7.14",
            "triton-rocm~=3.9.0",
            ["--index-url", "https://download.pytorch.org/whl/rocm7.14", "triton-rocm~=3.9.0"],
        ),
        (
            "2.9.1+rocm6.4",
            "pytorch-triton-rocm==3.5.1",
            [
                "--index-url",
                "https://download.pytorch.org/whl/rocm6.4",
                "pytorch-triton-rocm==3.5.1",
            ],
        ),
        (
            "2.9.1+rocm7.2.0.lw.git7e1940d4",
            "triton==3.5.1+rocm7.2.0.gita272dfa8",
            [
                "--find-links",
                "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/",
                "triton==3.5.1+rocm7.2.0.gita272dfa8",
            ],
        ),
        *(
            (torch, triton, ["--index-url", "https://repo.amd.com/rocm/whl-multi-arch/", triton])
            for torch, triton in (
                ("2.11.0+rocm7.13.0", "triton==3.6.0+rocm7.13.0"),
                ("2.11.0+rocm7.14.0", "triton==3.7.1+git0263a6a6.rocm7.14.0"),
            )
        ),
    ],
)
def test_the_command_names_the_package_and_index_of_the_installed_torch(
    monkeypatch, torch_version, asks, want
):
    from core import _triton_guard as guard

    monkeypatch.setattr(guard.sys, "platform", "linux")
    monkeypatch.setattr(guard.importlib.metadata, "version", lambda name: torch_version)
    monkeypatch.setattr(
        guard.importlib.metadata,
        "requires",
        lambda name: ["numpy", f'{asks}; platform_system == "Linux"'],
    )
    assert guard._package_specs() == want


@pytest.mark.parametrize("space", [False, True])
@pytest.mark.parametrize("uv", ["on_path", "elsewhere", None])
def test_the_command_runs_in_a_shell_with_studios_own_python(monkeypatch, tmp_path, uv, space):
    """In PowerShell, < in a version is a redirection."""
    from core import _triton_guard as guard
    from unsloth_pwsh_runner import run_pwsh
    from utils import mlx_repair

    home = tmp_path / ("Jo Li" if space else "jo")
    home.mkdir()
    windows = sys.platform == "win32"

    def program(name):
        path = home / (f"{name}.ps1" if windows else name)
        path.write_text(
            f"'{name} ' + ($args -join ' ')\n" if windows else f'#!/bin/sh\necho {name} "$@"\n',
            encoding = "utf-8",
        )
        path.chmod(0o755)
        return str(path)

    tool, python = program("uv"), program("python")
    monkeypatch.setattr(mlx_repair, "_uv_executable", lambda: tool if uv else None)
    monkeypatch.setattr(
        guard.shutil, "which", lambda name: tool if uv == "on_path" and name == "uv" else None
    )
    monkeypatch.setattr(guard.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(guard.sys, "executable", python)
    spec = "triton-windows>=3.8,<3.9"
    monkeypatch.setattr(guard, "_package_specs", lambda: [spec])
    line = guard._install_command("--force-reinstall")
    monkeypatch.undo()
    env = dict(os.environ)
    if uv == "on_path":
        env["PATH"] = os.pathsep.join([str(home), env["PATH"]])
    shell = (
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]
        if windows
        else ["sh", "-c"]
    )
    run = run_pwsh if windows else subprocess.run
    done = run([*shell, line], capture_output = True, text = True, env = env, timeout = 120)
    assert done.returncode == 0, (line, done.stderr)
    said = done.stdout.replace('"', "").strip()
    assert said == (
        f"uv pip install --python {python} --force-reinstall {spec}"
        if uv
        else f"python -m pip install --force-reinstall {spec}"
    ), line


@pytest.mark.parametrize("studios_own", [True, False])
def test_the_command_names_studios_own_uv_by_its_path(monkeypatch, tmp_path, studios_own):
    from core import _triton_guard as guard
    from core.inference import cosmos_guardrail_install as guardrail
    from utils import mlx_repair, paths

    uv = tmp_path / ("uv" if studios_own else "bin") / mlx_repair._UV_NAME
    monkeypatch.setattr(paths, "studio_root", lambda: tmp_path)
    monkeypatch.setattr(mlx_repair.shutil, "which", lambda name: str(uv) if name == "uv" else None)
    monkeypatch.setattr(guard, "_package_specs", lambda: ["triton"])
    for line in (guard._install_command(), guardrail.manual_install_command()):
        assert (str(uv) in line) is studios_own, line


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


_CARDS = """
cards = {cards!r}
torch.version.hip = {hip!r}
torch.cuda.device_count = lambda: len(cards)
torch.cuda.get_device_capability = lambda index = None: tuple(cards[index or 0])
torch.cuda.get_device_name = lambda index = None: "Card %d" % (index or 0)
logging.getLogger("core._triton_guard").setLevel(logging.INFO)
told = []
class Told(logging.Handler):
    def emit(self, record):
        told.append(record.getMessage())
logging.getLogger("core._triton_guard").addHandler(Told())
def build():
    return healthy
"""


@pytest.mark.parametrize(
    "cards, hip, on",
    [
        ([(6, 1)], None, False),
        ([(5, 2), (6, 1)], None, False),
        ([(7, 0)], None, True),
        ([(7, 5)], None, True),
        ([(8, 6), (6, 1)], None, True),
        ([(6, 1)], "7.2", True),
    ],
    ids = ["gtx10", "gtx900_and_gtx10", "volta", "gtx16", "rtx_with_a_gtx10_beside_it", "rocm"],
)
def test_a_card_older_than_triton_supports_never_tries_a_compile(cards, hip, on):
    got = _run(
        _STUB_TRITON
        + _CARDS.format(cards = cards, hip = hip)
        + """
verdicts = [guard.ensure_triton_builds(), guard.ensure_triton_builds()]
disabled, value, runtime = bool(torch._dynamo.config.disable), None, None
if disabled:
    from core.inference.diffusion_speed import torch_compile_runtime_available
    value = torch.compile(lambda x: x + 1, backend = lambda gm, inputs: 1 / 0)(torch.zeros(1)).item()
    runtime = torch_compile_runtime_available()
out(verdicts = verdicts, kept = sys.modules["triton"] is stub, builds = len(builds), disabled = disabled, value = value,
    runtime = runtime, told = told, warnings = records)
"""
    )
    assert got["verdicts"] == [on, on] and got["kept"] is on
    assert got["builds"] == (1 if on else 0) and got["disabled"] is not on
    assert got["warnings"] == []
    if on:
        assert got["told"] == []
    else:
        assert got["value"] == 1.0 and got["runtime"] is False
        major, minor = cards[0]
        assert got["told"] == [
            f"Triton and torch.compile stay off: Card 0 has compute capability {major}.{minor}, and Triton needs 7.0 "
            "or newer. Pictures and videos still work, only slower."
        ]


_USES_OF_TRITON = """
from core.inference import diffusion_vae_fused as vae
vae.is_rocm_torch = lambda torch: False
vae._toolchain_ok = lambda: True
vae._kernels = lambda: types.SimpleNamespace()
"""


def test_a_load_on_the_old_card_of_two_takes_triton_from_every_kernel():
    """The fused VAE and its like only ask whether Triton is there, so the load's own card decides."""
    got = _run(
        _STUB_TRITON
        + _CARDS.format(cards = [(8, 6), (6, 1)], hip = None)
        + _USES_OF_TRITON
        + """
steps = []
for ordinal in (0, 1, 0, 1):
    verdict = guard.ensure_triton_builds(ordinal = ordinal)
    steps.append([verdict, vae.runtime_ok(), bool(torch._dynamo.config.disable), sys.modules["triton"] is stub])
out(steps = steps, told = told)
"""
    )
    assert got["steps"] == [
        [True, True, False, True],
        [False, False, True, False],
        [False, False, True, False],
        [False, False, True, False],
    ]
    assert got["told"] == [
        "Triton and torch.compile stay off: Card 1 has compute capability 6.1, and Triton needs 7.0 or newer. "
        "Pictures and videos still work, only slower. Restart Studio before using the newer card again."
    ]


@pytest.mark.parametrize("backend", ["image", "video"])
def test_a_load_checks_the_card_it_goes_to_and_a_poll_checks_none(backend):
    got = _run(
        _STUB_TRITON
        + _CARDS.format(cards = [(8, 6), (6, 1)], hip = None)
        + f"""
if {backend!r} == "image":
    from core.inference import diffusion as mod
    instance = mod.DiffusionBackend()
    mod.detect_family_for_pick = lambda *a, **k: (_ for _ in ()).throw(ValueError("stop here"))
else:
    from core.inference import video as mod
    instance = mod.VideoBackend()
    mod._detect_load_family = lambda *a, **k: (_ for _ in ()).throw(ValueError("stop here"))
asked = []
own = guard.card_below_triton
guard.card_below_triton = lambda index = None: asked.append(index) or own(index)
for poll in ("status", "load_progress", "generate_progress"):
    getattr(instance, poll)()
polled = list(asked)
import threading
load = threading.Thread(target = instance._run_load, kwargs = dict(repo_id = "a/b", gpu_ordinal = 1, _load_token = instance._load_token))
load.start()
load.join()
out(polled = polled, first = asked[:1], off = guard.triton_off_reason())
"""
    )
    assert got["polled"] == []
    assert got["first"] == [1] and got["off"].startswith("Card 1 has compute capability 6.1")


def test_every_load_passes_the_guard_without_pytorch():
    got = _run(
        """
for name in [n for n in sys.modules if n == "torch" or n.startswith("torch.")]:
    del sys.modules[name]
class NoTorch:
    def find_spec(self, name, path = None, target = None):
        if name.partition(".")[0] == "torch":
            raise ModuleNotFoundError("No module named 'torch'", name = "torch")
sys.meta_path.insert(0, NoTorch())
from core import _triton_guard as guard
out(verdicts = [guard.ensure_triton_builds(None, None, "video") for _ in range(3)], after = guard.card_after_unload(guard.logger, None, "video"))
"""
    )
    assert got == {"verdicts": [True, True, True], "after": None}


@pytest.mark.parametrize(
    "name, native",
    [("minimax_h3_fl2va-Q4_K_M.gguf", True), ("wan2.2-ti2v-5b-Q4_K_M.gguf", False)],
)
def test_a_native_video_model_on_the_old_card_leaves_triton_on(name, native):
    got = _run(
        _STUB_TRITON
        + _CARDS.format(cards = [(8, 6), (6, 1)], hip = None)
        + _BACKENDS.format(backend = "video")
        + f"""
from core.inference.video_families import detect_video_family
fam = detect_video_family("MiniMax-H3" if {native!r} else "Wan2.2-TI2V-5B")
mine.validate_load_request = lambda *a, **k: fam
ran = []
own = mine._run_load
mine._run_load = lambda **k: ran.append(own(**k))
mine.begin_load(repo_id = "new/model", gguf_filename = {name!r}, family_override = fam.name, gpu_ordinal = 1)
import time
for _ in range(1200):
    if ran:
        break
    time.sleep(0.05)
out(engine = mine._loading.engine, error = mine._loading.error, off = guard.triton_off_reason())
"""
    )
    assert got["engine"] == ("sd_cpp" if native else "diffusers") and "stop here" in got["error"]
    assert (got["off"] is None) == native


_BACKENDS = """
from core.inference import diffusion, video
images, videos = diffusion.DiffusionBackend(), video.VideoBackend()
diffusion._diffusion_backend, video._backend = images, videos
mine, other = (images, videos) if {backend!r} == "image" else (videos, images)
def stop(*a, **k):
    raise ValueError("stop here")
diffusion.detect_family_for_pick = video._detect_load_family = stop
def load(ordinal, **pick):
    import threading
    mine._loading = types.SimpleNamespace(error = None, repo_id = "new/model")
    thread = threading.Thread(target = mine._run_load, kwargs = dict(repo_id = "new/model", gpu_ordinal = ordinal, _load_token = mine._load_token, **pick))
    thread.start()
    thread.join()
    return mine._loading.error
resident = lambda **k: types.SimpleNamespace(repo_id = "old/model", **k)
guard.ensure_triton_builds(ordinal = 0)
"""


@pytest.mark.parametrize("backend", ["image", "video"])
def test_a_failed_load_on_the_old_card_leaves_triton_to_the_model_still_loaded(backend):
    got = _run(
        _STUB_TRITON
        + _CARDS.format(cards = [(8, 6), (6, 1)], hip = None)
        + _BACKENDS.format(backend = backend)
        + f"""
mine._state = resident(engine = "diffusers")
error = load(1)
kept = [guard.triton_off_reason(), sys.modules["triton"] is stub]
mine._state = None
guard.card_after_unload(guard.logger, 0, {backend!r})
newer = guard.triton_off_reason()
guard.card_after_unload(guard.logger, 1, {backend!r})
out(error = error, kept = kept, newer = newer, off = guard.triton_off_reason())
"""
    )
    assert "stop here" in got["error"]
    assert got["kept"] == [None, True] and got["newer"] is None
    assert got["off"].startswith("Card 1 has compute capability 6.1")


@pytest.mark.parametrize("backend", ["image", "video"])
@pytest.mark.parametrize("what", ["loaded", "loading", "native", "native loading", "failed"])
def test_a_load_on_the_old_card_leaves_triton_to_the_other_media_model(backend, what):
    got = _run(
        _STUB_TRITON
        + _CARDS.format(cards = [(8, 6), (6, 1)], hip = None)
        + _BACKENDS.format(backend = backend)
        + f"""
if {what!r} in ("loaded", "native"):
    other._state = resident(engine = "sd_cpp" if {what!r} == "native" else "diffusers")
else:
    other._loading = resident(
        error = "it failed" if {what!r} == "failed" else None, engine = "sd_cpp" if {what!r} == "native loading" else "diffusers"
    )
newer = load(0)
error = load(1)
off, kept = guard.triton_off_reason(), sys.modules["triton"] is stub
from core.inference import diffusion_speed as speed
speed.torch_compile_runtime_available = lambda: True
compiled = speed._gguf_dequant_compilable(is_gguf = True, on_cuda = True, family_allows_compile = True, target = types.SimpleNamespace(ordinal = 1))
other._state = other._loading = None
load(1)
out(newer = newer, error = error, off = off, kept = kept, compiled = compiled, later = guard.triton_off_reason())
"""
    )
    assert "stop here" in got["newer"] and "stop here" in got["error"]
    if what in ("loaded", "loading"):
        assert got["off"] is None and got["kept"] and not got["compiled"] and got["later"]
    else:
        assert got["off"].startswith("Card 1")


def test_beside_a_newer_card_only_the_old_one_unpacks_gguf_uncompiled():
    got = _run(
        _STUB_TRITON
        + _CARDS.format(cards = [(6, 1), (8, 6)], hip = None)
        + """
from core.inference import diffusion_speed as speed
speed.torch_compile_runtime_available = lambda: True
target = lambda index: types.SimpleNamespace(backend = "cuda", ordinal = index)
out(compiled = [speed._gguf_dequant_compilable(True, True, True, target(i)) for i in (0, 1, None)])
"""
    )
    assert got["compiled"] == [False, True, False]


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


_CIRCLE = {
    "compiler/__init__.py": "",
    "compiler/code_generator.py": "import time\ndef flatten(): pass\ntime.sleep(1)\nfrom ..experimental.gluon import language\n",
    "experimental/__init__.py": "",
    "experimental/gluon/__init__.py": "from triton.compiler.code_generator import flatten\n",
    "experimental/gluon/language.py": "",
}


@pytest.mark.parametrize("guarded", [False, True])
def test_two_threads_that_build_their_first_kernels_do_not_deadlock(tmp_path, guarded):
    for name, text in _CIRCLE.items():
        path = tmp_path / "triton" / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text)
    got = _run(
        _STUB_TRITON
        + f"""
import importlib, threading
stub.__path__ = [{str(tmp_path / "triton")!r}]
def build():
    return healthy
verdict = guard.ensure_triton_builds() if {guarded} else True
errors = []
def first_build(name):
    try:
        importlib.import_module(name)
    except Exception as exc:
        errors.append(type(exc).__name__)
threads = [threading.Thread(target = first_build, args = (n,)) for n in (
    "triton.compiler.code_generator", "triton.experimental.gluon.language")]
threads[0].start()
while "triton.compiler.code_generator" not in sys.modules:
    pass
threads[1].start()
[t.join() for t in threads]
out(verdict = verdict, errors = errors, builds = len(builds))
"""
    )
    assert got["verdict"] is True
    if guarded:
        assert got["errors"] == [] and got["builds"] == 1
    else:
        assert "_DeadlockError" in got["errors"]  # else this test shows nothing


def test_after_the_check_a_first_build_imports_nothing_more_of_triton():
    pytest.importorskip("triton")
    got = _run(
        _REAL_TRITON
        + """
from core import _triton_guard as guard
guard._build_driver = lambda: None
verdict = guard.ensure_triton_builds()
before = set(sys.modules)
import importlib
for name in ("triton.compiler.code_generator", "triton.language.semantic", "triton.experimental.gluon"):
    importlib.import_module(name)
out(verdict = verdict, late = sorted(n for n in set(sys.modules) - before if n.startswith("triton")))
"""
    )
    assert got["verdict"] is True and got["late"] == []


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


@pytest.mark.parametrize("helper", [False, True])
def test_a_refusal_says_what_to_set_and_how_to_get_the_signed_helper(helper):
    got = _run(
        _REFUSED_TRITON
        + f"""
import importlib.util
found = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a: {helper} if name == "unsloth_triton_helper" and {helper} else (
    None if name == "unsloth_triton_helper" else found(name, *a))
before = guard.precision_blocked_reason()
guard.ensure_triton_builds()
from core.inference import diffusion
from core.inference.diffusion_auto_policy import precision_refusal_message
target = types.SimpleNamespace(backend = "cuda", device = "cuda", dtype = torch.bfloat16, supports_default_torch_compile = True)
reason = diffusion._pipeline_quant_uncompilable_reason(target, None, None, model_kind = "pipeline")
out(before = before, warnings = records,
    refused = precision_refusal_message("transformer_quant", "fp8", reason, off_label = "Off to run the checkpoint as-is"))
"""
    )
    assert got["before"] is None and len(got["warnings"]) == 1
    warning, refused = got["warnings"][0], got["refused"]
    assert "still work, only slower, with Precision (Advanced settings) on Auto" in warning
    assert "FP8" in warning and "INT8" not in warning and "restart Studio" in warning
    assert refused.startswith(
        "transformer_quant='fp8' could not be used: "
    )  # the page's toast looks for this
    assert (
        "Smart App Control blocked" in refused
        and "Set Precision (Advanced settings) to Auto" in refused
    )
    for text in (warning, refused):
        assert ("unsloth studio update" in text) is not helper
        assert ("Wait a while" in text) is helper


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
