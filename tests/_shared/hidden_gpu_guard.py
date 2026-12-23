# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A test run started with every GPU hidden (CUDA_VISIBLE_DEVICES empty or -1) never reaches one.

Once the driver has found cards, it keeps them for the rest of the process. Many tests remove or change the mask,
and one device count inside such a test left every card of the host usable, also after the mask was back: the next
CUDA call opened a context (up to about 600 MiB) on each card it named.
So the state at the start of the run decides, not the mask at the time of the call:

* torch: its C++ code keeps the first device count, so one is taken while the cards are hidden; its Python side
  reports no cards, and a CUDA initialisation is refused and recorded.
* ctypes: libcuda and NVML do not load, as on a host without an NVIDIA driver.
* child processes: one started without the empty mask finds unloadable driver libraries (Linux, first on
  LD_LIBRARY_PATH, so the mask a test gives its child stays as it is) or gets the empty mask (Windows). The host's
  own nvidia-smi is not found.
"""

import atexit
import ctypes
import functools
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback

MASK = "CUDA_VISIBLE_DEVICES"
_HIDDEN = ("", "-1")
_DRIVER_LIBRARY = re.compile(
    r"(?:^|[\\/])(?:libcuda\.so|libnvidia-ml\.so|nvcuda\.dll|nvcuda$|nvml\.dll|nvml$)",
    re.IGNORECASE,
)
# (mask, stack) of every refused CUDA initialisation since the last clear().
attempts = []
_installed = False
_host_smi = frozenset()
# Holds empty files named like the driver libraries: the loader stops at them ("file too short").
stub_dir = None


def c_mask():
    """CUDA_VISIBLE_DEVICES as the driver reads it: the C environment, which os.environ writes reach."""
    if os.name == "nt":
        raw = os.environ.get(MASK)
        return None if raw is None else raw.strip()
    getenv = ctypes.CDLL(None).getenv
    getenv.restype, getenv.argtypes = ctypes.c_char_p, [ctypes.c_char_p]
    raw = getenv(MASK.encode())
    return None if raw is None else raw.decode(errors = "replace").strip()


def installed():
    return _installed


def _audit(event, args):
    if event == "ctypes.dlopen" and args and args[0]:
        name = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else ""
        if _DRIVER_LIBRARY.search(name):
            raise OSError(f"{name}: not loaded, this test run hides every GPU")


def _count_while_hidden(count):
    """One real count with the cards hidden: torch's C++ code keeps the first answer for the process."""
    before = os.environ.get(MASK)
    os.environ[MASK] = ""
    try:
        count()
    except Exception:
        pass
    finally:
        if before is None:
            del os.environ[MASK]
        else:
            os.environ[MASK] = before


def guard_torch(torch):
    c = getattr(torch, "_C", None)
    init, count = getattr(c, "_cuda_init", None), getattr(c, "_cuda_getDeviceCount", None)
    if init is None or getattr(init, "_hidden_gpu_guard", False):
        return

    def _cuda_init(*args, **kwargs):
        mask = c_mask()
        if mask not in _HIDDEN:
            attempts.append((mask, "".join(traceback.format_stack(limit = 12)[:-1])))
            raise RuntimeError("a CPU test initialised CUDA after unhiding the GPUs (refused)")
        raise RuntimeError("No CUDA GPUs are available")

    _cuda_init._hidden_gpu_guard = True
    c._cuda_init = _cuda_init
    if count is not None:
        _count_while_hidden(count)
        c._cuda_getDeviceCount = lambda: 0


class _GuardTorchOnImport:
    """Stays installed: a test that drops torch from sys.modules gets a fresh, unguarded torch._C."""

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if name != "torch":
            return None
        # The finders behind this one, asked directly: importlib.util.find_spec returns a loaded module's old spec.
        behind = sys.meta_path[sys.meta_path.index(self) + 1 :] if self in sys.meta_path else []
        spec = None
        for finder in behind:
            find = getattr(finder, "find_spec", None)
            spec = None if find is None else find(name, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def _exec(module):
            exec_module(module)
            guard_torch(module)

        spec.loader.exec_module = _exec
        return spec


def _hides(source):
    raw = source.get(MASK)
    if raw is None:
        raw = {os.fsencode(k): v for k, v in source.items()}.get(MASK.encode())
    return raw is not None and os.fsdecode(raw).strip() in _HIDDEN


def _closed(source):
    """The one variable that keeps a child with this environment off the cards, and its value."""
    if stub_dir is None:
        return MASK, ""
    own = {os.fsencode(k): v for k, v in source.items()}.get(b"LD_LIBRARY_PATH")
    own = os.fsdecode(own) if own else ""
    return "LD_LIBRARY_PATH", f"{stub_dir}{os.pathsep}{own}" if own else stub_dir


def _hidden_env(env):
    """``env`` for a child that reaches no card; the same object when it hides them already."""
    source = os.environ if env is None else env
    if _hides(source):
        return env
    name, value = _closed(source)
    hidden = {k: v for k, v in source.items() if os.fsencode(k) != name.encode()}
    hidden[name] = value
    return hidden


def _is_host_smi(args, executable, env):
    program = executable
    if program is None:
        program = args if isinstance(args, (str, bytes, os.PathLike)) else next(iter(args), "")
    program = os.fsdecode(program)
    if "nvidia-smi" not in os.path.basename(program):
        return False
    path = (os.environ if env is None else env).get("PATH")
    found = shutil.which(program, path = path)
    return found is not None and os.path.realpath(found) in _host_smi


def _guard_children():
    real = subprocess.Popen.__init__
    signature = inspect.signature(real)

    @functools.wraps(real)
    def __init__(self, *args, **kwargs):
        call = signature.bind(self, *args, **kwargs)
        given = call.arguments
        env = given.get("env")
        if _is_host_smi(given["args"], given.get("executable"), env):
            # What Popen.__del__ reads on an instance that never started.
            self._child_created = False
            raise FileNotFoundError(2, "this test run hides every GPU", "nvidia-smi")
        hidden = _hidden_env(env)
        if hidden is not env:
            given["env"] = hidden
        real(*call.args, **call.kwargs)

    subprocess.Popen.__init__ = __init__

    if os.name == "nt":
        return
    from multiprocessing import util

    spawn = util.spawnv_passfds

    @functools.wraps(spawn)
    def spawnv_passfds(*args, **kwargs):
        # This call takes no environment: it hands over the process's own.
        if _hides(os.environ):
            return spawn(*args, **kwargs)
        name, value = _closed(os.environ)
        before = os.environ.get(name)
        os.environ[name] = value
        try:
            return spawn(*args, **kwargs)
        finally:
            if before is None:
                del os.environ[name]
            else:
                os.environ[name] = before

    util.spawnv_passfds = spawnv_passfds


def install():
    """Guards this process when it was started with every GPU hidden. True when it is guarded."""
    global _installed, _host_smi, stub_dir
    if _installed:
        return True
    if os.environ.get(MASK, "x").strip() not in _HIDDEN:
        return False
    _installed = True
    smi = [shutil.which("nvidia-smi"), "/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]
    _host_smi = frozenset(os.path.realpath(p) for p in smi if p and os.path.isfile(p))
    if sys.platform.startswith("linux"):
        stub_dir = tempfile.mkdtemp(prefix = "hidden-gpu-")
        atexit.register(shutil.rmtree, stub_dir, ignore_errors = True)
        for name in ("libcuda.so.1", "libcuda.so", "libnvidia-ml.so.1", "libnvidia-ml.so"):
            open(os.path.join(stub_dir, name), "w").close()
    sys.addaudithook(_audit)
    if sys.platform != "darwin":  # no NVIDIA driver there
        _guard_children()
    if "torch" in sys.modules:
        guard_torch(sys.modules["torch"])
    sys.meta_path.insert(0, _GuardTorchOnImport())
    return True
