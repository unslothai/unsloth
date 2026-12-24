# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The stand-in's probe of an installed bitsandbytes runs once per process, and an "unusable" verdict is reused
by later processes (on disk, keyed by the install, torch, driver, GPUs and library environment) so they skip
importing a broken bitsandbytes. Transient errors and missing installs are never remembered. CPU only: a fake
bitsandbytes package on sys.path, torch.cuda patched to report one GPU, the installer loaded by path."""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")
AVAILABILITY = os.path.join(REPO, "unsloth", "bnb_availability.py")

DRIVER = f"""
import importlib.util, json, os, sys, types
import torch
# Hide any real bitsandbytes: only the fake under FAKE_SITE exists (torch is already imported).
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p or ".", "bitsandbytes"))]
torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 1
torch.cuda.get_device_capability = lambda index = None: (8, 9)
sys.modules["unsloth"] = types.ModuleType("unsloth")
fixes = types.ModuleType("unsloth.import_fixes")
fixes.maybe_set_windows_rocm_bnb_version = lambda: None
sys.modules["unsloth.import_fixes"] = fixes
spec = importlib.util.spec_from_file_location("unsloth.bnb_availability", {AVAILABILITY!r})
availability = importlib.util.module_from_spec(spec)
spec.loader.exec_module(availability)
sys.modules["unsloth.bnb_availability"] = availability
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
shim._windows_default = lambda: False  # the probe's own rules, which Windows needs only with an Intel PyTorch
# The cache key needs a driver identity; UNSLOTH_TEST_DRIVER = "none" models a machine where none is readable,
# "real" keeps the shim's own reader (the host's driver library / kernel module).
if os.environ.get("UNSLOTH_TEST_DRIVER") == "none":
    shim._driver_identity = lambda rocm: None
elif os.environ.get("UNSLOTH_TEST_DRIVER") != "real":
    shim._driver_identity = lambda rocm: "api" + os.environ.get("UNSLOTH_TEST_DRIVER", "13000")
if os.environ.get("FAKE_SITE"):
    sys.path.insert(0, os.environ["FAKE_SITE"])
"""

BROKEN = """
import os
with open(os.environ["FAKE_MARKER"], "a") as f:
    f.write("import\\n")
kind = os.environ.get("FAKE_ERROR", "missing_lib")
if kind == "oom":
    raise RuntimeError("CUDA error: out of memory")
if kind == "busy":
    raise RuntimeError("CUDA error: CUDA-capable device(s) is/are busy or unavailable")
raise OSError("libbitsandbytes_cuda128.so: cannot open shared object file: No such file or directory")
"""

WORKING = """
import os, types
with open(os.environ["FAKE_MARKER"], "a") as f:
    f.write("import\\n")

class _Handle:
    restype = None

class _Lib:
    def __getattr__(self, name):
        return _Handle()

functional = types.ModuleType("bitsandbytes.functional")
functional.lib = _Lib()
"""


def fake_install(root, source):
    package = os.path.join(root, "site", "bitsandbytes")
    os.makedirs(package, exist_ok = True)
    with open(os.path.join(package, "__init__.py"), "w") as handle:
        handle.write(source)
    return os.path.join(root, "site")


def run(
    tmp_path,
    body,
    site = None,
    **env_extra,
):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "UNSLOTH_BNB_SHIM": "auto",
            "UNSLOTH_BNB_SHIM_QUIET": "1",
            "UNSLOTH_BNB_SHIM_CACHE_DIR": str(tmp_path / "cache"),
            "FAKE_MARKER": str(tmp_path / "marker"),
            "FAKE_SITE": site or "",
        }
    )
    env.pop("UNSLOTH_BNB_SHIM_CACHE", None)
    env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", DRIVER + textwrap.dedent(body)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = str(tmp_path),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    return json.loads(lines[-1][4:])


INSTALL = """
active = shim.install()
print("OUT " + json.dumps({"active": active, "probe": shim._STATE["probe"], "reason": shim._STATE["reason"]}))
"""


def imports(tmp_path):
    marker = tmp_path / "marker"
    return marker.read_text().count("import") if marker.exists() else 0


def cache_files(tmp_path):
    root = tmp_path / "cache"
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def test_second_process_skips_importing_a_broken_install(tmp_path):
    site = fake_install(tmp_path, BROKEN)
    first = run(tmp_path, INSTALL, site)
    assert first["active"] is True and first["probe"] == "import"
    assert imports(tmp_path) == 1
    files = cache_files(tmp_path)
    assert len(files) == 1 and files[0].startswith("unusable-") and files[0].endswith(".json")
    second = run(tmp_path, INSTALL, site)
    assert second["active"] is True and second["probe"] == "disk"
    assert "remembered" in second["reason"]
    # The broken bitsandbytes was not imported again.
    assert imports(tmp_path) == 1


def test_one_probe_per_process(tmp_path):
    site = fake_install(tmp_path, BROKEN)
    out = run(
        tmp_path,
        """
        verdicts = [shim._real_unusable(), shim._real_unusable(), shim.install(), shim._real_unusable()]
        print("OUT " + json.dumps(verdicts))
        """,
        site,
        UNSLOTH_BNB_SHIM_CACHE = "0",
    )
    assert out == [True, True, True, True]
    assert imports(tmp_path) == 1


def test_key_change_probes_again(tmp_path):
    site = fake_install(tmp_path, BROKEN)
    run(tmp_path, INSTALL, site)
    assert imports(tmp_path) == 1
    # A reinstall rewrites the package files.
    init = os.path.join(site, "bitsandbytes", "__init__.py")
    stat = os.stat(init)
    os.utime(init, ns = (stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert run(tmp_path, INSTALL, site)["probe"] == "import"
    assert imports(tmp_path) == 2
    # Another native library choice.
    assert run(tmp_path, INSTALL, site, BNB_CUDA_VERSION = "124")["probe"] == "import"
    assert imports(tmp_path) == 3
    # Another GPU.
    body = INSTALL.replace(
        "active = shim.install()",
        "torch.cuda.get_device_capability = lambda index = None: (9, 0)\nactive = shim.install()",
    )
    assert run(tmp_path, body, site)["probe"] == "import"
    assert imports(tmp_path) == 4
    # Each of those is remembered under its own key.
    assert run(tmp_path, INSTALL, site, BNB_CUDA_VERSION = "124")["probe"] == "disk"
    assert imports(tmp_path) == 4
    assert len(cache_files(tmp_path)) == 4


def test_transient_errors_are_not_remembered(tmp_path):
    site = fake_install(tmp_path, BROKEN)
    for kind in ("oom", "busy"):
        before = imports(tmp_path)
        out = run(
            tmp_path,
            """
            verdicts = [shim._real_unusable(), shim._real_unusable()]
            print("OUT " + json.dumps({"verdicts": verdicts, "memo": shim._STATE["unusable"]}))
            """,
            site,
            FAKE_ERROR = kind,
        )
        # Still treated as unusable for this call, but probed again each time, here and in the next process.
        assert out == {"verdicts": [True, True], "memo": None}, kind
        assert imports(tmp_path) == before + 2, kind
        assert cache_files(tmp_path) == [], kind
        run(tmp_path, INSTALL, site, FAKE_ERROR = kind)
        assert imports(tmp_path) == before + 3, kind


# What bitsandbytes >= 0.46 leaves when its library does not load: the import works, `lib` is a stub.
STUB = """
import os, sys, types
with open(os.environ["FAKE_MARKER"], "a") as f:
    f.write("import\\n")

class _Stub:
    error_msg = os.environ.get("FAKE_LOAD_ERROR")
    def __getattr__(self, name):
        return lambda *a, **k: None

functional = types.ModuleType("bitsandbytes.functional")
cextension = types.ModuleType("bitsandbytes.cextension")
functional.lib = cextension.lib = _Stub() if _Stub.error_msg else None  # 0.45 leaves None
sys.modules["bitsandbytes.functional"] = functional
sys.modules["bitsandbytes.cextension"] = cextension
"""


REFUSED = "[WinError {}] An Application Control policy has blocked this file"


@pytest.mark.parametrize("code", [577, 1260, 4551, 4559, 4581])
def test_a_smart_app_control_refusal_is_not_remembered(tmp_path, code):
    site = fake_install(tmp_path, STUB)
    for count in (1, 2):
        out = run(tmp_path, INSTALL, site, FAKE_LOAD_ERROR = REFUSED.format(code))
        # Windows may allow the file next time, so the next process has to look again.
        assert out["active"] is True and out["probe"] != "disk"
        assert imports(tmp_path) == count
        assert cache_files(tmp_path) == []


def test_a_stub_without_its_library_is_still_remembered(tmp_path):
    site = fake_install(tmp_path, STUB)
    missing = "Could not find module 'libbitsandbytes_rocm715.dll' (or one of its dependencies)"
    assert run(tmp_path, INSTALL, site, FAKE_LOAD_ERROR = missing)["probe"] == "import"
    assert run(tmp_path, INSTALL, site, FAKE_LOAD_ERROR = missing)["probe"] == "disk"


# Only the shim sees Windows; its error mode calls are recorded.
AS_WINDOWS = """
import ctypes
shim.os = types.SimpleNamespace(**vars(os))
shim.os.name = os.environ["FAKE_OS"]
modes = [0x8000]
ctypes.WinDLL = lambda name: types.SimpleNamespace(
    GetThreadErrorMode = lambda: modes[-1], SetThreadErrorMode = lambda mode, old: modes.append(mode)
)
active = shim.install()
print("OUT " + json.dumps({"active": active, "modes": modes}))
"""


def test_an_install_that_keeps_no_error_is_only_remembered_off_windows(tmp_path):
    site = fake_install(tmp_path, STUB)
    # No box may wait for a click while the probe loads the library, and the mode is put back.
    windows = {"active": True, "modes": [0x8000, 0x8001, 0x8000]}
    for count in (1, 2):
        assert run(tmp_path, AS_WINDOWS, site, FAKE_OS = "nt") == windows
        assert imports(tmp_path) == count and cache_files(tmp_path) == []
    for _ in range(2):
        out = run(tmp_path, AS_WINDOWS, site, FAKE_OS = "posix")
        assert out == {"active": True, "modes": [0x8000]}
    assert imports(tmp_path) == 3 and len(cache_files(tmp_path)) == 1


@pytest.mark.skipif(sys.platform != "win32", reason = "opens a Windows error box without the fix")
def test_a_library_windows_cannot_load_opens_no_box(tmp_path):
    (tmp_path / "bad.dll").write_bytes(b"MZ" + b"\0" * 4096)
    body = """
    import ctypes
    ctypes.WinDLL("kernel32").SetErrorMode(0)  # some shells already pass the setting on
    try:
        with shim._no_loader_box():
            ctypes.WinDLL(os.environ["BAD_DLL"])
    except OSError as error:
        print("OUT " + json.dumps(error.winerror))
    """
    # An open box would wait until the timeout.
    assert run(tmp_path, body, BAD_DLL = str(tmp_path / "bad.dll")) == 193


def test_cache_off_and_missing_or_working_installs_write_nothing(tmp_path):
    site = fake_install(tmp_path, BROKEN)
    run(tmp_path, INSTALL, site, UNSLOTH_BNB_SHIM_CACHE = "0")
    run(tmp_path, INSTALL, site, UNSLOTH_BNB_SHIM_CACHE = "0")
    assert imports(tmp_path) == 2 and cache_files(tmp_path) == []
    # Not installed: find_spec answers, nothing is stored, so a later install is probed.
    missing = run(tmp_path, INSTALL, None)
    assert missing["active"] is True and "not installed" in missing["reason"]
    assert cache_files(tmp_path) == []
    working = fake_install(str(tmp_path / "w"), WORKING)
    out = run(tmp_path, INSTALL, working)
    assert out["active"] is False and out["probe"] == "import"
    assert cache_files(tmp_path) == []


def test_native_kernels_ready_checks_a_module_once():
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                f"""
                import importlib.util, json, types
                spec = importlib.util.spec_from_file_location("_av", {AVAILABILITY!r})
                av = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(av)
                calls = []
                class Handle:
                    restype = None
                class Lib:
                    def __getattr__(self, name):
                        calls.append(name)
                        return Handle()
                bnb = types.SimpleNamespace(functional = types.SimpleNamespace(lib = Lib()))
                first = [av.native_kernels_ready(bnb, "cuda"), len(calls)]
                again = [av.native_kernels_ready(bnb, "cuda"), len(calls)]
                bnb.functional.lib = Lib()
                swapped = [av.native_kernels_ready(bnb, "cuda"), len(calls)]
                print("OUT " + json.dumps([first, again, swapped]))
                """
            ),
        ],
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert out.returncode == 0, out.stderr
    (first, again, swapped) = json.loads(out.stdout.split("OUT ")[-1])
    assert first[0] is True and first[1] > 0
    # Same module and library: answered from the first check.
    assert again == first
    # A new library object (a reload) is checked again.
    assert swapped[0] is True and swapped[1] == 2 * first[1]


def test_no_driver_identity_writes_nothing(tmp_path):
    # Without a driver version a driver upgrade that fixes the library could not change the key, so no verdict
    # is stored and every process probes the install itself.
    site = fake_install(tmp_path, BROKEN)
    run(tmp_path, INSTALL, site, UNSLOTH_TEST_DRIVER = "none")
    run(tmp_path, INSTALL, site, UNSLOTH_TEST_DRIVER = "none")
    assert imports(tmp_path) == 2 and cache_files(tmp_path) == []


@pytest.mark.skipif(
    not any(os.path.exists(p) for p in ("/proc/driver/nvidia/version", "/dev/kfd")),
    reason = "no NVIDIA or AMD GPU driver on this host",
)
def test_real_driver_identity_keeps_the_cache(tmp_path):
    # torch._C._cuda_getDriverVersion never existed, so the key reads the driver itself.
    site = fake_install(tmp_path, BROKEN)
    first = run(tmp_path, INSTALL, site, UNSLOTH_TEST_DRIVER = "real")
    second = run(tmp_path, INSTALL, site, UNSLOTH_TEST_DRIVER = "real")
    assert first["probe"] == "import" and second["probe"] == "disk"
    assert imports(tmp_path) == 1 and len(cache_files(tmp_path)) == 1


IDENTITY = """
import builtins, ctypes
class _Lib:
    def cuDriverGetVersion(self, out):
        out._obj.value = 13000
        return 0
ctypes.CDLL = lambda name, **kwargs: _Lib()
real_open = builtins.open
def fake_open(path, *args, **kwargs):
    if path == "/proc/driver/nvidia/version" and os.environ.get("FAKE_BUILD"):
        return real_open(os.environ["FAKE_BUILD"], *args, **kwargs)
    if str(path).startswith(("/proc/driver", "/sys/module")):
        raise OSError(path)
    return real_open(path, *args, **kwargs)
builtins.open = fake_open
print("OUT " + json.dumps(shim._driver_identity(False)))
"""


def test_api_version_alone_is_no_identity(tmp_path):
    # An API version survives driver upgrades that keep it, so a cached failure would outlive the fix.
    assert run(tmp_path, IDENTITY, UNSLOTH_TEST_DRIVER = "real") is None
    if os.name == "nt":  # Windows reads the build from the loaded DLL, not /proc
        return
    build = tmp_path / "build"
    build.write_text("NVRM version: 590.48.01\n")
    identity = run(tmp_path, IDENTITY, UNSLOTH_TEST_DRIVER = "real", FAKE_BUILD = str(build))
    assert identity == "api13000|NVRM version: 590.48.01"


HIP_SOURCE = r"""
#include <stdlib.h>
__attribute__((constructor)) static void load(void) {
    if (getenv("FAKE_HIP_LOADED")) abort();  /* rocprofiler's abort on a second HIP runtime */
    setenv("FAKE_HIP_LOADED", "1", 1);
}
int hipDriverGetVersion(int *out) { *out = VERSION; return 0; }
"""

HIP_IDENTITY = """
import builtins, ctypes
ctypes.CDLL(os.environ["FAKE_WHEEL_HIP"])  # what import torch maps
real_open = builtins.open
def fake_open(path, *args, **kwargs):
    if path == "/sys/module/amdgpu/version":
        return real_open(os.environ["FAKE_BUILD"], *args, **kwargs)
    return real_open(path, *args, **kwargs)
builtins.open = fake_open
identity = shim._driver_identity(True)
with real_open("/proc/self/maps") as maps:
    second = os.environ["FAKE_SYSTEM_HIP"] in maps.read()
print("OUT " + json.dumps({"identity": identity, "second": second}))
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("cc") is None,
    reason = "needs Linux and a C compiler",
)
def test_rocm_identity_reads_the_mapped_hip_runtime(tmp_path):
    # torch's wheel maps its own libamdhip64.so.7; the soname libamdhip64.so resolves (ld.so.conf) to a system
    # ROCm. Opening that second copy aborted the process (#21763).
    libs = {}
    for name, version, soname in (
        ("wheel", 71826464, "libamdhip64.so.7"),
        ("system", 70253211, "libamdhip64.so"),
    ):
        (tmp_path / name).mkdir()
        source = tmp_path / f"{name}.c"
        source.write_text(HIP_SOURCE)
        libs[name] = tmp_path / name / soname
        subprocess.run(
            ["cc", "-shared", "-fPIC", f"-DVERSION={version}", "-o", str(libs[name]), str(source)],
            check = True,
        )
    build = tmp_path / "build"
    build.write_text("6.16.13\n")
    identity = run(
        tmp_path,
        HIP_IDENTITY,
        UNSLOTH_TEST_DRIVER = "real",
        FAKE_WHEEL_HIP = str(libs["wheel"]),
        FAKE_SYSTEM_HIP = str(libs["system"]),
        FAKE_BUILD = str(build),
        LD_LIBRARY_PATH = str(tmp_path / "system"),
    )
    # A ROCm torch maps its own runtime too; either mapped copy is right, the search-path one never is.
    assert identity["second"] is False
    assert (
        identity["identity"].endswith("|6.16.13") and identity["identity"] != "api70253211|6.16.13"
    )
