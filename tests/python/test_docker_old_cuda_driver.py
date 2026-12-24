# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The CUDA image starts and finds the GPU on a pre-570 host driver (GeForce / RTX on 550-565, CUDA 12.4-12.7).

Two things stopped it: the base image's NVIDIA_REQUIRE_CUDA=cuda>=12.8 (the toolkit refuses to create the
container), and the base's CUDA 12.8 forward-compat libcuda, which recent toolkits load ahead of the host driver
and which fails with error 804 on non data center GPUs. The driver is mocked: two tiny C libraries stand in for
the compat and host libcuda, and ldconfig / nvidia-smi are stubs.
"""

import os
import re
import shutil
import stat
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_DOCKER = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "docker")
_ENTRYPOINT = os.path.join(_DOCKER, "entrypoint.sh")
_DOCKERFILE = os.path.join(_DOCKER, "Dockerfile")

_CC = shutil.which("cc") or shutil.which("gcc")
_needs_shell_and_cc = pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None or _CC is None or sys.platform == "darwin",
    reason = "POSIX shell, a C compiler and Linux /proc/self/maps required",
)
# As root the entrypoint rewrites the real /etc/ld.so.conf.d; that branch was checked on hardware instead.
_not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason = "would edit the host loader config"
)

# What load_libcuda prints: the libcuda a fresh process loads by default, its CUDA version and cuInit result.
_LOAD = (
    "import ctypes; l = ctypes.CDLL('libcuda.so.1'); v = ctypes.c_int(); l.cuDriverGetVersion(ctypes.byref(v)); "
    "rc = l.cuInit(0); f = [x.split()[-1] for x in open('/proc/self/maps') if 'libcuda.so' in x]; "
    "print('LOADED', v.value, rc, f[0])"
)


def _stub(path, body):
    with open(path, "w", encoding = "utf-8") as f:
        f.write("#!/usr/bin/env bash\n" + body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


def _fake_libcuda(directory, file_version, version, init_rc):
    """libcuda.so.<file_version> answering cuDriverGetVersion / cuInit, plus its libcuda.so.1 link"""
    os.makedirs(directory, exist_ok = True)
    src = os.path.join(directory, f"fake_cuda_{file_version}.c")
    with open(src, "w", encoding = "utf-8") as f:
        f.write(
            f"int cuDriverGetVersion(int *v) {{ *v = {version}; return 0; }}\n"
            f"int cuInit(unsigned int flags) {{ (void)flags; return {init_rc}; }}\n"
        )
    lib = os.path.join(directory, f"libcuda.so.{file_version}")
    subprocess.run([_CC, "-shared", "-fPIC", "-o", lib, src], check = True)
    link = os.path.join(directory, "libcuda.so.1")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.basename(lib), link)
    return link


def _run(
    tmp_path,
    compat = (12080, 804),
    host = (12040, 0),
    host_driver = "550.144.03",
    extra_env = None,
    layout = "ldconfig",
):
    """Boot the entrypoint with the compat libcuda (570.124.06) loaded by default, as the toolkit leaves it.

    layout "ldconfig": compat dir first in the loader cache (cuda-compat-mode=ldconfig, what Vast hosts showed);
    "mount": compat file next to the host's in the driver dir, libcuda.so.1 pointing at it (the default mount mode);
    "none": a driver new enough that the toolkit injects nothing.
    """
    compat_dir = str(tmp_path / "usr" / "local" / "cuda-12.8" / "compat")
    host_dir = str(tmp_path / "usr" / "lib" / "x86_64-linux-gnu")
    host_link = _fake_libcuda(host_dir, host_driver, *host)
    if layout == "mount":
        first = _fake_libcuda(host_dir, "570.124.06", *compat)
        search = host_dir
    elif layout == "ldconfig":
        first = _fake_libcuda(compat_dir, "570.124.06", *compat)
        search = compat_dir
    else:
        first, search = host_link, host_dir
    bindir = tmp_path / "bin"
    bindir.mkdir()
    listing = f"\tlibcuda.so.1 (libc6,x86-64) => {first}\n"
    if first != host_link:
        listing += f"\tlibcuda.so.1 (libc6,x86-64) => {host_link}\n"
    _stub(str(bindir / "ldconfig"), f"printf '%b' '{listing}'\n")
    _stub(
        str(bindir / "nvidia-smi"),
        f'case "$*" in\n  *compute_cap*) echo "8.6" ;;\n  *driver_version*) echo "{host_driver}" ;;\n'
        '  *) echo "GPU 0: NVIDIA GeForce RTX 3090 (UUID: GPU-abc)" ;;\nesac\n',
    )
    _stub(str(bindir / "python3"), f'exec "{sys.executable}" "$@"\n')
    env = {
        "PATH": str(bindir) + ":/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "UNSLOTH_STUDIO_HOME": str(tmp_path / "studio"),
        "UNSLOTH_SKIP_GPU_CHECK": "1",
        # the loader cache order, modelled by the search path so the test never edits /etc
        "LD_LIBRARY_PATH": search,
        "NVIDIA_CTK_LIBCUDA_DIR": host_dir,
    }
    env.update(extra_env or {})
    proc = subprocess.run(
        [shutil.which("bash") or "/bin/bash", _ENTRYPOINT, sys.executable, "-I", "-S", "-c", _LOAD],
        env = env,
        capture_output = True,
        text = True,
        timeout = 120,
    )
    m = re.search(r"^LOADED (\d+) (-?\d+) (\S+)$", proc.stdout, re.M)
    assert proc.returncode == 0 and m, (proc.returncode, proc.stdout, proc.stderr)
    return (
        int(m.group(1)),
        int(m.group(2)),
        os.path.basename(os.path.realpath(m.group(3))),
        proc.stderr,
    )


@_needs_shell_and_cc
@_not_root
class TestCompatLibcudaOnOldDriver:
    def test_failing_compat_driver_is_replaced_by_the_host_driver(self, tmp_path):
        ver, rc, path, err = _run(tmp_path)
        assert (ver, rc) == (12040, 0), (ver, rc, path, err)
        assert path == "libcuda.so.550.144.03", path
        assert "host driver 550.144.03 supports CUDA 12.4" in err and "CUDA error 804" in err, err
        assert "UNSLOTH_CUDA_COMPAT=1" in err, err

    def test_cuda_12_2_host_gets_the_host_driver_and_a_llama_cpp_warning(self, tmp_path):
        # only reachable when the requirement is bypassed (NVIDIA_DISABLE_REQUIRE): torch works, llama.cpp kernels do not
        ver, rc, path, err = _run(tmp_path, host = (12020, 0), host_driver = "535.274.02")
        assert (ver, rc) == (12020, 0) and path != "libcuda.so.570.124.06", (ver, rc, path, err)
        assert "llama.cpp needs CUDA 12.4" in err, err

    def test_cuda_12_4_host_gets_no_llama_cpp_warning(self, tmp_path):
        _, _, _, err = _run(tmp_path)
        assert "llama.cpp needs" not in err, err

    def test_mount_mode_compat_file_beside_the_host_one_is_replaced(self, tmp_path):
        # docker run --gpus with libnvidia-container's default cuda-compat-mode=mount: no "compat" in the loaded path
        ver, rc, path, err = _run(tmp_path, layout = "mount")
        assert (ver, rc, path) == (12040, 0, "libcuda.so.550.144.03"), (ver, rc, path, err)
        assert "host driver 550.144.03 supports CUDA 12.4" in err, err

    def test_working_compat_driver_is_kept(self, tmp_path):
        # data center GPU: forward compat is supported, so nothing changes
        ver, rc, path, err = _run(tmp_path, compat = (12080, 0))
        assert (ver, rc) == (12080, 0) and path == "libcuda.so.570.124.06", (ver, rc, path, err)
        assert "forward-compat driver (this GPU supports it)" in err, err

    def test_override_keeps_the_compat_driver(self, tmp_path):
        ver, rc, path, err = _run(tmp_path, extra_env = {"UNSLOTH_CUDA_COMPAT": "1"})
        assert (ver, rc) == (12080, 804) and path == "libcuda.so.570.124.06", (ver, rc, path, err)
        assert "Unsloth: host driver" not in err, err

    def test_override_forces_the_host_driver(self, tmp_path):
        ver, rc, path, err = _run(
            tmp_path, compat = (12080, 0), extra_env = {"UNSLOTH_CUDA_COMPAT": "0"}
        )
        assert (ver, rc) == (12040, 0) and path != "libcuda.so.570.124.06", (ver, rc, path, err)
        assert "UNSLOTH_CUDA_COMPAT=0" in err, err

    def test_pre_cuda12_host_driver_is_left_alone(self, tmp_path):
        # a CUDA 11 driver cannot run the image's CUDA 12 userspace; swapping would only hide the real error
        ver, rc, path, err = _run(tmp_path, host = (11080, 0), host_driver = "470.256.02")
        assert (ver, rc) == (12080, 804) and path == "libcuda.so.570.124.06", (ver, rc, path, err)

    def test_no_compat_in_the_cache_means_no_probe_and_no_message(self, tmp_path):
        ver, rc, path, err = _run(tmp_path, layout = "none")
        assert (ver, rc) == (12040, 0) and path != "libcuda.so.570.124.06", (ver, rc, path, err)
        assert "Unsloth: host driver" not in err and "forward-compat" not in err, err


def _requirement(dockerfile):
    """NVIDIA_REQUIRE_CUDA the runtime stage sets, or None when it only inherits the base's."""
    text = open(dockerfile, encoding = "utf-8").read()
    runtime = text[text.index("AS runtime") :]
    m = re.search(r'^ENV NVIDIA_REQUIRE_CUDA="([^"]+)"', runtime, re.M)
    return m.group(1) if m else None


def _satisfied(requirement, cuda, driver, brand):
    """libnvidia-container semantics: space separated terms are ORed, comma separated ones ANDed."""

    def ver(s):
        return tuple(int(x) for x in s.split("."))

    def holds(cond):
        m = re.fullmatch(r"(cuda|driver|brand)(>=|<=|=|<|>)?(.*)", cond)
        key, op, val = m.groups()
        if key == "brand":
            return val.lstrip("=") == brand
        have, want = (ver(cuda), ver(val)) if key == "cuda" else (ver(driver), ver(val))
        n = max(len(have), len(want))
        have, want = have + (0,) * (n - len(have)), want + (0,) * (n - len(want))
        return {
            ">=": have >= want,
            "<=": have <= want,
            "<": have < want,
            ">": have > want,
            "=": have == want,
        }[op]

    return any(all(holds(c) for c in term.split(",")) for term in requirement.split())


class TestImageRequirement:
    def test_runtime_stage_requires_cuda_12_4_not_12_8(self):
        req = _requirement(_DOCKERFILE)
        assert req, "runtime stage inherits the base's cuda>=12.8 requirement"
        # the reporter: Debian, RTX 3090, driver 550 (CUDA 12.4)
        assert _satisfied(req, "12.4", "550.144.03", "geforce")
        assert _satisfied(req, "12.6", "560.35.03", "geforcertx")
        assert _satisfied(req, "12.8", "570.26", "geforce")
        assert _satisfied(req, "13.0", "580.65.06", "nvidiartx")
        # everything the base admitted still starts: data center GPUs on 470 / 535 use forward compat
        assert _satisfied(req, "11.4", "470.256.02", "tesla")
        assert _satisfied(req, "12.2", "535.274.02", "tesla")
        assert _satisfied(req, "12.2", "535.274.02", "nvidiartx")
        # below 12.4 the llama.cpp prebuilt cannot load its kernels on a GeForce, so keep refusing there
        assert not _satisfied(req, "12.2", "535.274.02", "geforce")
        assert not _satisfied(req, "12.0", "525.105.17", "geforcertx")
        assert not _satisfied(req, "11.4", "470.256.02", "geforce")

    def test_base_requirement_would_refuse_the_reporters_host(self):
        # guards the evaluator itself: the base image's value really does refuse GeForce on 550
        base = "cuda>=12.8 brand=tesla,driver>=550,driver<551 brand=nvidia,driver>=550,driver<551"
        assert not _satisfied(base, "12.4", "550.144.03", "geforce")
        assert _satisfied(base, "12.4", "550.144.03", "tesla")
