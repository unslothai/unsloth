#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The build plan for the prebuilt CUDA wheels, and the release notes that describe them.

prebuilt-cuda-wheels.yml needs three things that are all awkward inside YAML and all worth a
unit test: a matrix expanded from free-text dispatch inputs, the upstream wheel filename for a
cell, and a release body regenerated from whatever is on the release right now. They live here
together because they share one table -- SPECS below -- and a drift between the name a cell
builds and the name the notes advertise is the one failure nobody would notice until a user's
pip install 404s.

Every value that reaches a shell command in the workflow is validated against that table rather
than interpolated from the dispatch input. The workflow is dispatch-only and gated, but an
input that becomes `git checkout $REF` is a command injection whether or not the door in front
of it is locked, so package, torch and python are resolved to known-good constants here and the
raw input is never used again.

Subcommands:

  matrix         read UW_PACKAGES / UW_TORCH_VERSIONS / UW_PYTHON_VERSIONS / UW_PLATFORMS from
                 the environment and print the `include` list for the build matrix as JSON.
  wheel-name     print the single upstream-style filename for one cell.
  notes          read `sha256  filename` lines on stdin and print the release body.
  sums           read `sha256  filename` lines on stdin and print SHA256SUMS for the wheels.
  size-gate      fail if a built wheel's CUDA extension is larger than its package allows.

Usage:
  prebuilt_wheels.py matrix
  prebuilt_wheels.py wheel-name --package flash-attn --torch 2.13.0 --python 3.13 [--platform win_amd64]
  prebuilt_wheels.py notes --tag prebuilt-wheels-cu13 --repo unslothai/unsloth < SHA256SUMS
  prebuilt_wheels.py size-gate --package flash-attn dist/flash_attn-*.whl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile

# Local version segment (cu13), not the toolkit patch level.
CUDA_TAG = "13"

CUDA_TOOLKIT = "13.0"

# torch 2.7+ wheels are cxx11 ABI only; the tag stays to match upstream filenames.
CXX11_ABI = "TRUE"

# Device code is most of every wheel. Upstream flash-attn 2.8.1 compressed all of it; the commit
# we build from dropped those flags, and in default mode its cubins went in uncompressed (the zip
# still gets 3.5x out of the 1.49 GB extension; upstream's is 139 MB). Measured on one flash-attn
# TU (nvcc 13.1, sm_80/90/100/120 + compute_120 PTX): 18.8 MB as is, 3.5 MB with these flags, and
# the module loads no slower. causal-conv1d's and mamba-ssm's large cubins are already compressed
# in default mode; repacking the released ones in size mode takes causal_conv1d_cuda from 248 to
# 103 MB and selective_scan_cuda to about two thirds.
# The workflow appends this to NVCC_APPEND_FLAGS (Windows already puts _USE_MATH_DEFINES there),
# which nvcc reads itself, so it reaches every nvcc call each setup.py makes without patching
# them; it is not in SPECS' env because that is word-split. --compress-mode=size needs a
# CUDA >= 12.4 driver to load, below the cu13 floor.
NVCC_APPEND_FLAGS = "-Xfatbin -compress-all --compress-mode=size"

# ccache hashes the nvcc command line, not NVCC_APPEND_FLAGS; Linux ccache 4.5 has no namespaces, so
# the flags' identity goes into actions/cache key, or old caches return uncompressed objects.
CCACHE_TAG = "fatbin-size-sass"

# SASS targets per package (patch_cuda_targets.py trims each setup.py to these). causal-conv1d's
# and mamba-ssm's own list also builds sm_87 (Jetson Orin), sm_110 (Jetson Thor) and sm_121 (GB10 /
# DGX Spark, N1X), which are integrated Arm GPUs: no x86 host can have one, so the x86 wheels drop
# them and the Arm wheels keep the full list. Every GPU a platform can reach keeps SASS compiled
# for its own arch (ptxas schedules 87 / 103 / 121 differently from 80 / 100 / 120), so nothing
# falls back to a sibling's cubin. flash-attn keeps its list in its SPECS env
# (FLASH_ATTN_CUDA_ARCHS); the patch only drops the PTX its setup.py adds for the newest arch.
# On Arm the GPU comes with the machine, so those wheels hold SASS for the machines there are and one
# PTX (ARM_PTX) for the next ones. SASS: sm_120 on Windows (N1X is sm_121, and nvcc writes the same
# bytes for both: all 3538 kernels of NVIDIA's own wheel compare equal); on Linux sm_90 (GH200),
# sm_100 (GB200), sm_110 (Jetson Thor) and sm_120 (DGX Spark).
# compute_80 is the lowest flash-attn supports, so it reaches every GPU without SASS here, not only
# newer ones: an A100 in an Arm server, Jetson Orin, B300. It is also 15% smaller than compute_120.
# Measured on a B200 with only the PTX, as a future chip sees it: 32 s for the first forward and 13 s
# for the first backward, then 0.06 s from the driver's cache; same speed and results as SASS.
SSM_SASS = "75;80;90;100;103;120"
SSM_SASS_ARM = "75;80;87;90;100;103;110;120;121"
SSM_SASS_BY_PLATFORM = {"linux_aarch64": SSM_SASS_ARM, "win_arm64": SSM_SASS_ARM}
FLASH_SASS_BY_PLATFORM = {"linux_aarch64": "90;100;110;120", "win_arm64": "120"}
ARM_PTX = {"linux_aarch64": "80", "win_arm64": "80"}


def cuda_archs(package: str, platform: str) -> str:
    """The SASS targets one cell must contain, ';'-separated, as the gate checks them."""
    if package == "flash-attn":
        return FLASH_SASS_BY_PLATFORM.get(platform, SPECS[package]["env"]["FLASH_ATTN_CUDA_ARCHS"])
    return SSM_SASS_BY_PLATFORM.get(platform, SSM_SASS)


def cuda_ptx(package: str, platform: str) -> str:
    """The one PTX target the cell must contain, "" for none (x86_64)."""
    return ARM_PTX.get(platform, "")


# Not manylinux, so pip accepts any glibc; floor is ubuntu-22.04 (2.35), not ubuntu-latest.
PLATFORM_TAG = "linux_x86_64"

# Keyed by pip platform tag, and no upstream release ships a Windows wheel; abi is
# torch._C._GLIBCXX_USE_CXX11_ABI (asserted, Windows cu130 torch reports True too); pytorch_nvcc
# goes unquoted into build.ninja, the only way to cache nvcc on Windows, so its paths must have no
# spaces.
PLATFORMS = {
    "linux_x86_64": {
        "os": "linux",
        "runner": "ubuntu-22.04",
        "abi": "TRUE",
        "label": "",
        "pytorch_nvcc": "ccache /usr/local/cuda-13.0/bin/nvcc",
        # Extra torches only for causal-conv1d and mamba-ssm, whose upstream wheels are larger.
        "extra_torches": ("2.10.0", "2.11.0", "2.12.0"),
        "extra_torch_packages": ("causal-conv1d", "mamba-ssm"),
    },
    "win_amd64": {
        "os": "windows",
        # Visual Studio 2022 (MSVC 14.4x), a host compiler CUDA 13.0's Windows guide supports.
        "runner": "windows-2022",
        "abi": "TRUE",
        "label": " / win_amd64",
        "pytorch_nvcc": "C:/ccache/ccache.exe C:/cuda/bin/nvcc.exe",
        # On top of TORCH_VERSIONS: upstream's torch2.10 wheels (which Linux also reuses for 2.11
        # and 2.12) have no Windows build.
        "extra_torches": ("2.10.0", "2.11.0", "2.12.0"),
    },
    # Upstream's aarch64 wheels stop at torch 2.10. ubuntu-22.04-arm keeps the glibc 2.35 floor
    # the x86_64 build has, and the build asserts it.
    "linux_aarch64": {
        "os": "linux",
        "runner": "ubuntu-22.04-arm",
        "abi": "TRUE",
        "label": " / linux_aarch64",
        "pytorch_nvcc": "ccache /usr/local/cuda-13.0/bin/nvcc",
        # Same as linux_x86_64 for the older torches.
        "extra_torches": ("2.10.0", "2.11.0", "2.12.0"),
        "extra_torch_packages": ("causal-conv1d", "mamba-ssm"),
    },
    # Built against the CUDA torches that exist for it on NVIDIA's index: 2.14.0+cu134 (CUDA 13.4,
    # the first toolkit with a Windows ARM64 nvcc) and 2.15.0+cu135. NVIDIA publishes flash-attn for
    # them too, 447 MB to download and 1.6 GB installed; ours is about 90 MB.
    # Each torch builds with the toolkit its own +cuNNN tag names, from WIN_ARM64_CUDA_REDIST.
    "win_arm64": {
        "os": "windows",
        "runner": "windows-11-arm",
        "abi": "TRUE",
        "label": " / win_arm64",
        "pytorch_nvcc": "C:/ccache/ccache.exe C:/cuda/bin/nvcc.exe",
        "torches": ("2.14.0", "2.15.0"),
        "extra_pythons": {"flash-attn": ("3.14",)},
        "shared_device_code": ("flash-attn",),
        "torch_locals": {"2.14.0": "cu134", "2.15.0": "cu135"},
        "torch_index_args": "--extra-index-url https://pypi.nvidia.com/nvtorch_oot",
    },
}

# Windows ARM64 CUDA toolkit per torch, installed from NVIDIA's redist archives: (release,
# manifest URL, manifest sha256). The manifest lists a sha256 for every archive, so pinning it
# pins everything unpacked. Keyed by torch so a cell's nvcc matches the +cuNNN torch it links.
_CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist"
WIN_ARM64_CUDA_REDIST = {
    "2.14.0": (
        "13.4.1",
        f"{_CUDA_REDIST}/redistrib_13.4.1.json",
        "e24677584a7161a69f370271fc638b252a0e77e48bdf5fccf1862bae028c08d5",
    ),
    "2.15.0": (
        "13.5.0",
        f"{_CUDA_REDIST}/redistrib_13.5.0.json",
        "401529e951b845788177f999c0756c520c4d0db1cd4cd05c0a295e331884b596",
    ),
}

# Per platform, what differs from the x86_64 defaults below without changing any x86_64 cell.
_PLATFORM_DEFAULTS = {
    "torches": None,  # every TORCH_VERSIONS entry
    "packages": None,  # every SPECS entry
    "extra_pythons": None,  # package -> interpreters beyond PYTHON_VERSIONS
    # Packages whose .cu sources include no Python header: the warm slices of one interpreter serve
    # all of them, as the workflow keeps torch at one path there; only flash_api.cpp is compiled
    # per interpreter.
    "shared_device_code": (),
    "extra_torch_packages": None,  # packages built for `extra_torches` (None = `packages`)
    "torch_local": "",
    "torch_locals": None,  # torch version -> local tag, over `torch_local`
    "torch_index_args": "--index-url https://download.pytorch.org/whl/cu130",
}
# Checks interpreter arch: emulated x64 Python on ARM must not make an x64 wheel named arm64.
_PY_PLATFORM = {
    "linux_x86_64": "linux-x86_64",
    "win_amd64": "win-amd64",
    "linux_aarch64": "linux-aarch64",
    "win_arm64": "win-arm64",
}


def _platform(platform: str, key: str):
    return PLATFORMS[platform].get(key, _PLATFORM_DEFAULTS.get(key))


def _torch_local(platform: str, torch_version: str) -> str:
    """The +cuNNN local tag the platform's torch carries for this version ("" for none)."""
    per_torch = _platform(platform, "torch_locals") or {}
    return per_torch.get(torch_version, _platform(platform, "torch_local"))


def _cuda_redist(platform: str, torch_version: str) -> tuple[str, str, str]:
    """(release, manifest URL, manifest sha256) of the redist toolkit, or empty strings."""
    if platform != "win_arm64":
        return "", "", ""
    return WIN_ARM64_CUDA_REDIST[torch_version]


# torch 2.10 and 2.11 pin triton==3.6.0, 2.12.0 triton==3.7.0, 2.13 triton==3.7.1, 2.14
# triton~=3.8.0 and 2.15 triton~=3.9.0 (Linux-only markers); exact pins keep the Windows smoke
# test reproducible. 3.8.0.post29 and 3.9.0.post30 also publish win_arm64 wheels.
TRITON_WINDOWS = {
    "2.10": "3.6.0.post26",
    "2.11": "3.6.0.post26",
    "2.12": "3.7.0.post26",
    "2.13": "3.7.1.post27",
    "2.14": "3.8.0.post29",
    "2.15": "3.9.0.post30",
}
WINDOWS_SMOKE_EXCLUDE = ("triton", "tilelang", "apache-tvm-ffi", "quack-kernels")

# Source revisions, pinned to a commit rather than a branch or a tag.
#
# flash-attn 2.8.4 does not exist as an upstream release: 2.8.3.post1 is the newest tag, and
# the version in flash_attn/__init__.py on main has already moved to 2.8.4. The pin is the
# commit that carries that version AND the c++20 switch (Dao-AILab/flash-attention#2899),
# which is what makes it build against torch 2.13 at all.
#
# mamba-ssm and causal-conv1d are pinned to the commit their released version was cut from.
SPECS = {
    "flash-attn": {
        "dist": "flash_attn",
        "version": "2.8.4",
        "repo": "Dao-AILab/flash-attention",
        "ref": "edb5c76ee329b18ed95d1f7ea9aa522a1331ab7d",
        "submodules": True,
        # nvcc 13 OOMs above one job on a 16 GB hosted runner.
        "max_jobs": "1",
        "nvcc_threads": "2",
        "env": {
            "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
            "FLASH_ATTENTION_FORCE_CXX11_ABI": CXX11_ABI,
            # sm_86/89 run sm_80 cubins. The Arm platforms have their own list and a PTX.
            "FLASH_ATTN_CUDA_ARCHS": "80;90;100;120",
        },
        # Shard the compile to stay below GitHub's 6-hour job limit.
        "shards": 8,
        # Leave time to upload partial caches after a build timeout.
        "build_timeout": "300m",
        "import_names": ["flash_attn", "flash_attn_2_cuda"],
        # Size cap for flash-attn, in MB: x86 ~165, linux_aarch64 with its PTX ~232, uncompressed 1490.
        "max_extension_mb": 260,
    },
    "causal-conv1d": {
        "dist": "causal_conv1d",
        "version": "1.7.0",
        "repo": "Dao-AILab/causal-conv1d",
        "ref": "cd81f0413cad2fc1e6f17e785ac39f59aae690cd",
        "submodules": False,
        "max_jobs": "4",
        "nvcc_threads": "2",
        "env": {
            "CAUSAL_CONV1D_FORCE_BUILD": "TRUE",
        },
        "build_timeout": "120m",
        "import_names": ["causal_conv1d", "causal_conv1d_cuda"],
        # x86 ~31 trimmed without -lineinfo (Arm ~53), 117 before, 263 in default mode.
        "max_extension_mb": 80,
    },
    "mamba-ssm": {
        "dist": "mamba_ssm",
        "version": "2.3.2.post1",
        "repo": "state-spaces/mamba",
        "ref": "e9594ce1c732d97440f0332fdc43170a2294dbfa",
        "submodules": False,
        "max_jobs": "4",
        "nvcc_threads": "2",
        "env": {
            "MAMBA_FORCE_BUILD": "TRUE",
            # Mamba-1's selective-scan kernels are opt-in upstream and are the reason for this wheel.
            "MAMBA_KEEP_CUDA_BUILD": "TRUE",
        },
        # See patch_mamba_cxx20.py.
        "patch": "cxx20",
        "build_timeout": "180m",
        "import_names": ["mamba_ssm", "selective_scan_cuda"],
        # Cap for mamba-ssm; the gate catches flags or a trim that never reached nvcc.
        "max_extension_mb": 130,
    },
}

TORCH_VERSIONS = ("2.13.0", "2.14.0")


def _platform_torches(platform: str) -> tuple[str, ...]:
    """What a platform builds: its own `torches`, else TORCH_VERSIONS plus its `extra_torches`."""
    return _platform(platform, "torches") or (
        *(_platform(platform, "extra_torches") or ()),
        *TORCH_VERSIONS,
    )


def _platform_packages(platform: str, torch_version: str) -> tuple[str, ...]:
    """Packages a platform builds for one torch: `extra_torch_packages` for its `extra_torches`."""
    packages = _platform(platform, "packages") or tuple(SPECS)
    if torch_version in (_platform(platform, "extra_torches") or ()):
        packages = _platform(platform, "extra_torch_packages") or packages
    return packages


# Accepted from a dispatch; each platform builds only its own subset (2.10.0, 2.11.0 and 2.12.0:
# every package on win_amd64, causal-conv1d and mamba-ssm on Linux).
ALLOWED_TORCH = tuple(
    sorted(
        {torch for platform in PLATFORMS for torch in _platform_torches(platform)},
        key = lambda v: tuple(map(int, v.split("."))),
    )
)

# cp313 is the default because each extra interpreter is a whole flash-attn build; 3.14 is absent:
# torch has a cu130 wheel for it, but nothing in the Unsloth stack is tested on 3.14 yet. Only
# flash-attn on win_arm64 takes it (`extra_pythons`), where NVIDIA's own wheel covers 3.14.
PYTHON_VERSIONS = ("3.11", "3.12", "3.13")


def _platform_pythons(platform: str, package: str) -> tuple[str, ...]:
    """The interpreters one platform builds a package for."""
    return PYTHON_VERSIONS + (_platform(platform, "extra_pythons") or {}).get(package, ())


# Accepted from a dispatch; a cell outside its platform's own list is left out.
ALLOWED_PYTHON = tuple(
    sorted(
        {
            v
            for platform in PLATFORMS
            for package in SPECS
            for v in _platform_pythons(platform, package)
        },
        key = lambda v: tuple(map(int, v.split("."))),
    )
)

DEFAULT_PACKAGES = tuple(SPECS)
DEFAULT_TORCH = TORCH_VERSIONS
DEFAULT_PYTHON = ("3.13",)
# ARM is opt-in, so an ordinary dispatch builds exactly what it did before ARM existed.
DEFAULT_PLATFORMS = ("linux_x86_64", "win_amd64")


def torch_minor(torch_version: str) -> str:
    """2.13.0 -> 2.13. The local version segment carries the minor and nothing finer."""
    major, minor = torch_version.split(".")[:2]
    return f"{major}.{minor}"


def python_tag(python_version: str) -> str:
    """3.13 -> cp313."""
    major, minor = python_version.split(".")[:2]
    return f"cp{major}{minor}"


def local_version(torch_version: str, platform: str = PLATFORM_TAG) -> str:
    """The `+cu13torch2.13cxx11abiTRUE` segment, byte for byte as upstream writes it."""
    abi = PLATFORMS[platform]["abi"]
    return f"+cu{CUDA_TAG}torch{torch_minor(torch_version)}cxx11abi{abi}"


def wheel_name(
    package: str,
    torch_version: str,
    python_version: str,
    platform: str = PLATFORM_TAG,
) -> str:
    """The published filename for one cell.

    This is the whole point of the local version segment: pip refuses to install a wheel whose
    local version does not match what was requested, and a direct URL install of
    `...torch2.13...` into a torch 2.14 environment is a mistake the filename can prevent and
    an `undefined symbol` traceback at import time cannot.
    """
    spec = SPECS[package]
    tag = python_tag(python_version)
    return (
        f"{spec['dist']}-{spec['version']}{local_version(torch_version, platform)}"
        f"-{tag}-{tag}-{platform}.whl"
    )


def _split(raw: str) -> list[str]:
    return [item.strip() for item in raw.replace("\n", ",").split(",") if item.strip()]


def _resolve(raw: str, allowed, default, label: str) -> list[str]:
    """Free text in, allowlisted constants out, in the order the allowlist declares them.

    Order matters for more than tidiness: the matrix is emitted in this order and GitHub
    dispatches cells in it, so the longest build in the set starts first rather than last.
    """
    wanted = _split(raw) or list(default)
    unknown = [item for item in wanted if item not in allowed]
    if unknown:
        raise SystemExit(
            f"unknown {label}: {', '.join(sorted(unknown))}. " f"Allowed: {', '.join(allowed)}."
        )
    return [item for item in allowed if item in wanted]


def _build_env(spec: dict, platform: str) -> str:
    """The package's NAME=VALUE pairs for one platform.

    Per platform: flash-attn's FLASH_ATTN_CUDA_ARCHS, and its FORCE_CXX11_ABI, which makes its setup.py set
    torch._C._GLIBCXX_USE_CXX11_ABI before it builds and names the wheel. It follows the platform's
    `abi`, so the name it writes always agrees with the one the build asserts. Today that is TRUE on
    both platforms, which on a torch already reporting True is a no-op.
    """
    abi = PLATFORMS[platform]["abi"]
    pairs = []
    for key, value in spec["env"].items():
        if key.endswith("FORCE_CXX11_ABI"):
            value = abi
        elif key == "FLASH_ATTN_CUDA_ARCHS":
            value = cuda_archs("flash-attn", platform)
        pairs.append(f"{key}={value}")
    return " ".join(pairs)


def _smoke(package: str, torch_version: str, platform: str) -> tuple[str, str]:
    """(dependencies to leave out, extra requirement to add) for the import smoke test."""
    if PLATFORMS[platform]["os"] != "windows" or package != "mamba-ssm":
        return "", ""
    return (
        " ".join(WINDOWS_SMOKE_EXCLUDE),
        f"triton-windows=={TRITON_WINDOWS[torch_minor(torch_version)]}",
    )


def build_matrix(
    packages: str = "",
    torches: str = "",
    pythons: str = "",
    platforms: str = "",
) -> list[dict]:
    chosen_packages = _resolve(packages, DEFAULT_PACKAGES, DEFAULT_PACKAGES, "package")
    chosen_torch = _resolve(torches, ALLOWED_TORCH, DEFAULT_TORCH, "torch version")
    chosen_python = _resolve(pythons, ALLOWED_PYTHON, DEFAULT_PYTHON, "python version")
    chosen_platforms = _resolve(platforms, tuple(PLATFORMS), DEFAULT_PLATFORMS, "platform")

    include = []
    for platform in chosen_platforms:
        target = PLATFORMS[platform]
        torches = _platform_torches(platform)
        for torch_version in chosen_torch:
            if torch_version not in torches:
                continue
            local = _torch_local(platform, torch_version)
            redist_version, redist_url, redist_sha256 = _cuda_redist(platform, torch_version)
            packages_here = _platform_packages(platform, torch_version)
            warm_python = next((v for v in DEFAULT_PYTHON if v in chosen_python), chosen_python[0])
            for python_version in chosen_python:
                for package in chosen_packages:
                    if package not in packages_here:
                        continue
                    if python_version not in _platform_pythons(platform, package):
                        continue
                    spec = SPECS[package]
                    smoke_exclude, smoke_extra = _smoke(package, torch_version, platform)
                    include.append(
                        {
                            "package": package,
                            "dist": spec["dist"],
                            "version": spec["version"],
                            "repo": spec["repo"],
                            "ref": spec["ref"],
                            "submodules": "recursive" if spec["submodules"] else "false",
                            "patch": spec.get("patch", ""),
                            "torch": torch_version,
                            "torch_mm": torch_minor(torch_version),
                            "python": python_version,
                            "python_tag": python_tag(python_version),
                            "warm_python_tag": python_tag(
                                warm_python
                                if package in _platform(platform, "shared_device_code")
                                else python_version
                            ),
                            "cuda_tag": CUDA_TAG,
                            "abi": target["abi"],
                            "max_jobs": spec["max_jobs"],
                            "nvcc_threads": spec["nvcc_threads"],
                            "build_timeout": spec["build_timeout"],
                            "shards": spec.get("shards", 0),
                            "build_env": _build_env(spec, platform),
                            "nvcc_append_flags": NVCC_APPEND_FLAGS,
                            "ccache_tag": CCACHE_TAG,
                            "cuda_archs": cuda_archs(package, platform),
                            "cuda_ptx": cuda_ptx(package, platform),
                            "max_extension_mb": spec["max_extension_mb"],
                            "import_names": " ".join(spec["import_names"]),
                            "wheel_name": wheel_name(
                                package, torch_version, python_version, platform
                            ),
                            # Job name in the Actions UI; Linux keeps its old label.
                            "label": f"{package} / torch {torch_minor(torch_version)} / "
                            f"{python_tag(python_version)}{target['label']}",
                            "platform": platform,
                            "os": target["os"],
                            "runner": target["runner"],
                            "pytorch_nvcc": target["pytorch_nvcc"],
                            "smoke_exclude": smoke_exclude,
                            "smoke_extra": smoke_extra,
                            "torch_spec": f"torch=={torch_version}"
                            + (f"+{local}" if local else ""),
                            "torch_index_args": _platform(platform, "torch_index_args"),
                            "py_platform": _PY_PLATFORM[platform],
                            "cuda_redist_version": redist_version,
                            "cuda_redist_url": redist_url,
                            "cuda_redist_sha256": redist_sha256,
                        }
                    )
    if not include:
        raise SystemExit(
            "no cells: none of the chosen platforms builds that package / torch combination "
            "(torch 2.10.0 to 2.12.0 build flash-attn on win_amd64 only; win_arm64 builds for torch "
            "2.14.0 and 2.15.0 only; python 3.14 is flash-attn on win_arm64 only)."
        )
    return include


def gpu_matrix(include: list[dict]) -> list[dict]:
    """Cells the (x86_64 Linux) self-hosted GPU runner can load."""
    return [cell for cell in include if cell["platform"] == "linux_x86_64"]


# mamba-ssm without its CUDA extension. Since 2.3.2.post1 its setup.py builds selective_scan_cuda
# only with MAMBA_KEEP_CUDA_BUILD=TRUE, and the Mamba-2 hybrids (Nemotron-H, Falcon-H1, Granite-4.0-H,
# Bamba, Zamba2, Mamba2) never call it on transformers 5: they need mamba_ssm's Triton ops plus a
# causal conv, which unsloth-zoo supplies in Triton. One py3-none-any wheel (about 224 KB) then serves
# every torch, Python and OS, instead of a 230 to 594 MB CUDA wheel per cell. Built from the same pin
# as the CUDA wheel and published beside it whenever a run builds mamba-ssm.
PURE_PACKAGE = "mamba-ssm"
PURE_SMOKE_TORCH = "2.13.0"
# Import smoke only (no GPU on these runners). triton / triton-windows match that torch's Triton.
PURE_SMOKE_TRITON = {"linux": "triton==3.7.1", "windows": "triton-windows==3.7.1.post27"}
# What `import mamba_ssm` pulls in besides torch and Triton: mixer_seq_simple imports
# huggingface_hub and transformers.generation. tilelang / quack-kernels (Mamba-3) are optional.
PURE_SMOKE_DEPS = ("einops", "packaging", "huggingface_hub", "transformers")
PURE_IMPORTS = (
    "import mamba_ssm",
    "from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined",
    "from mamba_ssm.ops.triton.selective_state_update import selective_state_update",
)


def pure_wheel_name() -> str:
    return f"{SPECS[PURE_PACKAGE]['dist']}-{SPECS[PURE_PACKAGE]['version']}-py3-none-any.whl"


def pure_matrix(packages: str = "") -> list[dict]:
    """The extension-free mamba-ssm build: one cell when the run builds mamba-ssm, else none."""
    chosen = _resolve(packages, DEFAULT_PACKAGES, DEFAULT_PACKAGES, "package")
    if PURE_PACKAGE not in chosen:
        return []
    spec = SPECS[PURE_PACKAGE]
    return [
        {
            "package": PURE_PACKAGE,
            "dist": spec["dist"],
            "version": spec["version"],
            "repo": spec["repo"],
            "ref": spec["ref"],
            "wheel_name": pure_wheel_name(),
            "smoke_torch": PURE_SMOKE_TORCH,
            "smoke_triton_linux": PURE_SMOKE_TRITON["linux"],
            "smoke_triton_windows": PURE_SMOKE_TRITON["windows"],
            "smoke_deps": " ".join(PURE_SMOKE_DEPS),
            "smoke_imports": "; ".join(PURE_IMPORTS),
        }
    ]


def check_pure_wheel(wheel: str) -> list[str]:
    """Problems with the extension-free wheel: its exact name, no compiled code, a pure tag."""
    problems = []
    name = os.path.basename(wheel)
    if name != pure_wheel_name():
        problems.append(f"{name}: expected {pure_wheel_name()}")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        compiled = [n for n in names if n.endswith((".so", ".pyd", ".dll", ".dylib"))]
        if compiled:
            problems.append(f"{name}: carries compiled code: {', '.join(compiled)}")
        dist = SPECS[PURE_PACKAGE]["dist"]
        for required in (f"{dist}/__init__.py", f"{dist}/ops/triton/ssd_combined.py"):
            if required not in names:
                problems.append(f"{name}: {required} is missing")
        wheel_meta = [n for n in names if n.endswith(".dist-info/WHEEL")]
        if len(wheel_meta) != 1:
            problems.append(f"{name}: expected one .dist-info/WHEEL, found {len(wheel_meta)}")
        else:
            meta = archive.read(wheel_meta[0]).decode("utf-8", "replace").splitlines()
            if "Root-Is-Purelib: true" not in meta or "Tag: py3-none-any" not in meta:
                problems.append(f"{name}: WHEEL metadata is not pure py3-none-any")
    return problems


def warm_matrix(include: list[dict]) -> list[dict]:
    """One warm job per (cell, shard), for the cells whose package is sharded. Cells that share
    their device code are warmed once, by the interpreter `warm_python_tag` names."""
    return [
        {
            **cell,
            "shard": shard,
            "label": f"{cell['label']} / shard {shard + 1} of {cell['shards']}",
        }
        for cell in include
        if cell["python_tag"] == cell["warm_python_tag"]
        for shard in range(cell["shards"])
    ]


def parse_wheel_name(name: str) -> dict | None:
    """Filename back to the facts the notes table needs, or None if it is not one of ours.

    Deliberately strict. The release holds SHA256SUMS and .sigstore.json bundles beside the
    wheels, and a loose parse would put them in the table as packages. The ABI must match the
    platform's, so a stray `cxx11abiFALSE` wheel is not one of ours.
    """
    platform = next((tag for tag in PLATFORMS if name.endswith(f"-{tag}.whl")), None)
    if platform is None:
        return None
    stem = name[: -len(f"-{platform}.whl")]
    parts = stem.split("-")
    if len(parts) != 4:
        return None
    dist, version_local, tag, abi_tag = parts
    if tag != abi_tag or "+" not in version_local:
        return None
    version, local = version_local.split("+", 1)
    if not local.startswith(f"cu{CUDA_TAG}torch") or "cxx11abi" not in local:
        return None
    torch_part, abi = local[len(f"cu{CUDA_TAG}torch") :].split("cxx11abi", 1)
    if abi != PLATFORMS[platform]["abi"]:
        return None
    package = next((key for key, spec in SPECS.items() if spec["dist"] == dist), None)
    if package is None:
        return None
    return {
        "package": package,
        "dist": dist,
        # From the file, not SPECS: an asset left over from an older pin is a different version.
        "version": version,
        "torch": torch_part,
        "cuda": CUDA_TAG,
        "python": tag,
        "abi": abi,
        "platform": platform,
        "name": name,
    }


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


PLATFORM_NAMES = {
    "linux_x86_64": "Linux x86_64",
    "win_amd64": "Windows x86_64",
    "linux_aarch64": "Linux aarch64",
    "win_arm64": "Windows ARM64",
}


def _coverage(rows: list[dict]) -> str:
    """`PyTorch 2.13 and 2.14 on Python 3.13` for a set of parsed rows.

    Torch minors with different interpreter sets are listed separately, so 2.11 on 3.11-3.13
    beside 2.13 on 3.13 alone never reads as 2.13 on 3.11.
    """
    by_torch: dict[str, set[str]] = {}
    for row in rows:
        by_torch.setdefault(row["torch"], set()).add(row["python"])
    groups: dict[tuple[str, ...], list[str]] = {}
    for torch in sorted(by_torch, key = lambda v: tuple(map(int, v.split(".")))):
        pythons = tuple(
            f"{cp[2]}.{cp[3:]}" for cp in sorted(by_torch[torch], key = lambda cp: int(cp[3:]))
        )
        groups.setdefault(pythons, []).append(torch)
    parts = [
        f"{_join(torches)} on Python {_join(list(pythons))}" for pythons, torches in groups.items()
    ]
    return f"PyTorch {'; '.join(parts)}"


def _packages(rows: list[dict]) -> str:
    """`flash-attn 2.8.4 and mamba-ssm 2.3.2.post1` for a set of parsed rows, in SPECS order."""
    order = {package: index for index, package in enumerate(SPECS)}
    pairs = sorted(
        {(row["package"], row["version"]) for row in rows}, key = lambda pv: (order[pv[0]], pv[1])
    )
    return _join([f"{package} {version}" for package, version in pairs])


def _built(rows: list[dict]) -> str:
    """`flash-attn 2.8.4, built for PyTorch ...`, split by package where coverage differs (Linux
    builds causal-conv1d and mamba-ssm for torch 2.10 to 2.12 but flash-attn only for 2.13+)."""
    by_coverage: dict[str, list[dict]] = {}
    for package in SPECS:
        package_rows = [row for row in rows if row["package"] == package]
        if package_rows:
            by_coverage.setdefault(_coverage(package_rows), []).extend(package_rows)
    return "; ".join(
        f"{_packages(group)}, built for {coverage}" for coverage, group in by_coverage.items()
    )


def render_notes(entries: list[tuple[str, str]], tag: str, repo: str) -> str:
    """One-sentence release body from `(sha256, filename)` pairs.

    Regenerated from the release's current assets on every publish, so a run that adds one
    torch minor or one platform still describes everything attached.
    """
    parsed = [row for row in (parse_wheel_name(name) for _, name in entries) if row is not None]
    pure = any(name == pure_wheel_name() for _, name in entries)
    tail = (
        f" Also {PURE_PACKAGE} {SPECS[PURE_PACKAGE]['version']} without its CUDA extension "
        f"({pure_wheel_name()}), for Mamba-2 models whose causal conv runs on Triton.\n"
        if pure
        else "\n"
    )
    if not parsed:
        return tail.lstrip() if pure else "No wheels are attached to this release yet.\n"
    platforms = [tag for tag in PLATFORMS if any(row["platform"] == tag for row in parsed)]
    if len(platforms) == 1:
        return (
            f"Prebuilt {PLATFORM_NAMES[platforms[0]]} CUDA {CUDA_TAG} wheels for "
            f"{_built(parsed)}.{tail}"
        )
    # Per platform: separate runs need not cover the same packages or torch minors.
    per_platform = " ".join(
        f"{PLATFORM_NAMES[platform]}: {_built(rows)}."
        for platform in platforms
        for rows in [[row for row in parsed if row["platform"] == platform]]
    )
    return f"Prebuilt CUDA {CUDA_TAG} wheels. {per_platform}{tail}"


def render_sums(entries: list[tuple[str, str]]) -> str:
    """SHA256SUMS for every wheel on the release, in `sha256sum` format, sorted by filename.

    Built from the whole release, not from one run's output, because runs add to the tag one
    platform or one torch minor at a time and the file is replaced on every publish: a run that
    only built Windows wheels must not leave a SHA256SUMS that no longer lists the Linux ones. A
    digest that is not a 64-digit hex string is refused rather than written, because a checksum
    file with a placeholder in it is worse than none.
    """
    rows = []
    for digest, name in entries:
        if not name.endswith(".whl"):
            continue
        digest = digest.removeprefix("sha256:").lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise SystemExit(f"no usable sha256 for {name}: {digest!r}")
        rows.append((name, digest))
    if not rows:
        raise SystemExit("no wheels to list")
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(rows))


def _cmd_matrix(args: argparse.Namespace) -> int:
    include = build_matrix(
        packages = os.environ.get("UW_PACKAGES", ""),
        torches = os.environ.get("UW_TORCH_VERSIONS", ""),
        pythons = os.environ.get("UW_PYTHON_VERSIONS", ""),
        platforms = os.environ.get("UW_PLATFORMS", ""),
    )
    matrix = json.dumps({"include": include}, separators = (",", ":"))
    warm = warm_matrix(include)
    gpu = gpu_matrix(include)
    pure = pure_matrix(os.environ.get("UW_PACKAGES", ""))
    print(matrix)

    # Written here to keep quote-heavy JSON out of a shell round trip.
    if args.github:
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding = "utf-8") as handle:
                handle.write(f"matrix={matrix}\n")
                handle.write(f"count={len(include)}\n")
                warm_json = json.dumps({"include": warm}, separators = (",", ":"))
                handle.write(f"warm_matrix={warm_json}\n")
                handle.write(f"warm_count={len(warm)}\n")
                gpu_json = json.dumps({"include": gpu}, separators = (",", ":"))
                handle.write(f"gpu_matrix={gpu_json}\n")
                handle.write(f"gpu_count={len(gpu)}\n")
                pure_json = json.dumps({"include": pure}, separators = (",", ":"))
                handle.write(f"pure_matrix={pure_json}\n")
                handle.write(f"pure_count={len(pure)}\n")
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            listing = "\n".join(f"- `{cell['wheel_name']}`" for cell in include + pure)
            with open(summary, "a", encoding = "utf-8") as handle:
                handle.write(f"### Build plan\n\n{len(include) + len(pure)} cells:\n\n{listing}\n")
    return 0


def _cmd_wheel_name(args: argparse.Namespace) -> int:
    if args.package not in SPECS:
        raise SystemExit(f"unknown package: {args.package}")
    if args.torch not in ALLOWED_TORCH:
        raise SystemExit(f"unknown torch version: {args.torch}")
    if args.python not in ALLOWED_PYTHON:
        raise SystemExit(f"unknown python version: {args.python}")
    if args.platform not in PLATFORMS:
        raise SystemExit(f"unknown platform: {args.platform}")
    # The same cells build_matrix accepts: no name for a wheel nothing builds.
    if args.torch not in _platform_torches(args.platform):
        raise SystemExit(f"torch {args.torch} is not built for {args.platform}")
    if args.package not in _platform_packages(args.platform, args.torch):
        raise SystemExit(f"{args.package} for torch {args.torch} is not built for {args.platform}")
    if args.python not in _platform_pythons(args.platform, args.package):
        raise SystemExit(f"{args.package} is not built for python {args.python} on {args.platform}")
    print(wheel_name(args.package, args.torch, args.python, args.platform))
    return 0


def _read_digest_lines() -> list[tuple[str, str]]:
    """`digest  filename` lines on stdin, in sha256sum's layout or with a single space."""
    entries = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        if not name:
            digest, _, name = line.partition(" ")
        entries.append((digest.strip(), name.strip().lstrip("*")))
    return entries


def extension_sizes(wheel: str) -> dict[str, int]:
    """Uncompressed size of each compiled extension (.so / .pyd) in a wheel, by member name."""
    with zipfile.ZipFile(wheel) as archive:
        return {
            info.filename: info.file_size
            for info in archive.infolist()
            if info.filename.endswith((".so", ".pyd"))
        }


def _cmd_size_gate(args: argparse.Namespace) -> int:
    if args.package not in SPECS:
        raise SystemExit(f"unknown package {args.package!r}")
    limit = SPECS[args.package]["max_extension_mb"]
    sizes = extension_sizes(args.wheel)
    if not sizes:
        raise SystemExit(f"{args.wheel}: no compiled extension in the wheel")
    over = False
    for name, size in sorted(sizes.items()):
        megabytes = size / 1e6
        print(f"{name}: {megabytes:.0f} MB (limit {limit} MB)")
        over = over or megabytes > limit
    if over:
        print(
            f"::error::{args.wheel}: a CUDA extension is over {limit} MB; is NVCC_APPEND_FLAGS "
            "reaching nvcc?"
        )
        return 1
    return 0


# Fatbin layout: magic, version 1, 16-byte header, entries of kind (1 PTX, 2 ELF) with arch at byte
# 28; parsed directly since cuobjdump reads only host objects and names PTX sm_XX.ptx.
_FATBIN_MAGIC = (0xBA55ED50).to_bytes(4, "little")
_FATBIN_PTX, _FATBIN_ELF = 1, 2


def device_targets(data: bytes) -> tuple[set[str], set[str]]:
    """(SASS archs, PTX archs) of every fatbin embedded in an ELF .so or PE .pyd."""
    sass, ptx = set(), set()
    pos = data.find(_FATBIN_MAGIC)
    while pos >= 0:
        version = int.from_bytes(data[pos + 4 : pos + 6], "little")
        header = int.from_bytes(data[pos + 6 : pos + 8], "little")
        size = int.from_bytes(data[pos + 8 : pos + 16], "little")
        end = pos + 16 + size
        if version != 1 or header != 16 or size <= 0 or end > len(data):
            pos = data.find(_FATBIN_MAGIC, pos + 4)
            continue
        entry = pos + 16
        while entry + 32 <= end:
            kind = int.from_bytes(data[entry : entry + 2], "little")
            entry_header = int.from_bytes(data[entry + 4 : entry + 8], "little")
            payload = int.from_bytes(data[entry + 8 : entry + 16], "little")
            arch = str(int.from_bytes(data[entry + 28 : entry + 32], "little"))
            if kind not in (_FATBIN_PTX, _FATBIN_ELF) or entry_header < 32:
                break
            if entry + entry_header + payload > end:
                break
            (ptx if kind == _FATBIN_PTX else sass).add(arch)
            entry += entry_header + payload
        pos = data.find(_FATBIN_MAGIC, end)
    return sass, ptx


def _archs(prefix: str, archs: set[str]) -> str:
    return ", ".join(f"{prefix}_{arch}" for arch in sorted(archs, key = int))


def check_targets(
    name: str,
    sass: set[str],
    ptx: set[str],
    want: set[str],
    want_ptx: set[str] = frozenset(),
) -> list[str]:
    """Problems with one extension's device code: every wanted SASS and PTX present, nothing else."""
    problems = []
    if missing := want - sass:
        problems.append(f"{name}: no SASS for {_archs('sm', missing)}")
    if extra := sass - want:
        problems.append(f"{name}: SASS for {_archs('sm', extra)} was not asked for")
    if missing := want_ptx - ptx:
        problems.append(f"{name}: no PTX for {_archs('compute', missing)}")
    if extra := ptx - want_ptx:
        problems.append(f"{name}: carries PTX for {_archs('compute', extra)}")
    return problems


def _cmd_targets_gate(args: argparse.Namespace) -> int:
    want = {arch for arch in args.archs.split(";") if arch}
    if not want:
        raise SystemExit("--archs is empty")
    want_ptx = {arch for arch in args.ptx.split(";") if arch}
    problems, checked = [], 0
    with zipfile.ZipFile(args.wheel) as archive:
        members = [n for n in archive.namelist() if n.endswith((".so", ".pyd"))]
        if not members:
            raise SystemExit(f"{args.wheel}: no compiled extension in the wheel")
        for member in members:
            sass, ptx = device_targets(archive.read(member))
            # A host-only helper module has no device code at all; only a CUDA one is checked.
            if not sass and not ptx:
                print(f"{member}: no device code")
                continue
            checked += 1
            print(
                f"{member}: SASS sm_{';'.join(sorted(sass, key = int))}"
                + (f", PTX compute_{';'.join(sorted(ptx, key = int))}" if ptx else ", no PTX")
            )
            problems += check_targets(member, sass, ptx, want, want_ptx)
    if not checked:
        # Every package is a CUDA extension, so no device code means the scan found nothing.
        problems.append(f"{args.wheel}: no extension with device code")
    for problem in problems:
        print(f"::error::{problem}")
    return 1 if problems else 0


def _cmd_pure_gate(args: argparse.Namespace) -> int:
    problems = check_pure_wheel(args.wheel)
    for problem in problems:
        print(f"::error::{problem}")
    if not problems:
        print(f"{os.path.basename(args.wheel)}: pure py3-none-any, no compiled code")
    return 1 if problems else 0


def _cmd_notes(args: argparse.Namespace) -> int:
    sys.stdout.write(render_notes(_read_digest_lines(), tag = args.tag, repo = args.repo))
    return 0


def _cmd_sums(args: argparse.Namespace) -> int:
    sys.stdout.write(render_sums(_read_digest_lines()))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    sub = parser.add_subparsers(dest = "command", required = True)

    matrix_parser = sub.add_parser("matrix", help = "print the build matrix as JSON")
    matrix_parser.add_argument(
        "--github",
        action = "store_true",
        help = "also append matrix/count, warm_matrix/warm_count, gpu_matrix/gpu_count and "
        "pure_matrix/pure_count to $GITHUB_OUTPUT and a listing to $GITHUB_STEP_SUMMARY",
    )
    matrix_parser.set_defaults(func = _cmd_matrix)

    name_parser = sub.add_parser("wheel-name", help = "print the filename for one cell")
    name_parser.add_argument("--package", required = True)
    name_parser.add_argument("--torch", required = True)
    name_parser.add_argument("--python", required = True)
    name_parser.add_argument("--platform", default = PLATFORM_TAG)
    name_parser.set_defaults(func = _cmd_wheel_name)

    notes_parser = sub.add_parser("notes", help = "print the release body, digests on stdin")
    notes_parser.add_argument("--tag", required = True)
    notes_parser.add_argument("--repo", required = True)
    notes_parser.set_defaults(func = _cmd_notes)

    sums_parser = sub.add_parser("sums", help = "print SHA256SUMS for every wheel, digests on stdin")
    sums_parser.set_defaults(func = _cmd_sums)

    gate_parser = sub.add_parser("size-gate", help = "fail if the wheel's extension is too large")
    gate_parser.add_argument("--package", required = True)
    gate_parser.add_argument("wheel")
    gate_parser.set_defaults(func = _cmd_size_gate)

    targets_parser = sub.add_parser(
        "targets-gate", help = "fail unless the wheel's device code is exactly --archs SASS and --ptx"
    )
    targets_parser.add_argument("--archs", required = True)
    targets_parser.add_argument("--ptx", default = "", help = "PTX targets it must carry")
    targets_parser.add_argument("wheel")
    targets_parser.set_defaults(func = _cmd_targets_gate)

    pure_parser = sub.add_parser(
        "pure-gate", help = "fail unless the wheel is the extension-free mamba-ssm build"
    )
    pure_parser.add_argument("wheel")
    pure_parser.set_defaults(func = _cmd_pure_gate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
