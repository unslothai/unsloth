# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

"""An llm-compressor for transformers 5, in a folder of its own.

A compressed-tensors export quantizes in a second Python process. The llm-compressor of that process and the two packages
only it needs come from this folder, put first on its PYTHONPATH; torch, transformers and everything else stay those of the
user's environment, in which nothing is installed or changed.
"""

import importlib.metadata
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# (lowest transformers, highest transformers, packages): the ranges the releases declare themselves.
_LOGURU = ("loguru==0.7.3", "31a33c10c8e1e10422bfd431aeb5d351c7cf7fa671e3c4df004162264b28220c")
RELEASES = (
    (
        "5.9.0",
        "5.14.1",
        (
            (
                "llmcompressor==0.13.0",
                "c703127445219309bcc77b8fea8b928e81fa70a8a6be9c98eef23b51165fff0c",
            ),
            (
                "compressed-tensors==0.18.0",
                "91168237c2d815614c44dfc354c61c613085c811dabbb2ccdb929e9aaa313b8f",
            ),
            _LOGURU,
        ),
    ),
    (
        "5.15.0",
        "5.21.0",
        (
            (
                "llmcompressor==0.15.0",
                "14ec067298bebeb1c8824b6ef5b44cf872a57f4326fbf35848a4c83093e52292",
            ),
            (
                "compressed-tensors==0.20.1",
                "15307c904904219cafcb57d55f16b1bd6baf108d0421b65dfa79eece01672382",
            ),
            _LOGURU,
        ),
    ),
    (
        "5.24.0",
        "5.27.1",
        (
            (
                "llmcompressor==0.16.0",
                "461df3d71d9f4f98a6558075d83e6fab489ba2711708356b60675bf9f16603c3",
            ),
            (
                "compressed-tensors==0.21.0",
                "a0823fc8bc4a8f76ace654843122b95f78d89b48eeb7f330c1b3a70499758434",
            ),
            _LOGURU,
        ),
    ),
)
# loguru imports these on Windows.
WINDOWS = (
    ("win32-setctime==1.2.0", "95d644c4e708aba81dc3704a116d8cbc974d70b3bdb8be1d150e36be6e9d1390"),
    ("colorama==0.4.6", "4f1d9991f5acc0ca119f9d443620b77f9d6b33703e51011c16baf57afb285fc6"),
)
_PROBE = (
    "import sys; sys.path[:1] = [] if sys.path[0] == '' else sys.path[:1]\n"
    "from llmcompressor import oneshot\n"
    "from llmcompressor.modifiers.quantization import QuantizationModifier\n"
)


def _packages(transformers_version):
    from packaging.version import parse

    active = parse(str(transformers_version).split("+", 1)[0])
    for low, high, packages in RELEASES:
        if parse(low) <= active <= parse(high):
            return packages + (WINDOWS if os.name == "nt" else ())
    return None


def _downloads_forbidden():
    on = ("1", "true", "yes", "on")
    return any(
        os.environ.get(name, "").strip().lower() in on
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    ) or os.environ.get("UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL", "0").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
    )


def child_pythonpath(folder):
    """PYTHONPATH of the second process: `folder` before what this process was started with."""
    return os.pathsep.join(x for x in (folder, os.environ.get("PYTHONPATH", "")) if x)


def _imports(folder):
    """The error of importing llm-compressor in a fresh interpreter with `folder` first, or None."""
    env = {**os.environ, "PYTHONPATH": child_pythonpath(folder)}
    try:
        run = subprocess.run(
            [sys.executable, "-c", _PROBE],
            env = {**os.environ, "PIP_USER": "0"},  # a `user = true` in pip.conf forbids --target
            stdout = subprocess.DEVNULL,
            stderr = subprocess.PIPE,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 600,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)
    return (
        None
        if run.returncode == 0
        else (run.stderr.strip().splitlines() or ["it does not start"])[-1]
    )


def _installed_one_fits(transformers_version):
    """True if the environment already has an llm-compressor that declares the active transformers and imports."""
    from packaging.requirements import Requirement

    try:
        pins = [Requirement(line) for line in importlib.metadata.requires("llmcompressor") or ()]
    except Exception:
        return False
    active = str(transformers_version).split("+", 1)[0]
    fits = all(
        pin.specifier.contains(active, prereleases = True)
        for pin in pins
        if pin.name == "transformers"
    )
    return fits and _imports("") is None


def _install(packages, folder):
    """Download the exact wheels, checked by their sha256, into `folder`. Returns the error or None."""
    import importlib.util

    lines = "".join(f"{name} --hash=sha256:{digest}\n" for name, digest in packages)
    options = ["--target", folder, "--no-deps", "--only-binary", ":all:"]
    if importlib.util.find_spec("pip") is not None:
        installer = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-input",
            "--disable-pip-version-check",
        ]
        installer += ["--retries", "1", "--timeout", "20", "--require-hashes"]
    elif shutil.which("uv") is not None:
        # --require-hashes would refuse a user's own constraint file; the hashes given here are checked without it too.
        installer = ["uv", "pip", "install", "--python", sys.executable, "--verify-hashes"]
    else:
        return "this environment has neither pip nor uv"
    wanted = Path(folder) / "requirements.txt"
    wanted.write_text(lines, encoding = "utf-8")
    try:
        run = subprocess.run(
            [*installer, *options, "-r", str(wanted)],
            env = {**os.environ, "PIP_USER": "0"},  # a `user = true` in pip.conf forbids --target
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 900,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)
    if run.returncode == 0:
        return None
    lines = [line for line in run.stdout.strip().splitlines() if line.strip()] or [
        "the download failed"
    ]
    return next((line for line in reversed(lines) if "error" in line.lower()), lines[-1]).strip()


def llm_compressor_folder(transformers_version, allow_download = True):
    """(folder for the second process, or "" if the environment has a fitting llm-compressor; why there is none, or None).

    The folder is made next to its final place and moved there only once it imports, so that no half of it stays."""
    packages = _packages(transformers_version)
    if packages is None:
        ranges = ", ".join(f"{low} to {high}" for low, high, _ in RELEASES)
        return None, (
            f"needs llm-compressor, which runs with transformers up to 4.57.6 and {ranges}, "
            f"not with your {transformers_version}"
        )
    if _installed_one_fits(transformers_version):
        return "", None
    release, tensors = (name.partition("==")[2] for name, _ in packages[:2])
    try:
        return _folder_of(packages, release, f"{release}-{tensors}", allow_download)
    except (
        OSError,
        RuntimeError,
    ) as error:  # no home folder, one that cannot be read or written, a full disk
        return None, f"needs llm-compressor {release}, which has no folder to go into ({error})"


def _folder_of(packages, release, name, allow_download):
    # UNSLOTH_HOME moves ~/.unsloth, as for Unsloth Studio's installer.
    root = os.environ.get("UNSLOTH_HOME", "").strip()
    root = Path(root).expanduser().absolute() if root else Path.home() / ".unsloth"
    place = root / "llm-compressor" / name
    if (place / "llmcompressor").is_dir():
        problem = _imports(str(place))
        return (
            (str(place), None)
            if problem is None
            else (
                None,
                f"cannot use llm-compressor {release} in {place} ({problem})",
            )
        )
    needs = f"needs llm-compressor {release}, which is not installed,"
    if not allow_download or _downloads_forbidden():
        return (
            None,
            f"{needs} and downloads are switched off (offline mode, or no automatic installs)",
        )
    print(
        f"Unsloth: Fetching llm-compressor {release} for this export, once: about 1 MB to download, 9 MB in {place}. "
        "Your installed packages stay as they are.",
        flush = True,
    )
    made = None
    try:
        place.parent.mkdir(parents = True, exist_ok = True)
        made = tempfile.mkdtemp(prefix = ".new-", dir = place.parent)
        problem = _install(packages, made) or _imports(made)
        if problem is None:
            try:
                os.replace(made, place)
            except OSError:
                if not (place / "llmcompressor").is_dir():  # else another export was faster
                    raise
    finally:
        if made is not None:
            shutil.rmtree(made, ignore_errors = True)
    if problem:
        return None, f"{needs} and it could not be fetched ({problem})"
    return str(place), None
