# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[3]
INSTALL_SH = REPO_ROOT / "install.sh"
STUDIO = REPO_ROOT / "studio"
SINGLE_ENV = STUDIO / "backend" / "requirements" / "single-env"
DARWIN_OVERRIDES = SINGLE_ENV / "overrides-darwin-arm64.txt"
NO_MLX_OVERRIDES = SINGLE_ENV / "overrides-darwin-arm64-no-mlx.txt"

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason = "POSIX shell installer test"),
    pytest.mark.skipif(shutil.which("bash") is None, reason = "bash not available"),
]


def _installer_floor() -> str:
    match = re.search(
        r'^_unsloth_release_install_spec="\$\{_unsloth_desktop_install_spec:-unsloth>=([0-9.]+)\}"',
        INSTALL_SH.read_text(encoding = "utf-8"),
        re.MULTILINE,
    )
    assert match, "install.sh no longer declares its default unsloth floor"
    return match[1]


def _override_block() -> str:
    text = INSTALL_SH.read_text(encoding = "utf-8")
    start = text.index("_bootstrap_packaged_mlx_override() {")
    end = text.index("\n_TORCH_SHADOW_WARNED=false", start)
    product = re.search(r"^_macos_product_major\(\) \{.*?^\}$", text, re.MULTILINE | re.DOTALL)
    assert product, "install.sh no longer reads the macOS version"
    return product[0] + "\n" + text[start:end]


def _installer_override(
    tmp_path,
    macos,
    *,
    arch = "arm64",
    os_name = "macos",
    old_python = False,
    preset = None,
    freeze_torch = False,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok = True)
    sw_vers = bin_dir / "sw_vers"
    sw_vers.write_text(f'#!/bin/sh\necho "{macos}"\n', encoding = "utf-8")
    packaged = tmp_path / "packaged" / "overrides-darwin-arm64.txt"
    packaged.parent.mkdir(exist_ok = True)
    shutil.copy(DARWIN_OVERRIDES, packaged)
    fake_py = tmp_path / "python"
    fake_py.write_text(
        textwrap.dedent(
            f"""\
            #!/bin/sh
            case "$*" in
                *version_info*) exit {1 if old_python else 0} ;;
                *PackageNotFoundError*) echo 'torch==2.12.1' ;;
                *) echo "{packaged}" ;;
            esac
            """
        ),
        encoding = "utf-8",
    )
    for path in (sw_vers, fake_py):
        path.chmod(0o755)
    script = textwrap.dedent(
        """\
        set -eu
        substep() { :; }
        run_install_cmd_retry() { :; }
        eval "$BLOCK"
        if [ -n "$TORCH_BLOCK" ]; then
            eval "$TORCH_BLOCK"
            _build_unsloth_torch_overrides
            printf '%s' "$_UNSLOTH_TORCH_OVERRIDES"
            exit
        fi
        printf '%s' "${UV_OVERRIDE:-}"
        """
    )
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        "BLOCK": _override_block(),
        "TORCH_BLOCK": "",
        "OS": os_name,
        "_ARCH": arch,
        "SKIP_TORCH": "false",
        "PACKAGE_NAME": "unsloth",
        "C_WARN": "",
        "_VENV_PY": str(fake_py),
        "_OVERRIDES_FILE": "",
        "_UV_OVERRIDE_TMPDIR": "",
    }
    if preset is not None:
        env["UV_OVERRIDE"] = preset
    if freeze_torch:
        text = INSTALL_SH.read_text(encoding = "utf-8")
        start = text.index("\n_TORCH_SHADOW_WARNED=false")
        end = text.index('\n_unsloth_desktop_install_spec=""', start)
        env["TORCH_BLOCK"] = text[start:end]
    proc = subprocess.run(
        ["bash", "-c", script], env = env, capture_output = True, text = True, timeout = 60
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.split()


def _dropped(files) -> set[str]:
    dropped = set()
    for path in files:
        for line in Path(path).read_text(encoding = "utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line.endswith('sys_platform == "never"'):
                dropped.add(canonicalize_name(line.split(";", 1)[0].strip()))
    return dropped


_RESOLVER_VERDICT_MARKERS = ("no solution found", "unsatisfiable", "because", "conflict")


def _resolve(
    requirement: str,
    macos: str,
    overrides,
    *,
    no_deps = False,
) -> dict[str, str]:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip(reason = "uv is required for the cross-platform resolver check")
    cmd = [uv, "pip", "compile", "-", "--no-header", "--no-annotate"]
    if no_deps:
        cmd.append("--no-deps")
    cmd += ["--python-platform", "aarch64-apple-darwin", "--python-version", "3.13"]
    for path in overrides:
        cmd += ["--override", str(path)]
    try:
        proc = subprocess.run(
            cmd,
            input = requirement + "\n",
            capture_output = True,
            text = True,
            timeout = 240,
            env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": macos},
        )
    except subprocess.TimeoutExpired:
        pytest.skip(reason = "uv pip compile timed out resolving from the package index")
    if proc.returncode != 0:
        if not any(marker in proc.stderr.lower() for marker in _RESOLVER_VERDICT_MARKERS):
            pytest.skip(reason = f"index unreachable: {proc.stderr.strip()[:300]}")
        pytest.fail(
            f"{requirement} does not resolve on macOS {macos} arm64:\n{proc.stderr[-2000:]}"
        )
    resolved = {}
    for line in proc.stdout.splitlines():
        name, sep, version = line.partition("==")
        if sep:
            resolved[canonicalize_name(name.strip())] = version.strip()
    return resolved


@pytest.mark.parametrize("macos", ["12.7.6", "13.3", "13.6.9"])
@pytest.mark.parametrize("desktop", [False, True], ids = ["shell", "desktop"])
def test_installer_resolves_a_studio_release_below_macos_14(tmp_path, macos, desktop):
    floor = _installer_floor()
    requirement = f"unsloth>={floor}" if desktop else "unsloth"
    overrides = _installer_override(tmp_path, macos)
    target = ".".join(macos.split(".")[:2])
    resolved = _resolve(requirement, target, overrides)
    assert Version(resolved["unsloth"]) >= Version(floor), (
        f"macOS {macos} arm64 resolves unsloth {resolved['unsloth']}, older than the installer's "
        f"floor {floor}: that wheel has no studio/setup.sh and no Studio CLI"
    )
    assert "mlx" not in resolved and "bitsandbytes" not in resolved


# uv's --python-platform target leaves platform_release empty, so a dependency that splits on the
# Darwin release (unsloth-zoo keeps mlx 0.32.5 where '23.' in platform_release, i.e. macOS 14)
# resolves there as if for macOS 15+ and finds no macOS 14 wheel. A real Mac evaluates the marker
# with its own release, so this resolves universally, keeps the lines that release selects, then
# checks those exact pins have distributions for the target.
_DARWIN_MARKERS = {
    "os_name": "posix",
    "sys_platform": "darwin",
    "platform_system": "Darwin",
    "platform_machine": "arm64",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "python_version": "3.13",
    "python_full_version": "3.13.0",
    "implementation_version": "3.13.0",
}


def _resolve_on_darwin_release(
    requirement: str, macos: str, darwin_release: str, overrides
) -> dict[str, str]:
    from packaging.requirements import Requirement

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip(reason = "uv is required for the cross-platform resolver check")
    cmd = [uv, "pip", "compile", "-", "--no-header", "--no-annotate", "--universal"]
    cmd += ["--python-version", "3.13"]
    for path in overrides:
        cmd += ["--override", str(path)]
    try:
        proc = subprocess.run(
            cmd, input = requirement + "\n", capture_output = True, text = True, timeout = 240
        )
    except subprocess.TimeoutExpired:
        pytest.skip(reason = "uv pip compile timed out resolving from the package index")
    if proc.returncode != 0:
        if not any(marker in proc.stderr.lower() for marker in _RESOLVER_VERDICT_MARKERS):
            pytest.skip(reason = f"index unreachable: {proc.stderr.strip()[:300]}")
        pytest.fail(f"{requirement} does not resolve universally:\n{proc.stderr[-2000:]}")
    environment = {**_DARWIN_MARKERS, "platform_release": darwin_release}
    pins = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        req = Requirement(line)
        if req.marker is None or req.marker.evaluate(environment):
            name = canonicalize_name(req.name)
            version = str(req.specifier).removeprefix("==")
            assert pins.setdefault(name, version) == version, (name, pins[name], version)
    pinned = "\n".join(f"{name}=={version}" for name, version in sorted(pins.items()))
    # The exact pins must still have a distribution this macOS can install.
    assert _resolve(pinned, macos, [], no_deps = True) == pins
    return pins


def test_macos_14_keeps_the_mlx_stack(tmp_path):
    overrides = _installer_override(tmp_path, "15.5")
    assert not _dropped(overrides)
    resolved = _resolve_on_darwin_release("unsloth", "14.0", "23.6.0", overrides)
    assert Version(resolved["unsloth"]) >= Version(_installer_floor())
    assert {"mlx", "mlx-lm", "mlx-vlm", "bitsandbytes"} <= resolved.keys()


@pytest.mark.parametrize(
    "macos, old_python, expected",
    [
        ("13.6.9", False, True),
        ("12.7.6", False, True),
        ("", False, True),
        ("14.0", False, False),
        ("26.1", False, False),
        ("15.5", True, True),
    ],
)
def test_drop_follows_studios_mlx_rule(tmp_path, macos, old_python, expected):
    overrides = _installer_override(tmp_path, macos, old_python = old_python)
    assert bool(_dropped(overrides)) is expected


def test_other_platforms_are_untouched(tmp_path):
    assert _installer_override(tmp_path, "13.6.9", os_name = "linux") == []
    assert _installer_override(tmp_path, "13.6.9", arch = "x86_64") == []


def test_a_callers_override_is_kept(tmp_path):
    own = tmp_path / "own.txt"
    own.write_text("transformers==5.5.4\n", encoding = "utf-8")
    overrides = _installer_override(tmp_path, "13.6.9", preset = str(own))
    assert overrides[0] == str(own)
    assert _dropped(overrides) == {"mlx", "mlx-lm", "mlx-vlm", "bitsandbytes"}


def test_torch_override_keeps_caller_relative_include(tmp_path):
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    own = caller_dir / "own.txt"
    own.write_text("-r nested.txt\n", encoding = "utf-8")
    (caller_dir / "nested.txt").write_text("torchvision==0.27.1\n", encoding = "utf-8")

    overrides = _installer_override(tmp_path, "13.6.9", preset = str(own), freeze_torch = True)
    merged = Path(overrides[0])
    assert (merged.parent / "nested.txt").is_file(), merged.read_text(encoding = "utf-8")
    assert _dropped(overrides) == {"mlx", "mlx-lm", "mlx-vlm", "bitsandbytes"}


def test_installer_and_studio_drop_the_same_packages(tmp_path):
    assert _dropped(_installer_override(tmp_path, "13.6.9")) == _dropped([NO_MLX_OVERRIDES])


def _studio_probe(macos: str) -> dict:
    probe = textwrap.dedent(
        f"""\
        import json, os, platform, sys, urllib.request
        sys.platform = "darwin"
        platform.machine = lambda: "arm64"
        platform.mac_ver = lambda *a, **k: ("{macos}", ("", "", ""), "arm64")
        os.environ.pop("UV_OVERRIDE", None)
        sys.path.insert(0, {str(STUDIO)!r})
        import install_python_stack as stack
        extras, temps = stack._effective_requirements(stack.REQ_ROOT / "extras-no-deps.txt")
        text = extras.read_text(encoding = "utf-8")
        for temp in temps:
            temp.unlink(missing_ok = True)
        print(json.dumps({{"override": os.environ.get("UV_OVERRIDE", "").split(), "extras": text}}))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe], capture_output = True, text = True, timeout = 120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_studio_update_resolves_the_desktop_floor_below_macos_14():
    overrides = _studio_probe("13.6.9")["override"]
    floor = _installer_floor()
    resolved = _resolve(f"unsloth>={floor}\nunsloth-zoo", "13.3", overrides)
    assert Version(resolved["unsloth"]) >= Version(floor)


def test_studio_update_keeps_the_mlx_override_on_macos_14():
    assert _studio_probe("14.6")["override"] == [str(DARWIN_OVERRIDES)]


@pytest.mark.parametrize("macos, kept", [("13.6.9", False), ("12.7.6", False), ("14.6", True)])
def test_extras_skip_wheels_that_need_macos_14(macos, kept):
    assert ("torch-c-dlpack-ext" in _studio_probe(macos)["extras"]) is kept
