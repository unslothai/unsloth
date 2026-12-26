# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pathlib
import re
import shutil
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "_shared"))
from unsloth_pwsh_runner import run_pwsh  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
INSTALL_PS1 = REPO_ROOT / "install.ps1"


@pytest.fixture(scope = "module")
def source() -> str:
    return INSTALL_PS1.read_text(encoding = "utf-8-sig")


def _function_body(source: str, name: str) -> str:
    match = re.search(r"(?ms)^    function " + re.escape(name) + r"\b.*?^    \}$", source)
    assert match, f"install.ps1 no longer defines {name}"
    return match.group(0)


def _staging_loop(source: str) -> str:
    match = re.search(
        r"(?ms)^        \$WoaExtraStaged = 0$.*?^        if \(\$WoaExtraStaged -gt 0\)", source
    )
    assert match, "the wheelhouse staging loop moved"
    return match.group(0)


def test_the_pypi_probe_is_pypi_only(source):
    """The wheelhouse always holds the staged wheel, so the probe must ask PyPI alone."""
    body = _function_body(source, "Test-WoaPyPIWheel")
    assert "pypi.org/simple" in body
    for other in ("WoaWheelhouse", "index.txt", "Get-ChildItem"):
        assert other not in body, f"Test-WoaPyPIWheel consults {other}; it must ask PyPI alone"


def test_both_staging_branches_skip_what_pypi_publishes(source):
    loop = _staging_loop(source)
    calls = re.findall(r"Test-WoaWheelhouseWheelIsRedundant", loop)
    assert (
        len(calls) == 2
    ), f"expected the redundancy guard in both staging branches, found {len(calls)}"


def test_the_guard_is_version_aware(source):
    """If PyPI lags, dropping our wheel would downgrade the install."""
    body = _function_body(source, "Test-WoaWheelhouseWheelIsRedundant")
    assert "-Floor $fields[1]" in body, "the guard must floor PyPI at the staged version"
    probe = _function_body(source, "Test-WoaPyPIWheel")
    assert "Test-WoaVersionAtLeast" in probe, "the probe must compare versions, not just presence"


def test_the_guard_only_judges_wheels_this_venv_could_use(source):
    body = _function_body(source, "Test-WoaWheelhouseWheelIsRedundant")
    assert "Test-WoaWheelTagsUsable" in body


def test_interpreter_agnostic_wheels_still_count(source):
    body = _function_body(source, "Test-WoaWheelTagsUsable")
    assert '"abi3"' in body and '"none"' in body
    assert '$AbiTag -like "*t"' in body


def test_pyarrow_keeps_its_own_pypi_first_path(source):
    body = _function_body(source, "Get-WoaPyarrowSource")
    assert 'return "pypi"' in body
    loop = _staging_loop(source)
    assert re.search(
        r'-like "pyarrow-\*"\) \{ continue \}', loop
    ), "the generic loop must leave pyarrow to Get-WoaPyarrowSource"


DEFAULT_WHEELHOUSE = "https://github.com/unslothai/unsloth/releases/download/Windows-ARM64"

PWSH = shutil.which("pwsh")
requires_pwsh = pytest.mark.skipif(PWSH is None, reason = "pwsh not available")


def _wheelhouse_assignment(source: str) -> str:
    match = re.search(r"(?ms)^    \$script:WoaWheelhouse = if .*?^    \}$", source)
    assert match, "install.ps1 no longer assigns $script:WoaWheelhouse in one block"
    return match.group(0)


def test_the_default_wheelhouse_url_is_exactly_this(source):
    assert DEFAULT_WHEELHOUSE in _wheelhouse_assignment(source)


def test_the_default_is_a_release_download_url_on_this_repo(source):
    """releases/tag serves the HTML page, not the asset."""
    assert DEFAULT_WHEELHOUSE.startswith("https://github.com/unslothai/unsloth/releases/download/")
    assert "/releases/tag/" not in DEFAULT_WHEELHOUSE, "that URL is the HTML page, not the asset"
    assert not DEFAULT_WHEELHOUSE.endswith("/"), "Join-UrlPath adds the slash"


def test_the_release_tag_is_the_one_the_workflow_publishes(source):
    """A renamed release tag 404s and reads as no wheelhouse."""
    workflow = (REPO_ROOT / ".github" / "workflows" / "woa-wheelhouse.yml").read_text(
        encoding = "utf-8"
    )
    match = re.search(r'release_tag:\s*\n\s*description:[^\n]*\n\s*default:\s*"([^"]+)"', workflow)
    assert match, "woa-wheelhouse.yml no longer declares a default release_tag"
    assert DEFAULT_WHEELHOUSE.endswith(
        "/" + match.group(1)
    ), f"the installer points at {DEFAULT_WHEELHOUSE}, the workflow publishes {match.group(1)}"


@requires_pwsh
@pytest.mark.parametrize(
    ("configured", "expected", "why"),
    [
        (None, DEFAULT_WHEELHOUSE, "unset falls back to the published wheelhouse"),
        ("", DEFAULT_WHEELHOUSE, "empty is not a configuration"),
        ("https://example.test/wheels", "https://example.test/wheels", "a mirror is honoured"),
        ("https://example.test/wheels/", "https://example.test/wheels", "one trailing slash goes"),
        ("https://example.test/wheels///", "https://example.test/wheels", "so do several"),
        (
            "  https://example.test/wheels  ",
            "https://example.test/wheels",
            "surrounding space goes",
        ),
        (r"C:\wheels", r"C:\wheels", "a local directory survives untouched"),
        (
            "C:" + chr(92) + "wheels" + chr(92),
            "C:" + chr(92) + "wheels" + chr(92),
            "TrimEnd takes '/' only, so a trailing backslash stays",
        ),
    ],
)
def test_the_wheelhouse_override_is_normalised(source, configured, expected, why):
    setup = (
        "Remove-Item Env:UNSLOTH_WOA_WHEELHOUSE -ErrorAction SilentlyContinue; "
        if configured is None
        else f"$env:UNSLOTH_WOA_WHEELHOUSE = '{configured}'; "
    )
    script = (
        "$ErrorActionPreference = 'Stop'; "
        + setup
        + _wheelhouse_assignment(source).strip()
        + '; Write-Output "<<<$script:WoaWheelhouse>>>"'
    )
    done = run_pwsh(
        [PWSH, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert out[out.index("<<<") + 3 : out.rindex(">>>")] == expected, why
