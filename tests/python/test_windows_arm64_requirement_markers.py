# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Marker split rows must be exact complements, since an overlap or gap fails silently."""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import pytest

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet


REPO_ROOT = Path(__file__).resolve().parents[2]
REQ_FILES = [
    REPO_ROOT / "studio/backend/requirements/extras.txt",
    REPO_ROOT / "studio/backend/requirements/no-torch-runtime.txt",
    REPO_ROOT / "studio/backend/requirements/single-env/constraints.txt",
    REPO_ROOT / "studio/backend/requirements/studio.txt",
]

PLATFORMS = [
    ("linux", "Linux", "x86_64", "posix"),
    ("linux", "Linux", "aarch64", "posix"),
    ("linux", "Linux", "armv7l", "posix"),
    ("linux", "Linux", "ppc64le", "posix"),
    ("linux", "Linux", "s390x", "posix"),
    ("darwin", "Darwin", "arm64", "posix"),
    ("darwin", "Darwin", "x86_64", "posix"),
    ("win32", "Windows", "AMD64", "nt"),
    ("win32", "Windows", "x86", "nt"),
    ("win32", "Windows", "ARM64", "nt"),
]
PYTHONS = ["3.9", "3.10", "3.11", "3.12", "3.13", "3.14"]
WOA = ("win32", "Windows", "ARM64", "nt")


def _env(plat, py):
    sys_platform, platform_system, platform_machine, os_name = plat
    return {
        "implementation_name": "cpython",
        "implementation_version": f"{py}.0",
        "os_name": os_name,
        "platform_machine": platform_machine,
        "platform_python_implementation": "CPython",
        "platform_release": "",
        "platform_system": platform_system,
        "platform_version": "",
        "python_full_version": f"{py}.0",
        "python_version": py,
        "sys_platform": sys_platform,
        "extra": "",
    }


ENVS = [(plat, py, _env(plat, py)) for plat, py in itertools.product(PLATFORMS, PYTHONS)]


def _live(rows, env):
    return [r for r in rows if r.marker is None or r.marker.evaluate(env)]


def _rows(path: Path) -> list[Requirement]:
    out = []
    for raw in path.read_text(encoding = "utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "-")):
            continue
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(Requirement(line))
    return out


def _by_name(reqs: list[Requirement]) -> dict[str, list[Requirement]]:
    grouped: dict[str, list[Requirement]] = {}
    for req in reqs:
        grouped.setdefault(req.name.lower().replace("_", "-"), []).append(req)
    return grouped


def _multi_row_groups(reqs):
    for name, group in _by_name(reqs).items():
        if len(group) < 2 or len({tuple(sorted(r.extras)) for r in group}) > 1:
            continue
        yield name, group


def _markers(group) -> list[str]:
    return [str(r.marker).replace("'", '"') for r in group if r.marker is not None]


def _pyproject() -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - 3.10 runs use tomli
        import tomli as tomllib
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding = "utf-8"))["project"]


def _pyproject_extras() -> dict[str, list[Requirement]]:
    out = {}
    for extra, lines in _pyproject()["optional-dependencies"].items():
        out[extra] = [Requirement(l) for l in lines]
    return out


ALL_SOURCES: list[tuple[str, list[Requirement]]] = [(p.name, _rows(p)) for p in REQ_FILES] + [
    (f"pyproject[{k}]", v) for k, v in _pyproject_extras().items()
]
per_source = pytest.mark.parametrize("label,reqs", ALL_SOURCES, ids = [s[0] for s in ALL_SOURCES])


def _one_pin_within_the_other_rows(live) -> bool:
    """Installers apply every constraint, so an exact version may sit on top of a floor that allows it."""
    pins = [s.version for r in live for s in r.specifier if s.operator == "=="]
    return len(pins) == 1 and all(r.specifier.contains(pins[0], prereleases = True) for r in live)


@per_source
def test_split_rows_never_overlap(label, reqs):
    for name, group in _multi_row_groups(reqs):
        for plat, py, env in ENVS:
            live = _live(group, env)
            if label == "constraints.txt" and _one_pin_within_the_other_rows(live):
                continue
            assert len(live) <= 1, (
                f"{label}: {name} has {len(live)} live rows on "
                f"{plat[0]}/{plat[2]}/py{py}: {[str(r) for r in live]}"
            )


@per_source
def test_no_package_is_dropped_on_a_non_woa_platform(label, reqs):
    if "constraints" in label:
        return
    for name, group in _multi_row_groups(reqs):
        markers = _markers(group)
        if not (
            any('platform_machine == "ARM64"' in m for m in markers)
            and any('platform_machine != "ARM64"' in m for m in markers)
        ):
            continue
        for plat, py, env in ENVS:
            if plat == WOA:
                continue
            assert _live(
                group, env
            ), f"{label}: {name} has no live row on {plat[0]}/{plat[2]}/py{py}"


def test_arm64_marker_is_case_sensitive_and_windows_only():
    woa = Requirement('x==1; sys_platform == "win32" and platform_machine == "ARM64"')
    other = Requirement('x==1; sys_platform != "win32" or platform_machine != "ARM64"')
    for plat, py, env in ENVS:
        live = woa.marker.evaluate(env)
        assert live == (plat == WOA), f"win-ARM64 marker fired on {plat[0]}/{plat[2]}"
        assert live != other.marker.evaluate(
            env
        ), f"the two halves are not complementary on {plat[0]}/{plat[2]}"


@per_source
def test_no_row_is_dead_on_arrival(label, reqs):
    for req in reqs:
        if req.marker is None:
            continue
        assert any(req.marker.evaluate(env) for _, _, env in ENVS), (
            f"{label}: `{req}` is live in none of the {len(ENVS)} environments tested, so it "
            f'can never install. A lowercase "arm64" next to sys_platform == "win32" is the '
            f'usual cause: Windows reports "ARM64".'
        )


# Checked per source: studio.txt and pyproject[studio] mirror, so a global check hides a lost row.
WOA_ROWS_BY_SOURCE = {
    "extras.txt": {"av": "split", "soxr": "dropped"},
    "no-torch-runtime.txt": {"pymupdf": "split", "sqlite-vec": "dropped"},
    "constraints.txt": {
        "av": "split",
        "pandas": "split",
        "pyarrow": "split",
    },
    "studio.txt": {"pandas": "split", "pymupdf": "split"},
    "pyproject[studio]": {"pandas": "split", "pymupdf": "split"},
    "pyproject[triton]": {"triton-windows": "split"},
    "pyproject[windows]": {"xformers": "dropped"},
}


@pytest.mark.parametrize("label,expected", sorted(WOA_ROWS_BY_SOURCE.items()))
def test_the_woa_split_is_used_where_we_claim_it_is(label, expected):
    groups = _by_name(dict(ALL_SOURCES)[label])
    for name, shape in sorted(expected.items()):
        markers = _markers(groups.get(name, []))
        positive = [m for m in markers if 'platform_machine == "ARM64"' in m]
        negative = [m for m in markers if 'platform_machine != "ARM64"' in m]
        if shape == "split":
            assert positive, f"{label}: {name} lost its Windows-on-ARM row"
        else:
            assert negative and not positive, (
                f"{label}: {name} should be excluded on Windows on ARM by a negative "
                f"marker only; found positive={positive}"
            )


PACKAGE_PYTHON_FLOORS = {
    "pandas": [(SpecifierSet(">=3.0"), (3, 11))],
}


def _minor(py: str) -> tuple:
    major, minor = py.split(".")
    return (int(major), int(minor))


def _lowest_allowed(req) -> str:
    lowers = [s.version for s in req.specifier if s.operator in (">=", "==", "~=", ">")]
    return lowers[0] if lowers else "0"


@per_source
def test_a_selected_row_is_installable_on_the_python_it_was_selected_for(label, reqs):
    for plat, py, env in ENVS:
        for req in _live(reqs, env):
            for spec, floor in PACKAGE_PYTHON_FLOORS.get(req.name.lower(), ()):
                if not spec.contains(_lowest_allowed(req), prereleases = True):
                    continue
                assert _minor(py) >= floor, (
                    f"{label}: `{req}` is live on Python {py} {plat[2]}, but every "
                    f"version it admits needs Python >= {floor[0]}.{floor[1]}. "
                    "The row is unsatisfiable there; the marker needs a "
                    "python_version bound as well as a platform one."
                )


def test_the_woa_pandas_split_covers_every_supported_python():
    for label, reqs in ALL_SOURCES:
        rows = [r for r in reqs if r.name.lower() == "pandas"]
        if not rows:
            continue
        for py in PYTHONS:
            live = _live(rows, _env(WOA, py))
            assert len(live) == 1, (
                f"{label}: Windows ARM64 on Python {py} has {len(live)} live pandas "
                f"rows, expected exactly 1: {[str(r) for r in live]}"
            )
            if _minor(py) < (3, 11):
                assert "3.0" not in str(
                    live[0].specifier
                ), f"{label}: Python {py} must not be handed the pandas 3 row"


_SPEC = importlib.util.spec_from_file_location(
    "_ips_marker_skiplist", REPO_ROOT / "studio" / "install_python_stack.py"
)
IPS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(IPS)
WOA_SKIPPED = {IPS._canonical_dist_name(n) for n in IPS.WINDOWS_ARM64_SKIP_PACKAGES}


# Only `studio` is installed on Windows on ARM; the other extras are x64 recipes.
WOA_INSTALLABLE_EXTRAS = ["studio"]
per_extra = pytest.mark.parametrize("extra", WOA_INSTALLABLE_EXTRAS, ids = WOA_INSTALLABLE_EXTRAS)


@per_extra
def test_a_skipped_package_is_not_left_live_in_an_extra(extra):
    """`pip install unsloth[studio]` skips the installer's filtering, so pyproject's rows must agree."""
    live = [
        str(req)
        for req in _live(_pyproject_extras()[extra], _env(WOA, "3.13"))
        if IPS._canonical_dist_name(req.name) in WOA_SKIPPED
    ]
    assert not live, (
        f"pyproject[{extra}] leaves these live on Windows ARM64 even though the installer "
        f"treats them as unavailable there, so `pip install unsloth[{extra}]` cannot "
        f"resolve: {live}"
    )


@per_extra
def test_dropping_a_package_on_woa_drops_it_nowhere_else(extra):
    for req in _pyproject_extras()[extra]:
        if IPS._canonical_dist_name(req.name) not in WOA_SKIPPED or req.marker is None:
            continue
        for plat, py, env in ENVS:
            if plat == WOA:
                continue
            assert req.marker.evaluate(env), (
                f"pyproject[{extra}] {req.name} is dropped on {plat[0]}/{plat[2]}/"
                f"py{py} too, which is not what the ARM64 marker is for"
            )


@pytest.mark.parametrize(
    "arm64_pc, native, pinned",
    [
        (True, False, True),
        (True, True, False),  # native: only the wheels install.ps1 brings
        (False, False, False),
    ],
)
def test_x64_python_on_an_arm64_pc_gets_the_x64_pandas_and_pyarrow(
    monkeypatch, arm64_pc, native, pinned
):
    """Its markers say ARM64, whose open rows take releases Smart App Control may not know yet."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "studio"))
    import install_python_stack as stack

    monkeypatch.setattr(stack, "_is_windows_arm64", lambda: arm64_pc)
    monkeypatch.setattr(stack, "_is_win_arm64_interpreter", lambda: native)
    # Python's processor query to Windows can get no answer, even after uv's succeeded.
    monkeypatch.setattr(stack.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(stack, "_torchvision_lacks_videoreader", lambda version = None: pinned)
    path, temps = stack._effective_constraints()
    try:
        rows = _rows(path)
        live = [_live(rows, _env(WOA, py)) for py in PYTHONS]
    finally:
        for temp in temps:
            temp.unlink()
    x64 = _live(_rows(REQ_FILES[2]), _env(("win32", "Windows", "AMD64", "nt"), "3.13"))
    studio = [
        _live(_rows(REPO_ROOT / "studio/backend/requirements/studio.txt"), _env(WOA, py))
        for py in PYTHONS
    ]
    for name, opened in (("pandas", "<4,>=3.0"), ("pyarrow", ">=21.0.0")):
        pin = next(str(r.specifier) for r in x64 if r.name == name)
        assert pin.startswith("==")
        for py, selected in zip(PYTHONS, live):
            found = [str(r.specifier) for r in selected if r.name == name]
            old = name == "pandas" and tuple(map(int, py.split("."))) < (3, 11)
            assert found == [pin if pinned or old else opened]
        for selected in studio:
            assert all(
                r.specifier.contains(pin[2:]) for r in selected if r.name == name
            ), "no version fits both"
    names = lambda some: sorted(r.name for r in some if r.name not in ("pandas", "pyarrow"))
    assert names(rows) == names(_rows(REQ_FILES[2])) and len(temps) == (2 if pinned else 0)


def test_studio_takes_the_fixed_pyarrow_where_it_has_a_wheel():
    # PyArrow before 26.0.1 bundles the old Brotli decoder.
    for plat, py, env in ENVS:
        pins = [str(r.specifier) for r in _live(_rows(REQ_FILES[2]), env) if r.name == "pyarrow"]
        fixed = plat[0] != "win32" and tuple(map(int, py.split("."))) >= (3, 11)
        if plat != WOA:
            assert pins == ["==26.0.1" if fixed else "==23.0.1"], (plat, py)


def test_pip_install_unsloth_takes_a_pyarrow_windows_knows():
    rows = [Requirement(line) for line in _pyproject()["dependencies"]]
    rows = [row for row in rows if row.name == "pyarrow"]
    for plat, py, env in ENVS:
        live = _live(rows, env)
        if plat[0] != "win32" or plat == WOA:
            assert not live, f"{plat[0]}/{plat[2]} must stay as it was"
            continue
        pins = [r for r in _live(_rows(REQ_FILES[2]), env) if r.name == "pyarrow"]
        (cap,), ((studio,),) = live, [[s.version for s in r.specifier] for r in pins]
        allowed = [v for v in (studio, "24.0.0", "25.0.0", "27.0.0") if cap.specifier.contains(v)]
        assert allowed == [studio, "24.0.0"]
