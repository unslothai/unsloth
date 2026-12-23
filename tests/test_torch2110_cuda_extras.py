# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""CUDA extras must pin the torch trio to the +cuXXX build; xformers does not pin torch itself."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = pytest.importorskip("tomli")

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = REPO / "pyproject.toml"
AUTO_INSTALL = REPO / "unsloth" / "_auto_install.py"
_TORCH_TRIO = ("torch", "torchvision", "torchaudio")
# torchaudio stops at 2.11.0 (stable ABI), so the 2.12+ leaves keep it.
_TORCH212_TRIO = {
    "torch2120": {"torch": "2.12.0", "torchvision": "0.27.0", "torchaudio": "2.11.0"},
    "torch2121": {"torch": "2.12.1", "torchvision": "0.27.1", "torchaudio": "2.11.0"},
    "torch2130": {"torch": "2.13.0", "torchvision": "0.28.0", "torchaudio": "2.11.0"},
    "torch2140": {"torch": "2.14.0", "torchvision": "0.29.0", "torchaudio": "2.11.0"},
    "torch2141": {"torch": "2.14.1", "torchvision": "0.29.1", "torchaudio": "2.11.0"},
}
_TORCH212_CUDA = ("cu126", "cu130")
# CUDA 13.2+: {(cuda, series): (torch, torchvision, torchaudio)}, local builds included.
_CUDA132_TRIO = {
    ("cu132", "torch2130"): ("2.13.0+cu132", "0.28.0+cu132", "2.11.1+cu132"),
    ("cu132", "torch2140"): ("2.14.0+cu132", "0.29.0+cu132", "2.11.1+cu132"),
    ("cu132", "torch2141"): ("2.14.1+cu132", "0.29.1+cu132", "2.11.1+cu132"),
    ("cu132", "torch2150"): ("2.15.0+cu132", "0.29.2+cu132", "2.11.1+cu132"),
    ("cu132", "torch2160"): ("2.16.0+cu132", "0.29.2+cu132", "2.11.1+cu132"),
    ("cu134", "torch2150"): ("2.15.0+cu134", "0.29.2+cu134", "2.11.1+cu134"),
    ("cu134", "torch2160"): ("2.16.0+cu134", "0.29.2+cu134", "2.11.1+cu134"),
    # The cu135 index lists the cu134 torchvision; torchaudio comes from PyPI.
    ("cu135", "torch2160"): ("2.16.0+cu135", "0.29.2+cu134", "2.11.1"),
}


def _extras() -> dict[str, list[str]]:
    with open(PYPROJECT, "rb") as f:
        data = tomllib.load(f)
    return data["project"]["optional-dependencies"]


def _extra(name: str) -> list[str]:
    return _extras()[name]


def _published_cuda132() -> dict[tuple[str, str], tuple[str, str, str]]:
    """The CUDA 13.2+ extras whose torch the base ceiling admits; the others could not be installed."""
    with open(PYPROJECT, "rb") as f:
        deps = map(Requirement, tomllib.load(f)["project"]["dependencies"])
    (torch,) = [r for r in deps if r.name == "torch"]
    return {k: v for k, v in _CUDA132_TRIO.items() if v[0].split("+")[0] in torch.specifier}


def _reqs(specs: list[str]) -> dict[str, list[Requirement]]:
    out: dict[str, list[Requirement]] = {}
    for spec in specs:
        r = Requirement(spec)
        out.setdefault(r.name.lower(), []).append(r)
    return out


def _assert_xformers_035(xformers: list[Requirement], cuda: str, extra: str) -> None:
    """xformers must be 0.0.35 on Linux x86-64 and Windows AMD64 only, by URL pins or a merged marker."""
    urls = [r for r in xformers if r.url]
    if urls:
        linux = [r for r in urls if r.url.endswith("manylinux_2_28_x86_64.whl")]
        windows = [r for r in urls if r.url.endswith("win_amd64.whl")]
        assert len(linux) == 1 and len(windows) == 1, f"{extra}: unexpected wheels {xformers}"
        for r in linux + windows:
            assert (
                f"/whl/{cuda}/xformers-0.0.35-" in r.url
            ), f"{extra}: xformers not on the {cuda} index: {r.url}"
    else:
        (req,) = xformers
        assert (
            str(req.specifier) == "==0.0.35"
        ), f"{extra}: xformers pinned as '{req.specifier}', expected ==0.0.35"
        linux = windows = xformers

    for r in xformers:
        assert r.marker is not None, f"{extra}: xformers needs a platform marker"
        assert not r.marker.evaluate({"sys_platform": "linux", "platform_machine": "aarch64"})
        assert not r.marker.evaluate({"sys_platform": "win32", "platform_machine": "ARM64"})
    assert linux[0].marker.evaluate({"sys_platform": "linux", "platform_machine": "x86_64"})
    assert windows[0].marker.evaluate({"sys_platform": "win32", "platform_machine": "AMD64"})


@pytest.mark.parametrize("cuda", ["cu126", "cu128", "cu130"])
def test_cuda12_torch2110_pins_matching_local_build(cuda: str):
    reqs = _reqs(_extra(f"{cuda}onlytorch2110"))
    for pkg in _TORCH_TRIO:
        (req,) = reqs[pkg]
        spec = str(req.specifier)
        assert (
            spec == f"=={('2.11.0' if pkg != 'torchvision' else '0.26.0')}+{cuda}"
        ), f"{cuda}onlytorch2110: {pkg} pinned as '{spec}', expected the +{cuda} local build"
    _assert_xformers_035(reqs["xformers"], cuda, f"{cuda}onlytorch2110")


@pytest.mark.parametrize("cuda", ["cu126", "cu128", "cu130"])
@pytest.mark.parametrize("variant", ["", "ampere-"])
def test_torch2110_wrapper_references_matching_leaf(cuda: str, variant: str):
    specs = _extra(f"{cuda}-{variant}torch2110")
    assert specs == [
        "unsloth[huggingface]",
        "bitsandbytes>=0.45.5,!=0.46.0,!=0.48.0",
        f"unsloth[{cuda}onlytorch2110]",
    ]


@pytest.mark.parametrize("cuda", _TORCH212_CUDA)
@pytest.mark.parametrize("series", sorted(_TORCH212_TRIO))
def test_cuda12_torch212_pins_matching_local_build(cuda: str, series: str):
    reqs = _reqs(_extra(f"{cuda}only{series}"))
    for pkg, want in _TORCH212_TRIO[series].items():
        (req,) = reqs[pkg]
        spec = str(req.specifier)
        assert spec == f"=={want}+{cuda}", (
            f"{cuda}only{series}: {pkg} pinned as '{spec}', "
            f"expected the =={want}+{cuda} local build"
        )
        assert req.marker is None, f"the {pkg} pin must apply on every machine"
    _assert_xformers_035(reqs["xformers"], cuda, f"{cuda}only{series}")


@pytest.mark.parametrize("cuda", _TORCH212_CUDA)
@pytest.mark.parametrize("series", sorted(_TORCH212_TRIO))
@pytest.mark.parametrize("variant", ["", "ampere-"])
def test_torch212_wrapper_references_matching_leaf(cuda: str, series: str, variant: str):
    specs = _extra(f"{cuda}-{variant}{series}")
    assert specs == [
        "unsloth[huggingface]",
        "bitsandbytes>=0.45.5,!=0.46.0,!=0.48.0",
        f"unsloth[{cuda}only{series}]",
    ]


@pytest.mark.parametrize("cuda, series", sorted(_published_cuda132()))
def test_cuda132_extras_pin_builds_that_exist(cuda: str, series: str):
    reqs = _reqs(_extra(f"{cuda}only{series}"))
    for pkg, want in zip(_TORCH_TRIO, _CUDA132_TRIO[cuda, series]):
        (req,) = reqs[pkg]
        assert str(req.specifier) == f"=={want}"
        assert req.marker is None, f"the {pkg} pin must apply on every machine"
    # PyPI refuses links, its xformers 0.0.35 is built for CUDA 12, and 0.0.36 needs an mslk that PyPI does not have.
    assert "xformers" not in reqs and "mslk" not in reqs
    for variant in ("", "ampere-"):
        assert _extra(f"{cuda}-{variant}{series}") == [
            "unsloth[huggingface]",
            "bitsandbytes>=0.45.5,!=0.46.0,!=0.48.0",
            f"unsloth[{cuda}only{series}]",
        ]


def test_no_cuda132_extras_without_wheels():
    found = set()
    for name in _extras():
        m = re.fullmatch(r"(cu13[2-9])only(torch\d+)", name)
        if m:
            found.add(m.groups())
    assert found == set(_published_cuda132())


@pytest.mark.parametrize("series", sorted(_TORCH212_TRIO))
def test_no_cu128_torch212_extras(series: str):
    names = _extras()
    for name in (f"cu128only{series}", f"cu128-{series}", f"cu128-ampere-{series}"):
        assert name not in names, f"{name} cannot resolve: no torch 2.12 on the cu128 index"


@pytest.mark.parametrize("series", sorted(_TORCH212_TRIO))
def test_auto_install_maps_torch212_to_defined_extras(series: str):
    source = AUTO_INSTALL.read_text(encoding = "utf-8")
    assert f"'cu{{}}{{}}-{series}'" in source, f"_auto_install.py never selects {series}"
    assert f"'-{series}'" in source, f"{series} missing from the extra-index-url gate"
    names = _extras()
    for cuda in _TORCH212_CUDA:
        for variant in ("", "-ampere"):
            assert f"cu{cuda[2:]}{variant}-{series}" in names


def _run_auto_install(torch_version: str, cuda: str, capsys) -> str:
    import sys
    import types

    fake = types.ModuleType("torch")
    fake.__version__ = torch_version
    fake.version = types.SimpleNamespace(cuda = cuda)
    fake.cuda = types.SimpleNamespace(get_device_capability = lambda: (9, 0))
    fake._C = types.SimpleNamespace(_GLIBCXX_USE_CXX11_ABI = True)
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake
    try:
        exec(compile(AUTO_INSTALL.read_text(encoding = "utf-8"), str(AUTO_INSTALL), "exec"), {})
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved
    return capsys.readouterr().out


@pytest.mark.parametrize(
    "torch_version, series",
    [
        ("2.12.0+cu130", "torch2120"),
        ("2.12.1", "torch2121"),
        ("2.13.0+cu126", "torch2130"),
        ("2.14.0+cu130", "torch2140"),
        ("2.14.1+cu130", "torch2141"),
        ("2.14.1", "torch2141"),
    ],
)
@pytest.mark.parametrize("cuda", ["12.6", "13.0"])
def test_auto_install_selects_series(torch_version: str, series: str, cuda: str, capsys):
    out = _run_auto_install(torch_version, cuda, capsys)
    tag = cuda.replace(".", "")
    assert f'"unsloth[cu{tag}-{series}] @' in out
    assert f"--extra-index-url https://download.pytorch.org/whl/cu{tag}" in out


@pytest.mark.parametrize("cuda, series", sorted(_CUDA132_TRIO))
@pytest.mark.parametrize("local", [True, False])
def test_auto_install_selects_cuda132_series(cuda: str, series: str, local: bool, capsys):
    version = _CUDA132_TRIO[cuda, series][0]
    version = version if local else version.split("+")[0]
    out = _run_auto_install(version, f"{cuda[2:4]}.{cuda[4]}", capsys)
    assert f'"unsloth[{cuda}-{series}] @' in out
    assert f"--extra-index-url https://download.pytorch.org/whl/{cuda}" in out


@pytest.mark.parametrize(
    "torch_version, cuda, want",
    [
        # cu128 tops out at torch 2.11; 2.15 dropped cu126 / cu130.
        ("2.12.1", "12.8", "12.6 or 13.0"),
        ("2.12.1", "13.2", "12.6 or 13.0"),
        ("2.13.0", "12.8", "12.6, 13.0 or 13.2"),
        ("2.14.0", "12.8", "12.6, 13.0 or 13.2"),
        ("2.14.1", "12.8", "12.6, 13.0 or 13.2"),
        ("2.14.1", "13.4", "12.6, 13.0 or 13.2"),
        ("2.15.0", "12.6", "13.2 or 13.4"),
        ("2.15.0", "13.0", "13.2 or 13.4"),
        ("2.15.0", "13.5", "13.2 or 13.4"),
        ("2.16.0", "13.0", "13.2, 13.4 or 13.5"),
    ],
)
def test_auto_install_names_the_cuda_versions_a_torch_ships_for(torch_version, cuda, want, capsys):
    with pytest.raises(RuntimeError, match = f"requires CUDA {re.escape(want)}!"):
        _run_auto_install(torch_version, cuda, capsys)


@pytest.mark.parametrize(
    "torch_version, cuda",
    [
        ("2.5.1", "13.2"),
        ("2.6.0", "13.5"),
        ("2.9.1", "13.2"),
        ("2.11.0", "13.2"),
        ("2.16.0", "13.3"),
    ],
)
def test_auto_install_rejects_cuda_without_wheels(torch_version: str, cuda: str, capsys):
    with pytest.raises(RuntimeError, match = "CUDA"):
        _run_auto_install(torch_version, cuda, capsys)


@pytest.mark.parametrize(
    "torch_version, cuda, series",
    [
        ("2.6.0+cu124", "12.4", "torch260"),
        ("2.7.0+cu118", "11.8", "torch270"),
        ("2.7.0+cu126", "12.6", "torch270"),
        ("2.7.0+cu128", "12.8", "torch270"),
        ("2.7.1+cu118", "11.8", "torch271"),
        ("2.7.1+cu126", "12.6", "torch271"),
        ("2.7.1+cu128", "12.8", "torch271"),
        ("2.7.1", "12.6", "torch271"),
        ("2.8.0+cu128", "12.8", "torch280"),
    ],
)
def test_auto_install_selects_torch27_series(torch_version: str, cuda: str, series: str, capsys):
    out = _run_auto_install(torch_version, cuda, capsys)
    tag = cuda.replace(".", "")
    assert f'"unsloth[cu{tag}-{series}] @' in out
    assert f"cu{tag}-{series}" in _extras()


@pytest.mark.parametrize(
    "torch_version, message",
    [
        ("2.12.2", "not supported"),
        ("2.13.1", "not supported"),
        ("2.14.2", "not supported"),
        ("2.15.1", "not supported"),
        ("2.16.1", "too new"),
    ],
)
def test_auto_install_rejects_unpinned_versions(torch_version: str, message: str, capsys):
    with pytest.raises(RuntimeError, match = message):
        _run_auto_install(torch_version, "13.0", capsys)


@pytest.mark.parametrize(
    "torch_version",
    [
        "2.13.0rc1",
        "2.13.0a0+git1234",
        "2.14.0rc2+cu130",
        "2.13.0+git1234",
        "2.14.0+cu130.custom",
        "2.16.0rc3+cu135",
    ],
)
def test_auto_install_rejects_nonstable_torch213_plus(torch_version: str, capsys):
    with pytest.raises(RuntimeError, match = "pre-release or custom build"):
        _run_auto_install(torch_version, "13.0", capsys)


@pytest.mark.parametrize("cuda", ["cu126", "cu128", "cu130"])
def test_cuda12_torch2100_keeps_torch_pinned_off_x86(cuda: str):
    reqs = _reqs(_extra(f"{cuda}onlytorch2100"))
    (torch_req,) = reqs["torch"]
    assert str(torch_req.specifier) == "==2.10.0", (
        f"{cuda}onlytorch2100 must pin torch==2.10.0 for machines where the "
        f"x86-64-only xformers wheel (and its transitive pin) is skipped"
    )
    assert torch_req.marker is None, "the torch pin must apply on every machine"
