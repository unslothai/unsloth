# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""RX 9000 on Linux gets torch 2.11 for ROCm 7.14 from AMD's multi-arch index; every other card and choice stays."""

import importlib.util
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
INSTALL_SH = (ROOT / "install.sh").read_text(encoding = "utf-8")
FAMILY = "https://repo.amd.com/rocm/whl/gfx120X-all/"
MULTI = "https://repo.amd.com/rocm/whl-multi-arch/"
EXTRAS = "device-gfx1200,device-gfx1201"

_spec = importlib.util.spec_from_file_location(
    "_stack_rx9000", ROOT / "studio" / "install_python_stack.py"
)
stack = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = stack
_spec.loader.exec_module(stack)


def _function(name):
    return re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", INSTALL_SH, re.M | re.S)[0]


def _route(
    url,
    pinned = "false",
    skip = "false",
    mirror = "",
):
    """The route's own lines of install.sh, then what the rest of the script reads from the URL."""
    block = re.search(r'^_RX9000_INDEX_URL=""\n.*?^fi\n', INSTALL_SH, re.M | re.S)[0]
    script = "\n".join(
        [
            "set -eu",
            *map(
                _function,
                (
                    "_torch_index_url_leaf",
                    "_is_pip_rocm_family_leaf",
                    "_expected_torch_flavor_tag",
                    "_torch_index_repairable",
                    "_torch_spec_with_extra",
                    "_tauri_torch_index_family",
                ),
            ),
            f"_torch_index_pinned={pinned} SKIP_TORCH={skip} UNSLOTH_AMD_ROCM_MIRROR='{mirror}'",
            f"TORCH_INDEX_URL='{url}' _TORCH_EXTRA='' TORCHAUDIO_CONSTRAINT=old",
            block,
            'leaf=$(_torch_index_url_leaf "$TORCH_INDEX_URL")',
            'printf "%s|" "$TORCH_INDEX_URL" "$(_torch_spec_with_extra "torch>=2.11.0,<2.12.0")" "$TORCHAUDIO_CONSTRAINT" "$leaf"',
            'printf "%s|" "$(_expected_torch_flavor_tag "$TORCH_INDEX_URL")" "$(_torch_index_repairable "$TORCH_INDEX_URL")"',
            '_tauri_torch_index_family "$TORCH_INDEX_URL"',
        ]
    )
    run = subprocess.run(["bash", "-c", script], capture_output = True, text = True)
    assert run.returncode == 0, run.stderr
    return run.stdout.strip().split("|")


@pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32", reason = "needs a POSIX shell"
)
def test_install_sh_route():
    url, torch, audio, leaf, flavor, repairable, family = _route(FAMILY)
    assert (url, torch) == (MULTI, f"torch[{EXTRAS}]>=2.11.0,<2.12.0")
    assert audio == "torchaudio>=2.11.0,<2.11.0.1"
    # All later checks still see the RX 9000 family.
    assert (leaf, flavor, repairable, family) == ("gfx120x-all", "rocm", "yes", "rocm7.14")


@pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32", reason = "needs a POSIX shell"
)
@pytest.mark.parametrize(
    "url, how",
    [
        ("https://repo.amd.com/rocm/whl/gfx1151/", {}),
        ("https://repo.amd.com/rocm/whl/gfx110X-all/", {}),
        ("https://download.pytorch.org/whl/rocm7.2", {}),
        ("https://download.pytorch.org/whl/cu130", {}),
        (FAMILY, {"pinned": "true"}),
        (MULTI, {"pinned": "true"}),
        (FAMILY, {"skip": "true"}),
        ("https://mirror.example/whl/gfx120X-all/", {"mirror": "https://mirror.example/whl"}),
    ],
)
def test_install_sh_leaves_the_rest(url, how):
    got = _route(url, **how)
    assert got[:3] == [url, "torch>=2.11.0,<2.12.0", "old"]
    assert (got[3] == "gfx120x-all") == ("gfx120X-all" in url)


@pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32", reason = "needs a POSIX shell"
)
@pytest.mark.parametrize("rx9000", [True, False])
def test_a_second_run_keeps_torch_and_takes_the_torchaudio_that_loads(rx9000):
    script = "\n".join(
        [
            "set -eu",
            _function("_torch_spec_with_extra"),
            _function("_torchaudio_for_torch_minor"),
            _function("_install_torch_default_index"),
            'run_install_cmd_retry() { shift; echo "$*"; }',
            f"_RX9000_INDEX_URL='{MULTI if rx9000 else ''}' TORCH_INDEX_URL='{MULTI}' _VENV_PY=py",
            f"_TORCH_EXTRA='{EXTRAS}' _PREV_TORCH_PIN='torch==2.11.0' TORCH_CONSTRAINT='torch==2.11.0'",
            "TORCHAUDIO_CONSTRAINT='torchaudio>=2.11.0,<2.11.0.1'",
            "_install_torch_default_index",
        ]
    )
    run = subprocess.run(["bash", "-c", script], capture_output = True, text = True)
    assert run.returncode == 0, run.stderr
    assert f"torch[{EXTRAS}]==2.11.0 torchvision[{EXTRAS}]==0.26.* " in run.stdout
    assert ("torchaudio>=2.11.0,<2.11.0.1 " in run.stdout) == rx9000
    assert ("torchaudio==2.11.* " in run.stdout) != rx9000


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.delenv("UNSLOTH_AMD_ROCM_MIRROR", raising = False)


@pytest.mark.parametrize("gfx", ["gfx1200", "gfx1201", "gfx1201:xnack-"])
def test_studio_takes_the_same_wheels(linux, gfx):
    index = stack._amd_arch_index_url(gfx)
    assert index == MULTI and f'_RX9000_INDEX_URL="{index}"' in INSTALL_SH
    torch, vision, audio = stack._with_device_extras(stack._ROCM_TORCH_PKG_SPECS["rocm7.2"], index)
    assert torch == f"torch[{EXTRAS}]>=2.11.0,<2.12.0" and f'_TORCH_EXTRA="{EXTRAS}"' in INSTALL_SH
    assert vision == f"torchvision[{EXTRAS}]>=0.26.0,<0.27.0"
    assert f'TORCHAUDIO_CONSTRAINT="{audio}"' in INSTALL_SH


def test_studio_leaves_the_rest(linux, monkeypatch):
    specs = stack._ROCM_TORCH_PKG_SPECS["rocm7.2"]
    for gfx, leaf in (("gfx1151", "gfx1151"), ("gfx1100", "gfx110X-all"), ("gfx90a", "gfx90a")):
        index = stack._amd_arch_index_url(gfx)
        assert index == f"https://repo.amd.com/rocm/whl/{leaf}/"
        assert stack._with_device_extras(specs, index) == specs
    monkeypatch.setenv("UNSLOTH_AMD_ROCM_MIRROR", "https://mirror.example/whl")
    index = stack._amd_arch_index_url("gfx1201")
    assert index == "https://mirror.example/whl/gfx120X-all/"
    assert stack._with_device_extras(specs, index) == specs


@pytest.mark.parametrize(
    "requires, packs, family",
    [
        (
            ["rocm-sdk-libraries==7.14.1; extra == 'libraries'"],
            ("gfx1200", "gfx1201"),
            "gfx120x-all",
        ),
        (["rocm-sdk-libraries==7.14.1; extra == 'libraries'"], ("gfx1201",), None),
        (["rocm-sdk-libraries==7.14.1; extra == 'libraries'"], (), None),
        # A `device-all` build serves every card.
        (["rocm-sdk-libraries==7.14.1"], ("gfx1100", "gfx1200", "gfx1201"), None),
        # Left behind by an earlier install: `rocm` names what is active.
        (["rocm-sdk-libraries-gfx1151==7.13.0"], ("gfx1200", "gfx1201"), "gfx1151"),
    ],
)
def test_the_new_build_counts_as_the_rx_9000_family(linux, monkeypatch, requires, packs, family):
    """So an update keeps it, and a card of another family still gets its own wheels."""

    # `gfx12-0` holds what both chips share.
    names = [f"amd-torch-device-{gfx}" for gfx in (*packs, "gfx12-0")]
    dists = [SimpleNamespace(metadata = {"Name": name}) for name in ("torch", *names)]
    monkeypatch.setattr(metadata, "requires", lambda name: requires if name == "rocm" else ["rocm"])
    monkeypatch.setattr(metadata, "distributions", lambda: dists)
    assert stack._installed_rocm_wheel_family() == family
    if family == "gfx120x-all":
        assert stack._already_on_amd_arch_leaf("gfx120X-all", "2.11.0+rocm7.14.1")
        assert not stack._already_on_amd_arch_leaf("gfx110X-all", "2.11.0+rocm7.14.1")


def test_rocm_may_be_built_from_its_sdist_there():
    """The `rocm` package is published as an sdist only, as on the family indexes."""
    for url, exempt in ((MULTI, True), (FAMILY, True), ("https://pypi.org/simple", False)):
        assert stack._pins_amd_arch_index(["pip", "install", "--index-url", url]) is exempt
