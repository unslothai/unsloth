# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
_STACK_PATH = PACKAGE_ROOT / "studio" / "install_python_stack.py"
_STACK_SPEC = importlib.util.spec_from_file_location("studio_ips_amd_fastpath", _STACK_PATH)
assert _STACK_SPEC is not None and _STACK_SPEC.loader is not None
stack = importlib.util.module_from_spec(_STACK_SPEC)
sys.modules[_STACK_SPEC.name] = stack
_STACK_SPEC.loader.exec_module(stack)

_ROUTING_ENV = (
    "UNSLOTH_TORCH_INDEX_URL",
    "UNSLOTH_TORCH_INDEX_FAMILY",
    "UNSLOTH_TORCH_BACKEND",
    "UNSLOTH_NO_TORCH",
    "UNSLOTH_ROCM_GFX_ARCH",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
)


def _host(
    monkeypatch,
    *,
    torch = ("2.9.0", ""),
    ran = True,
    importable = True,
    gfx = ("gfx1151",),
    rocm_gpu = True,
    rocm_ver = (6, 4),
    inferred = None,
    nvidia = False,
    backend = "",
    machine = "x86_64",
    linux = True,
    no_torch = False,
    env = None,
    probe_source = "kfd",
    installed_family = None,
):
    for name in _ROUTING_ENV:
        monkeypatch.delenv(name, raising = False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(stack, "IS_LINUX", linux)
    # Pinned, or Windows and macOS runners take their own branch and install nothing.
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "NO_TORCH", no_torch)
    monkeypatch.setattr(stack, "_TORCH_BACKEND", backend)
    monkeypatch.setattr(stack.platform, "machine", lambda: machine)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: nvidia)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: rocm_gpu and not nvidia)

    def _detect(dedup = True, **_kw):
        # Reset the probe source global to avoid test-order dependence.
        stack._LAST_AMD_GFX_PROBE = probe_source if gfx else None
        return list(dict.fromkeys(gfx)) if dedup else list(gfx)

    monkeypatch.setattr(stack, "_detect_amd_gfx_codes", _detect)
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: [], raising = False)
    # On the gfx1151 runner these would read a real wheel out of the venv.
    monkeypatch.setattr(stack, "_installed_rocm_wheel_family", lambda: installed_family)
    monkeypatch.setattr(stack, "_torch_requires_rocm_sdk", lambda: installed_family is not None)
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda: rocm_ver)
    monkeypatch.setattr(stack, "_infer_linux_amd_gfx_arch", lambda: inferred)
    version, hip = torch
    monkeypatch.setattr(stack, "_probe_torch_runtime", lambda: (ran, importable, version, hip, ""))

    def _no_installs(*_a, **_k):
        raise AssertionError("the fast-path probe must not install anything")

    monkeypatch.setattr(stack, "pip_install", _no_installs)
    monkeypatch.setattr(stack, "pip_install_try", _no_installs)


def _needs_pass():
    return stack._amd_torch_needs_dependency_pass()


@pytest.mark.parametrize(
    "version",
    ["2.9.0+cpu", "2.9.0+cu128", "2.9.0", "2.8.0a0+34c6371d24.nv25.08"],
)
def test_a_non_rocm_wheel_on_a_rocm_host_forces_the_pass(monkeypatch, version):
    _host(monkeypatch, torch = (version, ""))
    assert _needs_pass() is True


def test_an_explicit_rocm_pin_answers_without_a_hardware_probe(monkeypatch):
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        rocm_gpu = False,
        gfx = (),
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm6.4"},
    )
    assert _needs_pass() is True


def test_a_real_device_selection_is_not_a_hidden_host(monkeypatch):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), env = {"HIP_VISIBLE_DEVICES": "1"})
    assert _needs_pass() is True


@pytest.mark.parametrize(
    "torch",
    [
        ("2.9.0+rocm6.4", "6.4"),
        ("2.9.0+rocm6.4", ""),
        ("2.11.0+rocm7.13.0", "7.13"),
        ("2.5.0a0+git1234567", "6.2.41134"),
    ],
)
def test_a_rocm_wheel_keeps_the_fast_path(monkeypatch, torch):
    # gfx1100 is carried by every generic ROCm wheel.
    _host(monkeypatch, torch = torch, gfx = ("gfx1100",))
    assert _needs_pass() is False


@pytest.mark.parametrize("rocm_ver", [(6, 0), (6, 1), (6, 2), (6, 3)])
def test_automatic_generic_torch_uses_the_bnb_compatibility_floor(monkeypatch, rocm_ver):
    _host(monkeypatch, torch = ("2.6.0+cpu", ""), gfx = ("gfx1100",), rocm_ver = rocm_ver)
    installs = _repair_installs(monkeypatch)
    assert installs == ["https://download.pytorch.org/whl/rocm6.4"]


@pytest.mark.parametrize(
    "rocm_ver, expected",
    [
        ((6, 4), "rocm6.4"),
        ((7, 0), "rocm7.0"),
        ((7, 1), "rocm7.1"),
        ((7, 2), "rocm7.2"),
    ],
)
def test_automatic_generic_torch_keeps_newer_published_families(monkeypatch, rocm_ver, expected):
    _host(monkeypatch, torch = ("2.6.0+cpu", ""), gfx = ("gfx1100",), rocm_ver = rocm_ver)
    installs = _repair_installs(monkeypatch)
    assert installs == [f"https://download.pytorch.org/whl/{expected}"]


@pytest.mark.parametrize("rocm_ver", [(6, 0), (6, 1), (6, 2), (6, 3)])
def test_stale_automatic_generic_rocm_torch_escapes_the_update_fast_path(monkeypatch, rocm_ver):
    _host(
        monkeypatch,
        torch = (f"2.6.0+rocm{rocm_ver[0]}.{rocm_ver[1]}", f"{rocm_ver[0]}.{rocm_ver[1]}"),
        gfx = ("gfx1100",),
        rocm_ver = rocm_ver,
    )
    assert _needs_pass() is True
    installs = _repair_installs(monkeypatch)
    assert installs == ["https://download.pytorch.org/whl/rocm6.4"]


@pytest.mark.parametrize(
    "rocm_ver, installed_tag",
    [((6, 4), "6.3"), ((7, 0), "6.1")],
)
def test_old_generic_tag_is_repaired_even_when_host_selects_newer_rocm(
    monkeypatch, rocm_ver, installed_tag
):
    _host(
        monkeypatch,
        torch = (f"2.6.0+rocm{installed_tag}", installed_tag),
        gfx = ("gfx1100",),
        rocm_ver = rocm_ver,
    )
    assert _needs_pass() is True


@pytest.mark.parametrize(
    "rocm_ver, installed",
    [
        ((6, 4), "2.6.0+rocm6.4"),
        ((7, 0), "2.9.0+rocm7.0"),
        ((7, 1), "2.10.0+rocm7.1"),
        ((7, 2), "2.11.0+rocm7.2"),
    ],
)
def test_compatible_automatic_generic_rocm_torch_keeps_the_fast_path(
    monkeypatch, rocm_ver, installed
):
    _host(
        monkeypatch,
        torch = (installed, installed.split("+rocm", 1)[-1]),
        gfx = ("gfx1100",),
        rocm_ver = rocm_ver,
    )
    assert _needs_pass() is False
    installs = _repair_installs(monkeypatch)
    assert installs == []


@pytest.mark.parametrize(
    "env",
    [
        {"UNSLOTH_TORCH_INDEX_FAMILY": "rocm6.1"},
        {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm6.1"},
    ],
)
def test_explicit_rocm6_1_pins_remain_authoritative(monkeypatch, env):
    _host(
        monkeypatch,
        torch = ("2.6.0+cpu", ""),
        gfx = ("gfx1100",),
        rocm_ver = (6, 1),
        env = env,
    )
    installs = _repair_installs(monkeypatch)
    assert installs == ["https://download.pytorch.org/whl/rocm6.1"]


@pytest.mark.parametrize(
    "env",
    [
        {"UNSLOTH_TORCH_INDEX_FAMILY": "rocm6.1"},
        {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm6.1"},
    ],
)
def test_explicit_rocm6_1_build_is_not_marked_stale(monkeypatch, env):
    _host(
        monkeypatch,
        torch = ("2.6.0+rocm6.1", "6.1"),
        gfx = ("gfx1100",),
        rocm_ver = (6, 1),
        env = env,
    )
    assert _needs_pass() is False


def test_gfx906_legacy_torch_routing_is_not_floored_to_generic_bnb_rocm6_4(monkeypatch):
    _host(monkeypatch, torch = ("2.6.0+cpu", ""), gfx = ("gfx906",), rocm_ver = (6, 4))
    installs = _repair_installs(monkeypatch)
    assert installs == ["https://download.pytorch.org/whl/rocm6.3"]


@pytest.mark.parametrize("gfx", ["gfx1150", "gfx1151"])
def test_a_strix_host_on_a_wheel_without_its_kernels_forces_the_pass(monkeypatch, gfx):
    """rocm6.4 lacks gfx1150/gfx1151 kernels; AMD dates support to 7.1."""
    _host(monkeypatch, torch = ("2.9.0+rocm6.4", "6.4"), gfx = (gfx,))
    assert _needs_pass() is True
    _host(monkeypatch, torch = ("2.11.0+rocm7.2", "7.2"), gfx = (gfx,), rocm_ver = (7, 2))
    assert _needs_pass() is True
    _host(
        monkeypatch,
        torch = ("2.11.0+rocm7.13.0", "7.13"),
        gfx = (gfx,),
        rocm_ver = (7, 2),
        installed_family = gfx,
    )
    assert _needs_pass() is False


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"ran": False}, id = "probe-did-not-run"),
        pytest.param({"importable": False}, id = "torch-does-not-import"),
        pytest.param({"torch": (None, "")}, id = "no-version-reported"),
        pytest.param({"torch": ("", "")}, id = "empty-version-reported"),
    ],
)
def test_an_unreadable_torch_keeps_the_fast_path(monkeypatch, kwargs):
    _host(monkeypatch, **kwargs)
    assert _needs_pass() is False


def test_a_mixed_arch_host_keeps_the_fast_path_only_while_it_is_ambiguous(monkeypatch):
    # Ambiguous: amd-smi lists in discovery order, but a mask indexes HIP order.
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        gfx = ("gfx1151", "gfx1103"),
        probe_source = "amd-smi",
        env = {"HIP_VISIBLE_DEVICES": "1"},
    )
    assert _needs_pass() is False
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        gfx = ("gfx1151", "gfx1103"),
        env = {"ROCR_VISIBLE_DEVICES": "GPU-8d1f2e3a4b5c6d7e"},
    )
    assert _needs_pass() is False
    # KFD node order IS the order the mask indexes.
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        gfx = ("gfx1100", "gfx1103"),
        env = {"HIP_VISIBLE_DEVICES": "1"},
    )
    assert _needs_pass() is True


def test_two_cards_of_one_arch_are_not_ambiguous(monkeypatch):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), gfx = ("gfx1100", "gfx1100"))
    assert _needs_pass() is True


@pytest.mark.parametrize(
    "mask", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
)
@pytest.mark.parametrize("value", ["", "-1", " "])
def test_a_mask_that_hides_every_device_keeps_the_fast_path(monkeypatch, mask, value):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), env = {mask: value})
    assert _needs_pass() is False


@pytest.mark.parametrize(
    "env",
    [
        {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "-1"},
        {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": ""},
        {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": ""},
    ],
)
def test_stacked_masks_with_a_hidden_layer_keep_the_fast_path(monkeypatch, env):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), env = env)
    assert _needs_pass() is False


def test_stacked_masks_that_all_select_are_not_a_hidden_host(monkeypatch):
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        env = {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"},
    )
    assert _needs_pass() is True


@pytest.mark.parametrize("cuda", ["", "-1"])
def test_a_set_hip_mask_shadows_the_cuda_alias(monkeypatch, cuda):
    """CUDA_VISIBLE_DEVICES is HIP's alias, not a layer under a set HIP mask."""
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        env = {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": cuda},
    )
    assert _needs_pass() is True


def test_a_hidden_hip_mask_wins_over_a_selecting_cuda_alias(monkeypatch):
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        env = {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "0"},
    )
    assert _needs_pass() is False


def test_an_nvidia_host_keeps_the_fast_path(monkeypatch):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), nvidia = True)
    assert _needs_pass() is False


def test_an_nvidia_host_with_an_inferable_amd_arch_keeps_the_fast_path(monkeypatch):
    """_infer_linux_amd_gfx_arch never checks NVIDIA."""
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        nvidia = True,
        rocm_gpu = False,
        gfx = (),
        inferred = "gfx1151",
    )
    assert _needs_pass() is False


def test_a_host_with_no_amd_gpu_keeps_the_fast_path(monkeypatch):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), rocm_gpu = False, gfx = ())
    assert _needs_pass() is False


@pytest.mark.parametrize("backend", ["cpu", "cuda", "xpu"])
def test_a_resolved_non_rocm_backend_keeps_the_fast_path(monkeypatch, backend):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), backend = backend)
    assert _needs_pass() is False


@pytest.mark.parametrize(
    "pin",
    [
        "https://download.pytorch.org/whl/cpu",
        "https://download.pytorch.org/whl/cu128",
        "https://download.pytorch.org/whl/xpu",
        "https://mirror.internal.example/simple",
    ],
)
def test_a_non_rocm_pin_keeps_the_fast_path(monkeypatch, pin):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), env = {"UNSLOTH_TORCH_INDEX_URL": pin})
    assert _needs_pass() is False


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"no_torch": True}, id = "gguf-only-install"),
        pytest.param({"linux": False}, id = "not-linux"),
        pytest.param({"machine": "aarch64"}, id = "no-rocm-wheels-for-this-arch"),
    ],
)
def test_a_host_without_rocm_wheels_keeps_the_fast_path(monkeypatch, kwargs):
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), **kwargs)
    assert _needs_pass() is False


def _run_cli(
    *args,
    env = None,
    safe_path = False,
):
    # Pinned: a marker left in sys.prefix by xdist workers makes the child exit 1 before the gate.
    child = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/nonexistent",
        "UNSLOTH_NO_TORCH": "0",
        **(env or {}),
    }
    if safe_path:
        child["PYTHONSAFEPATH"] = "1"
    return subprocess.run(
        [sys.executable, str(_STACK_PATH), *args],
        env = child,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
        timeout = 180,
    )


def _decision(result):
    stdout = result.stdout.decode(errors = "replace")
    marked = [
        line.strip()
        for line in stdout.splitlines()
        if line.strip().startswith(stack._AMD_FASTPATH_DECISION_MARKER)
    ]
    assert len(marked) == 1, f"expected one decision line, got {marked!r} in {stdout!r}"
    line = marked[0]
    expected = "needs_pass=True" if result.returncode == 0 else "needs_pass=False"
    assert expected in line, f"decision line disagrees with exit {result.returncode}: {line}"
    return line


@pytest.mark.parametrize("env_name", ["UNSLOTH_NO_TORCH", "UNSLOTH_TORCH_BACKEND"])
@pytest.mark.parametrize("safe_path", [False, True])
def test_the_cli_reports_keep_the_fast_path_as_a_non_zero_exit(env_name, safe_path):
    env = {"UNSLOTH_NO_TORCH": "1", "UNSLOTH_TORCH_BACKEND": "cpu"}
    result = _run_cli(
        "--amd-torch-needs-dependency-pass",
        env = {env_name: env[env_name]},
        safe_path = safe_path,
    )
    stderr = result.stderr.decode(errors = "replace")
    # An import failure also exits 1, so exit 1 alone does not prove the gate ran.
    assert not stderr, stderr
    # Not an assert message, so _decision also runs when passing.
    decision = _decision(result)
    assert result.returncode == 1, decision
    expected_field = {
        "UNSLOTH_NO_TORCH": "no_torch=True",
        "UNSLOTH_TORCH_BACKEND": "backend='cpu'",
    }[env_name]
    assert expected_field in decision


@pytest.mark.parametrize(
    "version,hip,expected",
    [("2.9.0+cpu", None, 0), ("2.9.0+rocm6.4", "6.4.43483", 1)],
)
def test_the_cli_answers_end_to_end_over_a_stub_torch(tmp_path, version, hip, expected):
    """Exit 0 is the only outcome that moves setup.sh."""
    (tmp_path / "torch.py").write_text(
        "import types\n"
        f"__version__ = {version!r}\n"
        f"version = types.SimpleNamespace(hip = {hip!r}, cuda = None)\n"
    )
    result = _run_cli(
        "--amd-torch-needs-dependency-pass",
        env = {
            "UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm6.4",
            "PYTHONPATH": str(tmp_path),
        },
    )
    stderr = result.stderr.decode(errors = "replace")
    assert not stderr, stderr
    decision = _decision(result)
    assert result.returncode == expected, f"{decision}\n{stderr}"
    assert f"'{version}'" in decision, decision


@pytest.mark.parametrize(
    "argv",
    [
        ["--amd-torch-needs-dependency-pass", "--amd-torch-needs-dependency-pass"],
        ["--amd-torch-needs-dependency-passs"],
        ["--amd-torch-needs-dependency-pass", "extra"],
    ],
)
def test_a_malformed_probe_call_never_falls_through_to_the_installer(argv):
    result = _run_cli(*argv)
    assert result.returncode == 2, result.stdout.decode(errors = "replace")


def _repair_installs(monkeypatch):
    installed = []

    def _record(_label, *args, **_kw):
        if "--index-url" in args:
            installed.append(args[args.index("--index-url") + 1])

    monkeypatch.setattr(stack, "pip_install", _record)
    monkeypatch.setattr(stack, "pip_install_try", lambda *a, **k: True)
    monkeypatch.setattr(stack, "_clear_confirmed_hsa_spoof", lambda _g: None)
    monkeypatch.setattr(stack, "_bnb_rocm_prerelease_url", lambda: None)
    monkeypatch.setattr(stack, "_bitsandbytes_installed", lambda: False)
    monkeypatch.setattr(stack, "_install_bnb_windows_rocm", lambda: True)
    stack._ensure_rocm_torch()
    return installed


@pytest.mark.parametrize(
    "label,host,expected",
    [
        ("a visible GPU with a readable ROCm version", dict(rocm_ver = (6, 4), inferred = None), True),
        (
            "a Strix host below the per-arch floor",
            dict(rocm_ver = (7, 0), inferred = None, gfx = ("gfx1151",)),
            True,
        ),
        (
            "a gfx906 host on a newer ROCm",
            dict(rocm_ver = (6, 4), inferred = None, gfx = ("gfx906",)),
            True,
        ),
        (
            "UNSLOTH_ROCM_GFX_ARCH naming the arch with no runtime",
            dict(rocm_ver = None, inferred = "gfx1151", rocm_gpu = False, gfx = ()),
            True,
        ),
        (
            "an arch inferred from the CPU model with no runtime",
            dict(rocm_ver = None, inferred = "gfx1151", rocm_gpu = False, gfx = ()),
            True,
        ),
        (
            "UNSLOTH_ROCM_GFX_ARCH rescuing a visible GPU with an unreadable ROCm",
            dict(rocm_ver = None, inferred = "gfx1151", gfx = ("gfx1151",)),
            True,
        ),
        (
            "a non-Strix GPU on a ROCm with a published wheel family",
            dict(rocm_ver = (6, 4), inferred = None, gfx = ("gfx1030",)),
            True,
        ),
        (
            "a visible Strix GPU whose ROCm version cannot be read",
            dict(rocm_ver = None, inferred = None),
            True,
        ),
        (
            "a visible GPU whose ROCm version cannot be read",
            dict(rocm_ver = None, inferred = None, gfx = ("gfx1100",)),
            False,
        ),
        (
            "a ROCm older than any published wheel family",
            dict(rocm_ver = (5, 0), inferred = None, gfx = ("gfx1030",)),
            False,
        ),
        (
            "an inferred arch AMD publishes no per-arch index for",
            dict(rocm_ver = None, inferred = "gfx900", rocm_gpu = False, gfx = ()),
            False,
        ),
    ],
)
def test_the_preflight_and_the_repair_agree(monkeypatch, label, host, expected):
    env = {"UNSLOTH_ROCM_GFX_ARCH": host["inferred"]} if "GFX_ARCH" in label else None
    _host(monkeypatch, torch = ("2.9.0+cpu", ""), env = env, **host)
    preflight = stack._amd_torch_needs_dependency_pass()
    assert preflight is expected, label

    _host(monkeypatch, torch = ("2.9.0+cpu", ""), env = env, **host)
    installs = _repair_installs(monkeypatch)
    if preflight:
        assert installs, f"{label}: preflight forced a pass the repair declined"
    else:
        assert not installs, f"{label}: the repair acts but the preflight kept the fast path"


def _rocm_torch(
    monkeypatch,
    *,
    family,
    owns_sdk = None,
    **kw,
):
    _host(monkeypatch, torch = ("2.11.0+rocm7.13.0", "7.13"), **kw)
    _owns = family is not None if owns_sdk is None else owns_sdk
    monkeypatch.setattr(stack, "_torch_requires_rocm_sdk", lambda: _owns)
    monkeypatch.setattr(stack, "_installed_rocm_wheel_family", lambda: family)


def test_a_generic_wheel_without_kernels_for_this_gpu_forces_the_pass(monkeypatch):
    _rocm_torch(monkeypatch, family = None, gfx = ("gfx1103",))
    assert _needs_pass() is True


def test_a_per_arch_wheel_built_for_another_gpu_forces_the_pass(monkeypatch):
    _rocm_torch(monkeypatch, family = "gfx110x-all", gfx = ("gfx1200",))
    assert _needs_pass() is True


def test_that_repair_is_reachable_with_no_readable_rocm_version(monkeypatch):
    _rocm_torch(monkeypatch, family = "gfx110x-all", gfx = ("gfx1200",), rocm_ver = None)
    assert _needs_pass() is True


@pytest.mark.parametrize(
    "family, gfx",
    [
        ("gfx1152", ("gfx1152",)),
        ("gfx110x-all", ("gfx1103",)),
        (None, ("gfx1100",)),
    ],
)
def test_a_healthy_rocm_install_still_keeps_the_fast_path(monkeypatch, family, gfx):
    _rocm_torch(monkeypatch, family = family, gfx = gfx)
    assert _needs_pass() is False


def test_an_unknowable_family_keeps_the_fast_path(monkeypatch):
    """Forcing the pass on an unread family would reinstall multiple GB on every update."""
    _rocm_torch(monkeypatch, family = None, owns_sdk = True, gfx = ("gfx1152",))
    assert _needs_pass() is False


def test_a_matching_family_below_its_torch_floor_forces_the_pass(monkeypatch):
    _rocm_torch(monkeypatch, family = "gfx1152", gfx = ("gfx1152",))
    monkeypatch.setattr(
        stack, "_probe_torch_runtime", lambda: (True, True, "2.10.0+rocm7.13.0", "7.13", "")
    )
    assert _needs_pass() is True


def test_a_leaf_with_no_torch_floor_keeps_the_fast_path_below_211(monkeypatch):
    _rocm_torch(monkeypatch, family = "gfx90a", gfx = ("gfx90a",))
    monkeypatch.setattr(
        stack, "_probe_torch_runtime", lambda: (True, True, "2.10.0+rocm7.13.0", "7.13", "")
    )
    assert _needs_pass() is False


def test_a_named_arch_resolves_a_host_no_ordinal_can(monkeypatch):
    _host(
        monkeypatch,
        torch = ("2.9.0+cpu", ""),
        gfx = ("gfx1151", "gfx1103"),
        probe_source = "amd-smi",
        env = {"HIP_VISIBLE_DEVICES": "1", "UNSLOTH_ROCM_GFX_ARCH": "gfx1103"},
    )
    assert _needs_pass() is True


def test_a_rocm_pin_is_not_asked_a_hardware_question(monkeypatch):
    _rocm_torch(
        monkeypatch,
        family = "gfx110x-all",
        gfx = ("gfx1151",),
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm7.13"},
    )
    assert _needs_pass() is False
    _rocm_torch(
        monkeypatch,
        family = "gfx110x-all",
        gfx = ("gfx1151",),
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm6.4"},
    )
    assert _needs_pass() is True
    _rocm_torch(monkeypatch, family = "gfx110x-all", gfx = ("gfx1151",))
    assert _needs_pass() is True


def test_a_stale_family_no_index_can_repair_keeps_the_fast_path(monkeypatch):
    _rocm_torch(monkeypatch, family = "gfx110x-all", gfx = ("gfx1010",))
    assert _needs_pass() is False
    # Datacentre parts have no leaf but are served by the generic index.
    for _gfx in ("gfx942", "gfx950"):
        _rocm_torch(monkeypatch, family = "gfx110x-all", gfx = (_gfx,))
        assert _needs_pass() is True, _gfx


def test_a_mixed_host_gfx906_keeps_the_fast_path(monkeypatch):
    """gfx906's rocm6.3 route opens only when it is the sole detected arch."""
    _rocm_torch(
        monkeypatch,
        family = "gfx110x-all",
        gfx = ("gfx1100", "gfx906"),
        env = {"HIP_VISIBLE_DEVICES": "1"},
    )
    assert _needs_pass() is False
    _rocm_torch(monkeypatch, family = "gfx110x-all", gfx = ("gfx906",))
    assert _needs_pass() is True


def test_a_confirmed_spoof_forces_the_pass_even_on_a_matching_family(monkeypatch):
    _rocm_torch(
        monkeypatch,
        family = "gfx1152",
        gfx = (),
        rocm_ver = None,
        env = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
    )
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: ["gfx1152"], raising = False)
    assert _needs_pass() is True


def test_a_sole_gfx906_above_its_legacy_tag_forces_the_pass(monkeypatch):
    _rocm_torch(monkeypatch, family = None, gfx = ("gfx906",), rocm_ver = (6, 4))
    assert _needs_pass() is True
    _host(monkeypatch, torch = ("2.9.0+rocm6.3", "6.3"), gfx = ("gfx906",), rocm_ver = (6, 4))
    assert _needs_pass() is False


def test_a_repin_to_another_per_arch_leaf_forces_the_pass(monkeypatch):
    """Both leaves share a torch version tag, so version comparison sees no change."""
    _rocm_torch(
        monkeypatch,
        family = "gfx110x-all",
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://repo.amd.com/rocm/whl/gfx120X-all/"},
    )
    assert _needs_pass() is True


def test_a_pin_naming_the_installed_leaf_keeps_the_fast_path(monkeypatch):
    _rocm_torch(
        monkeypatch,
        family = "gfx120x-all",
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://repo.amd.com/rocm/whl/gfx120X-all/"},
    )
    assert _needs_pass() is False


def test_a_pin_at_a_non_floor_leaf_already_satisfied_keeps_the_fast_path(monkeypatch):
    _rocm_torch(
        monkeypatch,
        family = "gfx110x-all",
        env = {"UNSLOTH_TORCH_INDEX_URL": "https://repo.amd.com/rocm/whl/gfx110X-all/"},
    )
    assert _needs_pass() is False
