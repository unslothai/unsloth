# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "studio_install_python_stack_xpu_auto", ROOT / "studio" / "install_python_stack.py"
)
stack = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = stack
_SPEC.loader.exec_module(stack)


def _pci(monkeypatch, tmp_path, *devices):
    root = tmp_path / "pci"
    root.mkdir(exist_ok = True)
    for old in root.iterdir():
        for f in old.iterdir():
            f.unlink()
        old.rmdir()
    for i, (vendor, device, cls) in enumerate(devices):
        d = root / f"0000_{i:02x}_00.0"  # ":" is not legal in Windows paths
        d.mkdir()
        (d / "vendor").write_text(vendor + "\n")
        (d / "device").write_text(device + "\n")
        (d / "class").write_text(cls + "\n")
    monkeypatch.setattr(stack, "_PCI_DEVICES_ROOT", str(root), raising = False)


@pytest.fixture(autouse = True)
def _linux(monkeypatch, tmp_path):
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    for var in ("UNSLOTH_TORCH_INDEX_URL", "UNSLOTH_TORCH_INDEX_FAMILY"):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: False)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: False)
    monkeypatch.setattr(stack, "_is_wsl", lambda: False)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    for var in (
        "UV_OFFLINE",
        "ZE_AFFINITY_MASK",
        "ONEAPI_DEVICE_SELECTOR",
        "SYCL_DEVICE_FILTER",
        "SYCL_DEVICE_ALLOWLIST",
        "UNSLOTH_DISABLE_XPU_AUTO",
        "UNSLOTH_ROCM_GFX_ARCH",
    ):
        monkeypatch.delenv(var, raising = False)
    # install.sh exports this beside the backend it resolved.
    monkeypatch.setenv("UNSLOTH_TORCH_BACKEND_SOURCE", "resolved")
    _pci(monkeypatch, tmp_path, ("0x8086", "0x56a0", "0x030000"))
    stack._invalidate_torch_runtime_probe()
    yield
    stack._invalidate_torch_runtime_probe()


def _run(
    backend,
    recorded,
    version = "2.11.0+cpu",
    probe_only = False,
):
    with (
        patch.object(stack, "_TORCH_BACKEND", backend),
        patch.object(stack, "_RECORDED_TORCH_TAG", recorded),
        patch.object(stack, "_probe_torch_runtime", return_value = (True, True, version, None, None)),
        patch.object(stack, "pip_install") as pip,
    ):
        pip.result = (
            stack._ensure_xpu_torch(probe_only = probe_only)
            if probe_only
            else stack._ensure_xpu_torch()
        )
    return pip


@pytest.mark.parametrize(
    ("backend", "recorded"),
    [("xpu", None), ("", "xpu")],
    ids = ["install.sh route", "standalone update, recorded xpu"],
)
def test_the_auto_route_repairs_a_cpu_wheel_from_the_xpu_index(backend, recorded):
    pip = _run(backend, recorded)
    assert pip.called
    assert pip.call_args.args[-2:] == ("--index-url", "https://download.pytorch.org/whl/xpu")


@pytest.mark.parametrize(
    ("backend", "recorded"),
    [("cpu", None), ("cpu", "cpu"), ("cpu", "xpu"), ("cuda", None), ("rocm", "xpu"), ("", "cu128")],
)
def test_no_xpu_signal_or_another_stated_backend_leaves_torch_alone(backend, recorded):
    assert not _run(backend, recorded).called


def test_another_family_pin_wins_over_a_recorded_xpu(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "cpu")
    assert not _run("", "xpu").called


def test_a_supported_xpu_wheel_is_left_alone():
    assert not _run("xpu", None, version = "2.9.1+xpu").called


def test_install_sh_exports_the_xpu_backend():
    source = (ROOT / "install.sh").read_text(encoding = "utf-8")
    assert re.search(r'^\s*xpu\)\s*export UNSLOTH_TORCH_BACKEND="xpu"', source, re.M)


@pytest.mark.parametrize("vendor", ["_has_usable_nvidia_gpu", "_has_rocm_gpu"])
def test_a_recorded_xpu_flavor_yields_to_a_gpu_added_since(monkeypatch, vendor):
    monkeypatch.setattr(stack, vendor, lambda: True)
    assert not _run("", "xpu").called


def test_install_sh_route_still_acts_beside_another_vendor_probe(monkeypatch):
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    assert _run("xpu", None).called


@pytest.mark.parametrize(("backend", "recorded"), [("xpu", None), ("", "xpu")])
def test_an_unexpressible_repair_is_reported(monkeypatch, backend, recorded):
    monkeypatch.setattr(stack, "_pytorch_whl_leaf_url", lambda leaf: None)
    pip = _run(backend, recorded)
    assert pip.result is False and not pip.called
    assert _run(backend, recorded, version = "2.9.1+xpu").result is None


@pytest.mark.parametrize(
    ("backend", "recorded", "version", "needs"),
    [
        ("", "xpu", "2.11.0+cpu", True),
        ("", "xpu", "2.9.1+xpu", False),
        ("", "cpu", "2.11.0+cpu", True),
        ("", None, "2.11.0+cpu", True),
        ("", "cpu", "2.10.0+xpu", False),
    ],
)
def test_the_fast_path_probe_matches_the_repair(backend, recorded, version, needs):
    pip = _run(backend, recorded, version = version, probe_only = True)
    assert bool(pip.result) is needs and not pip.called


def test_setup_sh_forces_the_pass_on_a_stale_xpu_wheel():
    setup = (ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
    stack_src = (ROOT / "studio" / "install_python_stack.py").read_text(encoding = "utf-8")
    assert setup.count("--xpu-torch-needs-dependency-pass") == 2
    assert 'sys.argv[1:] == ["--xpu-torch-needs-dependency-pass"]' in stack_src


@pytest.mark.parametrize("backend, recorded", [("xpu", None), ("", "xpu")])
@pytest.mark.parametrize(
    "case",
    [
        "intel gone",
        "non-Arc iGPU only",
        "Cedar Trail 0x0be0",
        "Cedar Trail 0x0be5",
        "AMD beside Arc",
        "mask set",
        "oneAPI selector",
        "SYCL filter",
        "SYCL allowlist",
        "opt-out",
    ],
)
def test_the_unpinned_route_is_revalidated(monkeypatch, tmp_path, backend, recorded, case):
    if case == "intel gone":
        _pci(monkeypatch, tmp_path)
    elif case == "non-Arc iGPU only":
        _pci(monkeypatch, tmp_path, ("0x8086", "0x46a6", "0x030000"))
    elif case.startswith("Cedar Trail"):
        _pci(monkeypatch, tmp_path, ("0x8086", case.split()[-1], "0x030000"))
    elif case == "oneAPI selector":
        monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    elif case == "SYCL filter":
        monkeypatch.setenv("SYCL_DEVICE_FILTER", "level_zero:gpu:0")
    elif case == "SYCL allowlist":
        monkeypatch.setenv("SYCL_DEVICE_ALLOWLIST", "DeviceType:cpu")
    elif case == "AMD beside Arc":
        _pci(
            monkeypatch,
            tmp_path,
            ("0x8086", "0x56a0", "0x030000"),
            ("0x1002", "0x744c", "0x030000"),
        )
    elif case == "mask set":
        monkeypatch.setenv("ZE_AFFINITY_MASK", "0")
    else:
        monkeypatch.setenv("UNSLOTH_DISABLE_XPU_AUTO", "1")
    assert not _run(backend, recorded).called


def test_a_stated_xpu_backend_is_not_revalidated(monkeypatch, tmp_path):
    # The user asked for XPU, so a hidden Arc does not undo it.
    _pci(monkeypatch, tmp_path)
    monkeypatch.delenv("UNSLOTH_TORCH_BACKEND_SOURCE")
    assert _run("xpu", None).called
    assert not _run("", "xpu").called


def test_an_explicit_pin_stays_authoritative(monkeypatch, tmp_path):
    _pci(monkeypatch, tmp_path)
    monkeypatch.setenv("ZE_AFFINITY_MASK", "0")
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "xpu")
    assert _run("", None).called


# An older installer put CPU torch on an Intel GPU that install.sh now gives XPU torch (#28205).


def _update(
    recorded = "cpu",
    pinned = False,
    backend = "",
    version = "2.11.0+cpu",
    after = "2.10.0+xpu",
    cuda = None,
):
    """One `unsloth studio update` pass; returns what it installs and records."""
    resident = [version]

    def install(label, *args, **_kwargs):
        installs.append((label, args))
        resident[0] = after

    installs = []
    with (
        patch.object(stack, "_TORCH_BACKEND", backend),
        patch.object(stack, "_RECORDED_TORCH_TAG", recorded),
        patch.object(stack, "_RECORDED_TORCH_TAG_PINNED", pinned),
        patch.object(stack, "_probe_torch_runtime", lambda: (True, True, resident[0], None, cuda)),
        patch.object(stack, "_installed_torch_version_label", lambda: resident[0]),
        patch.object(stack, "pip_install", install),
    ):
        needs = stack._xpu_torch_needs_dependency_pass()
        results = []
        for _ in range(2):  # the pass checks torch early and again at the end
            results.append(stack._ensure_xpu_torch())
            results.append(stack._ensure_cpu_torch())
        tag = stack._recordable_torch_flavor_tag(stack._expected_torch_flavor_tag())
        record = (tag, bool(tag) and stack._expected_torch_flavor_was_pinned(tag))
        again = stack._xpu_torch_needs_dependency_pass()
    return {
        "needs": needs,
        "installs": installs,
        "record": record,
        "again": again,
        "results": results,
    }


@pytest.mark.parametrize("recorded", ["cpu", None])
@pytest.mark.parametrize("device", ["0x7d55", "0x56a0", "0xe20b"])
def test_an_update_moves_an_older_cpu_install_once(monkeypatch, tmp_path, capsys, recorded, device):
    _pci(monkeypatch, tmp_path, ("0x8086", device, "0x030000"))
    got = _update(recorded)
    assert got["needs"] is True and got["again"] is False
    ((_label, args),) = got["installs"]
    assert args[-2:] == ("--index-url", "https://download.pytorch.org/whl/xpu")
    assert set(stack._XPU_TORCH_PKG_SPEC) <= set(args)
    assert got["record"] == ("xpu", False)
    (line,) = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert "2.4 GB" in line and "UNSLOTH_DISABLE_XPU_AUTO=1" in line


@pytest.mark.parametrize(
    "case",
    [
        "opt-out",
        "pinned family cpu",
        "stated cpu backend",
        "recorded pinned cpu",
        "NVIDIA beside Arc",
        "AMD beside Arc",
        "AMD without a PCI record",
        "non-listed iGPU",
        "ONEAPI_DEVICE_SELECTOR",
        "ZE_AFFINITY_MASK",
        "SYCL_DEVICE_FILTER",
        "SYCL_DEVICE_ALLOWLIST",
        "WSL",
        "aarch64",
        "no torch",
        "macOS",
        "Windows",
        "private CUDA build",
        "recorded CUDA",
    ],
)
def test_an_update_keeps_torch_where_xpu_was_not_the_automatic_choice(monkeypatch, tmp_path, case):
    arc = ("0x8086", "0x7d55", "0x030000")
    kwargs = {}
    if case == "opt-out":
        monkeypatch.setenv("UNSLOTH_DISABLE_XPU_AUTO", "1")
    elif case == "pinned family cpu":
        monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "cpu")
        kwargs["backend"] = "cpu"
    elif case == "stated cpu backend":
        monkeypatch.delenv("UNSLOTH_TORCH_BACKEND_SOURCE")
        kwargs["backend"] = "cpu"
    elif case == "recorded pinned cpu":
        kwargs["pinned"] = True
    elif case == "NVIDIA beside Arc":
        monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    elif case == "AMD beside Arc":
        _pci(monkeypatch, tmp_path, arc, ("0x1002", "0x744c", "0x030000"))
    elif case == "AMD without a PCI record":
        monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    elif case == "non-listed iGPU":
        _pci(monkeypatch, tmp_path, ("0x8086", "0x46a6", "0x030000"))
    elif case == "WSL":
        monkeypatch.setattr(stack, "_is_wsl", lambda: True)
    elif case == "aarch64":
        monkeypatch.setattr(stack.platform, "machine", lambda: "aarch64")
    elif case == "no torch":
        monkeypatch.setattr(stack, "NO_TORCH", True)
    elif case == "macOS":
        monkeypatch.setattr(stack, "IS_MACOS", True)
    elif case == "Windows":
        monkeypatch.setattr(stack, "IS_WINDOWS", True)
    elif case == "private CUDA build":
        kwargs.update(version = "2.11.0", cuda = "12.8")
    elif case == "recorded CUDA":
        kwargs["recorded"] = "cu128"
    else:
        monkeypatch.setenv(case, "0")
    got = _update(**kwargs)
    assert got["installs"] == [] and got["needs"] is False


def test_the_opt_out_is_remembered(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DISABLE_XPU_AUTO", "1")
    tag, pinned = _update()["record"]
    assert (tag, pinned) == ("cpu", True)
    monkeypatch.delenv("UNSLOTH_DISABLE_XPU_AUTO")
    assert _update(tag, pinned)["installs"] == []


def test_an_offline_pass_leaves_the_cpu_build(monkeypatch, capsys):
    monkeypatch.setenv("UV_OFFLINE", "1")
    got = _update()
    # setup.sh reads the probe and says that the switch waits for the next online update.
    assert got["installs"] == [] and got["needs"] is True and got["record"] == ("cpu", False)
    assert "next online update" in capsys.readouterr().out


def test_a_mirror_that_cannot_name_the_xpu_index_is_reported(monkeypatch):
    monkeypatch.setattr(stack, "_pytorch_whl_leaf_url", lambda leaf: None)
    got = _update()
    assert got["installs"] == [] and got["results"][0] is False


def test_a_pass_killed_after_the_switch_records_xpu():
    got = _update("cpu", version = "2.10.0+xpu")
    assert got["installs"] == [] and got["record"] == ("xpu", False)


@pytest.mark.parametrize("pinned", [True, False])
def test_the_rerun_of_a_replaced_installer_keeps_a_cpu_choice(monkeypatch, tmp_path, pinned):
    # The first half parks the manifest, so the second half finds only the parked copy.
    manifest = stack.install_manifest
    parked = {"expected_torch_tag": "cpu", "expected_torch_tag_pinned": pinned}
    monkeypatch.setattr(manifest, "read_manifest", lambda root = None: None)
    monkeypatch.setattr(manifest, "read_previous_manifest", lambda root = None: parked)
    monkeypatch.setattr(sys, "platform", "linux")
    spec = importlib.util.spec_from_file_location("studio_stack_rerun", _SPEC.origin)
    rerun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rerun)
    assert rerun._RECORDED_TORCH_TAG_PINNED is pinned
    assert rerun._RECORDED_TORCH_TAG == ("cpu" if pinned else None)


def test_setup_sh_gives_every_xpu_torch_an_xpu_bitsandbytes_after_the_pass():
    setup = (ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
    spec = re.search(r'^_BNB_XPU_SPEC="([^"]+)"', (ROOT / "install.sh").read_text("utf-8"), re.M)[1]
    step = setup.index(f'"install bitsandbytes (xpu)" fast_install --no-deps "{spec}"')
    assert setup.index("--xpu-torch-needs-dependency-pass") < step
    assert setup.index("\n    install_python_stack\n") < step


def test_the_allowlist_matches_hardware_py():
    import ast

    def tables(path):
        out = {}
        for node in ast.parse(path.read_text(encoding = "utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ("_INTEL_XPU_PCI_ID_RANGES", "_INTEL_XPU_PCI_IDS"):
                    value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
                    out[name] = set(ast.literal_eval(value))
        return out

    hardware = tables(ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py")
    assert tables(ROOT / "studio" / "install_python_stack.py") == hardware
    assert len(hardware) == 2


@pytest.mark.parametrize("device", ["0x0bd0", "0x0bd5", "0x0b69", "0x0b6e", "0xb084", "0xb087"])
def test_pvc_and_ptl_arc_pro_ids_route(monkeypatch, tmp_path, device):
    _pci(monkeypatch, tmp_path, ("0x8086", device, "0x030000"))
    assert stack._intel_xpu_auto_route_holds()


@pytest.mark.parametrize("mask", ["", "default"])
def test_an_unset_equivalent_mask_keeps_the_route(monkeypatch, tmp_path, mask):
    # Level Zero reads these as no mask, so every Intel GPU stays visible.
    _pci(monkeypatch, tmp_path, ("0x8086", "0x56a0", "0x030000"))
    monkeypatch.setenv("ZE_AFFINITY_MASK", mask)
    assert stack._intel_xpu_auto_route_holds()


def test_an_explicit_pin_wins_over_a_sycl_selector(monkeypatch, tmp_path):
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "xpu")
    assert _run("", None).called
