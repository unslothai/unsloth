# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Video support follows torch devices (CUDA, XPU, Metal), not MLX; hardware probes are mocked."""

import ast
import sys
import types
from pathlib import Path

import pytest

import utils.hardware.hardware as hw

_BACKEND = Path(__file__).resolve().parent.parent


def _src(rel):
    return (_BACKEND / rel).read_text(encoding = "utf-8")


def _func_src(rel, name):
    src = _src(rel)
    node = next(
        n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.get_source_segment(src, node)


def _patch(
    monkeypatch,
    *,
    torch: bool,
    device,
    apple: bool,
    chat_only_reason = "no_gpu",
    system = None,
    mps = None,
    torch_import_error = None,
    rosetta = False,
    installed_without_torch = False,
    cpu_training_reason = None,
):
    monkeypatch.setattr(hw, "_has_torch", lambda: torch)
    monkeypatch.setattr(hw, "_installed_without_torch", lambda: installed_without_torch)
    monkeypatch.setattr(hw, "_CPU_TRAINING_REASON", cpu_training_reason)
    monkeypatch.setattr(hw, "_running_under_rosetta", lambda: rosetta)
    monkeypatch.setattr(hw, "get_device", lambda: device)
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: apple)
    monkeypatch.setattr(hw, "CHAT_ONLY_REASON", chat_only_reason)
    # Pinned so a real broken-torch host cannot leak in; the Apple branch reads it.
    monkeypatch.setattr(hw, "TORCH_IMPORT_ERROR", torch_import_error)
    monkeypatch.setattr(hw, "_torch_mps_available", lambda: torch if mps is None else mps)
    # video_capability() reads platform.system() directly, so pin the OS too.
    monkeypatch.setattr(hw.platform, "system", lambda: system or ("Darwin" if apple else "Linux"))
    # Developer mode's CPU opt-in reads the env and the settings store; pinned off so neither an
    # ambient UNSLOTH_VIDEO_ALLOW_CPU nor a real Studio home changes the matrix below.
    monkeypatch.setattr(hw, "_video_cpu_opt_in", lambda: False)


def test_cuda_supports_video(monkeypatch):
    _patch(monkeypatch, torch = True, device = hw.DeviceType.CUDA, apple = False)
    cap = hw.video_capability()
    assert cap["video_supported"] is True
    assert cap["video_unsupported_reason"] is None
    assert cap["video_unsupported_message"] is None


def test_xpu_supports_video(monkeypatch):
    _patch(monkeypatch, torch = True, device = hw.DeviceType.XPU, apple = False)
    assert hw.video_capability()["video_supported"] is True


def test_apple_silicon_with_mps_supports_video(monkeypatch):
    """Apple Silicon runs the same device-neutral diffusers pipelines on Metal. The host may
    report MLX or plain CPU depending on what else is installed; neither changes the answer."""
    for device in (hw.DeviceType.MLX, hw.DeviceType.CPU):
        _patch(monkeypatch, torch = True, device = device, apple = True)
        cap = hw.video_capability()
        assert cap["video_supported"] is True
        assert cap["video_unsupported_reason"] is None
        assert cap["video_unsupported_message"] is None


def test_apple_silicon_without_torch_reports_pytorch_missing(monkeypatch):
    _patch(monkeypatch, torch = False, device = hw.DeviceType.MLX, apple = True)
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "pytorch_not_installed"


@pytest.mark.parametrize(
    "device, chat_only_reason",
    [
        (hw.DeviceType.MLX, None),
        (hw.DeviceType.CPU, "mlx_unavailable"),
    ],
)
def test_apple_silicon_with_broken_torch_is_not_told_to_install_it(
    monkeypatch, device, chat_only_reason
):
    # A wheel with broken native libs makes _has_torch() False, same as absent.
    _patch(
        monkeypatch,
        torch = False,
        device = device,
        apple = True,
        chat_only_reason = chat_only_reason,
        torch_import_error = "OSError('broken native library')",
    )
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "detection_failed"
    assert "fails to import" in cap["video_unsupported_message"]
    assert "not installed" not in cap["video_unsupported_message"]


def test_apple_silicon_without_a_metal_device_is_not_supported(monkeypatch):
    # Apple Silicon does not imply MPS; a torch built without it cannot run the pipelines.
    _patch(monkeypatch, torch = True, device = hw.DeviceType.MLX, apple = True, mps = False)
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "mps_unavailable"


def test_mlx_device_is_apple_even_without_the_apple_probe(monkeypatch):
    _patch(monkeypatch, torch = True, device = hw.DeviceType.MLX, apple = False)
    assert hw.video_capability()["video_supported"] is True


def test_no_torch_non_apple_reports_pytorch_missing(monkeypatch):
    _patch(monkeypatch, torch = False, device = hw.DeviceType.CPU, apple = False)
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "pytorch_not_installed"
    assert "PyTorch is not installed" in cap["video_unsupported_message"]


def test_cpu_with_torch_reports_no_accelerator(monkeypatch):
    _patch(monkeypatch, torch = True, device = hw.DeviceType.CPU, apple = False)
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "no_accelerator"
    assert "PyTorch is not installed" not in cap["video_unsupported_message"]


def test_a_failed_detection_is_reported_as_such(monkeypatch):
    """Same rule as export: a broken probe leaves the host looking CPU-only, so reporting
    no_accelerator would point the remediation at hardware that may be fine."""
    _patch(
        monkeypatch,
        torch = True,
        device = hw.DeviceType.CPU,
        apple = False,
        chat_only_reason = "detection_failed",
    )
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "detection_failed"
    assert "detection failed" in cap["video_unsupported_message"].lower()


def test_main_endpoints_expose_video_capability():
    m = _src("main.py")
    assert m.count("**video_capability()") >= 2
    assert '"/api/system/hardware"' in m and '"/api/system"' in m


def _fake_torch(monkeypatch, backends):
    torch = types.ModuleType("torch")
    torch.backends = backends
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(hw, "_has_torch", lambda: True)


def test_mps_probe_reads_availability_not_whether_torch_was_built_with_it(monkeypatch):
    class _Mps:
        def __init__(self, available):
            self._available = available

        def is_available(self):
            return self._available

        def is_built(self):
            return True

    # is_built() is true even when no device is reachable, so it must not be the predicate.
    _fake_torch(monkeypatch, types.SimpleNamespace(mps = _Mps(available = False)))
    assert hw._torch_mps_available() is False
    _fake_torch(monkeypatch, types.SimpleNamespace(mps = _Mps(available = True)))
    assert hw._torch_mps_available() is True


def test_mps_probe_treats_a_torch_without_the_backend_as_no_metal(monkeypatch):
    _fake_torch(monkeypatch, types.SimpleNamespace())
    assert hw._torch_mps_available() is False


def test_mps_probe_reports_no_metal_rather_than_raising(monkeypatch):
    class _Boom:
        def is_available(self):
            raise RuntimeError("Metal probe blew up")

    _fake_torch(monkeypatch, types.SimpleNamespace(mps = _Boom()))
    assert hw._torch_mps_available() is False


def test_mps_probe_reports_no_metal_when_torch_is_absent(monkeypatch):
    monkeypatch.setattr(hw, "_has_torch", lambda: False)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert hw._torch_mps_available() is False


def test_hardware_package_reexports_video_capability():
    init = _src("utils/hardware/__init__.py")
    assert "def video_capability()" in init
    assert '"video_capability"' in init


def test_video_capability_separates_apple_silicon_from_intel_macs():
    cap = _func_src("utils/hardware/hardware.py", "_video_capability_verdict")
    assert "DeviceType.CUDA, DeviceType.XPU" in cap
    assert "_has_torch()" in cap
    # Strip comments so a word surviving in a comment cannot satisfy the assertion.
    code = "\n".join(
        line.split("#", 1)[0] for line in cap.splitlines() if not line.strip().startswith("#")
    )
    assert "_torch_mps_available()" in code, (
        "Apple Silicon must be admitted on a measured Metal device, not on the platform alone, "
        "or a torch without MPS is promised video it cannot run"
    )
    assert 'platform.system() == "Darwin"' in code, (
        "the remaining macOS branch must key on Darwin, or an Intel Mac falls through to be "
        "told to install PyTorch or buy a GPU for something it cannot do either way"
    )
    assert "DeviceType.MLX" in code


def test_frontend_reads_the_new_fields():
    hook = (_BACKEND.parent / "frontend" / "src" / "hooks" / "use-hardware-info.ts").read_text(
        encoding = "utf-8"
    )
    for field in (
        "video_supported",
        "video_unsupported_reason",
        "video_unsupported_message",
        "video_native_only",
    ):
        assert field in hook, f"{field} is not consumed by use-hardware-info.ts"


def test_intel_mac_is_macos_unsupported_not_a_missing_gpu(monkeypatch):
    for torch_present in (True, False):
        _patch(
            monkeypatch,
            torch = torch_present,
            device = hw.DeviceType.CPU,
            apple = False,
            system = "Darwin",
            mps = False,
        )
        cap = hw.video_capability()
        assert cap["video_supported"] is False
        assert cap["video_unsupported_reason"] == "macos_unsupported", (
            f"Intel Mac with torch={torch_present} reported " f"{cap['video_unsupported_reason']!r}"
        )
        assert "Apple Silicon" in cap["video_unsupported_message"]
        assert "GPU" not in cap["video_unsupported_message"]


def test_rosetta_is_told_to_reinstall_native_not_that_it_is_an_intel_mac(monkeypatch):
    _patch(
        monkeypatch,
        torch = True,
        device = hw.DeviceType.CPU,
        apple = False,
        system = "Darwin",
        mps = False,
        chat_only_reason = "rosetta",
        rosetta = True,
    )
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "rosetta"
    assert "arm64" in cap["video_unsupported_message"]
    assert "Intel Mac" not in cap["video_unsupported_message"]


def test_a_broken_probe_still_beats_the_macos_branch(monkeypatch):
    # detection_failed is checked first: an unknown verdict must not read as coming soon.
    _patch(
        monkeypatch,
        torch = True,
        device = hw.DeviceType.CPU,
        apple = True,
        chat_only_reason = "detection_failed",
        system = "Darwin",
    )
    assert hw.video_capability()["video_unsupported_reason"] == "detection_failed"


def test_no_torch_install_with_a_gpu_points_at_the_full_install(monkeypatch):
    """A --no-torch (Chat only) install on a GPU host: the reinstall without --no-torch is the fix, not a bare
    "install PyTorch" that would leave the install recorded as Chat only."""
    _patch(
        monkeypatch,
        torch = False,
        device = hw.DeviceType.CPU,
        apple = False,
        chat_only_reason = "no_torch",
        installed_without_torch = True,
    )
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "pytorch_not_installed"
    assert "--no-torch" in cap["video_unsupported_message"]
    assert "Install PyTorch" not in cap["video_unsupported_message"]
    assert cap["video_cpu_opt_in_applicable"] is False


def test_no_torch_install_without_a_gpu_is_not_told_to_install_pytorch(monkeypatch):
    """The full install trains on the CPU here and brings no video device, so neither fix is offered, and the
    CPU opt-in cannot admit a host that has no torch at all."""
    _patch(
        monkeypatch,
        torch = False,
        device = hw.DeviceType.CPU,
        apple = False,
        chat_only_reason = "no_torch",
        installed_without_torch = True,
        cpu_training_reason = "no_torch",
    )
    monkeypatch.setattr(hw, "_video_cpu_opt_in", lambda: True)
    cap = hw.video_capability()
    assert cap["video_supported"] is False
    assert cap["video_unsupported_reason"] == "pytorch_not_installed"
    assert "No supported accelerator" in cap["video_unsupported_message"]
    assert "PyTorch" not in cap["video_unsupported_message"]
    assert cap["video_cpu_opt_in_applicable"] is False


def test_apple_silicon_no_torch_install_points_at_the_full_install(monkeypatch):
    _patch(
        monkeypatch,
        torch = False,
        device = hw.DeviceType.CPU,
        apple = True,
        chat_only_reason = "no_torch",
        installed_without_torch = True,
    )
    cap = hw.video_capability()
    assert cap["video_unsupported_reason"] == "pytorch_not_installed"
    assert "--no-torch" in cap["video_unsupported_message"]


@pytest.mark.parametrize("apple", [True, False])
@pytest.mark.parametrize("chat_only_reason", ["no_torch", None])
def test_no_torch_with_a_gpu_for_sd_cpp_runs_gguf_video(monkeypatch, apple, chat_only_reason):
    _patch(
        monkeypatch,
        torch = False,
        device = hw.DeviceType.CPU,
        apple = apple,
        chat_only_reason = chat_only_reason,
        installed_without_torch = chat_only_reason is not None,
    )
    monkeypatch.setattr(hw, "_native_video_available", lambda: True)
    cap = hw.video_capability()
    assert cap["video_supported"] is True and cap["video_native_only"] is True
    assert cap["video_unsupported_reason"] is None and cap["video_cpu_experimental"] is False


@pytest.mark.parametrize(
    "host, reason",
    [
        (dict(torch = False, apple = True, torch_import_error = "OSError"), "detection_failed"),
        (dict(torch = True, apple = True, mps = False), "mps_unavailable"),
        (dict(torch = False, apple = False, system = "Darwin", rosetta = True), "rosetta"),
        (dict(torch = False, apple = False, system = "Darwin"), "macos_unsupported"),
        (dict(torch = True, apple = False), "no_accelerator"),
    ],
)
def test_the_native_engine_lifts_no_other_refusal(monkeypatch, host, reason):
    _patch(monkeypatch, device = hw.DeviceType.CPU, **host)
    monkeypatch.setattr(hw, "_native_video_available", lambda: True)
    cap = hw.video_capability()
    assert cap["video_supported"] is False and cap["video_native_only"] is False
    assert cap["video_unsupported_reason"] == reason


@pytest.mark.parametrize(
    "platform, accelerator, virtual, device",
    [
        ("linux", "cuda", False, "cuda"),
        ("win32", "vulkan", False, "vulkan"),
        ("linux", "auto", False, "cpu"),
        ("darwin", "auto", False, "mps"),
        ("darwin", "auto", True, "cpu"),
    ],
)
def test_the_native_engine_needs_a_gpu_build(monkeypatch, platform, accelerator, virtual, device):
    from core.inference import sd_cpp_args, video_sd_cpp

    monkeypatch.setattr(video_sd_cpp, "torch_absent", lambda: True)
    monkeypatch.setattr(video_sd_cpp.sys, "platform", platform)
    monkeypatch.setattr(video_sd_cpp, "_native_accelerator", lambda: accelerator)
    monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: True)
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: virtual)
    assert video_sd_cpp.host_device() == device
    assert hw._native_video_available() is (device != "cpu")
