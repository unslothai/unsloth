# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest

_STACK = Path(__file__).resolve().parents[2] / "install_python_stack.py"


@pytest.fixture(scope = "module")
def stack():
    spec = importlib.util.spec_from_file_location("_unsloth_install_python_stack", _STACK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _StoppedAtProbe(BaseException):
    """Raised by the stubbed ROCm version probe so nothing past it runs."""


@pytest.fixture(autouse = True)
def _no_real_install(stack, monkeypatch):
    def _refuse(*args, **kwargs):
        pytest.fail(f"the test reached a real install: pip_install{args[:2]}")

    monkeypatch.setattr(stack, "pip_install", _refuse)
    monkeypatch.setattr(stack, "pip_install_try", _refuse)


def _reaches_the_version_probe(stack, monkeypatch) -> bool:
    reached = {"ran": False}

    def _probe(*args, **kwargs):
        reached["ran"] = True
        raise _StoppedAtProbe

    monkeypatch.setattr(stack, "_detect_rocm_version", _probe)
    try:
        stack._ensure_rocm_torch()
    except _StoppedAtProbe:
        pass
    return reached["ran"]


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_the_request_is_recognised(stack, monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", value)
    assert stack._rocm_torch_explicitly_requested() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "", "  "])
def test_anything_else_is_not_a_request(stack, monkeypatch, value):
    """An exported-but-empty variable means unset; reading it as a request would swap a CUDA stack."""
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", value)
    assert stack._rocm_torch_explicitly_requested() is False


def test_unset_is_not_a_request(stack, monkeypatch):
    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    assert stack._rocm_torch_explicitly_requested() is False


def test_an_nvidia_host_still_hides_the_amd_card_by_default(stack, monkeypatch):
    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    assert stack._has_rocm_gpu() is False


def _rocminfo(monkeypatch, stack, output: str):
    monkeypatch.setattr(
        stack.shutil, "which", lambda c: "/usr/bin/rocminfo" if c == "rocminfo" else None
    )
    monkeypatch.setattr(
        stack.subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(returncode = 0, stdout = output),
    )
    monkeypatch.setattr(stack.os.path, "isdir", lambda p: False)


def test_the_request_lets_the_amd_probe_run_on_a_mixed_host(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    _rocminfo(monkeypatch, stack, "  Name:                    gfx1201")
    assert stack._has_rocm_gpu() is True


def test_the_same_host_without_the_request_still_answers_no(stack, monkeypatch):
    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    _rocminfo(monkeypatch, stack, "  Name:                    gfx1201")
    assert stack._has_rocm_gpu() is False


def test_the_request_does_not_invent_a_card(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    _rocminfo(monkeypatch, stack, "  Name:                    gfx000")
    assert stack._has_rocm_gpu() is False


def _shell_function(name: str) -> str:
    install_sh = Path(__file__).resolve().parents[3] / "install.sh"
    lines = install_sh.read_text(encoding = "utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{name}() {{"))
    depth = 0
    for end in range(start, len(lines)):
        depth += lines[end].count("{") - lines[end].count("}")
        if depth == 0:
            return "\n".join(lines[start : end + 1])
    raise AssertionError(f"unterminated function {name}")


def _shell_constant(name: str) -> str:
    install_sh = Path(__file__).resolve().parents[3] / "install.sh"
    return next(
        line
        for line in install_sh.read_text(encoding = "utf-8").splitlines()
        if line.startswith(f"{name}=")
    )


def _clean_env(extra: "dict | None" = None) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.endswith("VISIBLE_DEVICES") and k != "UNSLOTH_ROCM_GFX_ARCH"
    }
    env.update(extra or {})
    return env


def _run_bash(
    script: str,
    *args: str,
    env: "dict | None" = None,
) -> subprocess.CompletedProcess[str]:
    # System32 bash is a WSL launcher, and the lifted functions can exceed Windows' argv limit.
    bash = Path(os.environ["ProgramFiles"]) / "Git/bin/bash.exe" if os.name == "nt" else "bash"
    with tempfile.TemporaryFile() as source:
        source.write(script.encode("utf-8"))
        source.seek(0)
        return subprocess.run(
            [bash, "-s", "--", *args],
            stdin = source,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            env = env or _clean_env(),
        )


def _bash(script: str, *, env: "dict | None" = None) -> str:
    out = _run_bash(script, env = env)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


# Do not reach a real rocminfo on a ROCm build host.
_rocminfo_stub = "rocminfo() { return 1; }"


def _wheel_route_defs(*, arch_family: bool = True, rocminfo: str = _rocminfo_stub) -> "list[str]":
    return [
        _shell_function("_amd_hardware_corroborated"),
        *([_shell_function("_amd_arch_index_family_for_gfx")] if arch_family else []),
        _shell_function("_amd_gfx_has_wheel_route"),
        _shell_function("_amd_visible_masks_select_no_gpu"),
        _shell_function("_amd_generic_tag_carries_gfx"),
        _shell_function("_amd_mask_survivors"),
        _shell_function("_amd_runtime_gfx_target"),
        _shell_function("_amd_gfx_is_shadowing_integrated"),
        _shell_function("_amd_prefer_discrete_gfx"),
        _shell_function("_rocminfo_gpu_records"),
        _shell_function("_amd_ordered_gfx_devices"),
        "_ensure_rocm_probe_env() { :; }",
        rocminfo,
        _shell_function("_amd_request_has_a_wheel_route"),
    ]


def _fake_rocminfo(devices: "list[str]") -> str:
    blocks = [
        "Agent 1",
        "*******",
        "  Name:                    AMD Ryzen 9",
        "  Marketing Name:          AMD Ryzen 9",
        "  Device Type:             CPU",
    ]
    for _i, _gfx in enumerate(devices):
        blocks += [
            "*******",
            f"Agent {_i + 2}",
            "*******",
            f"  Name:                    {_gfx}",
            "  Marketing Name:          AMD Radeon Graphics",
            "  Device Type:             GPU",
            "  ISA Info:",
            "    ISA 1",
            f"      Name:                    amdgcn-amd-amdhsa--{_gfx}",
        ]
    body = "\n".join(blocks).replace("'", "")
    return "rocminfo() { cat <<'ROCMINFO_EOF'\n" + body + "\nROCMINFO_EOF\n}"


def _index_url(env: str, stubs: str) -> str:
    return _index_url_run(env, stubs).stdout


def _index_url_run(env: str, stubs: str) -> "subprocess.CompletedProcess[str]":
    script = "\n".join(
        [
            # Pin Linux x86_64: other `uname -m` values return the cpu index outright.
            'uname() { case "${1:-}" in -m) echo x86_64 ;; *) echo Linux ;; esac; }',
            _shell_function("_rocm_torch_explicitly_requested"),
            stubs,
            *_wheel_route_defs(arch_family = False),
            # Floors the generic leaf via this helper; undefined, every pick is bare .../whl/.
            _shell_constant("_ROCM_BNB_GENERIC_FLOOR_TAG"),
            _shell_function("_rocm_bnb_compatible_generic_tag"),
            _shell_function("get_torch_index_url"),
            f"{env} get_torch_index_url",
        ]
    )
    return _run_bash(script)


_MIXED_HOST = "\n".join(
    [
        "_has_usable_nvidia_gpu() { return 0; }",
        "_has_amd_rocm_gpu() { return 0; }",
        "_probe_amd_gfx_arch() { echo gfx1201; }",
        "_amd_arch_index_family_for_gfx() { echo gfx120X-all; }",
        "_kfd_gfx_targets() { echo gfx1201; }",
        "_infer_linux_amd_gfx_arch() { echo gfx1201; }",
        "_amd_sole_index_arch() { echo gfx1201; }",
        "_amd_gpu_present_via_pci() { return 0; }",
        "_detect_rocm_version_tag() { echo rocm7.0; }",
        "_amd_agreed_index_family() { echo gfx120X-all; }",
        "_rocm_sdk_install_hint() { echo ''; }",
        "nvidia-smi() { echo 'CUDA Version: 13.0'; }",
    ]
)


def test_the_shell_installer_selects_a_rocm_index_under_the_request(stack):
    out = _index_url("UNSLOTH_FORCE_ROCM_TORCH=1", _MIXED_HOST)
    assert "rocm" in out or "gfx" in out, out


def test_the_same_host_without_the_request_still_selects_cuda(stack):
    out = _index_url("UNSLOTH_FORCE_ROCM_TORCH=0", _MIXED_HOST)
    assert "rocm" not in out and "gfx" not in out, out


_NO_AMD_CARD = "\n".join(
    [
        _MIXED_HOST.replace(
            "_has_amd_rocm_gpu() { return 0; }", "_has_amd_rocm_gpu() { return 1; }"
        ),
        "_probe_amd_gfx_arch() { :; }",
        "_kfd_gfx_targets() { :; }",
        "_infer_linux_amd_gfx_arch() { :; }",
        "_amd_gpu_present_via_pci() { return 1; }",
    ]
)


def test_the_request_does_not_select_rocm_without_an_amd_card(stack):
    out = _index_url("UNSLOTH_FORCE_ROCM_TORCH=1", _NO_AMD_CARD)
    assert "rocm" not in out and "gfx" not in out, out


@pytest.mark.parametrize(
    "rocm_gpu, archs",
    [(True, ["gfx1100"]), (False, ["gfx1151"])],
    ids = ["runtime-visible", "runtime-less-but-inferable"],
)
def test_the_cuda_repair_stands_down_under_the_request(stack, monkeypatch, rocm_gpu, archs):
    _mixed_host(stack, monkeypatch, rocm_gpu = rocm_gpu, archs = archs, display = True)
    probed = {"ran": False}
    monkeypatch.setattr(
        stack,
        "_probe_torch_runtime",
        lambda *a, **k: (
            probed.__setitem__("ran", True),
            (True, True, "2.11.0+rocm7.0", True, False),
        )[1],
    )
    stack._ensure_cuda_torch()
    assert probed["ran"] is False


def test_the_cuda_repair_still_runs_without_the_request(stack, monkeypatch):
    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    probed = {"ran": False}
    monkeypatch.setattr(
        stack,
        "_probe_torch_runtime",
        lambda *a, **k: (
            probed.__setitem__("ran", True),
            (True, True, "2.11.0+rocm7.0", True, False),
        )[1],
    )
    monkeypatch.setattr(stack, "pip_install", lambda *a, **k: None)
    stack._ensure_cuda_torch()
    assert probed["ran"] is True


def test_windows_is_not_swapped_by_a_declared_arch_alone(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1151")
    monkeypatch.setattr(stack, "IS_WINDOWS", True)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_explicit_rocm_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_explicit_unknown_family_torch_index_url", lambda: None)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    monkeypatch.delenv("UNSLOTH_EXPECTED_TORCH_TAG", raising = False)
    # The override answers the arch; with it hidden, no hardware probe finds an AMD card.
    monkeypatch.setattr(
        stack,
        "_detect_windows_gfx_arch",
        lambda *a, **k: os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or None,
    )
    assert stack._windows_forced_rocm_is_viable() is False
    stack._ensure_rocm_torch()
    assert os.environ["UNSLOTH_ROCM_GFX_ARCH"] == "gfx1151"


def _nvidia_wins(env: str, stubs: str) -> bool:
    script = "\n".join(
        [
            _shell_function("_rocm_torch_explicitly_requested"),
            stubs,
            *_wheel_route_defs(),
            _shell_function("_nvidia_gpu_wins_over_amd"),
            f"{env} _nvidia_gpu_wins_over_amd && echo NVIDIA || echo AMD",
        ]
    )
    out = _run_bash(script)
    assert out.stdout.strip() in ("NVIDIA", "AMD"), out
    return out.stdout.strip() == "NVIDIA"


# Stub the probes, not _amd_request_has_a_wheel_route, or cases assert about the stub.
_NO_AMD = "\n".join(
    [
        "_has_amd_rocm_gpu() { return 1; }",
        "_probe_amd_gfx_arch() { :; }",
        "_kfd_gfx_targets() { :; }",
        "_infer_linux_amd_gfx_arch() { :; }",
        "_amd_gpu_present_via_pci() { return 1; }",
    ]
)

_ROUTABLE_AMD = "\n".join(
    [
        # Kept so a predicate asking the OLD presence question still runs.
        "_has_amd_rocm_gpu() { return 0; }",
        "_probe_amd_gfx_arch() { echo gfx1201; }",
        "_kfd_gfx_targets() { echo gfx1201; }",
        "_infer_linux_amd_gfx_arch() { echo gfx1201; }",
        "_amd_gpu_present_via_pci() { return 0; }",
    ]
)

_PURE_NVIDIA = "\n".join(["_has_usable_nvidia_gpu() { return 0; }", _NO_AMD])

_PURE_AMD = "\n".join(["_has_usable_nvidia_gpu() { return 1; }", _ROUTABLE_AMD])

_MIXED = "\n".join(["_has_usable_nvidia_gpu() { return 0; }", _ROUTABLE_AMD])


def test_the_reroute_predicate_yields_to_the_request_on_a_mixed_host():
    assert not _nvidia_wins("UNSLOTH_FORCE_ROCM_TORCH=1", _MIXED)


def test_the_same_mixed_host_without_the_request_keeps_cuda():
    assert _nvidia_wins("", _MIXED)


def test_the_request_does_not_yield_a_pure_nvidia_host():
    assert _nvidia_wins("UNSLOTH_FORCE_ROCM_TORCH=1", _PURE_NVIDIA)


def test_a_host_with_no_nvidia_card_is_unchanged_either_way():
    assert not _nvidia_wins("", _PURE_AMD)
    assert not _nvidia_wins("UNSLOTH_FORCE_ROCM_TORCH=1", _PURE_AMD)


def test_the_reroutes_ask_the_request_aware_predicate():
    install_sh = Path(__file__).resolve().parents[3] / "install.sh"
    body = install_sh.read_text(encoding = "utf-8")
    marker = "_amd_no_rocm_version_reroute=false"
    tail = body[body.index(marker) :]
    assert "! _nvidia_gpu_wins_over_amd" in tail
    assert "! _has_usable_nvidia_gpu" not in tail, (
        "a per-arch reroute still asks the bare NVIDIA probe, so the explicit "
        "request cannot reach the AMD wheels it selected"
    )


def test_the_cuda_repair_still_runs_when_the_request_finds_no_amd_card(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: False)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    probed = {"ran": False}
    monkeypatch.setattr(
        stack,
        "_probe_torch_runtime",
        lambda *a, **k: (
            probed.__setitem__("ran", True),
            (True, True, "2.11.0+rocm7.0", True, False),
        )[1],
    )
    monkeypatch.setattr(stack, "pip_install", lambda *a, **k: None)
    stack._ensure_cuda_torch()
    assert probed["ran"] is True


def _cuda_restore_block() -> str:
    install_sh = Path(__file__).resolve().parents[3] / "install.sh"
    lines = install_sh.read_text(encoding = "utf-8").splitlines()
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if line.startswith('if [ "$_torch_index_pinned" = false ]')
            and "_rocm_torch_explicitly_requested" in "".join(lines[i : i + 2])
        ),
        None,
    )
    if start is None:
        return ""
    end = next(i for i in range(start, len(lines)) if lines[i] == "fi")
    return "\n".join(lines[start : end + 1])


def _index_after_the_guard(env: str, resolved: str, cuda_answer: str) -> str:
    script = "\n".join(
        [
            _shell_function("_rocm_torch_explicitly_requested"),
            # Lifted from install.sh, not restated, so the classifier cannot agree with itself.
            _shell_function("_torch_index_url_leaf"),
            _shell_function("_torch_index_url_is_rocm"),
            "_has_usable_nvidia_gpu() { return 0; }",
            f"get_torch_index_url() {{ echo {cuda_answer!r}; }}",
            "_torch_index_pinned=false",
            "SKIP_TORCH=false",
            f"TORCH_INDEX_URL={resolved!r}",
            f"{env} true",
            _cuda_restore_block(),
            'printf "%s\\n" "$TORCH_INDEX_URL"',
        ]
    )
    return _bash(script, env = _clean_env(dict([env.split("=", 1)] if "=" in env else [])))


_CUDA = "https://download.pytorch.org/whl/cu130"


def test_a_dead_end_amd_route_keeps_cuda():
    assert (
        _index_after_the_guard(
            "UNSLOTH_FORCE_ROCM_TORCH=1",
            resolved = "https://download.pytorch.org/whl/cpu",
            cuda_answer = _CUDA,
        )
        == _CUDA
    )


def test_a_resolved_rocm_index_is_left_alone():
    rocm = "https://repo.amd.com/rocm/whl/gfx1151"
    assert (
        _index_after_the_guard(
            "UNSLOTH_FORCE_ROCM_TORCH=1",
            resolved = rocm,
            cuda_answer = _CUDA,
        )
        == rocm
    )


def test_a_deliberate_cpu_install_without_the_request_is_untouched():
    cpu = "https://download.pytorch.org/whl/cpu"
    assert _index_after_the_guard("", resolved = cpu, cuda_answer = _CUDA) == cpu


def test_a_mirror_whose_base_path_says_rocm_is_not_a_rocm_index():
    """Matching the whole URL would read a mirror's base path, like /rocm-cache/cpu, as ROCm."""
    assert (
        _index_after_the_guard(
            "UNSLOTH_FORCE_ROCM_TORCH=1",
            resolved = "https://mirror.local/rocm-cache/cpu",
            cuda_answer = _CUDA,
        )
        == _CUDA
    )


def test_a_mirrored_rocm_index_is_still_left_alone():
    rocm = "https://mirror.local/rocm-cache/rocm7.2"
    assert (
        _index_after_the_guard(
            "UNSLOTH_FORCE_ROCM_TORCH=1",
            resolved = rocm,
            cuda_answer = _CUDA,
        )
        == rocm
    )


def test_the_radeon_repo_leaf_counts_as_a_rocm_index():
    """_is_pip_rocm_family_leaf rightly declines rocm-rel-X.Y; it only matches pip family indexes."""
    radeon = "https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4/"
    assert (
        _index_after_the_guard(
            "UNSLOTH_FORCE_ROCM_TORCH=1",
            resolved = radeon,
            cuda_answer = _CUDA,
        )
        == radeon
    )


def test_a_miscomputing_arch_host_keeps_the_cuda_repair(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    monkeypatch.setattr(stack, "_miscomputing_arch_host", lambda: True)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    probed = {"ran": False}
    monkeypatch.setattr(
        stack,
        "_probe_torch_runtime",
        lambda *a, **k: (
            probed.__setitem__("ran", True),
            (True, True, "2.11.0+rocm7.0", True, False),
        )[1],
    )
    monkeypatch.setattr(stack, "pip_install", lambda *a, **k: None)
    stack._ensure_cuda_torch()
    assert probed["ran"] is True


def test_the_rocm_installer_bails_on_the_same_arch(stack, monkeypatch):
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "_miscomputing_arch_host", lambda: True)
    monkeypatch.setattr(stack, "_explicit_rocm_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_explicit_unknown_family_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    installed = {"ran": False}
    monkeypatch.setattr(
        stack,
        "pip_install",
        lambda *a, **k: installed.__setitem__("ran", True),
    )
    stack._ensure_rocm_torch()
    assert installed["ran"] is False


def _gpu_summary_branch(
    resolved: str,
    request: str,
    pinned: bool = False,
) -> str:
    install_sh = Path(__file__).resolve().parents[3] / "install.sh"
    lines = install_sh.read_text(encoding = "utf-8").splitlines()
    head = next(
        (l for l in lines if l.startswith("if _has_usable_nvidia_gpu && ")),
        "if _nvidia_gpu_wins_over_amd; then",
    )
    if head.rstrip().endswith("\\"):
        _at = lines.index(head)
        while lines[_at].rstrip().endswith("\\"):
            _at += 1
            head = head.rstrip().rstrip("\\") + " " + lines[_at].strip()
    tail = next(
        (l for l in lines if l.startswith("elif _torch_index_url_is_rocm")),
        'elif case "$TORCH_INDEX_URL" in */rocm*|*/gfx*) true ;; *) false ;; esac; then',
    )
    script = "\n".join(
        [
            _shell_function("_rocm_torch_explicitly_requested"),
            _shell_function("_torch_index_url_leaf"),
            _shell_function("_torch_index_url_is_rocm"),
            _shell_function("_nvidia_gpu_wins_over_amd"),
            "_has_usable_nvidia_gpu() { return 0; }",
            "_has_amd_rocm_gpu() { return 0; }",
            f"TORCH_INDEX_URL={resolved!r}",
            f"_torch_index_pinned={'true' if pinned else 'false'}",
            # export, not a VAR=VAL prefix: a prefix only applies to one command.
            f"export {request}" if request else ":",
            head,
            "echo nvidia",
            tail,
            "echo amd",
            "else",
            "echo amd-cpu-fallback",
            "fi",
        ]
    )
    return _bash(script)


def test_a_pinned_rocm_index_still_reports_the_nvidia_card():
    assert (
        _gpu_summary_branch("https://download.pytorch.org/whl/rocm7.2", "", pinned = True) == "nvidia"
    )


def test_an_unpinned_rocm_resolution_still_reports_amd():
    assert _gpu_summary_branch("https://download.pytorch.org/whl/rocm7.2", "") == "amd"


def test_the_summary_reports_cuda_after_the_cuda_restore():
    assert _gpu_summary_branch(_CUDA, "UNSLOTH_FORCE_ROCM_TORCH=1") == "nvidia"


def test_the_summary_still_reports_amd_when_the_request_won():
    assert (
        _gpu_summary_branch(
            "https://repo.amd.com/rocm/whl/gfx1151",
            "UNSLOTH_FORCE_ROCM_TORCH=1",
        )
        == "amd"
    )


def test_the_summary_on_a_pure_cuda_install_is_unchanged():
    assert _gpu_summary_branch(_CUDA, "") == "nvidia"


def _route_shell(probe: str, inferred: str, pci_ok: bool) -> bool:
    script = "\n".join(
        [
            f'_probe_amd_gfx_arch() {{ printf "%s\\n" {probe!r}; }}',
            "_kfd_gfx_targets() { :; }",
            f'_infer_linux_amd_gfx_arch() {{ [ -n {inferred!r} ] && printf "%s\\n" {inferred!r}; }}',
            f"_amd_gpu_present_via_pci() {{ return {0 if pci_ok else 1}; }}",
            *_wheel_route_defs(),
            "_detect_rocm_version_tag() { printf '%s\\n' rocm7.2; }",
            "_amd_request_has_a_wheel_route && echo yes || echo no",
        ]
    )
    return _bash(script, env = _clean_env()) == "yes"


@pytest.mark.parametrize(
    "probe, inferred, pci_ok, routes",
    [
        # gfx1010 (RDNA 1) is in neither the generic wheel nor any per-arch index.
        ("gfx1010", "", True, False),
        ("gfx1100", "", True, True),
        ("", "gfx1151", True, True),
        ("", "gfx1030", False, False),
        # gfx906's only route is the rocm6.3 legacy tag, open only when it is the sole arch.
        ("gfx906", "", True, True),
        ("gfx906\ngfx1010", "", True, False),
    ],
    ids = [
        "no-index",
        "generic-wheel",
        "inferable-no-runtime",
        "declared-without-a-card",
        "gfx906-sole-arch",
        "gfx906-mixed-amd",
    ],
)
def test_the_request_needs_a_card_whose_arch_an_index_serves(probe, inferred, pci_ok, routes):
    assert _route_shell(probe, inferred, pci_ok = pci_ok) is routes


def _mixed_host(stack, monkeypatch, **over):
    o = dict(
        request = True,
        nvidia = True,
        rocm_gpu = True,
        archs = ["gfx1100"],
        devices = None,
        masked = None,
        kfd = [],
        wsl = False,
        display = None,
        miscomputing = False,
        machine = "x86_64",
        windows = False,
        macos = False,
        backend = "",
        inferred = None,
        rocm = (6, 4),
        torch = "2.13.0+cu130",
        declared = None,
        pin = None,
        pin_url = None,
        masks = {},
    )
    o.update(over)
    if o["display"] is None:
        o["display"] = o["rocm_gpu"]
    devices = o["archs"] if o["devices"] is None else o["devices"]

    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    if o["request"]:
        monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    for _var in (
        "UNSLOTH_ROCM_GFX_ARCH",
        "UNSLOTH_TORCH_INDEX_URL",
        "UNSLOTH_TORCH_INDEX_FAMILY",
        "UNSLOTH_ROCM_TORCH_INSTALLED",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(_var, raising = False)
    for _var, _val in (
        ("UNSLOTH_ROCM_GFX_ARCH", o["declared"]),
        ("UNSLOTH_TORCH_INDEX_FAMILY", o["pin"]),
        ("UNSLOTH_TORCH_INDEX_URL", o["pin_url"]),
    ):
        if _val is not None:
            monkeypatch.setenv(_var, _val)
    for _var, _val in o["masks"].items():
        monkeypatch.setenv(_var, _val)

    monkeypatch.setattr(stack.platform, "machine", lambda: o["machine"])
    monkeypatch.setattr(stack, "IS_WINDOWS", o["windows"])
    monkeypatch.setattr(stack, "IS_MACOS", o["macos"])
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "_TORCH_BACKEND", o["backend"])
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda **kw: o["nvidia"])
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: o["rocm_gpu"])
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda *a, **k: list(o["kfd"]))
    monkeypatch.setattr(stack, "_is_wsl", lambda: o["wsl"])
    monkeypatch.setattr(stack, "_linux_amd_display_device_present", lambda: o["display"])
    monkeypatch.setattr(stack, "_miscomputing_arch_host", lambda: o["miscomputing"])
    monkeypatch.setattr(stack, "_infer_linux_amd_gfx_arch", lambda *a, **k: o["inferred"])
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda *a, **k: o["rocm"])
    monkeypatch.setattr(
        stack,
        "_physical_amd_gfx_archs",
        lambda: list(o["archs"]) or ([o["inferred"]] if o["inferred"] else []),
    )
    monkeypatch.setattr(
        stack,
        "_detect_amd_gfx_codes",
        lambda **k: list(
            devices if o["masked"] is None or k.get("ignore_visible_masks") else o["masked"]
        ),
    )
    monkeypatch.setattr(
        stack,
        "_probe_torch_runtime",
        lambda *a, **k: (True, True, o["torch"], "rocm" in o["torch"], ""),
    )
    monkeypatch.setattr(stack, "_installed_torch_version_label", lambda: o["torch"])
    monkeypatch.setattr(stack, "_torch_hip_version_on_disk", lambda: "")
    # Pin readers are deliberately not stubbed: env is cleared and pin cases need the real reader.
    return o


def _viable(
    stack,
    monkeypatch,
    *,
    corroborated: bool,
    archs: list,
    miscomputing = False,
    machine: str = "x86_64",
):
    _mixed_host(
        stack,
        monkeypatch,
        request = False,
        rocm_gpu = corroborated,
        archs = archs,
        miscomputing = miscomputing,
        machine = machine,
    )
    return stack._forced_rocm_route_is_viable()


def test_a_host_with_no_published_rocm_wheels_is_not_a_viable_route(stack, monkeypatch):
    assert (
        _viable(stack, monkeypatch, corroborated = True, archs = ["gfx1100"], machine = "aarch64")
        is False
    )


def test_the_same_host_on_x86_64_is_still_viable(stack, monkeypatch):
    assert (
        _viable(stack, monkeypatch, corroborated = True, archs = ["gfx1100"], machine = "x86_64") is True
    )


def test_the_python_route_test_matches_the_shell_one(stack, monkeypatch):
    """Both installer halves must agree, or `studio update` undoes what install.sh chose."""
    assert _viable(stack, monkeypatch, corroborated = True, archs = ["gfx1010"]) is False
    assert _viable(stack, monkeypatch, corroborated = True, archs = ["gfx1100"]) is True
    assert _viable(stack, monkeypatch, corroborated = False, archs = ["gfx1030"]) is False
    assert (
        _viable(
            stack,
            monkeypatch,
            corroborated = True,
            archs = ["gfx1033"],
            miscomputing = True,
        )
        is False
    )


def test_an_unroutable_card_keeps_the_cuda_repair(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: [])
    monkeypatch.setattr(stack, "_is_wsl", lambda: False)
    monkeypatch.setattr(stack, "_linux_amd_display_device_present", lambda: True)
    monkeypatch.setattr(stack, "_physical_amd_gfx_archs", lambda: ["gfx1010"])
    monkeypatch.setattr(stack, "_miscomputing_arch_host", lambda: False)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    probed = {"ran": False}
    monkeypatch.setattr(
        stack,
        "_probe_torch_runtime",
        lambda *a, **k: (
            probed.__setitem__("ran", True),
            (True, True, "2.11.0+rocm7.0", True, False),
        )[1],
    )
    monkeypatch.setattr(stack, "pip_install", lambda *a, **k: None)
    stack._ensure_cuda_torch()
    assert probed["ran"] is True


def test_a_declared_arch_does_not_force_rocm_over_a_working_cuda_stack(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1030")
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "_explicit_rocm_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_explicit_unknown_family_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_miscomputing_arch_host", lambda: False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: False)
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: [])
    monkeypatch.setattr(stack, "_is_wsl", lambda: False)
    monkeypatch.setattr(stack, "_linux_amd_display_device_present", lambda: False)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    installed = {"ran": False}
    monkeypatch.setattr(
        stack,
        "pip_install",
        lambda *a, **k: installed.__setitem__("ran", True),
    )
    stack._ensure_rocm_torch()
    assert installed["ran"] is False


def test_a_real_card_with_a_declared_arch_is_still_served(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1151")
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "_explicit_rocm_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_explicit_unknown_family_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_miscomputing_arch_host", lambda: False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: False)
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: [])
    monkeypatch.setattr(stack, "_is_wsl", lambda: False)
    monkeypatch.setattr(stack, "_linux_amd_display_device_present", lambda: True)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    for mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(mask, raising = False)
    monkeypatch.setattr(
        stack,
        "_probe_torch_runtime",
        lambda *a, **k: (True, True, "2.11.0", False, True),
    )
    assert _reaches_the_version_probe(stack, monkeypatch) is True


_UNROUTABLE_AMD = "\n".join(
    [
        "_has_usable_nvidia_gpu() { return 0; }",
        "_has_amd_rocm_gpu() { return 0; }",
        "_probe_amd_gfx_arch() { echo gfx1010; }",
        "_kfd_gfx_targets() { echo gfx1010; }",
        "_infer_linux_amd_gfx_arch() { echo gfx1010; }",
        "_amd_gpu_present_via_pci() { return 0; }",
    ]
)


def test_the_reroute_predicate_keeps_cuda_for_an_unroutable_card():
    assert _nvidia_wins("UNSLOTH_FORCE_ROCM_TORCH=1", _UNROUTABLE_AMD)


def test_the_reroute_predicate_still_yields_for_a_routable_one():
    assert not _nvidia_wins("UNSLOTH_FORCE_ROCM_TORCH=1", _MIXED)


def _shell_request_flag(value: "str | None") -> bool:
    # Via the environment: a tab in bash single quotes is a literal backslash-t.
    env = dict(os.environ)
    env.pop("UNSLOTH_FORCE_ROCM_TORCH", None)
    if value is not None:
        env["UNSLOTH_FORCE_ROCM_TORCH"] = value
    script = "\n".join(
        [
            _shell_function("_rocm_torch_explicitly_requested"),
            "_rocm_torch_explicitly_requested && echo yes || echo no",
        ]
    )
    return _bash(script, env = env) == "yes"


@pytest.mark.parametrize("value", [" true ", "\ttrue", "1 ", " ON"])
def test_the_shell_flag_is_trimmed_like_its_python_twin(value):
    assert _shell_request_flag(value) is True


@pytest.mark.parametrize("value", ["  ", "", "tru e", None])
def test_trimming_does_not_widen_what_counts_as_a_request(value):
    assert _shell_request_flag(value) is False


def _route_shell_masked(
    physical: "list[str]",
    rocm_tag: str = "rocm7.2",
    devices: "list[str] | None" = None,
    kfd: "list[str] | None" = None,
    **mask: str,
) -> bool:
    return (
        _bash(
            _route_script(physical, rocm_tag, devices, kfd, tail = _ROUTE_YES_NO),
            env = _route_env(mask),
        )
        == "yes"
    )


_ROUTE_YES_NO = "_amd_request_has_a_wheel_route && echo yes || echo no"
_ROUTE_TARGET = (
    '_amd_request_has_a_wheel_route >/dev/null 2>&1; printf "%s" "${_AMD_REQUEST_TARGET_GFX:-}"'
)


def _route_env(mask: dict) -> dict:
    return _clean_env(mask)


def _route_target_masked(
    physical: "list[str]",
    rocm_tag: str = "rocm7.2",
    devices: "list[str] | None" = None,
    kfd: "list[str] | None" = None,
    **mask: str,
) -> str:
    return _bash(
        _route_script(physical, rocm_tag, devices, kfd, tail = _ROUTE_TARGET),
        env = _route_env(mask),
    )


def _route_script(
    physical: "list[str]",
    rocm_tag: str,
    devices: "list[str] | None",
    kfd: "list[str] | None",
    *,
    tail: str,
) -> str:
    emit = 'printf "%s\\n" ' + " ".join(repr(a) for a in physical) if physical else ":"
    kfd_emit = 'printf "%s\\n" ' + " ".join(repr(a) for a in kfd) if kfd else ":"
    script = "\n".join(
        [
            f"_probe_amd_gfx_arch() {{ {emit}; }}",
            f"_kfd_gfx_targets() {{ {kfd_emit}; }}",
            "_infer_linux_amd_gfx_arch() { :; }",
            "_amd_gpu_present_via_pci() { return 0; }",
            *_wheel_route_defs(rocminfo = _fake_rocminfo(physical if devices is None else devices)),
            f"_detect_rocm_version_tag() {{ printf '%s\\n' {rocm_tag!r}; }}",
            tail,
        ]
    )
    return script


@pytest.mark.parametrize(
    "physical, mask, routes",
    [
        # rocminfo honours only ROCR_VISIBLE_DEVICES, amd-smi neither: no probe answers a HIP mask.
        (["gfx1100", "gfx1010"], "1", False),
        (["gfx1100", "gfx1010"], "0", True),
        # The runtime stops at the first entry naming no device, so survivors are the prefix.
        (["gfx1100", "gfx1010"], "0,GPU-abcdef", True),
        (["gfx1100", "gfx1010"], "1,GPU-abcdef", False),
        # gfx906's legacy reroute inspects the UNMASKED inventory and refuses a second AMD arch.
        (["gfx906", "gfx1100"], "0", False),
        # HIP remaps runtime ordinal 0 onto the head of the mask.
        (["gfx1100", "gfx1010"], "1,0", False),
        (["gfx1100", "gfx1010"], "0,1", True),
    ],
    ids = [
        "selected-unroutable",
        "selected-routable",
        "prefix-resolves",
        "prefix-unroutable",
        "gfx906-not-sole-arch",
        "mask-head-second-card",
        "mask-head-first-card",
    ],
)
def test_the_shell_route_judges_the_card_the_mask_selects(physical, mask, routes):
    assert _route_shell_masked(physical, HIP_VISIBLE_DEVICES = mask) is routes


def test_the_flat_probes_duplicate_rows_do_not_shift_the_ordinals():
    """rocminfo lists each target twice, so a two-card host yields four probe rows."""
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1100", "gfx1010", "gfx1010"],
            devices = ["gfx1100", "gfx1010"],
            HIP_VISIBLE_DEVICES = "1",
        )
        is False
    )


def test_the_same_duplicated_host_still_yields_for_the_routable_card():
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1100", "gfx1010", "gfx1010"],
            devices = ["gfx1100", "gfx1010"],
            HIP_VISIBLE_DEVICES = "0",
        )
        is True
    )


def test_a_mask_past_the_first_device_fails_closed_with_no_per_device_list():
    """Only rocminfo matches mask index order; amd-smi uses KFD order."""
    assert _route_shell_masked(["gfx1010", "gfx1100"], devices = [], HIP_VISIBLE_DEVICES = "1") is False


def test_one_arch_is_still_answerable_without_a_per_device_list():
    assert _route_shell_masked(["gfx1100", "gfx1100"], devices = [], HIP_VISIBLE_DEVICES = "0") is True


def test_discovery_order_does_not_answer_for_runtime_device_zero():
    assert _route_shell_masked(["gfx1100", "gfx1010"], devices = [], HIP_VISIBLE_DEVICES = "0") is False


def test_the_kernel_topology_supplies_the_order_amd_smi_cannot():
    """KFD node order is the order HIP and ROCr index."""
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1010"],
            devices = [],
            kfd = ["gfx1010", "gfx1100"],
            HIP_VISIBLE_DEVICES = "0",
        )
        is False
    )


def test_the_same_kernel_topology_still_yields_for_the_routable_card():
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1010"],
            devices = [],
            kfd = ["gfx1010", "gfx1100"],
            HIP_VISIBLE_DEVICES = "1",
        )
        is True
    )


@pytest.mark.parametrize(
    "mask, routes",
    [("7", False), ("1", True)],
    ids = ["mask-resolves-nothing", "mask-names-a-device"],
)
def test_a_declared_arch_does_not_answer_over_the_mask(mask, routes):
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1010"],
            devices = ["gfx1100", "gfx1010"],
            UNSLOTH_ROCM_GFX_ARCH = "gfx1100",
            HIP_VISIBLE_DEVICES = mask,
        )
        is routes
    )


def test_the_rocr_layer_is_resolved_the_same_way():
    assert _route_shell_masked(["gfx1100", "gfx1010"], ROCR_VISIBLE_DEVICES = "1") is False


@pytest.mark.parametrize(
    "mask",
    [
        {"HIP_VISIBLE_DEVICES": ""},
        {"HIP_VISIBLE_DEVICES": "-1"},
        {"ROCR_VISIBLE_DEVICES": "-1"},
        {"ROCR_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "0"},
        {"CUDA_VISIBLE_DEVICES": ""},
    ],
)
def test_a_mask_that_exposes_no_device_leaves_cuda_alone(mask):
    assert _route_shell_masked(["gfx1100"], **mask) is False


def test_an_unset_mask_is_not_a_no_gpu_selection():
    """An unset mask hides nothing: install.sh needs ${VAR+x}, not ${VAR:-}."""
    assert _route_shell_masked(["gfx1100"]) is True


@pytest.mark.parametrize("value", ["GPU-abcdef", "9"])
def test_a_mask_this_cannot_resolve_fails_closed(value):
    assert _route_shell_masked(["gfx1100", "gfx1010"], HIP_VISIBLE_DEVICES = value) is False


def test_a_masked_gfx906_alone_is_still_routable():
    assert _route_shell_masked(["gfx906"], HIP_VISIBLE_DEVICES = "0") is True


def test_an_explicit_cuda_pin_outranks_the_request(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "cu128")
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_miscomputing_arch_host", lambda: False)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    reached = {"ran": False}
    monkeypatch.setattr(
        stack,
        "_has_rocm_gpu",
        lambda: (reached.__setitem__("ran", True), True)[1],
    )
    stack._ensure_rocm_torch()
    assert reached["ran"] is False


def test_a_rocm_pin_is_still_honoured_over_an_nvidia_card(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "rocm7.0")
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "")
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    assert _reaches_the_version_probe(stack, monkeypatch) is True


def _viable_masked(
    stack,
    monkeypatch,
    *,
    devices: list,
    masked: "list | None" = None,
    inferred: "str | None" = None,
    rocm: "tuple | None" = (6, 4),
    declared: "str | None" = None,
    **mask: str,
) -> bool:
    _mixed_host(
        stack,
        monkeypatch,
        request = False,
        archs = devices,
        devices = devices,
        masked = masked,
        inferred = inferred,
        rocm = rocm,
        declared = declared,
        masks = mask,
    )
    return stack._forced_rocm_route_is_viable()


@pytest.mark.parametrize(
    "devices, mask, viable",
    [
        (["gfx1100", "gfx1010"], "1", False),
        (["gfx1100", "gfx1010"], "0", True),
        # _pick_visible_index folds out-of-range ordinals and UUIDs onto GPU 0; HIP exposes neither.
        (["gfx1100", "gfx1010"], "7", False),
        (["gfx1100", "gfx1010"], "GPU-9d4f00a1", False),
        (["gfx1010", "gfx1100"], "1", True),
        # gfx1033 is refused (studio/ROCM_RDNA2_APU.md), keyed on the selected card.
        (["gfx1033", "gfx1100"], "0", False),
        (["gfx1033", "gfx1100"], "1", True),
    ],
    ids = [
        "selected-unroutable",
        "selected-routable",
        "past-last-device",
        "uuid",
        "in-range-second",
        "selected-miscomputing",
        "healthy-sibling",
    ],
)
def test_the_python_route_judges_the_card_the_mask_selects(
    stack, monkeypatch, devices, mask, viable
):
    assert _viable_masked(stack, monkeypatch, devices = devices, HIP_VISIBLE_DEVICES = mask) is viable


def test_a_mask_exposing_no_device_is_not_a_viable_route(stack, monkeypatch):
    assert (
        _viable_masked(stack, monkeypatch, devices = ["gfx1100"], HIP_VISIBLE_DEVICES = "-1") is False
    )


def test_an_unmasked_host_is_judged_exactly_as_before(stack, monkeypatch):
    assert _viable_masked(stack, monkeypatch, devices = ["gfx1100", "gfx1010"]) is True
    assert _viable_masked(stack, monkeypatch, devices = ["gfx1010"]) is False


def _rocm_repair_reached(
    stack,
    monkeypatch,
    *,
    archs: list,
    viable: bool,
    pin: "str | None" = None,
    pin_url: "str | None" = None,
) -> bool:
    _mixed_host(stack, monkeypatch, archs = archs, pin = pin, pin_url = pin_url)
    monkeypatch.setattr(stack, "_forced_rocm_route_is_viable", lambda: viable)
    return _reaches_the_version_probe(stack, monkeypatch)


def test_the_request_needs_a_viable_route_to_bypass_nvidia(stack, monkeypatch):
    assert _rocm_repair_reached(stack, monkeypatch, archs = ["gfx1010"], viable = False) is False


def test_a_viable_route_still_lets_the_request_through(stack, monkeypatch):
    assert _rocm_repair_reached(stack, monkeypatch, archs = ["gfx1100"], viable = True) is True


@pytest.mark.parametrize("family", ["cpu", "cu128"])
def test_an_explicit_pin_of_another_family_outranks_the_request(stack, monkeypatch, family):
    assert (
        _rocm_repair_reached(stack, monkeypatch, archs = ["gfx1100"], viable = True, pin = family)
        is False
    )


@pytest.mark.parametrize(
    "pin_url, reached",
    [("https://download.pytorch.org/whl/rocm6.4", True), ("https://mirror.example/simple", False)],
    ids = ["rocm-pin-agrees", "unknown-family-pin"],
)
def test_a_pin_of_another_family_is_the_only_pin_that_outranks_the_request(
    stack, monkeypatch, pin_url, reached
):
    """An unknown pin leaf is applied verbatim, so _ensure_rocm_torch returns before any vendor gate."""
    assert (
        _rocm_repair_reached(stack, monkeypatch, archs = ["gfx1100"], viable = True, pin_url = pin_url)
        is reached
    )


def test_the_two_mask_layers_compose_in_the_order_the_runtime_reads_them():
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1010"], ROCR_VISIBLE_DEVICES = "1", HIP_VISIBLE_DEVICES = "0"
        )
        is False
    )


def test_the_same_two_layers_pointing_at_the_routable_card_still_depose_cuda():
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1010"], ROCR_VISIBLE_DEVICES = "0", HIP_VISIBLE_DEVICES = "0"
        )
        is True
    )


def test_two_cards_of_one_arch_do_not_shift_the_ordinals():
    assert _route_shell_masked(["gfx1010", "gfx1010", "gfx1100"], HIP_VISIBLE_DEVICES = "1") is False


def test_the_same_host_selecting_past_the_pair_is_still_routable():
    assert _route_shell_masked(["gfx1010", "gfx1010", "gfx1100"], HIP_VISIBLE_DEVICES = "2") is True


def test_a_declared_arch_decides_before_the_inventory():
    assert _route_shell_masked(["gfx1100"], UNSLOTH_ROCM_GFX_ARCH = "gfx1010") is False


def test_a_declared_arch_that_is_routable_still_deposes_cuda():
    """A routable declared arch beats inventory, for runtime-less cards (#7301)."""
    assert _route_shell_masked(["gfx1010"], UNSLOTH_ROCM_GFX_ARCH = "gfx1100") is True


def test_a_generic_only_arch_is_judged_against_the_tag_this_host_resolves():
    """gfx950 has only the generic wheel, whose tag follows the installed ROCm and can be stale."""
    assert _route_shell_masked(["gfx950"], rocm_tag = "rocm6.4") is False


def test_the_same_arch_on_a_tag_that_carries_it_is_routable():
    assert _route_shell_masked(["gfx950"], rocm_tag = "rocm7.0") is True


def test_an_arch_with_its_own_index_is_not_held_to_the_generic_floor():
    assert _route_shell_masked(["gfx1200"], rocm_tag = "rocm6.0") is True


def _corroborated_on_wsl(
    stack,
    monkeypatch,
    *,
    nvidia: bool,
    rocm_sees_a_gpu: bool = False,
) -> bool:
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: rocm_sees_a_gpu)
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: [])
    monkeypatch.setattr(stack, "_is_wsl", lambda: True)
    monkeypatch.setattr(stack, "_wsl_rocm_runtime_present", lambda: True)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: nvidia)
    return stack._amd_hardware_is_corroborated()


def test_leftover_wsl_rocm_files_are_not_a_card_beside_an_nvidia_gpu(stack, monkeypatch):
    """/dev/dxg (also made by NVIDIA passthrough) and librocdxg (left by ROCm) name no vendor."""
    assert _corroborated_on_wsl(stack, monkeypatch, nvidia = True) is False


def test_the_same_wsl_box_with_no_nvidia_card_still_counts(stack, monkeypatch):
    assert _corroborated_on_wsl(stack, monkeypatch, nvidia = False) is True


def test_a_wsl_box_whose_runtime_names_an_agent_counts_beside_nvidia(stack, monkeypatch):
    assert _corroborated_on_wsl(stack, monkeypatch, nvidia = True, rocm_sees_a_gpu = True) is True


def _needs_repair_passes_the_nvidia_gate(stack, monkeypatch, *, viable: bool) -> bool:
    class _Reached(Exception):
        pass

    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "IS_LINUX", True)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack, "_TORCH_BACKEND", "rocm")
    monkeypatch.setattr(stack, "_explicit_rocm_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_explicit_torch_index_url", lambda: None)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_rocm_torch_explicitly_requested", lambda: True)
    monkeypatch.setattr(stack, "_forced_rocm_route_is_viable", lambda: viable)

    def _sentinel():
        raise _Reached

    monkeypatch.setattr(stack, "_visible_masks_select_no_gpu", _sentinel)
    try:
        assert stack._amd_torch_needs_dependency_pass() is False
    except _Reached:
        return True
    return False


def test_an_unroutable_request_does_not_bypass_the_nvidia_fast_path(stack, monkeypatch):
    assert _needs_repair_passes_the_nvidia_gate(stack, monkeypatch, viable = False) is False


def test_a_routable_request_still_bypasses_it(stack, monkeypatch):
    assert _needs_repair_passes_the_nvidia_gate(stack, monkeypatch, viable = True) is True


def test_an_unresolvable_mask_does_not_answer_for_the_next_host(stack, monkeypatch):
    assert (
        _viable_masked(stack, monkeypatch, devices = ["gfx1100", "gfx1010"], HIP_VISIBLE_DEVICES = "7")
        is False
    )
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1100")
    assert _viable_masked(stack, monkeypatch, devices = ["gfx1100", "gfx1010"]) is True


def test_a_rocr_ordinal_past_the_last_device_is_not_a_viable_route(stack, monkeypatch):
    assert (
        _viable_masked(stack, monkeypatch, devices = ["gfx1100", "gfx1010"], ROCR_VISIBLE_DEVICES = "7")
        is False
    )


def test_a_rocr_prefix_that_survives_is_still_a_viable_route(stack, monkeypatch):
    assert (
        _viable_masked(
            stack, monkeypatch, devices = ["gfx1100", "gfx1010"], ROCR_VISIBLE_DEVICES = "0,7"
        )
        is True
    )


def test_a_rocm_version_no_wheel_family_serves_is_not_a_viable_route(stack, monkeypatch):
    assert _viable_masked(stack, monkeypatch, devices = ["gfx908"], rocm = (5, 7)) is False


def test_the_same_arch_on_a_version_with_a_wheel_family_is_viable(stack, monkeypatch):
    assert _viable_masked(stack, monkeypatch, devices = ["gfx908"], rocm = (6, 4)) is True


def test_an_arch_the_generic_wheel_lacks_still_routes_on_an_old_version(stack, monkeypatch):
    assert _viable_masked(stack, monkeypatch, devices = ["gfx1103"], rocm = (5, 7)) is True


def test_the_route_test_does_not_read_the_hosts_rocm_version(stack, monkeypatch):
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda: None)
    assert _viable_masked(stack, monkeypatch, devices = ["gfx1100"]) is True


def test_a_declared_arch_does_not_answer_over_an_unresolvable_mask_in_python(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1100")
    assert (
        _viable_masked(stack, monkeypatch, devices = ["gfx1100", "gfx1010"], HIP_VISIBLE_DEVICES = "7")
        is False
    )


def test_a_declared_arch_over_a_mask_that_resolves_is_still_viable_in_python(stack, monkeypatch):
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = ["gfx1100", "gfx1010"],
            declared = "gfx1100",
            HIP_VISIBLE_DEVICES = "1",
        )
        is True
    )


_VAN_GOGH_PLUS_DGPU = "\n".join(
    [
        "_has_usable_nvidia_gpu() { return 0; }",
        "_has_amd_rocm_gpu() { return 0; }",
        "_probe_amd_gfx_arch() { printf '%s\\n' gfx1033 gfx1100; }",
        # The real map: without it gfx1033 has no family and the control passes regardless.
        '_amd_arch_index_family_for_gfx() { case "$1" in'
        " gfx1100) echo gfx110X-all ;; gfx1033) echo gfx103X-all ;; *) return 1 ;; esac; }",
        "_kfd_gfx_targets() { printf '%s\\n' gfx1033 gfx1100; }",
        "_infer_linux_amd_gfx_arch() { :; }",
        "_amd_gpu_present_via_pci() { return 0; }",
        "_detect_rocm_version_tag() { echo rocm7.0; }",
        "_amd_sole_index_arch() { :; }",
        "_amd_agreed_index_family() { :; }",
        "_rocm_sdk_install_hint() { echo ''; }",
        "nvidia-smi() { echo 'CUDA Version: 13.0'; }",
    ]
)


def test_the_bad_arch_gate_answers_for_the_selected_card_under_the_request(stack):
    out = _index_url("UNSLOTH_FORCE_ROCM_TORCH=1 HIP_VISIBLE_DEVICES=1", _VAN_GOGH_PLUS_DGPU)
    assert out.strip().endswith("/rocm7.0"), out


def test_the_same_request_selecting_the_deck_still_takes_the_cpu_index(stack):
    out = _index_url("UNSLOTH_FORCE_ROCM_TORCH=1 HIP_VISIBLE_DEVICES=0", _VAN_GOGH_PLUS_DGPU)
    assert out.strip().endswith("/cpu"), out


def test_the_presence_rule_is_unchanged_for_a_host_that_did_not_ask(stack):
    out = _index_url(
        "HIP_VISIBLE_DEVICES=1",
        _VAN_GOGH_PLUS_DGPU.replace(
            "_has_usable_nvidia_gpu() { return 0; }", "_has_usable_nvidia_gpu() { return 1; }"
        ),
    )
    assert out.strip().endswith("/cpu"), out


def test_a_repeated_rocr_ordinal_does_not_invent_a_device(stack, monkeypatch):
    """ROCr stops at a repeated ordinal (ROCR-Runtime amd_filter_device.h), so 0,0 is one device."""
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = ["gfx1100", "gfx1010"],
            ROCR_VISIBLE_DEVICES = "0,0",
            HIP_VISIBLE_DEVICES = "1",
        )
        is False
    )


def test_two_distinct_rocr_ordinals_still_expose_both_devices(stack, monkeypatch):
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = ["gfx1100", "gfx1010"],
            ROCR_VISIBLE_DEVICES = "1,0",
            HIP_VISIBLE_DEVICES = "1",
        )
        is True
    )


def test_the_rocr_subset_is_the_prefix_of_devices_the_mask_surfaces(stack, monkeypatch):
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising = False)
    _devices = ["gfx1100", "gfx1010", "gfx1201"]
    for _mask, _expected in (
        ("0,0", ["gfx1100"]),
        ("1,1,2", ["gfx1010"]),
        ("0,7,1", ["gfx1100"]),
        ("2,0", ["gfx1201", "gfx1100"]),
        ("7", _devices),
    ):
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", _mask)
        assert stack._rocr_visible_subset(list(_devices))[0] == _expected, _mask


def test_a_declared_arch_resolves_its_mask_against_the_unmasked_list(stack, monkeypatch):
    """rocminfo is the one probe that ROCR_VISIBLE_DEVICES renumbers."""
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = ["gfx1100", "gfx1010"],
            masked = ["gfx1010"],
            declared = "gfx1100",
            ROCR_VISIBLE_DEVICES = "1",
        )
        is True
    )


def test_the_same_declared_host_with_a_mask_past_its_last_device_still_declines(stack, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1100")
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = ["gfx1100", "gfx1010"],
            masked = [],
            ROCR_VISIBLE_DEVICES = "7",
        )
        is False
    )


def test_the_installer_stops_the_rocr_prefix_at_a_repeat_too():
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1010"],
            devices = ["gfx1100", "gfx1010"],
            ROCR_VISIBLE_DEVICES = "0,0",
            HIP_VISIBLE_DEVICES = "1",
        )
        is False
    )


def test_the_installer_still_exposes_both_devices_for_distinct_ordinals():
    assert (
        _route_shell_masked(
            ["gfx1100", "gfx1010"],
            devices = ["gfx1100", "gfx1010"],
            ROCR_VISIBLE_DEVICES = "1,0",
            HIP_VISIBLE_DEVICES = "1",
        )
        is True
    )


def test_the_installer_does_not_apply_the_repeat_rule_to_the_hip_layer():
    """The repeated-ordinal cutoff is ROCr's rule; clr documents none for HIP_VISIBLE_DEVICES."""
    assert (
        _route_shell_masked(
            ["gfx1010", "gfx1100"],
            devices = ["gfx1010", "gfx1100"],
            HIP_VISIBLE_DEVICES = "1,1",
        )
        is True
    )


def test_an_unresolvable_mask_on_an_inferred_host_is_not_a_detection_miss(stack, monkeypatch):
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = [],
            inferred = "gfx1100",
            HIP_VISIBLE_DEVICES = "1",
        )
        is False
    )


def test_the_same_inferred_host_without_a_mask_is_still_a_route(stack, monkeypatch):
    assert _viable_masked(stack, monkeypatch, devices = [], inferred = "gfx1100") is True


def test_the_same_inferred_host_selecting_its_only_card_is_still_a_route(stack, monkeypatch):
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = [],
            inferred = "gfx1100",
            HIP_VISIBLE_DEVICES = "0",
        )
        is True
    )


def test_the_installer_already_declines_that_mask():
    assert _route_shell_masked(["gfx1100"], devices = [], HIP_VISIBLE_DEVICES = "1") is False


def test_the_installer_still_routes_that_host_unmasked():
    assert _route_shell_masked(["gfx1100"], devices = []) is True


_UUID_MASK = "0,GPU-DEADBEEFDEADBEEF"


@pytest.mark.parametrize(
    "devices, viable",
    [(["gfx1010", "gfx1100"], False), (["gfx1100", "gfx1100"], True)],
    ids = ["unlike-adapters", "one-architecture"],
)
def test_a_uuid_in_the_rocr_mask_is_a_rejection_only_where_it_is_ambiguous(
    stack, monkeypatch, devices, viable
):
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = devices,
            ROCR_VISIBLE_DEVICES = _UUID_MASK,
            HIP_VISIBLE_DEVICES = "0",
        )
        is viable
    )


def test_the_named_arch_the_message_offers_resolves_the_ambiguity(stack, monkeypatch):
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = ["gfx1010", "gfx1100"],
            declared = "gfx1100",
            ROCR_VISIBLE_DEVICES = _UUID_MASK,
            HIP_VISIBLE_DEVICES = "0",
        )
        is True
    )


def test_the_ambiguity_flag_does_not_survive_the_next_host(stack, monkeypatch):
    monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = ["gfx1010", "gfx1100"],
            ROCR_VISIBLE_DEVICES = _UUID_MASK,
            HIP_VISIBLE_DEVICES = "0",
        )
        is False
    )
    assert _viable_masked(stack, monkeypatch, devices = ["gfx1100"]) is True


def test_an_integrated_gpu_enumerated_first_does_not_strand_the_discrete_card():
    assert _route_shell_masked(["gfx90c", "gfx1200"]) is True
    assert _route_target_masked(["gfx90c", "gfx1200"]) == "gfx1200"


def test_a_routable_integrated_gpu_still_yields_to_the_discrete_one():
    assert _route_target_masked(["gfx1036", "gfx1100"]) == "gfx1100"


def test_a_discrete_card_enumerated_first_is_left_alone():
    assert _route_target_masked(["gfx1200", "gfx90c"]) == "gfx1200"


def test_an_integrated_gpu_alone_is_still_declined():
    assert _route_shell_masked(["gfx90c"]) is False
    assert _route_target_masked(["gfx90c"]) == ""


def test_an_unroutable_sibling_does_not_rescue_an_unroutable_integrated_pick():
    assert _route_shell_masked(["gfx90c", "gfx1010"]) is False


def test_gfx906_is_not_a_candidate_for_the_swap():
    """gfx906 routes to rocm6.3 only as sole arch; rocm7.x wheels' BLAS lacks gfx906 kernels."""
    assert _route_target_masked(["gfx1036", "gfx906"]) == "gfx1036"


def test_a_pinned_host_keeps_the_device_the_user_named():
    assert _route_target_masked(["gfx90c", "gfx1200"], HIP_VISIBLE_DEVICES = "0") == ""
    assert _route_shell_masked(["gfx90c", "gfx1200"], HIP_VISIBLE_DEVICES = "0") is False


def _versionless_reroute_block() -> str:
    install_sh = Path(__file__).resolve().parents[3] / "install.sh"
    lines = install_sh.read_text(encoding = "utf-8").splitlines()
    start = lines.index("_amd_no_rocm_version_reroute=false")
    end = next(i for i in range(start, len(lines)) if lines[i] == "esac")
    return "\n".join(lines[start : end + 1])


def _reroute_family(physical: "list[str]", **mask: str) -> str:
    emit = 'printf "%s\\n" ' + " ".join(repr(a) for a in physical)
    script = "\n".join(
        [
            "_torch_index_pinned=false",
            "SKIP_TORCH=false",
            'TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"',
            f"_probe_amd_gfx_arch() {{ {emit}; }}",
            f"_kfd_gfx_targets() {{ {emit}; }}",
            "_infer_linux_amd_gfx_arch() { :; }",
            "_amd_gpu_present_via_pci() { return 0; }",
            "_has_amd_rocm_gpu() { return 0; }",
            "_has_usable_nvidia_gpu() { return 1; }",
            _shell_function("_rocm_torch_explicitly_requested"),
            *_wheel_route_defs(rocminfo = _fake_rocminfo(physical)),
            _shell_function("_nvidia_gpu_wins_over_amd"),
            _shell_function("_amd_probe_arches"),
            _shell_function("_amd_agreed_index_family"),
            _shell_function("_amd_sole_index_arch"),
            _shell_function("_hsa_spoofed_physical_gfx"),
            "_detect_rocm_version_tag() { :; }",
            _versionless_reroute_block(),
            'printf "%s" "${_amd_probed_family:-}"',
        ]
    )
    return _bash(script, env = _route_env(mask))


_DECK_PLUS_RDNA2 = ["gfx1033", "gfx1030"]


def test_the_versionless_reroute_keeps_the_family_the_request_selected():
    assert (
        _reroute_family(_DECK_PLUS_RDNA2, UNSLOTH_FORCE_ROCM_TORCH = "1", HIP_VISIBLE_DEVICES = "1")
        == "gfx103X-all"
    )


def test_the_same_request_selecting_the_deck_still_loses_the_family():
    assert (
        _reroute_family(_DECK_PLUS_RDNA2, UNSLOTH_FORCE_ROCM_TORCH = "1", HIP_VISIBLE_DEVICES = "0")
        == ""
    )


def test_the_presence_rule_still_holds_for_a_host_that_did_not_ask():
    assert _reroute_family(_DECK_PLUS_RDNA2, HIP_VISIBLE_DEVICES = "1") == ""


@pytest.mark.parametrize(
    "arch, declared, viable",
    [
        ("gfx1100", "gfx1100:sramecc-:xnack-", True),
        ("gfx1100", "gfx1100", True),
        ("gfx1010", "gfx1010:xnack-", False),
    ],
    ids = ["suffixed-routable", "bare-routable", "suffixed-unroutable"],
)
def test_a_feature_suffix_changes_the_spelling_and_not_the_answer(
    stack, monkeypatch, arch, declared, viable
):
    assert (
        _viable_masked(
            stack,
            monkeypatch,
            devices = [arch],
            inferred = declared,
            rocm = (0, 0),
            declared = declared,
        )
        is viable
    )


@pytest.mark.parametrize(
    "declared,family",
    [
        ("gfx1100", "gfx110X-all"),
        ("gfx1100:sramecc-:xnack-", "gfx110X-all"),
        ("gfx1151", "gfx1151"),
        ("gfx1151:xnack-", "gfx1151"),
    ],
)
def test_a_feature_suffix_routes_to_the_same_index_as_the_bare_arch(
    stack, monkeypatch, declared, family
):
    """Users paste rocminfo's suffixed gfx1100:sramecc-:xnack-, but arch tables key on the bare arch."""
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    url = stack._amd_arch_index_url(declared)
    assert url is not None and family in url


def test_a_suffixed_miscomputing_arch_is_still_refused(stack, monkeypatch):
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    assert stack._amd_arch_index_url("gfx1033") is None
    assert stack._amd_arch_index_url("gfx1033:xnack-") is None


def test_an_unknown_arch_is_still_unrouted(stack, monkeypatch):
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    assert stack._amd_arch_index_url("gfx1010") is None
    assert stack._amd_arch_index_url("gfx1010:xnack-") is None


def _bad_arch_verdict(
    *,
    declared: str,
    probed: str,
    request: str = "1",
) -> str:
    lines = (
        (Path(__file__).resolve().parents[3] / "install.sh")
        .read_text(encoding = "utf-8")
        .splitlines()
    )
    end = next(i for i, line in enumerate(lines) if "end of the miscomputing-arch gate" in line)
    # The gate's first statement, not its comment; walking back from `_amd_gfx_bad_arch=false` lands in the exemption.
    first = "_amd_gfx_gate_probe=$(_probe_amd_gfx_arch physical"
    start = next(i for i in range(end, 0, -1) if lines[i].strip().startswith(first))
    # Wrapped in a function: the lifted block ends in `return`, which bash refuses at top level.
    gate = "_gate() {\n" + "\n".join(lines[start:end]) + "\n}"
    script = "\n".join(
        [
            _shell_function("_rocm_torch_explicitly_requested"),
            *_wheel_route_defs(arch_family = False),
            "_amd_arch_index_family_for_gfx() { case $1 in gfx1030|gfx1033) echo gfx103X-all ;;"
            " gfx1100) echo gfx110X-all ;; *) return 1 ;; esac; }",
            "_has_usable_nvidia_gpu() { return 0; }",
            "_amd_gpu_present_via_pci() { return 0; }",
            f"_probe_amd_gfx_arch() {{ echo {probed}; }}",
            f"_kfd_gfx_targets() {{ echo {probed}; }}",
            f"_infer_linux_amd_gfx_arch() {{ echo {declared or probed}; }}",
            "_detect_rocm_version_tag() { echo rocm7.1; }",
            "_ensure_rocm_probe_env() { :; }",
            '_base="https://download.pytorch.org/whl"',
            f'_amd_gfx_probe="{probed}"',
            "_amd_request_has_a_wheel_route || true",
            gate,
            "_verdict=$(_gate || true)",
            'printf "%s\\n" "${_verdict:-kept}"',
        ]
    )
    env = _clean_env({"UNSLOTH_FORCE_ROCM_TORCH": request})
    if declared:
        env["UNSLOTH_ROCM_GFX_ARCH"] = declared
    out = _run_bash(script, env = env)
    return (out.stdout.strip().splitlines() or [""])[-1]


def test_a_declared_arch_cannot_exempt_a_physical_gfx1033():
    assert _bad_arch_verdict(declared = "gfx1030", probed = "gfx1033").endswith("/cpu")


def test_a_probed_target_still_exempts_a_routable_sibling():
    assert _bad_arch_verdict(declared = "", probed = "gfx1100") == "kept"


def test_the_gate_still_fires_with_no_request_at_all():
    assert _bad_arch_verdict(declared = "", probed = "gfx1033", request = "0").endswith("/cpu")


def _reroute_family_for_target(
    *,
    inventory: list,
    target: str,
    source: str,
    bad_arch: str = "false",
) -> str:
    lines = (
        (Path(__file__).resolve().parents[3] / "install.sh")
        .read_text(encoding = "utf-8")
        .splitlines()
    )
    # Lift from the bad-arch verdict: the gate clears the family before the target sets it.
    start = next(
        i
        for i, line in enumerate(lines)
        if line.strip() == 'if [ "$_amd_reroute_bad_arch" = true ]; then'
    )
    # Cut at the outer if's fi by indentation; the first bare fi is the inner one.
    indent = len(lines[start]) - len(lines[start].lstrip())
    closes = [
        i
        for i in range(start + 1, len(lines))
        if lines[i].strip() == "fi" and len(lines[i]) - len(lines[i].lstrip()) == indent
    ]
    block = "\n".join(lines[start : closes[1] + 1])
    script = "\n".join(
        [
            _shell_function("_amd_arch_index_family_for_gfx"),
            _shell_function("_amd_probe_arches"),
            _shell_function("_amd_agreed_index_family"),
            _shell_function("_amd_sole_index_arch"),
            f'_amd_probe_out="{chr(10).join(inventory)}"',
            '_amd_probed_family=$(_amd_agreed_index_family "$_amd_probe_out") || _amd_probed_family=""',
            '_amd_probed_gfx_first=$(_amd_sole_index_arch "$_amd_probe_out") || _amd_probed_gfx_first=""',
            f'_amd_reroute_target="{target}"',
            f'_AMD_REQUEST_TARGET_SOURCE="{source}"',
            f"_amd_reroute_bad_arch={bad_arch}",
            block,
            'printf "%s\\n" "${_amd_probed_family:-none}"',
        ]
    )
    return _bash(script)


@pytest.mark.parametrize(
    "inventory, target, source, family",
    [
        (["gfx1033", "gfx1100"], "gfx1100", "probe", "gfx110X-all"),
        (["gfx1033", "gfx1100"], "gfx1100", "declared", "none"),
        (["gfx1100", "gfx1101"], "gfx1100", "probe", "gfx110X-all"),
    ],
    ids = ["cross-family-probe", "cross-family-declared", "single-family"],
)
def test_the_versionless_reroute_family_comes_from_the_selected_card(
    inventory, target, source, family
):
    assert _reroute_family_for_target(inventory = inventory, target = target, source = source) == family


def test_a_disqualified_family_is_not_put_back_by_the_target():
    assert (
        _reroute_family_for_target(
            inventory = ["gfx1033"], target = "gfx1033", source = "probe", bad_arch = "true"
        )
        == "none"
    )


def _unreadable_version_host(stack, monkeypatch, gfx: str) -> None:
    _mixed_host(stack, monkeypatch, archs = [gfx], kfd = [gfx], rocm = None)


@pytest.mark.parametrize("gfx", ["gfx1102"])
def test_an_unreadable_version_is_judged_as_the_installer_judges_it(stack, monkeypatch, gfx):
    _unreadable_version_host(stack, monkeypatch, gfx)
    assert stack._forced_rocm_route_is_viable() is False


@pytest.mark.parametrize("gfx", ["gfx1151", "gfx1032", "gfx1200", "gfx1201"])
def test_an_unreadable_version_still_serves_the_arches_that_do_install(stack, monkeypatch, gfx):
    _unreadable_version_host(stack, monkeypatch, gfx)
    assert stack._forced_rocm_route_is_viable() is True


@pytest.mark.parametrize("gfx", ["gfx1102", "gfx1200", "gfx1201"])
def test_a_readable_version_still_routes_the_same_three_arches(stack, monkeypatch, gfx):
    _unreadable_version_host(stack, monkeypatch, gfx)
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda: (6, 4))
    assert stack._forced_rocm_route_is_viable() is True


def _declared_on_physical(stack, monkeypatch, *, declared: str, physical: list) -> bool:
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", declared)
    for _mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(_mask, raising = False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    monkeypatch.setattr(stack, "_is_wsl", lambda: False)
    monkeypatch.setattr(stack, "_linux_amd_display_device_present", lambda: True)
    monkeypatch.setattr(stack, "_physical_amd_gfx_archs", lambda: list(physical))
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: list(physical))
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda: (6, 4))
    monkeypatch.setattr(stack, "_explicit_rocm_torch_index_url", lambda: None)
    return stack._forced_rocm_route_is_viable()


def test_a_declared_arch_cannot_exempt_a_physical_gfx1033_in_python(stack, monkeypatch):
    assert (
        _declared_on_physical(
            stack, monkeypatch, declared = "gfx1030", physical = ["gfx1033", "gfx1100"]
        )
        is False
    )


def test_a_probe_resolved_target_still_exempts_the_same_host(stack, monkeypatch):
    monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    for _mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(_mask, raising = False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    monkeypatch.setattr(stack, "_is_wsl", lambda: False)
    monkeypatch.setattr(stack, "_linux_amd_display_device_present", lambda: True)
    monkeypatch.setattr(stack, "_infer_linux_amd_gfx_arch", lambda: None)
    monkeypatch.setattr(stack, "_physical_amd_gfx_archs", lambda: ["gfx1033", "gfx1100"])
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda: ["gfx1033", "gfx1100"])
    monkeypatch.setattr(
        stack, "_detect_amd_gfx_codes", lambda dedup = True, **k: ["gfx1033", "gfx1100"]
    )
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda: (6, 4))
    monkeypatch.setattr(stack, "_explicit_rocm_torch_index_url", lambda: None)
    assert stack._runtime_gfx_target(None)[0] == "gfx1100"
    assert stack._forced_rocm_route_is_viable() is True


def test_a_declaration_still_routes_where_no_bad_arch_is_present(stack, monkeypatch):
    assert (
        _declared_on_physical(
            stack, monkeypatch, declared = "gfx1030", physical = ["gfx1030", "gfx1100"]
        )
        is True
    )


def test_the_documented_strix_declaration_still_routes(stack, monkeypatch):
    assert (
        _declared_on_physical(stack, monkeypatch, declared = "gfx1100", physical = ["gfx1151"]) is True
    )


def _viability_across_the_install(stack, monkeypatch, gfx, installed):
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.delenv("UNSLOTH_ROCM_GFX_ARCH", raising = False)
    for _mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(_mask, raising = False)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    monkeypatch.setattr(stack, "_kfd_gfx_targets", lambda *a, **k: [gfx])
    monkeypatch.setattr(stack, "_detect_amd_gfx_codes", lambda *a, **k: [gfx])
    monkeypatch.setattr(stack, "_physical_amd_gfx_archs", lambda *a, **k: [gfx])
    monkeypatch.setattr(stack, "_infer_linux_amd_gfx_arch", lambda *a, **k: None)
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda *a, **k: None)
    for _pin in (
        "_explicit_rocm_torch_index_url",
        "_explicit_cuda_torch_index_url",
        "_explicit_cpu_torch_index_url",
        "_explicit_torch_index_url",
    ):
        monkeypatch.setattr(stack, _pin, lambda: None)
    monkeypatch.setattr(
        stack, "_probe_torch_runtime", lambda *a, **k: (True, True, installed, "", "")
    )
    return stack._forced_rocm_route_is_viable()


def test_the_route_is_still_viable_once_the_wheel_it_authorised_is_installed(stack, monkeypatch):
    before = _viability_across_the_install(stack, monkeypatch, "gfx950", "2.9.0+cu128")
    after = _viability_across_the_install(stack, monkeypatch, "gfx950", "2.11.0+rocm7.1")
    assert before is True, "the request never authorised the swap, so there is nothing to keep"
    assert after is True, "the request withdrew the route its own install created"


def test_an_installed_rocm_build_on_an_unroutable_card_is_still_not_a_route(stack, monkeypatch):
    assert _viability_across_the_install(stack, monkeypatch, "gfx1010", "2.11.0+rocm7.1") is False


def test_the_cuda_repair_still_stands_down_after_the_swap(stack, monkeypatch):
    calls = []
    monkeypatch.setattr(stack, "pip_install", lambda *a, **k: calls.append(a[:1]))
    monkeypatch.setattr(stack, "pip_install_try", lambda *a, **k: calls.append(a[:1]))
    monkeypatch.delenv("UNSLOTH_TORCH_BACKEND", raising = False)
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    _viability_across_the_install(stack, monkeypatch, "gfx950", "2.11.0+rocm7.1")
    stack._ensure_cuda_torch()
    assert not calls, f"the CUDA repair overwrote the requested ROCm build: {calls}"


def _inferred_install_args(stack, monkeypatch, arch):
    calls = []
    monkeypatch.setattr(stack, "pip_install", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(stack, "pip_install_try", lambda *a, **k: calls.append(a))
    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", arch)
    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    # ROCm wheels are x86_64 only; state the host since this is about arch spelling.
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: False)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: False)
    monkeypatch.setattr(
        stack, "_probe_torch_runtime", lambda *a, **k: (True, True, "2.9.0", "", "")
    )
    monkeypatch.setattr(stack, "_detect_rocm_version", lambda *a, **k: None)
    for _pin in ("_explicit_rocm_torch_index_url", "_explicit_torch_index_url"):
        monkeypatch.setattr(stack, _pin, lambda: None)
    stack._ensure_rocm_torch()
    return [a for a in (calls[0] if calls else ()) if isinstance(a, str) and a.startswith("torch")]


@pytest.mark.parametrize(
    "bare,suffixed",
    [("gfx1151", "gfx1151:xnack-"), ("gfx1200", "gfx1200:sramecc+:xnack-")],
)
def test_a_suffixed_arch_installs_the_same_pins_as_the_bare_one(stack, monkeypatch, bare, suffixed):
    assert _inferred_install_args(stack, monkeypatch, suffixed) == _inferred_install_args(
        stack, monkeypatch, bare
    )


def test_the_suffixed_arch_reaches_that_branch_at_all(stack, monkeypatch):
    assert _inferred_install_args(stack, monkeypatch, "gfx1151:xnack-")


@pytest.mark.parametrize("arch", ["gfx90a:sramecc+:xnack-", "gfx908:xnack-"])
def test_an_arch_outside_the_pin_table_is_still_bounded(stack, monkeypatch, arch):
    assert _inferred_install_args(stack, monkeypatch, arch) == list(
        stack._ROCM_ARCH_INDEX_TORCH_PKG_SPEC
    )


def test_an_arch_inside_the_pin_table_keeps_its_own_pins(stack, monkeypatch):
    assert _inferred_install_args(stack, monkeypatch, "gfx1151") == list(
        stack._WINDOWS_ROCM_TORCH_PKG_SPECS["gfx1151"]
    )


def _mask_probe_count(stack, monkeypatch, requested):
    probes = {"n": 0}

    def _counted(*a, **k):
        probes["n"] += 1
        return []

    monkeypatch.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1100")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    for mask in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(mask, raising = False)
    if requested:
        monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    else:
        monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    monkeypatch.setattr(stack, "_kfd_gfx_targets", _counted)
    monkeypatch.setattr(stack, "_detect_amd_gfx_codes", _counted)
    target = stack._runtime_gfx_target(None)[0]
    assert target == "gfx1100", target
    return probes["n"]


def test_a_declared_arch_under_a_mask_costs_no_probe_unless_asked(stack, monkeypatch):
    assert _mask_probe_count(stack, monkeypatch, requested = False) == 0


def test_the_host_that_did_ask_still_resolves_its_mask(stack, monkeypatch):
    assert _mask_probe_count(stack, monkeypatch, requested = True) > 0


def test_an_escaped_mask_is_not_decoded_into_an_ordinal(stack):
    """`awk -v vis=...` ESCAPE-PROCESSES its operand, so a literal four-character \061 arrived
    inside awk as the ordinal 1 and the shell half selected the second card."""
    script = "\n".join(
        [_shell_function("_amd_mask_survivors"), 'printf "%s" "$(_amd_mask_survivors "$1" "$2")"']
    )
    out = _run_bash(script, "gfx1010\ngfx1100", "\\061")
    assert out.returncode == 0, out.stderr
    assert out.stdout == "", f"an escaped ordinal resolved a device: {out.stdout!r}"
    os.environ["HIP_VISIBLE_DEVICES"] = "\\061"
    try:
        assert stack._hip_layer_mask_names_a_device(2) is False
    finally:
        os.environ.pop("HIP_VISIBLE_DEVICES", None)


def test_a_plain_ordinal_still_selects_its_device(stack):
    script = "\n".join(
        [_shell_function("_amd_mask_survivors"), 'printf "%s" "$(_amd_mask_survivors "$1" "$2")"']
    )
    out = _run_bash(script, "gfx1010\ngfx1100", "1")
    assert out.returncode == 0, out.stderr
    assert out.stdout == "gfx1100", out.stdout


def test_the_index_selector_does_not_inherit_a_previous_target(stack):
    selector = _shell_function("get_torch_index_url")
    assert '_AMD_REQUEST_TARGET_GFX=""' in selector.splitlines()[1] or any(
        line.strip() == '_AMD_REQUEST_TARGET_GFX=""' for line in selector.splitlines()[:12]
    ), "the selector must clear the published target on entry"
    assert any(
        line.strip() == '_AMD_REQUEST_TARGET_SOURCE=""' for line in selector.splitlines()[:12]
    ), "the selector must clear the target SOURCE on entry too"


@pytest.mark.parametrize(
    "miscomputing, viable",
    [(True, False), (False, True)],
    ids = ["every-arch-computes-wrong", "control-healthy-host"],
)
def test_a_host_gate_decides_when_no_probe_can_name_a_device(
    stack, monkeypatch, miscomputing, viable
):
    """With no resolved target (Deck without rocminfo), only _miscomputing_arch_host declines."""
    _mixed_host(
        stack, monkeypatch, request = False, archs = ["gfx1033"], devices = [], miscomputing = miscomputing
    )
    assert stack._forced_rocm_route_is_viable() is viable


@pytest.mark.parametrize(
    "request_set, sees_amd",
    [("", False), ("UNSLOTH_FORCE_ROCM_TORCH=1", True)],
    ids = ["default-nvidia-wins", "request-opens-the-probe"],
)
def test_the_shell_probe_hides_the_amd_card_until_it_is_asked(request_set, sees_amd):
    script = "\n".join(
        [
            _shell_function("_rocm_torch_explicitly_requested"),
            _shell_function("_ensure_rocm_probe_env"),
            _shell_function("_has_amd_rocm_gpu"),
            "_has_usable_nvidia_gpu() { return 0; }",
            'rocminfo() { echo "  Name:                    gfx1100"; }',
            f"{request_set} _has_amd_rocm_gpu && echo yes || echo no",
        ]
    )
    assert _bash(script, env = _clean_env()) == ("yes" if sees_amd else "no")


def _igpu_host(archs: "list[str]", *, nvidia: bool = True) -> str:
    listed = " ".join(archs)
    return "\n".join(
        [
            _MIXED_HOST,
            '_run_bounded() { "$@"; }',
            '_cap_cuda_family_for_pre_turing() { echo "$1"; }',
            f"_has_usable_nvidia_gpu() {{ return {0 if nvidia else 1}; }}",
            f"_probe_amd_gfx_arch() {{ printf '%s\\n' {listed}; }}",
            _shell_function("_amd_arch_index_family_for_gfx"),
            f"_kfd_gfx_targets() {{ printf '%s\\n' {listed}; }}",
            "_infer_linux_amd_gfx_arch() { :; }",
            "_amd_sole_index_arch() { :; }",
            "_amd_agreed_index_family() { :; }",
        ]
    )


@pytest.mark.parametrize(
    "archs, env, torch, nvidia, refused",
    [
        (["gfx1036"], {}, "2.13.0+cu130", True, True),
        (["gfx1103"], {}, "", True, True),
        (["gfx1036", "gfx1201"], {"CUDA_VISIBLE_DEVICES": "0"}, "2.13.0+cu130", True, True),
        (["gfx1036", "gfx1201"], {}, "2.13.0+cu130", True, False),
        (["gfx1036", "gfx1201"], {"CUDA_VISIBLE_DEVICES": "1"}, "2.13.0+cu130", True, False),
        (["gfx1036"], {"HIP_VISIBLE_DEVICES": "0"}, "2.13.0+cu130", True, False),
        (["gfx1036"], {"ROCR_VISIBLE_DEVICES": "0"}, "2.13.0+cu130", True, False),
        (["gfx1036"], {"UNSLOTH_ROCM_GFX_ARCH": "gfx1036"}, "2.13.0+cu130", True, False),
        (["gfx1036"], {}, "2.11.0+rocm7.1", True, False),
        (["gfx1036"], {}, "2.13.0+cpu", False, False),
    ],
    ids = [
        "lone-igpu",
        "fresh-install",
        "cuda-mask-on-igpu",
        "igpu-beside-dgpu",
        "cuda-mask-on-dgpu",
        "hip-mask",
        "rocr-mask",
        "declared-arch",
        "already-rocm",
        "apu-only",
    ],
)
def test_a_forced_swap_is_refused_only_for_an_unnamed_igpu(
    stack, monkeypatch, capsys, archs, env, torch, nvidia, refused
):
    exports = " ".join(f"{k}={v}" for k, v in {"UNSLOTH_FORCE_ROCM_TORCH": "1", **env}.items())
    stubs = _igpu_host(archs, nvidia = nvidia)
    setup = f"export {exports}; _PREV_TORCH_VER='{torch}';"
    shell = _index_url_run(setup, stubs)
    assert shell.returncode == 0, shell.stderr
    assert "command not found" not in shell.stderr
    assert shell.stdout.strip().endswith("/cu130" if refused else "/rocm7.0"), shell.stdout
    assert shell.stderr.count(f"integrated GPU {archs[0]}") == int(refused), shell.stderr
    assert _nvidia_wins(setup, stubs) is refused

    monkeypatch.setattr(stack, "_FORCE_IGPU_NOTED", False, raising = False)
    declared = env.get("UNSLOTH_ROCM_GFX_ARCH")
    masks = {k: v for k, v in env.items() if k != "UNSLOTH_ROCM_GFX_ARCH"}
    _mixed_host(
        stack, monkeypatch, archs = archs, masks = masks, declared = declared, torch = torch, nvidia = nvidia
    )
    assert stack._forced_rocm_route_is_viable() is not refused
    assert (f"integrated GPU {archs[0]}" in capsys.readouterr().out) is refused


def test_update_does_not_start_the_unnamed_igpu_swap(stack, monkeypatch):
    _mixed_host(stack, monkeypatch, archs = ["gfx1036"])
    assert not _reaches_the_version_probe(stack, monkeypatch)
    assert not stack._amd_torch_needs_dependency_pass()


@pytest.mark.parametrize("driver", [False, True])
def test_host_proc_inventory_alone_cannot_veto_container_amd(stack, monkeypatch, driver):
    probe = stack._has_usable_nvidia_gpu
    _mixed_host(stack, monkeypatch, archs = ["gfx1036"], torch = "")
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", probe)
    monkeypatch.setattr(stack, "_nvidia_smi_candidates", lambda: [])
    inventory = types.SimpleNamespace(source = "cuda", devices = [{}]) if driver else None
    monkeypatch.setattr(stack, "_nvidia_library_inventory", lambda: inventory)
    with monkeypatch.context() as proc:
        proc.setattr(stack.sys, "platform", "linux")
        proc.setattr(stack.os.path, "isdir", lambda path: path == "/proc/driver/nvidia/gpus")
        proc.setattr(stack.os, "listdir", lambda path: ["0000:01:00.0"])
        assert probe()
        python_amd = stack._forced_rocm_route_is_viable()

    stubs = "\n".join(
        [
            _igpu_host(["gfx1036"]),
            _shell_function("_cvd_hides_nvidia"),
            _shell_function("_has_usable_nvidia_gpu").replace("/proc/driver/nvidia/gpus", "."),
            '_run_bounded() { [ "$2" != -L ] && "$@"; }',
            f"_nvidia_library_inventory() {{ return {0 if driver else 1}; }}",
        ]
    )
    setup = "export UNSLOTH_FORCE_ROCM_TORCH=1;"
    shell_cuda = _nvidia_wins(setup, stubs)
    index = _index_url(setup, stubs).strip().rsplit("/", 1)[-1]
    assert (python_amd, shell_cuda, index) == (not driver, driver, "cu130" if driver else "rocm7.0")


def test_an_update_repairs_a_rocm_torch_that_cannot_import(stack, monkeypatch):
    _mixed_host(stack, monkeypatch, archs = ["gfx1036"], torch = "2.11.0+rocm7.1")
    monkeypatch.setattr(stack, "_probe_torch_runtime", lambda: (True, False, None, "", ""))
    assert stack._forced_rocm_route_is_viable() is True
