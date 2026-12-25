# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""MLX installs must honor the platform, install mode, and supported versions."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
from packaging.requirements import Requirement

import install_python_stack as stack


class _BeforeExtras(Exception):
    pass


def _run_to_extras(
    monkeypatch,
    *,
    platform,
    skip_base,
    no_torch,
    shared_base = False,
    mlx_error = None,
    mlx_installable = True,
    engine_error = None,
):
    monkeypatch.setenv("SKIP_STUDIO_BASE", "1" if skip_base else "0")
    for name in ("STUDIO_LOCAL_REPO", "STUDIO_PACKAGE_NAME", "UNSLOTH_CI_SOURCE_OVERLAY"):
        monkeypatch.delenv(name, raising = False)
    for name, value in {
        "IS_WINDOWS": platform == "windows",
        "IS_LINUX": platform == "linux",
        "IS_MACOS": platform.startswith("macos"),
        "IS_MAC_ARM": platform == "macos_arm",
        "NO_TORCH": no_torch,
        "_rocm_windows_torch_installed": False,
    }.items():
        monkeypatch.setattr(stack, name, value)
    for name, value in {
        "_bootstrap_uv": True,
        "_shared_base_requirements": stack.REQ_ROOT / "base.txt" if shared_base else None,
        "_repair_duplicate_core_metadata": True,
        "_repair_damaged_core_payload": True,
        "_bitsandbytes_installed": False,
        "_has_usable_nvidia_gpu": True,
        "_ensure_cuda_torch": None,
        "_ensure_rocm_torch": None,
        "_ensure_xpu_torch": None,
        "_ensure_cpu_torch": None,
        "_ensure_xpu_triton": None,
        "run": None,
        # No-torch updates resolve the unsloth / unsloth-zoo pair against the package index;
        # keep these install-ordering cases offline (the resolver has its own tests).
        "_no_torch_pair": ("2026.11.1", "2026.11.1", 0),
        # The runner's own certifi / pip versions would otherwise decide whether a real install runs
        # (no uv on PATH: FileNotFoundError); the floor has its own tests in test_ca_trust_floor.py.
        "_trust_floor_specs": [],
        # Off macOS the floor would skip every case; it has its own tests.
        "_mlx_pins_are_installable": mlx_installable,
    }.items():
        monkeypatch.setattr(stack, name, Mock(return_value = value))
    monkeypatch.setattr(stack.install_manifest, "remove_manifest", Mock(return_value = True))
    monkeypatch.setattr(stack.install_manifest, "set_no_torch_marker", Mock())

    def record_install(label, *args, **kwargs):
        if label.startswith("Installing MLX") and mlx_error is not None:
            raise mlx_error
        if label.startswith("Installing the MLX image engine") and engine_error is not None:
            raise engine_error

    install = Mock(side_effect = record_install)
    monkeypatch.setattr(stack, "pip_install", install)
    progress = stack._progress

    steps: list[str] = []

    def stop_before_extras(label):
        if label == "unsloth extras":
            raise _BeforeExtras
        steps.append(label)
        progress(label)

    monkeypatch.setattr(stack, "_progress", stop_before_extras)
    with pytest.raises(_BeforeExtras):
        stack.install_python_stack()
    _run_to_extras.steps = steps
    _run_to_extras.engine_calls = [
        call
        for call in install.call_args_list
        if call.args[0].startswith("Installing the MLX image engine")
    ]
    return [call for call in install.call_args_list if call.args[0].startswith("Installing MLX")]


_LATEST_MLX = "0.33.0"


def _repair_specs():
    path = Path(stack.SCRIPT_DIR) / "backend" / "utils" / "mlx_repair.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    return next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_MLX_INSTALL_SPECS"
            for target in node.targets
        )
    )


# The MLX grammar engine slot (11d) runs after the harness stops; it shares the Apple Silicon gate.
_GRAMMAR_ENGINE_SLOT = 1
_HNSW_SLOT = 1


def _progress_calls(nodes) -> int:
    return sum(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_progress"
        for node in nodes
        for n in ast.walk(node)
    )


def _one_unconditional_progress(branch) -> bool:
    """The branch reaches exactly one _progress call, as a statement of its own, on every path."""
    direct = [
        stmt
        for stmt in branch
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "_progress"
    ]
    before = branch[: branch.index(direct[0])] if len(direct) == 1 else []
    exits = (ast.Return, ast.Raise, ast.Continue, ast.Break)
    return (
        len(direct) == 1
        and _progress_calls(branch) == 1
        and not any(isinstance(n, exits) for stmt in before for n in ast.walk(stmt))
    )


def test_the_grammar_engine_slot_and_step_share_the_apple_silicon_gate():
    source = Path(stack.__file__).read_text(encoding = "utf-8")
    lines = source.splitlines()
    install = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "install_python_stack"
    )
    # `if <gate>: base_total += 1  # MLX grammar engine ...`
    budget_gates = [
        node
        for node in ast.walk(install)
        if isinstance(node, ast.If)
        and len(node.body) == 1
        and isinstance(node.body[0], ast.AugAssign)
        and isinstance(node.body[0].target, ast.Name)
        and node.body[0].target.id == "base_total"
        and "# MLX grammar engine" in lines[node.body[0].lineno - 1]
    ]
    step_gates = [
        node
        for node in install.body
        if isinstance(node, ast.If)
        and '"MLX grammar engine' in (ast.get_source_segment(source, node) or "")
    ]
    assert len(budget_gates) == 1 and len(step_gates) == 1, "the budget line or step 11d moved"
    for gate in (budget_gates[0], step_gates[0]):
        assert isinstance(gate.test, ast.Name) and gate.test.id == "IS_MAC_ARM", ast.dump(gate.test)
    assert not step_gates[0].orelse, "a slot spent off Apple Silicon has no budget"
    (branch,) = step_gates[0].body
    assert isinstance(branch, ast.If) and branch.orelse, ast.dump(branch)
    assert _one_unconditional_progress(branch.body), ast.get_source_segment(source, branch)
    assert _one_unconditional_progress(branch.orelse), ast.get_source_segment(source, branch)


@pytest.mark.parametrize("platform", ["macos_arm", "macos_intel", "linux", "windows"])
@pytest.mark.parametrize("skip_base", [True, False], ids = ["fresh", "update"])
@pytest.mark.parametrize("no_torch", [False, True], ids = ["training", "gguf_only"])
@pytest.mark.parametrize("shared_base", [False, True], ids = ["empty_base", "shared_base"])
def test_mlx_install_respects_platform_mode_and_pins(
    monkeypatch, platform, skip_base, no_torch, shared_base
):
    # The repo's declared spec, not the installed zoo's narrowing (tested below).
    monkeypatch.setattr(stack, "_mlx_vlm_spec_for_installed_zoo", lambda: stack._MLX_VLM_SPEC)
    monkeypatch.setattr(stack, "_mlx_lm_spec_for_installed_zoo", lambda: stack._MLX_LM_SPEC)
    monkeypatch.setattr(stack, "_mlx_pins_for_installed_zoo", lambda: stack._MLX_PINS)
    calls = _run_to_extras(
        monkeypatch,
        platform = platform,
        skip_base = skip_base,
        no_torch = no_torch,
        shared_base = shared_base,
    )
    enabled = platform == "macos_arm"
    assert len(calls) == int(enabled)
    if platform.startswith("macos"):
        # Slots: no-torch runtime deps, two mac-arm (MLX step + re-resolve), diffusers 11c everywhere,
        # grammar engine 11d on Apple Silicon.
        assert stack._TOTAL == (
            (12 if skip_base and not shared_base else 13)
            + 1
            + 2 * int(enabled)
            + int(no_torch and not skip_base)
            + _GRAMMAR_ENGINE_SLOT * int(platform == "macos_arm")
            + _HNSW_SLOT
        )
    if enabled:
        # --upgrade-package takes a bare NAME, not a pin: skip its argument.
        args = list(calls[0].args[1:])
        pins = [
            arg
            for index, arg in enumerate(args)
            if not arg.startswith("-") and (index == 0 or args[index - 1] != "--upgrade-package")
        ]
        requirements = [Requirement(arg) for arg in pins]
        actual = {req.name: str(req.specifier) for req in requirements}
        expected = _repair_specs()
        # The installer's pin is chosen for the Python / macOS it was imported on, which this test does not mock.
        expected["mlx"] = expected["mlx-metal"] = f"=={stack._MLX_VERSION}"
        assert actual == {
            name: str(Requirement(name + spec).specifier) for name, spec in expected.items()
        }


@pytest.mark.parametrize("skip_base", [True, False], ids = ["fresh", "update"])
@pytest.mark.parametrize(
    "error", [SystemExit(7), KeyboardInterrupt()], ids = ["failed", "interrupted"]
)
def test_failed_mlx_install_stops_before_extras(monkeypatch, skip_base, error):
    write_manifest = Mock()
    monkeypatch.setattr(stack.install_manifest, "write_manifest", write_manifest)
    with pytest.raises(type(error)):
        _run_to_extras(
            monkeypatch, platform = "macos_arm", skip_base = skip_base, no_torch = False, mlx_error = error
        )
    write_manifest.assert_not_called()


@pytest.mark.parametrize(
    "returncodes", [(0,), (1, 0), (1, 7)], ids = ["uv", "pip_fallback", "both_fail"]
)
def test_mlx_command_preserves_pins_and_interpreter_on_fallback(monkeypatch, returncodes):
    with monkeypatch.context() as phase:
        call = _run_to_extras(phase, platform = "macos_arm", skip_base = True, no_torch = False)[0]
    monkeypatch.setattr(stack, "USE_UV", True)
    monkeypatch.setattr(stack, "UV_NEEDS_SYSTEM", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    monkeypatch.setattr(stack, "NO_TORCH", False)
    commands = []
    outcomes = iter(returncodes)

    def run(cmd, **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, next(outcomes), b"resolver failed")

    monkeypatch.setattr(stack.subprocess, "run", run)
    if returncodes[-1]:
        with pytest.raises(SystemExit) as exc:
            stack.pip_install(*call.args, **call.kwargs)
        assert exc.value.code == returncodes[-1]
    else:
        stack.pip_install(*call.args, **call.kwargs)
    assert len(commands) == len(returncodes)
    assert commands[0][:5] == ["uv", "pip", "install", "--python", sys.executable]
    if len(commands) > 1:
        assert commands[1][:4] == [sys.executable, "-m", "pip", "install"]
    args = list(call.args[1:])
    upgraded = {
        arg for index, arg in enumerate(args) if index and args[index - 1] == "--upgrade-package"
    }
    pins = {
        arg for index, arg in enumerate(args) if not arg.startswith("-") and arg not in upgraded
    }
    assert upgraded == {"mlx", "mlx-metal", "mlx-lm", "mlx-vlm"}
    for command in commands:
        assert pins <= set(command)
        assert "-c" in command
    # A dropped pip translation was a silent no-op; a bare uv --upgrade refetches ~60 MB per update.
    assert "--upgrade" not in commands[0]
    for name in upgraded:
        assert commands[0][commands[0].index("--upgrade-package") :].count(name) == 1
    if len(commands) > 1:
        assert "--upgrade" in commands[1]
        assert "--upgrade-package" not in commands[1]
        # ...and no project twice: pip refuses "mlx==0.32.3 mlx" with "Double requirement given".
        projects = [
            arg.split(";")[0].split("[")[0].split("=")[0].split("<")[0].split(">")[0].strip()
            for arg in commands[1]
            if arg and not arg.startswith("-") and arg != sys.executable
        ]
        assert len(projects) == len(set(projects)), projects


@pytest.mark.parametrize(
    "python_version, macos_major, installable",
    [
        ((3, 9, 6), 15, False),  # macOS ships 3.9; no release in the pinned set has a cp39 wheel
        ((3, 10, 0), 15, True),  # mlx-lm 0.32 requires Python 3.11; 3.10 resolves 0.31.3
        ((3, 12, 0), 13, False),  # Apple Silicon on Ventura: the pins are macosx_14_0 only
        ((3, 12, 0), 14, True),
        ((3, 12, 0), 26, True),
        # Unreadable version: skipping costs a launch, attempting costs the install.
        ((3, 12, 0), None, False),
        ((3, 9, 6), 13, False),
    ],
)
def test_mlx_pin_floor_matches_the_published_wheels(
    monkeypatch, python_version, macos_major, installable
):
    """The fallback pin, mlx 0.32.5, ships macosx_14_0_arm64 wheels, no sdist, and starts at cp310."""
    monkeypatch.setattr(stack.sys, "version_info", python_version)
    monkeypatch.setattr(stack, "_macos_release_major", Mock(return_value = macos_major))
    assert stack._mlx_pins_are_installable() is installable


def test_pin_floor_is_revisited_whenever_the_pins_move():
    """A pin bumped without its floor silently starts failing installs, so tie them here."""
    assert _repair_specs() == {
        "mlx": f"=={_LATEST_MLX}",
        "mlx-lm": ">=0.31.3,<=0.32.2",
        "mlx-vlm": ">=0.6.4,<=0.8.6",
    }
    assert (stack._MLX_MIN_PYTHON, stack._MLX_MIN_MACOS_MAJOR) == ((3, 10), 14)


@pytest.mark.parametrize("skip_base", [True, False], ids = ["fresh", "update"])
@pytest.mark.parametrize("shared_base", [False, True], ids = ["empty_base", "shared_base"])
def test_unsupported_apple_silicon_skips_mlx_without_failing_the_install(
    monkeypatch, skip_base, shared_base
):
    """Unsupported Apple Silicon skips MLX without failing the install; it stays chat-only."""
    calls = _run_to_extras(
        monkeypatch,
        platform = "macos_arm",
        skip_base = skip_base,
        no_torch = False,
        shared_base = shared_base,
        mlx_installable = False,
    )
    assert calls == []
    steps = _run_to_extras.steps
    assert "MLX stack (Apple Silicon)" not in steps
    assert "MLX stack (skipped, no wheel for this macOS or Python)" in steps
    # Skipped steps still spend their slots, including the re-resolve, 11c and 11d slots.
    assert (
        stack._TOTAL
        == (12 if skip_base and not shared_base else 13) + 1 + 2 + _GRAMMAR_ENGINE_SLOT + _HNSW_SLOT
    )


def test_supported_and_unsupported_hosts_share_one_progress_budget(monkeypatch):
    """Same total either way, so the bar cannot end short of its own total on an old Mac."""
    _run_to_extras(
        monkeypatch,
        platform = "macos_arm",
        skip_base = True,
        no_torch = False,
        mlx_installable = True,
    )
    supported = stack._TOTAL
    _run_to_extras(
        monkeypatch,
        platform = "macos_arm",
        skip_base = True,
        no_torch = False,
        mlx_installable = False,
    )
    assert stack._TOTAL == supported


def test_mlx_vlm_spec_is_intersected_with_the_installed_zoo(monkeypatch):
    """The MLX step runs before the core phase, and SKIP_STUDIO_BASE=1 skips that phase
    altogether, so a zoo predating the gated_delta_update fix would be left beside mlx-vlm
    0.7.1 and Qwen3.5 VLM training would raise TypeError at its first step."""
    import importlib.metadata

    monkeypatch.setattr(
        importlib.metadata,
        "requires",
        lambda _name: [
            'mlx==0.32.4; sys_platform == "darwin" and platform_machine == "arm64"',
            'mlx-vlm<0.7.0,>=0.4.4; sys_platform == "darwin" and platform_machine == "arm64"',
            'mlx-lm==0.31.3; sys_platform == "darwin" and platform_machine == "arm64"',
        ],
    )
    spec = stack._mlx_vlm_spec_for_installed_zoo()
    assert spec.startswith(stack._MLX_VLM_SPEC)
    assert "<0.7.0" in spec and "0.31.3" not in spec
    assert stack._mlx_lm_spec_for_installed_zoo() == f"{stack._MLX_LM_SPEC},==0.31.3"
    assert stack._mlx_pins_for_installed_zoo() == ("mlx==0.32.4", "mlx-metal==0.32.4")


@pytest.mark.parametrize(
    "declared",
    [None, ['mlx>=0.22.0; sys_platform == "darwin"'], ["mlx==0.32.*"], ["numpy"], ["mlx==0.32.2"]],
)
def test_mlx_pins_stay_ours_without_an_exact_zoo_pin(monkeypatch, declared):
    import importlib.metadata

    def _requires(_name):
        if declared is None:
            raise importlib.metadata.PackageNotFoundError("unsloth_zoo")
        return declared

    monkeypatch.setattr(importlib.metadata, "requires", _requires)
    assert stack._mlx_pins_for_installed_zoo() == stack._MLX_PINS


@pytest.mark.parametrize(
    "python_version, macos_major, expected",
    [
        ((3, 11, 0), 15, "0.33.0"),
        ((3, 13, 1), 26, "0.33.0"),
        ((3, 10, 14), 26, "0.32.5"),
        ((3, 12, 0), 14, "0.32.5"),
        ((3, 12, 0), None, "0.32.5"),
    ],
)
def test_mlx_pin_follows_the_published_wheels(monkeypatch, python_version, macos_major, expected):
    assert stack._MLX_PINS == (f"mlx=={stack._mlx_version()}", f"mlx-metal=={stack._mlx_version()}")
    monkeypatch.setattr(stack.sys, "version_info", python_version)
    monkeypatch.setattr(stack, "_macos_release_major", Mock(return_value = macos_major))
    assert stack._mlx_version() == expected


@pytest.mark.parametrize(
    "python_version, release, expected",
    [
        ("3.12.0", "25.5.0", "0.33.0"),
        ("3.12.0", "23.6.0", "0.32.5"),
        ("3.10.14", "25.5.0", "0.32.5"),
    ],
)
def test_mlx_pins_follow_the_zoo_pin_for_this_python_and_macos(
    monkeypatch, python_version, release, expected
):
    import importlib.metadata

    # unsloth-zoo's METADATA lines: the base pins, then the [mlx] extra's.
    monkeypatch.setattr(
        importlib.metadata,
        "requires",
        lambda _name: [
            'mlx==0.33.0; (sys_platform == "darwin" and platform_machine == "arm64") and python_version >= "3.11" and "23." not in platform_release',
            'mlx==0.32.5; (sys_platform == "darwin" and platform_machine == "arm64") and (python_version < "3.11" or "23." in platform_release)',
            'mlx==0.33.0; (python_version >= "3.11" and (sys_platform != "darwin" or "23." not in platform_release)) and extra == "mlx"',
            'mlx==0.32.5; (python_version < "3.11" or sys_platform == "darwin" and "23." in platform_release) and extra == "mlx"',
        ],
    )
    # packaging >= 26.3 caches the host environment on first use.
    monkeypatch.setitem(stack._APPLE_SILICON_MARKERS, "platform_release", release)
    monkeypatch.setitem(
        stack._APPLE_SILICON_MARKERS, "python_version", python_version.rsplit(".", 1)[0]
    )
    assert stack._mlx_pins_for_installed_zoo() == (f"mlx=={expected}", f"mlx-metal=={expected}")


def test_mlx_vlm_spec_is_unchanged_without_an_installed_zoo(monkeypatch):
    import importlib.metadata

    def _raise(_name):
        raise importlib.metadata.PackageNotFoundError("unsloth_zoo")

    monkeypatch.setattr(importlib.metadata, "requires", _raise)
    assert stack._mlx_vlm_spec_for_installed_zoo() == stack._MLX_VLM_SPEC


def test_an_mlx_lm_outside_the_installed_zoos_range_is_not_current(monkeypatch):
    monkeypatch.setattr(stack, "_exact_distribution_spec_is_installed", lambda _spec: True)
    monkeypatch.setattr(stack, "_mlx_closure_unmet", lambda: [])
    monkeypatch.setattr(stack, "_mlx_vlm_spec_for_installed_zoo", lambda: stack._MLX_VLM_SPEC)
    monkeypatch.setattr(stack, "_mlx_lm_spec_for_installed_zoo", lambda: stack._MLX_LM_SPEC)
    monkeypatch.setattr(stack, "_mlx_pins_for_installed_zoo", lambda: stack._MLX_PINS)
    monkeypatch.setattr(
        stack,
        "_installed_distribution_version",
        lambda name: "0.32.2" if name == "mlx-lm" else "0.7.8",
    )
    assert stack._mlx_stack_is_current() is True
    monkeypatch.setattr(
        stack, "_mlx_lm_spec_for_installed_zoo", lambda: f"{stack._MLX_LM_SPEC},==0.31.3"
    )
    assert stack._mlx_stack_is_current() is False


def test_the_skip_predicate_uses_the_narrowed_range(monkeypatch):
    """0.7.1 already installed beside a zoo declaring <0.7.0 must NOT read as current, or the
    step skips the install that would put mlx-vlm back where the zoo can drive it."""
    monkeypatch.setattr(stack, "_exact_distribution_spec_is_installed", lambda _spec: True)
    monkeypatch.setattr(
        stack,
        "_installed_distribution_version",
        lambda name: "0.32.2" if name == "mlx-lm" else "0.7.1",
    )
    monkeypatch.setattr(stack, "_mlx_closure_unmet", lambda: [])

    monkeypatch.setattr(stack, "_mlx_vlm_spec_for_installed_zoo", lambda: stack._MLX_VLM_SPEC)
    monkeypatch.setattr(stack, "_mlx_lm_spec_for_installed_zoo", lambda: stack._MLX_LM_SPEC)
    monkeypatch.setattr(stack, "_mlx_pins_for_installed_zoo", lambda: stack._MLX_PINS)
    assert stack._mlx_stack_is_current() is True

    monkeypatch.setattr(
        stack, "_mlx_vlm_spec_for_installed_zoo", lambda: f"{stack._MLX_VLM_SPEC},<0.7.0"
    )
    assert stack._mlx_stack_is_current() is False


def _zoo_spec_sequence(monkeypatch, specs):
    """_mlx_vlm_spec_for_installed_zoo answering differently before and after the core phase."""
    remaining = list(specs)

    def spec():
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    monkeypatch.setattr(stack, "_mlx_vlm_spec_for_installed_zoo", spec)
    monkeypatch.setattr(stack, "_mlx_lm_spec_for_installed_zoo", lambda: stack._MLX_LM_SPEC)
    monkeypatch.setattr(stack, "_mlx_pins_for_installed_zoo", lambda: stack._MLX_PINS)


def test_the_core_phase_upgrading_the_zoo_re_resolves_mlx(monkeypatch):
    """The MLX step runs before the core phase and honours the old zoo's range; without a re-resolve
    the narrower mlx-vlm stays for good, since 0.6.x satisfies _MLX_MIN_VERSIONS."""
    narrow = f"{stack._MLX_VLM_SPEC},<0.7.0"
    # Twice for the install step, then the widened answer after the core phase.
    _zoo_spec_sequence(monkeypatch, [narrow, narrow, stack._MLX_VLM_SPEC])
    calls = _run_to_extras(monkeypatch, platform = "macos_arm", skip_base = False, no_torch = False)
    assert len(calls) == 2
    assert "MLX stack (re-resolved for the new zoo)" in _run_to_extras.steps
    assert narrow in list(calls[0].args[1:])
    assert {stack._mlx_lm_spec_for_installed_zoo(), stack._MLX_VLM_SPEC} <= set(calls[1].args[1:])


def test_a_zoo_moving_only_its_mlx_lm_range_re_resolves_mlx(monkeypatch):
    _zoo_spec_sequence(monkeypatch, [stack._MLX_VLM_SPEC])
    narrow = f"{stack._MLX_LM_SPEC},==0.31.3"
    answers = [narrow, narrow, stack._MLX_LM_SPEC]
    monkeypatch.setattr(
        stack,
        "_mlx_lm_spec_for_installed_zoo",
        lambda: answers.pop(0) if len(answers) > 1 else answers[0],
    )
    calls = _run_to_extras(monkeypatch, platform = "macos_arm", skip_base = False, no_torch = False)
    assert len(calls) == 2
    assert narrow in list(calls[0].args[1:])
    assert stack._MLX_LM_SPEC in list(calls[1].args[1:])


def test_a_zoo_moving_only_its_mlx_pin_re_resolves_mlx(monkeypatch):
    _zoo_spec_sequence(monkeypatch, [stack._MLX_VLM_SPEC])
    old = ("mlx==0.32.4", "mlx-metal==0.32.4")
    answers = [old, old, stack._MLX_PINS]
    monkeypatch.setattr(
        stack,
        "_mlx_pins_for_installed_zoo",
        lambda: answers.pop(0) if len(answers) > 1 else answers[0],
    )
    calls = _run_to_extras(monkeypatch, platform = "macos_arm", skip_base = False, no_torch = False)
    assert len(calls) == 2
    assert set(old) <= set(calls[0].args[1:])
    assert set(stack._MLX_PINS) <= set(calls[1].args[1:])


def test_an_unchanged_zoo_does_not_re_resolve_mlx(monkeypatch):
    _zoo_spec_sequence(monkeypatch, [stack._MLX_VLM_SPEC])
    calls = _run_to_extras(monkeypatch, platform = "macos_arm", skip_base = False, no_torch = False)
    assert len(calls) == 1
    assert "MLX stack (zoo unchanged, skipped)" in _run_to_extras.steps


# ── Opt-in MLX image engine (mflux) ──────────────────────────────────────────


def test_mlx_image_engine_pins_leave_the_mlx_stack_alone():
    assert stack._MLX_PINS == (f"mlx=={stack._MLX_VERSION}", f"mlx-metal=={stack._MLX_VERSION}")
    names = {Requirement(spec).name.lower() for spec in stack._MLX_DIFFUSION_PINS}
    names |= {Requirement(spec).name.lower() for spec in stack._MLX_DIFFUSION_DEPS}
    assert names == {"mflux", "pillow", "piexif", "platformdirs", "toml"}
    # The heavy declared deps of mflux stay out: --no-deps plus this list is the whole install.
    assert not names & {
        "opencv-python",
        "opencv-python-headless",
        "matplotlib",
        "torch",
        "transformers",
        "mlx",
        "mlx-metal",
        "mlx-lm",
    }
    (pin,) = stack._MLX_DIFFUSION_PINS
    # The exact version the engine accepts at runtime, not a literal here that every mflux bump has to chase.
    version, compatible = _engine_mflux_versions()
    assert pin == f"mflux=={version}"
    assert version in compatible


def _engine_mflux_versions():
    """MFLUX_VERSION for this interpreter and MFLUX_COMPATIBLE_VERSIONS from the MLX engine, read from its source:
    the module needs numpy, which the installer tests do not."""
    path = (
        Path(stack.__file__).resolve().parent
        / "backend"
        / "core"
        / "inference"
        / "mlx_diffusion_convert.py"
    )
    values = {}
    for node in ast.parse(path.read_text(encoding = "utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            values[node.targets[0].id] = node.value
    pick = values["MFLUX_VERSION"]
    if isinstance(pick, ast.IfExp):  # "<new>" if sys.version_info >= (3, N) else "<old>"
        floor = ast.literal_eval(pick.test.comparators[0])
        pick = pick.body if sys.version_info >= floor else pick.orelse
    compatible = values["MFLUX_COMPATIBLE_VERSIONS"]
    return ast.literal_eval(pick), set(ast.literal_eval(compatible.args[0]))


@pytest.mark.parametrize("platform", ["macos_arm", "macos_intel", "linux", "windows"])
@pytest.mark.parametrize("no_torch", [False, True], ids = ["training", "gguf_only"])
def test_mlx_image_engine_installs_no_deps_only_where_the_mlx_stack_does(
    monkeypatch, platform, no_torch
):
    monkeypatch.setattr(stack, "_mlx_vlm_spec_for_installed_zoo", lambda: stack._MLX_VLM_SPEC)
    monkeypatch.setattr(stack, "_mlx_lm_spec_for_installed_zoo", lambda: stack._MLX_LM_SPEC)
    monkeypatch.setattr(stack, "_mlx_pins_for_installed_zoo", lambda: stack._MLX_PINS)
    monkeypatch.setattr(stack, "_mlx_diffusion_engine_is_current", lambda: False)
    _run_to_extras(monkeypatch, platform = platform, skip_base = True, no_torch = no_torch)
    calls = _run_to_extras.engine_calls
    assert len(calls) == int(platform == "macos_arm" and not no_torch)
    if calls:
        args = list(calls[0].args[1:])
        assert "--no-deps" in args
        specs = [arg for arg in args if not arg.startswith("-")]
        assert specs == [*stack._MLX_DIFFUSION_PINS, *stack._MLX_DIFFUSION_DEPS]
        assert not any("opencv" in arg or "matplotlib" in arg for arg in args)


def test_mlx_image_engine_skipped_off_the_wheel_floor(monkeypatch):
    monkeypatch.setattr(stack, "_mlx_diffusion_engine_is_current", lambda: False)
    _run_to_extras(
        monkeypatch, platform = "macos_arm", skip_base = True, no_torch = False, mlx_installable = False
    )
    assert _run_to_extras.engine_calls == []


@pytest.mark.skipif(sys.version_info < (3, 11), reason = "Pillow 13 needs Python 3.11")
def test_an_update_raises_an_old_pillow_once(monkeypatch):
    """An install from before the change has everything at its pin except Pillow 12.3.0."""
    installed = {"mflux": stack._MFLUX_PIN.partition("==")[2], "pillow": "12.3.0"}
    installed |= {"piexif": "1.1.3", "platformdirs": "4.3.8", "toml": "0.10.2"}
    monkeypatch.setattr(stack, "_installed_distribution_version", installed.get)
    monkeypatch.setattr(
        stack,
        "_exact_distribution_spec_is_installed",
        lambda spec: installed.get(spec.partition("==")[0]) == spec.partition("==")[2],
    )
    monkeypatch.setattr(stack, "_full_deps_requested", lambda: False)
    install = Mock(side_effect = lambda *a, **k: installed.update(pillow = "13.0.0"))
    monkeypatch.setattr(stack, "pip_install", install)
    stack._install_mlx_diffusion_engine()
    (call,) = install.call_args_list
    assert "--no-deps" in call.args
    (spec,) = [Requirement(a) for a in call.args if str(a).startswith("pillow")]
    assert spec.specifier.contains("13.0.0") and not spec.specifier.contains("12.3.0")
    stack._install_mlx_diffusion_engine()
    assert install.call_count == 1


def test_satisfied_mlx_image_engine_is_not_reinstalled(monkeypatch):
    monkeypatch.setattr(stack, "_mlx_diffusion_engine_is_current", lambda: True)
    monkeypatch.setattr(stack, "_full_deps_requested", lambda: False)
    _run_to_extras(monkeypatch, platform = "macos_arm", skip_base = True, no_torch = False)
    assert _run_to_extras.engine_calls == []


@pytest.mark.parametrize("skip_base", [True, False], ids = ["fresh", "update"])
def test_failed_mlx_image_engine_install_is_not_fatal(monkeypatch, skip_base):
    # The MLX stack still installs, and the pass carries on to the extras step.
    monkeypatch.setattr(stack, "_mlx_diffusion_engine_is_current", lambda: False)
    noted = Mock()
    monkeypatch.setattr(stack, "_note", noted)
    calls = _run_to_extras(
        monkeypatch,
        platform = "macos_arm",
        skip_base = skip_base,
        no_torch = False,
        engine_error = SystemExit(1),
    )
    assert calls and len(_run_to_extras.engine_calls) == 1
    assert any("mflux" in str(call.args[0]) for call in noted.call_args_list)


def test_mlx_image_engine_is_not_part_of_the_mlx_gate():
    # The self-heal and the chat-only gate judge mlx / mlx-lm / mlx-vlm only.
    assert "mflux" not in _repair_specs()
    source = (Path(stack.SCRIPT_DIR) / "backend" / "utils" / "mlx_repair.py").read_text(
        encoding = "utf-8"
    )
    assert "mflux" not in source
