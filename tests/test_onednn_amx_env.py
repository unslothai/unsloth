# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""oneDNN stays below AMX on Windows machines that announce AMX but describe no tiles (0xC000001D otherwise)."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "_onednn_amx_env.py"


def _load():
    # By path: importing unsloth._onednn_amx_env would run unsloth/__init__.py (and import torch).
    spec = importlib.util.spec_from_file_location("_onednn_amx_env_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _machine(
    monkeypatch,
    saves,
    highest = 0x1C,
    palettes = 0,
):
    module = _load()
    monkeypatch.setattr(module.sys, "platform", "win32")
    monkeypatch.setattr(module, "_windows_saves_amx_state", lambda: saves)
    leaves = {0: highest, 0x1D: palettes}
    monkeypatch.setattr(module, "_cpuid_eax", lambda *names: [leaves[n] for n in names])
    return module


@pytest.mark.parametrize(
    "saves, highest, palettes, capped",
    [
        (True, 0x1C, 0, True),  # Xeon 8573C on windows-2022, 2026-12-24
        (True, 0x1C, 7, True),  # above the highest leaf the answer is another leaf's
        (True, 0x20, 0, True),
        (True, 0x20, 1, False),  # AMX that works keeps its speed
        (False, 0x1C, 0, False),  # the same processor with AMX hidden
        (False, 0x0D, 0, False),  # AMD
    ],
)
def test_only_amx_without_tiles_is_capped(monkeypatch, saves, highest, palettes, capped):
    env = {}
    assert _machine(monkeypatch, saves, highest, palettes).install(env) is capped
    assert env == ({"ONEDNN_MAX_CPU_ISA": "AVX512_CORE_FP16"} if capped else {})


@pytest.mark.parametrize("name", ["ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"])
def test_a_value_set_by_the_user_wins(monkeypatch, name):
    env = {name: "AVX2"}
    assert _machine(monkeypatch, True).install(env) is False
    assert env == {name: "AVX2"}


def test_other_systems_are_left_alone(monkeypatch):
    module = _machine(monkeypatch, True)
    monkeypatch.setattr(module.sys, "platform", "linux")
    env = {}
    assert module.install(env) is False and env == {}


def test_a_failing_check_changes_nothing(monkeypatch):
    module = _machine(monkeypatch, True)
    monkeypatch.setattr(module, "_cpuid_eax", lambda *names: 1 / 0)
    env = {}
    assert module.install(env) is False and env == {}


@pytest.mark.skipif(sys.platform != "win32", reason = "reads the Windows processor")
def test_the_real_processor_is_read():
    import platform

    if platform.machine().upper() != "AMD64":
        pytest.skip("x86-64 only")
    module = _load()
    highest, _ = module._cpuid_eax(0, 0x1D)
    assert 1 <= highest < 0x100
    assert module.amx_without_tiles() in (True, False)


@pytest.mark.skipif(sys.platform != "win32", reason = "the crash is Windows only")
def test_a_bfloat16_product_survives_on_this_machine():
    """Ends with 0xC000001D on an affected machine without the module."""
    pytest.importorskip("torch")
    code = (
        "import importlib.util, sys\n"
        "s = importlib.util.spec_from_file_location('m', sys.argv[1])\n"
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); m.install()\n"
        "import torch\n"
        "a = torch.ones(256, 256, dtype = torch.bfloat16)\n"
        "assert (a @ a == 256).all()\n"
        "print('ok')\n"
    )
    env = {
        k: v for k, v in os.environ.items() if k not in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")
    }
    out = subprocess.run(
        [sys.executable, "-c", code, str(MODULE)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", (
        hex(out.returncode & 0xFFFFFFFF),
        out.stderr,
    )


def test_studio_and_unsloth_run_it_before_torch():
    init = (ROOT / "unsloth" / "__init__.py").read_text(encoding = "utf-8")
    assert init.index("_keep_onednn_off_broken_amx()") < init.index("_configure_amdgpu_ids()")
    compat = (ROOT / "studio" / "backend" / "utils" / "subprocess_compat.py").read_text(
        encoding = "utf-8"
    )
    body = compat[compat.index("def survive_refused_windows_libraries") :]
    assert '"_onednn_amx_env"' in body and "module.install()" in body
