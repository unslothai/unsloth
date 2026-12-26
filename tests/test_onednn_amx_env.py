# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "_onednn_amx_env.py"


def _load():
    spec = importlib.util.spec_from_file_location("_onednn_amx_env_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HYPER_V = ("Microsoft Corporation", "Virtual Machine")


def _machine(
    monkeypatch,
    saves,
    model = HYPER_V,
):
    module = _load()
    monkeypatch.setattr(module.sys, "platform", "win32")
    monkeypatch.setattr(module, "_windows_saves_amx_state", lambda: saves)
    monkeypatch.setattr(module, "_maker_and_model", lambda: model)
    return module


@pytest.mark.parametrize(
    "saves, model, capped",
    [
        (True, HYPER_V, True),
        (False, HYPER_V, False),
        (True, ("Dell Inc.", "Precision 7960 Tower"), False),
        (True, ("Microsoft Corporation", "Surface Laptop"), False),
    ],
)
def test_only_a_hyper_v_machine_with_amx_on_is_capped(monkeypatch, saves, model, capped):
    env = {}
    assert _machine(monkeypatch, saves, model).install(env) is capped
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
    monkeypatch.setattr(module, "_maker_and_model", lambda: 1 / 0)
    env = {}
    assert module.install(env) is False and env == {}


def test_no_machine_code_or_process_memory_calls():
    """Every Windows user gets this file, and antivirus software scores such calls."""
    text = MODULE.read_text(encoding = "utf-8")
    # In parts: scripts/lint_av_shapes.py refuses the whole names here too.
    for banned in (
        "Virtual" + "Alloc",
        "Virtual" + "Protect",
        "memmove",
        "CFUNCTYPE",
        "WriteProcess" + "Memory",
        "fromhex",
    ):
        assert banned not in text, banned


@pytest.mark.skipif(sys.platform != "win32", reason = "reads Windows")
def test_the_real_machine_is_read():
    module = _load()
    maker, model = module._maker_and_model()
    assert maker and model
    assert module.amx_cannot_be_trusted() in (True, False)


@pytest.mark.skipif(sys.platform != "win32", reason = "the crash is Windows only")
def test_a_bfloat16_product_survives_on_this_machine():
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


def test_eval_with_the_hf_backend_runs_it_before_lm_eval(monkeypatch):
    pytest.importorskip("typer")
    import importlib.util as util
    import unsloth_cli.commands.eval as evalmod

    ran = []

    def load(name, path):
        spec = util.spec_from_file_location(name, path)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            module.install = lambda: ran.append(Path(path))

        spec.loader.exec_module = exec_module
        return spec

    monkeypatch.setattr(evalmod, "spec_from_file_location", load)
    monkeypatch.setattr(evalmod.sys, "platform", "win32")
    evalmod._keep_onednn_off_broken_amx()
    assert ran == [MODULE]
    text = Path(evalmod.__file__).read_text(encoding = "utf-8")
    assert text.index("    _keep_onednn_off_broken_amx()\n") < text.index("    import lm_eval\n")
