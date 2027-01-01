# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("_moe_router_options_worker.py")


pytestmark = pytest.mark.xdist_group("test_moe_router_options_at_load")


@pytest.fixture(scope = "module")
def loaded(tmp_path_factory):
    for name in ("torch", "trl", "unsloth_zoo", "transformers.models.qwen3_moe"):
        if (
            importlib.util.find_spec(name.split(".")[0]) is None
            or importlib.util.find_spec(name) is None
        ):
            pytest.skip(f"{name} not installed")
    env = dict(os.environ, UNSLOTH_COMPILE_LOCATION = str(tmp_path_factory.mktemp("compiled")))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    # A real load leaves transformers.Trainer patched, so it gets its own process.
    done = subprocess.run(
        [sys.executable, str(WORKER)], env = env, capture_output = True, text = True, timeout = 900
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
    log = done.stdout + done.stderr
    if not lines and "huggingface.co" in log and "connect" in log.lower():
        pytest.skip("could not fetch the tiny models")
    assert lines, log[-4000:]
    result = json.loads(lines[-1][len("RESULT ") :])
    assert Path(result["unsloth"]).is_relative_to(ROOT)
    return result


@pytest.mark.parametrize("coef", [0.02, 0])
@pytest.mark.parametrize("name", ["qwen3_moe", "qwen3_5_moe"])
def test_the_options_reach_the_model(loaded, name, coef):
    if importlib.util.find_spec(f"transformers.models.{name}") is None:
        pytest.skip(f"this transformers version has no {name}")
    got = loaded[f"{name}-{coef}"]
    if isinstance(got, str) and got.startswith("no card: "):
        pytest.skip(got)
    assert isinstance(got, dict), got
    assert got["logits"] is True
    assert got["config"] == got["model"] == coef
    assert got["aux"] > 0
    assert got["loss"] == pytest.approx(coef * got["aux"], abs = 1e-4)


def test_an_option_the_model_lacks_is_named(loaded):
    assert "`router_aux_loss_coef` cannot be set for glm4_moe" in loaded["refused"]
