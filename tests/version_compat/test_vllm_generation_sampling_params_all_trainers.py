# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL >= 0.28 builds vLLM SamplingParams inside VLLMGeneration for GRPO, RLOO, Distillation and the
experimental RL trainers. Every generated Unsloth trainer that owns a VLLMGeneration must hand it the
user's args.vllm_sampling_params, or stop / min_p / ignore_eos / penalties are silently dropped."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_RL_PY = _ROOT / "unsloth" / "models" / "rl.py"
_ATTR = "_unsloth_vllm_sampling_params"


def _post_init_code():
    for node in ast.walk(ast.parse(_RL_PY.read_text(encoding = "utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _ATTR in node.value:
            return node.value
    raise AssertionError("vllm_sampling_params post-init code not found in rl.py")


def test_post_init_binds_user_sampling_params():
    user = object()
    trainer = SimpleNamespace(
        args = SimpleNamespace(vllm_sampling_params = user), vllm_generation = SimpleNamespace()
    )
    exec(_post_init_code(), {"self": trainer})
    assert getattr(trainer.vllm_generation, _ATTR) is user
    # Trainers without a VLLMGeneration (TRL < 0.28, use_vllm = False) are untouched.
    bare = SimpleNamespace(args = SimpleNamespace(vllm_sampling_params = user))
    exec(_post_init_code(), {"self": bare})
    assert not hasattr(bare, "vllm_generation")


_PROBE = r"""
import inspect, json, os, sys
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[1]))
from unsloth.models.rl import _patch_trl_rl_trainers
out = {}
for kind in ("grpo", "rloo", "distillation"):
    try:
        upstream = __import__("trl.trainer." + kind + "_trainer", fromlist = ["_"])
    except Exception as e:
        out[kind] = "absent"
        continue
    if "VLLMGeneration(" not in open(upstream.__file__, encoding = "utf-8").read():
        out[kind] = "no VLLMGeneration"
        continue
    _patch_trl_rl_trainers(kind + "_trainer")
    module = __import__("trl.trainer." + kind + "_trainer", fromlist = ["_"])
    trainer = [v for k, v in vars(module).items() if k.endswith("Trainer") and k.lower() == kind + "trainer"][0]
    assert "Unsloth" in trainer.__name__, trainer
    out[kind] = "_unsloth_vllm_sampling_params" in inspect.getsource(inspect.getmodule(trainer))
print("PROBE " + json.dumps(out))
"""


def test_every_vllm_generation_trainer_forwards_sampling_params(tmp_path):
    pytest.importorskip("trl")
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_DISABLE_CPU_FALLBACK"}
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    run = subprocess.run(
        [sys.executable, "-c", _PROBE, str(_ROOT)],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in run.stdout.splitlines() if l.startswith("PROBE ")]
    assert run.returncode == 0 and lines, run.stdout[-3000:] + run.stderr[-3000:]
    result = json.loads(lines[-1][len("PROBE ") :])
    built = {k: v for k, v in result.items() if isinstance(v, bool)}
    if not built:
        # TRL < 0.28 builds SamplingParams in the trainer itself (covered by the rl.py source replacement).
        pytest.skip(reason = f"this TRL builds no VLLMGeneration: {result}")
    assert all(built.values()), result
