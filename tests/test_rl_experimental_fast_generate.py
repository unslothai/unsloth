# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Online DPO / GKD rollouts on TRL >= 0.29 (trainers under trl.experimental) go through Unsloth's generation path:
PatchRL swaps their module's unwrap_model_for_generation, and their GenerationConfig keeps the KV cache under
gradient checkpointing. CPU only."""

import ast
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RL_REPLACEMENTS = ROOT / "unsloth" / "models" / "rl_replacements.py"


def _lift_use_cache_rewrite():
    tree = ast.parse(RL_REPLACEMENTS.read_text(encoding = "utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "rl_generation_config_use_cache":
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_GC_GATED_USE_CACHE" for t in node.targets
        ):
            body.append(node)
    assert len(body) == 2, "rl_generation_config_use_cache / _GC_GATED_USE_CACHE missing"
    namespace = {"re": re}
    exec(compile(ast.Module(body = body, type_ignores = []), str(RL_REPLACEMENTS), "exec"), namespace)
    return namespace["rl_generation_config_use_cache"]


def test_use_cache_rewrite_registered_for_online_dpo_and_gkd():
    text = RL_REPLACEMENTS.read_text(encoding = "utf-8")
    for trainer in ("online_dpo_trainer", "gkd_trainer"):
        assert f'RL_FUNCTIONS["{trainer}"].append(rl_generation_config_use_cache)' in text


# The three spellings TRL has used: Online DPO (dict), GKD >= 1.x (dict), GKD / Online DPO 0.x (keyword).
SPELLINGS = (
    '"use_cache": True if not self.args.gradient_checkpointing else False,',
    '"use_cache": False if args.gradient_checkpointing else True,',
    "use_cache=False if args.gradient_checkpointing else True,",
)


@pytest.mark.parametrize("line", SPELLINGS)
@pytest.mark.parametrize("env,want", [(None, True), ("1", True), ("0", False)])
def test_use_cache_kept_under_gradient_checkpointing(monkeypatch, line, env, want):
    rewrite = _lift_use_cache_rewrite()
    wrap = "{%s}" if line.startswith('"') else "dict(%s)"
    source = "def __init__(self, args):\n    kwargs = " + (wrap % line) + "\n    return kwargs\n"
    new = rewrite("__init__", source)
    assert "gradient_checkpointing else" not in new
    if env is None:
        monkeypatch.delenv("UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE", env)
    namespace = {"os": os}
    exec(new, namespace)

    class Args:
        def __init__(self, gradient_checkpointing):
            self.gradient_checkpointing = gradient_checkpointing

    class Self:
        def __init__(self, args):
            self.args = args

    on, off = Args(True), Args(False)
    assert namespace["__init__"](Self(on), on)["use_cache"] is want
    # Without checkpointing TRL already kept the cache, and so does the rewrite.
    assert namespace["__init__"](Self(off), off)["use_cache"] is True


def test_rewrite_leaves_other_functions_and_plain_false_alone():
    rewrite = _lift_use_cache_rewrite()
    other = 'def _generate(self):\n    g = {"use_cache": True if not self.args.gradient_checkpointing else False}\n'
    assert rewrite("_generate", other) == other
    fixed = 'def __init__(self, args):\n    g = {"use_cache": False}  # gradient_checkpointing\n'
    assert rewrite("__init__", fixed) == fixed


@pytest.mark.parametrize("trainer", ["online_dpo", "gkd"])
def test_rewrite_matches_installed_trl(trainer):
    if importlib.util.find_spec("trl") is None:
        pytest.skip("trl not installed")
    try:
        if importlib.util.find_spec(f"trl.experimental.{trainer}") is not None:
            module = __import__(f"trl.experimental.{trainer}.{trainer}_trainer", fromlist = ["x"])
        else:
            module = __import__(f"trl.trainer.{trainer}_trainer", fromlist = ["x"])
    except Exception as e:
        pytest.skip(f"cannot import TRL's {trainer} trainer: {e}")
    # TRL's own file: a conftest may already have swapped the class for Unsloth's.
    source = Path(module.__file__).read_text(encoding = "utf-8")
    if "gradient_checkpointing else" not in source:
        pytest.skip("this TRL does not gate use_cache on gradient checkpointing")
    new = _lift_use_cache_rewrite()("__init__", source)
    assert "gradient_checkpointing else" not in new
    assert "UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE" in new


_PROBE = textwrap.dedent(
    """
    import importlib, sys
    import unsloth
    from unsloth import FastLanguageModel
    from unsloth.models.rl import PatchRL
    PatchRL(FastLanguageModel)
    names = []
    for name in ("online_dpo", "gkd"):
        module = importlib.import_module(f"trl.experimental.{name}.{name}_trainer")
        names.append(getattr(module.unwrap_model_for_generation, "__qualname__", ""))
    print("QUALNAMES", "|".join(names))
    """
)


@pytest.mark.parametrize("env,swapped", [(None, True), ("0", False)])
def test_patch_rl_swaps_experimental_unwrap(env, swapped):
    if (
        importlib.util.find_spec("trl") is None
        or importlib.util.find_spec("trl.experimental.online_dpo") is None
    ):
        pytest.skip("needs TRL >= 0.29 (Online DPO under trl.experimental)")
    if importlib.util.find_spec("unsloth_zoo") is None:
        pytest.skip("unsloth_zoo not installed")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT), environment.get("PYTHONPATH", "")])
    environment.pop("UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE", None)
    # conftest refuses `import unsloth` on GPU-less runners; the probe needs only the CPU backend's import.
    environment.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    if env is not None:
        environment["UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE"] = env
    out = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env = environment,
        capture_output = True,
        text = True,
        timeout = 900,
        cwd = str(ROOT),
    )
    line = next((x for x in out.stdout.splitlines() if x.startswith("QUALNAMES")), None)
    assert line is not None, out.stderr[-2000:]
    for qualname in line.split(" ", 1)[1].split("|"):
        assert ("unsloth_unwrap_model_for_generation" in qualname) is swapped, qualname
