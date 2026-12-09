# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Online DPO / GKD rollouts on TRL >= 0.29 use Unsloth's unwrap and keep the KV cache under checkpointing. CPU only."""

import ast
import copy
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
RL_PY = ROOT / "unsloth" / "models" / "rl.py"
RL_REPLACEMENTS = ROOT / "unsloth" / "models" / "rl_replacements.py"


def _top_level(path, names):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            body.append(node)
    return body


def _lift_use_cache_rewrite():
    body = _top_level(RL_REPLACEMENTS, ("rl_generation_config_use_cache", "_GC_GATED_USE_CACHE"))
    assert len(body) == 2, "rl_generation_config_use_cache / _GC_GATED_USE_CACHE missing"
    namespace = {"re": re}
    exec(compile(ast.Module(body = body, type_ignores = []), str(RL_REPLACEMENTS), "exec"), namespace)
    return namespace["rl_generation_config_use_cache"]


def _production_experimental(name):
    """Mirror of rl.py's _import_trl_experimental_trainers: the module PatchRL would swap, or None."""
    if (
        importlib.util.find_spec("trl") is None
        or importlib.util.find_spec("trl.experimental") is None
    ):
        return None
    import trl.trainer

    if f"{name}_trainer" in set(dir(trl.trainer)):
        return None
    if importlib.util.find_spec(f"trl.experimental.{name}") is None:
        return None
    return importlib.util.find_spec(f"trl.experimental.{name}.{name}_trainer")


def test_flag_read_once_and_shared():
    body = _top_level(RL_REPLACEMENTS, ("_EXPERIMENTAL_FAST_GENERATE",))
    assert len(body) == 1
    for env, want in ((None, True), ("1", True), ("0", False)):
        environ = {} if env is None else {"UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE": env}
        namespace = {"os": SimpleNamespace(environ = environ)}
        exec(
            compile(ast.Module(body = body, type_ignores = []), str(RL_REPLACEMENTS), "exec"), namespace
        )
        assert namespace["_EXPERIMENTAL_FAST_GENERATE"] is want
    text = RL_REPLACEMENTS.read_text(encoding = "utf-8")
    for trainer in ("online_dpo_trainer", "gkd_trainer"):
        assert f'RL_FUNCTIONS["{trainer}"].append(rl_generation_config_use_cache)' in text
    assert "from unsloth.models.rl_replacements import _EXPERIMENTAL_FAST_GENERATE" in text
    # PatchRL uses the imported value, never a second read of the variable.
    rl = RL_PY.read_text(encoding = "utf-8")
    assert "_EXPERIMENTAL_FAST_GENERATE," in rl
    assert (
        'UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE"' not in rl
        and "UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE'" not in rl
    )


# The three spellings TRL has used: Online DPO (dict), GKD >= 1.x (dict), GKD / Online DPO 0.x (keyword).
SPELLINGS = (
    '"use_cache": True if not self.args.gradient_checkpointing else False,',
    '"use_cache": False if args.gradient_checkpointing else True,',
    "use_cache=False if args.gradient_checkpointing else True,",
)


@pytest.mark.parametrize("line", SPELLINGS)
@pytest.mark.parametrize("flag", [True, False])
def test_use_cache_kept_under_gradient_checkpointing(line, flag):
    wrap = "{%s}" if line.startswith('"') else "dict(%s)"
    source = "def __init__(self, args):\n    kwargs = " + (wrap % line) + "\n    return kwargs\n"
    new = _lift_use_cache_rewrite()("__init__", source)
    assert "gradient_checkpointing else" not in new
    namespace = {"_EXPERIMENTAL_FAST_GENERATE": flag}
    exec(new, namespace)

    class Args:
        def __init__(self, gradient_checkpointing):
            self.gradient_checkpointing = gradient_checkpointing

    class Self:
        def __init__(self, args):
            self.args = args

    on, off = Args(True), Args(False)
    assert namespace["__init__"](Self(on), on)["use_cache"] is flag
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
    spec = None
    if importlib.util.find_spec("trl.experimental") is not None:
        if importlib.util.find_spec(f"trl.experimental.{trainer}") is not None:
            spec = importlib.util.find_spec(f"trl.experimental.{trainer}.{trainer}_trainer")
    if spec is None:
        spec = importlib.util.find_spec(f"trl.trainer.{trainer}_trainer")
    if spec is None or spec.origin is None:
        pytest.skip(f"TRL ships no {trainer} trainer source")
    # The file, not the class: a conftest may already have swapped the class.
    source = Path(spec.origin).read_text(encoding = "utf-8")
    if "gradient_checkpointing else" not in source:
        pytest.skip("this TRL does not gate use_cache on gradient checkpointing (a legacy shim)")
    new = _lift_use_cache_rewrite()("__init__", source)
    assert "gradient_checkpointing else" not in new
    assert "_EXPERIMENTAL_FAST_GENERATE" in new


def _lift_from_patch_rl(name, namespace):
    tree = ast.parse(RL_PY.read_text(encoding = "utf-8"))
    scope = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "PatchRL")
    node = next(n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body = [node], type_ignores = []), str(RL_PY), "exec"), namespace)
    return namespace[name]


class _Model:
    def __init__(self, training):
        self.training = training
        self.config = SimpleNamespace(use_cache = True)
        self.gradient_checkpointing = False

    def modules(self):
        return [self]

    def generate(self, *args, **kwargs):
        return None

    def train(self, mode = True):
        self.training = mode
        return self


def _experimental_unwrap(calls):
    @contextmanager
    def trl_unwrap(model, *args, **kwargs):
        calls.append("trl")
        yield model

    def for_training(model, use_gradient_checkpointing):
        # As FastLanguageModel.for_training: training mode, cache off.
        calls.append("for_training")
        model.training = True
        model.config.use_cache = False

    @contextmanager
    def rl_generation():
        yield

    namespace = {
        "contextmanager": contextmanager,
        "unwrap_model_for_generation": trl_unwrap,
        "FastLanguageModel": SimpleNamespace(
            for_inference = lambda model: calls.append("for_inference"), for_training = for_training
        ),
        "copy": copy,
        "inspect": inspect,
        "torch": pytest.importorskip("torch"),
        "_decode_graphs": SimpleNamespace(
            rl_generation = rl_generation, release_for_training = lambda model: None
        ),
        "_caller_sampling_only": lambda model, kwargs: kwargs,
    }
    _lift_from_patch_rl("unsloth_unwrap_model_for_generation", namespace)
    return _lift_from_patch_rl("unsloth_unwrap_model_for_generation_experimental", namespace)


def test_eval_mode_teacher_keeps_mode_and_cache():
    # GKD's frozen teacher (seq_kd, lmbda=0) and SDFT evaluation enter in eval mode.
    calls = []
    teacher = _Model(training = False)
    with _experimental_unwrap(calls)(teacher) as unwrapped:
        assert unwrapped is teacher
    assert calls == ["trl"]
    assert teacher.training is False
    assert teacher.config.use_cache is True


def test_training_rollout_takes_unsloth_path():
    calls = []
    student = _Model(training = True)
    with _experimental_unwrap(calls)(student):
        pass
    assert calls == ["trl", "for_inference", "for_training"]


_PROBE = textwrap.dedent(
    """
    import importlib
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
    if any(_production_experimental(name) is None for name in ("online_dpo", "gkd")):
        pytest.skip(
            "Online DPO and GKD are not both discovered under trl.experimental (TRL < 0.29 or shims)"
        )
    if importlib.util.find_spec("unsloth_zoo") is None:
        pytest.skip("unsloth_zoo not installed")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT), environment.get("PYTHONPATH", "")])
    environment.pop("UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE", None)
    # conftest refuses `import unsloth` on GPU-less runners.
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
