# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""GRPO / RLOO generation buffer position on resume: TRL 1.19's _prepare_inputs against a simulated Trainer loop (CPU)."""

import ast
import inspect
import re
import textwrap
from pathlib import Path

import pytest

RL_REPLACEMENTS = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"

# TRL 1.19.0 GRPOTrainer._prepare_inputs (RLOO's is the same apart from the vision helpers).
TRL_119_PREPARE_INPUTS = """
def _prepare_inputs(self, generation_batch):
    mode = "train" if self.model.training else "eval"
    if mode == "train":
        generate_every = self.args.steps_per_generation * self.num_iterations
        if self._step % generate_every == 0 or self._buffered_inputs is None:
            # self._buffered_inputs=None can occur when resuming from a checkpoint
            generation_batch = self._generate_and_score_completions(generation_batch)
            generation_batch = split_pixel_values_by_grid(generation_batch)
            generation_batch = shuffle_sequence_dict(generation_batch)
            generation_batches = split_tensor_dict(generation_batch, self.args.steps_per_generation)
            self._buffered_inputs = [unsplit_pixel_values_by_grid(batch) for batch in generation_batches]
        inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]
    else:
        inputs = self._generate_and_score_completions(generation_batch)
    return inputs
"""

TRL_FIXED_MARKER = "self._step = self.state.global_step * self.args.gradient_accumulation_steps"


def _load_replacer():
    src = RL_REPLACEMENTS.read_text(encoding = "utf-8")
    ns = {"re": re}
    wanted = {"grpo_trainer__prepare_inputs_resume_step", "_RESUME_GENERATION_STEP_ANCHOR"}
    for node in ast.parse(src).body:
        name = None
        if isinstance(node, ast.FunctionDef):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in wanted:
            exec(compile(ast.Module([node], []), str(RL_REPLACEMENTS), "exec"), ns)
    assert "grpo_trainer__prepare_inputs_resume_step" in ns
    return ns["grpo_trainer__prepare_inputs_resume_step"]


REPLACER = _load_replacer()


def _registered_for(trainer_file):
    src = RL_REPLACEMENTS.read_text(encoding = "utf-8")
    return f'RL_FUNCTIONS["{trainer_file}"].append(grpo_trainer__prepare_inputs_resume_step)' in src


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _compile(source):
    ns = {
        "split_pixel_values_by_grid": lambda b: b,
        "unsplit_pixel_values_by_grid": lambda b: b,
        "shuffle_sequence_dict": lambda b: b,
        "split_tensor_dict": lambda b, n: [{"block": b["block"], "slot": i} for i in range(n)],
    }
    exec(textwrap.dedent(source), ns)
    return ns["_prepare_inputs"]


def _simulate(
    prepare_inputs,
    ga,
    spg,
    ni,
    steps,
    resume_at = None,
    ignore_data_skip = False,
):
    """(global step, block, slot) per micro step; batches repeat spg * ni times like RepeatSampler."""
    gens = []

    def make_trainer():
        t = _Obj(
            model = _Obj(training = True),
            args = _Obj(
                steps_per_generation = spg,
                gradient_accumulation_steps = ga,
                ignore_data_skip = ignore_data_skip,
            ),
            num_iterations = ni,
            state = _Obj(global_step = 0),
            _step = 0,
            _buffered_inputs = None,
        )
        t._generate_and_score_completions = lambda b: (gens.append(b["block"]), b)[1]
        return t

    def batch(m):
        return {"block": m // (spg * ni)}

    out = []
    t = make_trainer()
    start = 0
    if resume_at is not None:
        for m in range(resume_at * ga):
            t.state.global_step = m // ga
            prepare_inputs(t, batch(m))
            t._step += 1
        t = make_trainer()
        t.state.global_step = resume_at
        start = 0 if ignore_data_skip else resume_at * ga
    for i, m in enumerate(range(start, start + (steps - (resume_at or 0)) * ga)):
        t.state.global_step = (resume_at or 0) + i // ga
        x = prepare_inputs(t, batch(m))
        out.append((t.state.global_step, x["block"], x["slot"]))
        t._step += 1
    return out, gens


def _installed_trl_sources():
    out = []
    try:
        from trl import GRPOTrainer
    except Exception:
        return out
    try:
        src = textwrap.dedent(inspect.getsource(GRPOTrainer._prepare_inputs))
    except Exception:
        return out
    out.append(src)
    return out


CONFIGS = [
    # num_iterations > 1
    dict(ga = 2, spg = 2, ni = 2, steps = 8, resume_at = 1),
    dict(ga = 2, spg = 2, ni = 2, steps = 8, resume_at = 3),
    dict(ga = 4, spg = 4, ni = 3, steps = 9, resume_at = 2),
    # steps_per_generation does not divide gradient_accumulation_steps
    dict(ga = 3, spg = 2, ni = 1, steps = 8, resume_at = 1),
    dict(ga = 4, spg = 3, ni = 1, steps = 8, resume_at = 2),
]


def test_replacer_registered_for_grpo_and_rloo():
    assert _registered_for("grpo_trainer")
    assert _registered_for("rloo_trainer")


def test_replacer_inserts_reset_once():
    patched = REPLACER("_prepare_inputs", TRL_119_PREPARE_INPUTS)
    assert patched.count(TRL_FIXED_MARKER) == 1
    assert "if self._buffered_inputs is None and not self.args.ignore_data_skip:" in patched
    assert patched.index(TRL_FIXED_MARKER) < patched.index("if self._step % generate_every == 0")
    ast.parse(textwrap.dedent(patched))


def test_replacer_noop_when_already_fixed_or_other_function():
    patched = REPLACER("_prepare_inputs", TRL_119_PREPARE_INPUTS)
    assert REPLACER("_prepare_inputs", patched) == patched
    assert REPLACER("training_step", TRL_119_PREPARE_INPUTS) == TRL_119_PREPARE_INPUTS
    no_buffer = "def _prepare_inputs(self, x):\n    return x\n"
    assert REPLACER("_prepare_inputs", no_buffer) == no_buffer


@pytest.mark.parametrize(
    "cfg", CONFIGS, ids = lambda c: "ga{ga}_spg{spg}_ni{ni}_resume{resume_at}".format(**c)
)
def test_resumed_run_matches_uninterrupted_with_fix(cfg):
    buggy = _compile(TRL_119_PREPARE_INPUTS)
    fixed = _compile(REPLACER("_prepare_inputs", TRL_119_PREPARE_INPUTS))
    steps = cfg["steps"]
    resume_at = cfg["resume_at"]
    kw = dict(ga = cfg["ga"], spg = cfg["spg"], ni = cfg["ni"], steps = steps)

    full, _ = _simulate(fixed, **kw)
    tail = [x for x in full if x[0] >= resume_at]
    resumed_fixed, _ = _simulate(fixed, resume_at = resume_at, **kw)
    resumed_buggy, _ = _simulate(buggy, resume_at = resume_at, **kw)
    assert resumed_fixed == tail
    assert resumed_buggy != tail


@pytest.mark.parametrize("cfg", CONFIGS, ids = lambda c: "ga{ga}_spg{spg}_ni{ni}".format(**c))
def test_fresh_run_identical_with_and_without_fix(cfg):
    buggy = _compile(TRL_119_PREPARE_INPUTS)
    fixed = _compile(REPLACER("_prepare_inputs", TRL_119_PREPARE_INPUTS))
    kw = dict(ga = cfg["ga"], spg = cfg["spg"], ni = cfg["ni"], steps = cfg["steps"])
    assert _simulate(fixed, **kw) == _simulate(buggy, **kw)


def test_ignore_data_skip_left_alone():
    buggy = _compile(TRL_119_PREPARE_INPUTS)
    fixed = _compile(REPLACER("_prepare_inputs", TRL_119_PREPARE_INPUTS))
    kw = dict(ga = 2, spg = 2, ni = 2, steps = 6, resume_at = 1, ignore_data_skip = True)
    assert _simulate(fixed, **kw) == _simulate(buggy, **kw)


@pytest.mark.parametrize("src", _installed_trl_sources() or [None], ids = ["installed_trl"])
def test_installed_trl_source(src):
    if src is None:
        pytest.skip("TRL not importable")
    patched = REPLACER("_prepare_inputs", src)
    if TRL_FIXED_MARKER in src:
        # This TRL restores the position itself: the replacer must leave it unchanged.
        assert patched == src
        return
    if "self._buffered_inputs is None" not in src:
        assert patched == src
        return
    assert patched.count(TRL_FIXED_MARKER) == 1
    ast.parse(patched)
