# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""The GRPO old / ref scoring forward must not run under the eager_on_recompile stance Unsloth's
inference forwards leave on.

The packing leak probe (two eval, no-grad logits forwards) runs inside the first scoring call and is
counted as inference, so Dynamo switched to eager_on_recompile right before the reference forward.
Every frame that forward had to compile then ran eagerly, while the policy forward (grad, training)
restored the default stance and compiled it. On gemma-3-1b-it flex attention ran its dense eager
reference for the reference logps and the fused kernel for the policy: a fresh adapter with
learning_rate 0 logged a step-1 KL of 6.1e-4 instead of 0."""

import ast
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
if not hasattr(torch.compiler, "set_stance"):
    pytest.skip("torch without compiler stances", allow_module_level = True)

import torch._dynamo.eval_frame as eval_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_REPLACEMENTS = REPO_ROOT / "unsloth" / "models" / "rl_replacements.py"
SRC = RL_REPLACEMENTS.read_text(encoding = "utf-8")
HELPER = "_unsloth_grpo_training_stance"


def _helper():
    node = next(
        (n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == HELPER),
        None,
    )
    assert node is not None, f"{HELPER} is missing from rl_replacements.py"
    namespace = {"torch": torch}
    exec(ast.get_source_segment(SRC, node), namespace)
    return namespace[HELPER]


@pytest.fixture
def zoo_stance():
    utils = pytest.importorskip("unsloth_zoo.temporary_patches.utils")
    for name in ("UNSLOTH_INFERENCE_RUNS", "unsloth_claim_eager_stance", "unsloth_owns_stance"):
        assert hasattr(utils, name), name
    saved_owned = list(utils.UNSLOTH_EAGER_STANCE_OWNED)
    saved_runs = utils.UNSLOTH_INFERENCE_RUNS[0]
    saved_stance = eval_frame._stance
    yield utils
    eval_frame._set_stance(saved_stance)
    utils.UNSLOTH_EAGER_STANCE_OWNED[:] = saved_owned
    utils.UNSLOTH_INFERENCE_RUNS[0] = saved_runs


def _claim_eager(utils):
    """What the generated inference forward does on its second no-grad logits call."""
    previous = eval_frame._stance
    torch.compiler.set_stance(stance = "eager_on_recompile", skip_guard_eval_unsafe = False)
    utils.unsloth_claim_eager_stance(eval_frame._stance, previous)
    utils.UNSLOTH_INFERENCE_RUNS[0] = 2
    return previous


def test_releases_unsloth_eager_stance(zoo_stance):
    previous = _claim_eager(zoo_stance)
    _helper()()
    assert eval_frame._stance.stance == "default"
    assert eval_frame._stance is previous
    assert not zoo_stance.unsloth_owns_stance(eval_frame._stance)
    assert zoo_stance.UNSLOTH_INFERENCE_RUNS[0] == 0


def test_eager_frame_compiles_after_release(zoo_stance):
    """The defect itself: under the left-over stance a new frame runs eagerly, after the reset it compiles."""
    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    @torch.compile(backend = backend, dynamic = False)
    def scale(x):
        return x * 2

    scale(torch.ones(3))
    assert len(frames) == 1
    _claim_eager(zoo_stance)
    scale(torch.ones(5))  # a new shape needs a recompile: eager_on_recompile runs it eagerly
    assert len(frames) == 1
    _helper()()
    scale(torch.ones(7))
    assert len(frames) == 2


def test_keeps_a_user_stance(zoo_stance):
    torch.compiler.set_stance(stance = "eager_on_recompile", skip_guard_eval_unsafe = False)
    user = eval_frame._stance
    zoo_stance.UNSLOTH_INFERENCE_RUNS[0] = 3
    _helper()()
    assert eval_frame._stance is user
    assert zoo_stance.UNSLOTH_INFERENCE_RUNS[0] == 3


def test_scoring_resets_after_the_leak_probe():
    """Called in the scoring function after the packing checks, and mirrored into the generated trainer."""
    start = SRC.index("def grpo_trainer__get_per_token_logps_and_entropies(")
    end = SRC.index("\ndef ", start + 1)
    body = SRC[start:end]
    probe = body.index("_unsloth_grpo_refuse_boundary_blind_packing(self, model)")
    reset = body.index(f"{HELPER}()")
    assert probe < reset
    assert body.index('os.environ["UNSLOTH_RETURN_HIDDEN_STATES"]', reset) > reset
    assert re.search(
        rf'RL_PRE_ITEMS\["grpo_trainer"\]\.append\(inspect\.getsource\({HELPER}\)\)', SRC
    )
