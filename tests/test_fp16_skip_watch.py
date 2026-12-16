# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""float16 AMP skip watch: a run of GradScaler-skipped optimizer steps warns once instead of training nothing
silently. Loaded via ast so it runs on CPU without unsloth."""

import ast
import pathlib
import types

import pytest

torch = pytest.importorskip("torch")

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_UTILS = _ROOT / "unsloth" / "models" / "_utils.py"
_RL = _ROOT / "unsloth" / "models" / "rl.py"
_NAME = "_unsloth_fp16_skip_watch"


class _Log:
    def __init__(self):
        self.messages = []

    def warning(self, message, *args, **kwargs):
        self.messages.append(message)


def _load():
    tree = ast.parse(_UTILS.read_text(encoding = "utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == _NAME:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_FP16_SKIP_WARN_AFTER" for t in node.targets
        ):
            keep.append(node)
    assert _NAME in {
        n.name for n in keep if isinstance(n, ast.FunctionDef)
    }, f"{_NAME} missing from _utils.py"
    log = _Log()
    ns = {"torch": torch, "logger": log, "__name__": "unsloth.models._utils"}
    exec(compile(ast.Module(body = keep, type_ignores = []), str(_UTILS), "exec"), ns)
    return ns[_NAME], log


def _setup(init_scale = 2.0**16):
    watch, log = _load()
    scaler = torch.amp.GradScaler("cpu", init_scale = init_scale)
    trainer = types.SimpleNamespace(accelerator = types.SimpleNamespace(scaler = scaler))
    weight = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.SGD([weight], lr = 0.1)
    return watch, log, trainer, scaler, weight, optimizer


def _step(trainer, weight, optimizer, overflow):
    scaler = trainer.accelerator.scaler
    optimizer.zero_grad()
    x = torch.full((4,), float("inf") if overflow else 1.0)
    scaler.scale((weight * x).sum()).backward()
    scaler.step(optimizer)
    scaler.update()


def test_run_of_skipped_steps_warns_once():
    watch, log, trainer, scaler, weight, optimizer = _setup()
    assert watch(trainer) is scaler
    for _ in range(2):
        _step(trainer, weight, optimizer, overflow = True)
    assert log.messages == []
    _step(trainer, weight, optimizer, overflow = True)
    assert len(log.messages) == 1
    assert "skipped the last 3 optimizer steps" in log.messages[0]
    assert "UNSLOTH_FP16_INIT_SCALE" in log.messages[0]
    # Every step was skipped: the weights never moved.
    assert torch.equal(weight.detach(), torch.ones(4))
    _step(trainer, weight, optimizer, overflow = True)
    assert len(log.messages) == 1


def test_interrupted_skips_stay_quiet():
    watch, log, trainer, scaler, weight, optimizer = _setup()
    watch(trainer)
    for overflow in (True, True, False, True, True, False):
        _step(trainer, weight, optimizer, overflow)
    assert log.messages == []
    assert not torch.equal(weight.detach(), torch.ones(4))


def test_clean_steps_and_growth_stay_quiet():
    watch, log, trainer, scaler, weight, optimizer = _setup(init_scale = 4.0)
    scaler.set_growth_factor(2.0)
    scaler._growth_interval = 1
    watch(trainer)
    for _ in range(5):
        _step(trainer, weight, optimizer, overflow = False)
    assert log.messages == []
    assert scaler.get_scale() > 4.0


def test_non_finite_at_low_scale_is_called_out():
    watch, log, trainer, scaler, weight, optimizer = _setup(init_scale = 4.0)
    watch(trainer)
    for _ in range(4):
        _step(trainer, weight, optimizer, overflow = True)
    assert len(log.messages) == 2
    assert "a lower loss scale will not fix" in log.messages[1]


def test_wraps_once_and_skips_disabled_or_missing():
    watch, log, trainer, scaler, weight, optimizer = _setup()
    assert watch(trainer) is scaler
    wrapped = scaler.update
    assert watch(trainer) is None
    assert scaler.update is wrapped
    assert watch(types.SimpleNamespace()) is None
    assert watch(types.SimpleNamespace(accelerator = types.SimpleNamespace(scaler = None))) is None
    off = torch.amp.GradScaler("cpu", enabled = False)
    assert watch(types.SimpleNamespace(accelerator = types.SimpleNamespace(scaler = off))) is None
    assert "update" not in vars(off)


def test_wired_into_compute_loss_and_rl_trainers():
    tree = ast.parse(_UTILS.read_text(encoding = "utf-8"))
    pre = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_pre_compute_loss"
    )
    calls = {
        n.func.id for n in ast.walk(pre) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert _NAME in calls
    assert f"    {_NAME}(self)\\n" in _RL.read_text(encoding = "utf-8")


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GradScaler")
def test_cuda_judges_one_update_late_without_a_host_sync():
    watch, log = _load()
    scaler = torch.amp.GradScaler("cuda")
    trainer = types.SimpleNamespace(accelerator = types.SimpleNamespace(scaler = scaler))
    weight = torch.nn.Parameter(torch.ones(4, device = "cuda"))
    optimizer = torch.optim.AdamW([weight], lr = 0.1, fused = True)
    watch(trainer)
    for i in range(4):
        optimizer.zero_grad()
        x = torch.full((4,), float("inf"), device = "cuda")
        scaler.scale((weight * x).sum()).backward()
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            scaler.step(optimizer)
            scaler.update()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        # The third skip is read back at the fourth update().
        assert len(log.messages) == (1 if i == 3 else 0)
    assert "skipped the last 3 optimizer steps" in log.messages[0]
    assert torch.equal(weight.detach().cpu(), torch.ones(4))
