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
"""Opt-in UNSLOTH_FP16_INIT_SCALE: unset keeps torch's 2**16. Loaded via ast so it runs on CPU without unsloth."""

import ast
import math
import os
import pathlib
import types

import pytest

torch = pytest.importorskip("torch")
accelerate_utils = pytest.importorskip("accelerate.utils")
DistributedType = accelerate_utils.DistributedType

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_UTILS = _ROOT / "unsloth" / "models" / "_utils.py"
_RL = _ROOT / "unsloth" / "models" / "rl.py"
_NAME = "_unsloth_fp16_amp_init_scale"


def _load():
    tree = ast.parse(_UTILS.read_text(encoding = "utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == _NAME:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_TORCH_DEFAULT_INIT_SCALE" for t in node.targets
        ):
            keep.append(node)
    names = {n.name for n in keep if isinstance(n, ast.FunctionDef)}
    assert _NAME in names, f"{_NAME} missing from unsloth/models/_utils.py"
    ns = {"torch": torch, "os": os, "math": math, "__name__": "unsloth.models._utils"}
    exec(compile(ast.Module(body = keep, type_ignores = []), str(_UTILS), "exec"), ns)
    return ns


def _scaler(**kw):
    # A CPU GradScaler is the same exact type accelerate builds for CUDA (torch.amp.GradScaler).
    return torch.amp.GradScaler("cpu", **kw)


def _trainer(
    scaler,
    mixed_precision = "fp16",
    handler = None,
    dist = DistributedType.NO,
    procs = 1,
):
    acc = types.SimpleNamespace(
        scaler = scaler,
        mixed_precision = mixed_precision,
        scaler_handler = handler,
        distributed_type = dist,
        num_processes = procs,
    )
    return types.SimpleNamespace(accelerator = acc)


_ENV = "UNSLOTH_FP16_INIT_SCALE"
_DEFAULT = 2.0**16


@pytest.fixture(autouse = True)
def _no_env(monkeypatch):
    monkeypatch.delenv(_ENV, raising = False)


def _cases():
    """(trainer, scaler, guarded) for every guard: guarded=False must stay at 2**16 even with the env set."""
    sc = _scaler()
    yield _trainer(sc), sc, True
    sc = _scaler()
    yield _trainer(sc, dist = DistributedType.MULTI_GPU, procs = 2), sc, True
    for mp in ("bf16", "no", None):
        sc = _scaler()
        yield _trainer(sc, mixed_precision = mp), sc, False
    sc = _scaler()
    yield _trainer(sc, handler = object()), sc, False
    for dist in (DistributedType.DEEPSPEED, DistributedType.FSDP):
        sc = _scaler()
        yield _trainer(sc, dist = dist), sc, False

    class Sharded(torch.amp.GradScaler):
        pass

    sc = Sharded("cpu")
    yield _trainer(sc), sc, False
    sc = _scaler()
    sc.scale(torch.ones(()))
    yield _trainer(sc), sc, False
    saved = _scaler()
    saved.scale(torch.ones(()))
    sc = _scaler()
    sc.load_state_dict(saved.state_dict())
    tr = _trainer(sc)
    tr.state = types.SimpleNamespace(global_step = 500)
    yield tr, sc, False


def _scale_after(sc):
    sc.scale(torch.ones(()))
    return sc.get_scale()


def test_default_unset_keeps_torch_scale_everywhere():
    ns = _load()
    for tr, sc, _ in _cases():
        assert ns[_NAME](tr) is None
        assert _scale_after(sc) == _DEFAULT


@pytest.mark.parametrize("bad", ["0", "-8", "nan", "inf", "garbage", "  "])
def test_zero_or_invalid_env_untouched(monkeypatch, bad):
    ns = _load()
    monkeypatch.setenv(_ENV, bad)
    for tr, sc, _ in _cases():
        assert ns[_NAME](tr) is None
        assert _scale_after(sc) == _DEFAULT


def test_env_applies_only_to_guarded_cases(monkeypatch):
    ns = _load()
    monkeypatch.setenv(_ENV, "8192")
    for tr, sc, guarded in _cases():
        if guarded:
            assert ns[_NAME](tr) == 8192.0
            assert _scale_after(sc) == 8192.0
        else:
            assert ns[_NAME](tr) is None
            assert _scale_after(sc) == _DEFAULT


def test_env_leaves_user_init_scale(monkeypatch):
    ns = _load()
    monkeypatch.setenv(_ENV, "8192")
    sc = _scaler(init_scale = 2.0**20)
    assert ns[_NAME](_trainer(sc)) is None
    assert sc._init_scale == 2.0**20


def test_env_runs_once_per_scaler(monkeypatch):
    ns = _load()
    monkeypatch.setenv(_ENV, "8192")
    sc = _scaler()
    tr = _trainer(sc)
    assert ns[_NAME](tr) == 8192.0
    monkeypatch.setenv(_ENV, "1024")
    assert ns[_NAME](tr) is None
    assert sc._init_scale == 8192.0


def test_wired_into_compute_loss_and_rl_trainers():
    utils_src = _UTILS.read_text(encoding = "utf-8")
    tree = ast.parse(utils_src)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_pre_compute_loss"
    )
    calls = [
        n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert _NAME in calls
    # Before the fused CE reads the scaler (it scales in the forward).
    assert calls.index(_NAME) < calls.index("_unsloth_attach_accelerator_scaler")
    assert f"{_NAME}(self)" in _RL.read_text(encoding = "utf-8")
