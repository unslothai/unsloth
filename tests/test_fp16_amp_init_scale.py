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
"""Native fp16 AMP: Unsloth starts accelerate's GradScaler below torch's 2**16 before the first scale(),
and leaves bf16, explicit user scalers, started scalers, and DeepSpeed / FSDP scaling alone. Loaded from
the source with ast so the test runs on CPU without importing unsloth."""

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
            isinstance(t, ast.Name)
            and t.id in ("_FP16_AMP_DEFAULT_INIT_SCALE", "_TORCH_DEFAULT_INIT_SCALE")
            for t in node.targets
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


@pytest.fixture(autouse = True)
def _no_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FP16_INIT_SCALE", raising = False)


def test_fp16_default_scaler_starts_lower():
    ns = _load()
    sc = _scaler()
    assert sc.get_scale() == 2.0**16
    value = ns[_NAME](_trainer(sc))
    assert value == ns["_FP16_AMP_DEFAULT_INIT_SCALE"]
    assert 2.0**10 <= value < 2.0**16
    # The lazily built scale picks it up on the first scale() call.
    sc.scale(torch.ones(()))
    assert sc.get_scale() == value


def test_runs_once_per_scaler():
    ns = _load()
    sc = _scaler()
    tr = _trainer(sc)
    assert ns[_NAME](tr) is not None
    assert ns[_NAME](tr) is None


def test_bf16_and_no_amp_untouched():
    ns = _load()
    for mp in ("bf16", "no", None):
        sc = _scaler()
        assert ns[_NAME](_trainer(sc, mixed_precision = mp)) is None
        assert sc._init_scale == 2.0**16


def test_explicit_user_settings_respected():
    ns = _load()
    # GradScalerKwargs passed to the Accelerator.
    sc = _scaler()
    assert ns[_NAME](_trainer(sc, handler = object())) is None
    assert sc._init_scale == 2.0**16
    # A user scaler with its own init_scale.
    sc = _scaler(init_scale = 2.0**20)
    assert ns[_NAME](_trainer(sc)) is None
    assert sc._init_scale == 2.0**20
    # A scaler that already ran (resume, or set up by the user).
    sc = _scaler()
    sc.scale(torch.ones(()))
    assert ns[_NAME](_trainer(sc)) is None
    assert sc.get_scale() == 2.0**16


def test_resumed_checkpoint_scale_kept():
    ns = _load()
    saved = _scaler()
    saved.scale(torch.ones(()))
    sc = _scaler()
    sc.load_state_dict(saved.state_dict())
    tr = _trainer(sc)
    tr.state = types.SimpleNamespace(global_step = 500)
    assert ns[_NAME](tr) is None
    sc.scale(torch.ones(()))
    assert sc.get_scale() == 2.0**16
    # A fresh run at step 0 still starts lower.
    sc = _scaler()
    tr = _trainer(sc)
    tr.state = types.SimpleNamespace(global_step = 0)
    assert ns[_NAME](tr) == ns["_FP16_AMP_DEFAULT_INIT_SCALE"]


def test_deepspeed_fsdp_and_subclasses_untouched():
    ns = _load()
    for dist in (DistributedType.DEEPSPEED, DistributedType.FSDP):
        sc = _scaler()
        assert ns[_NAME](_trainer(sc, dist = dist)) is None
        assert sc._init_scale == 2.0**16

    class Sharded(torch.amp.GradScaler):
        pass

    sc = Sharded("cpu")
    assert ns[_NAME](_trainer(sc)) is None
    assert sc._init_scale == 2.0**16


def test_env_switch(monkeypatch):
    ns = _load()
    monkeypatch.setenv("UNSLOTH_FP16_INIT_SCALE", "0")
    sc = _scaler()
    assert ns[_NAME](_trainer(sc)) is None
    assert sc._init_scale == 2.0**16
    monkeypatch.setenv("UNSLOTH_FP16_INIT_SCALE", "4096")
    sc = _scaler()
    assert ns[_NAME](_trainer(sc)) == 4096.0
    assert sc._init_scale == 4096.0
    monkeypatch.setenv("UNSLOTH_FP16_INIT_SCALE", "garbage")
    sc = _scaler()
    assert ns[_NAME](_trainer(sc)) is None
    assert sc._init_scale == 2.0**16


def test_ddp_divides_by_loss_scale_ranks(monkeypatch):
    ns = _load()
    import sys

    fake = types.ModuleType("unsloth.models.fsdp2_native")
    fake._loss_scale_ranks = lambda trainer: 2
    pkg = types.ModuleType("unsloth.models")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth.models", pkg)
    monkeypatch.setitem(sys.modules, "unsloth.models.fsdp2_native", fake)
    ns["__package__"] = "unsloth.models"
    sc = _scaler()
    value = ns[_NAME](_trainer(sc, dist = DistributedType.MULTI_GPU, procs = 2))
    assert value == ns["_FP16_AMP_DEFAULT_INIT_SCALE"] / 2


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
