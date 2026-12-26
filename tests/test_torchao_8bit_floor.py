# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao's 8-bit AdamW: a weight whose gradient stops must not jump far beyond the learning rate."""

import importlib.util
import os
import subprocess
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao.optim")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    spec = importlib.util.spec_from_file_location(
        "_torchao_8bit_floor", os.path.join(REPO, "unsloth/optimizers/torchao_8bit_floor.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _steps(
    first,
    count,
    dtype,
    state = None,
    floor = None,
):
    from torchao.optim import AdamW8bit

    p = torch.nn.Parameter(torch.zeros(16, 256, dtype = dtype))
    opt = AdamW8bit([p], lr = 1e-3, weight_decay = 0.0)
    if floor is not None:
        assert floor(opt) and floor(opt)
    if state is not None:
        opt.load_state_dict(state)
    grad = torch.randn(16, 256, generator = torch.Generator().manual_seed(0)) * 1e-2
    largest = 0.0
    for step in range(first, first + count):
        p.grad = (grad if step == 0 else torch.zeros_like(grad)).to(dtype)
        before = p.detach().clone()
        opt.step()
        largest = max(largest, (p.detach() - before).abs().max().item())
    return largest, opt.state_dict()


def _main():
    which, folder = sys.argv[1:]
    floor = None if which == "stock" else _load().floor_torchao_8bit_state
    largest = max(_steps(0, 5, dtype, floor = floor)[0] for dtype in (torch.float32, torch.bfloat16))
    # One step, a checkpoint, and the rest: the checkpoint is always one that torchao alone wrote.
    saved = os.path.join(folder, "optimizer.pt")
    if which == "stock":
        torch.save(_steps(0, 1, torch.float32)[1], saved)
    resumed = _steps(1, 4, torch.float32, torch.load(saved, weights_only = False), floor)[0]
    print("LARGEST", largest, resumed)


def _run(which, folder):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR = str(folder), TORCHINDUCTOR_AUTOGRAD_CACHE = "1")
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run(
        [sys.executable, os.path.abspath(__file__), which, str(folder)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return [float(x) for x in out.stdout.split("LARGEST ")[1].split()]


def test_a_weight_whose_gradient_stops_does_not_jump(tmp_path):
    stock, resumed = _run("stock", tmp_path)
    assert stock > 0.1 and resumed > 0.1  # torchao alone: hundreds of times the learning rate
    # The same cache folder: a step compiled by torchao alone is not used. The same checkpoint: its zeros are lifted.
    stock, resumed = _run("patched", tmp_path)
    assert stock < 1.1e-3 and resumed < 1.1e-3


@pytest.mark.parametrize("switch, floored", [("1", True), ("0", False)])
def test_the_switch_also_covers_torchaos_own_step(monkeypatch, switch, floored):
    # A package of its own, so the relative imports resolve without importing Unsloth.
    package = types.ModuleType("_unsloth_optimizers_floor_switch")
    package.__path__ = [os.path.join(REPO, "unsloth", "optimizers")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    sr = importlib.import_module(package.__name__ + ".bf16_stochastic_rounding")
    floor = importlib.import_module(package.__name__ + ".torchao_8bit_floor")
    fast = importlib.import_module(package.__name__ + ".torchao_fast_8bit")
    calls = []
    monkeypatch.setattr(floor, "floor_torchao_8bit_state", lambda opt: calls.append(("floor", opt)))
    monkeypatch.setattr(fast, "fast_torchao_8bit_step", lambda opt: calls.append(("fast", opt)))
    monkeypatch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", switch)

    class Trainer:
        lr_scheduler = model = args = None

        def create_scheduler(
            self,
            num_training_steps,
            optimizer = None,
        ):
            return None

    sr.patch_trainer_bf16_stochastic_rounding(Trainer)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4))])
    Trainer().create_scheduler(1, opt)
    assert calls == [("floor", opt)] * floored + [("fast", opt)]


if __name__ == "__main__":
    _main()
