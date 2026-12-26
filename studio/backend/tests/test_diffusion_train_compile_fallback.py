# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A training whose torch.compile cannot run (Triton blocked by Windows, no working toolchain) goes on without it."""

from __future__ import annotations

import pytest
import torch
import torch._dynamo

from core import _triton_guard
from core.training import diffusion_dit_trainer as dit
from core.training.diffusion_train_common import DiffusionLoraConfig


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.linear(x).relu()


class _Denoiser(torch.nn.Module):
    """compile_repeated_blocks as diffusers does it; the backend stands in for inductor, which CPU tests lack."""

    _repeated_blocks = ["_Block"]

    def __init__(self, backend = "eager"):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block() for _ in range(3)])
        self.backend = backend
        self.asked = 0

    def compile_repeated_blocks(self, fullgraph, dynamic, **_kwargs):
        self.asked += 1
        for block in self.blocks:
            block.compile(fullgraph = fullgraph, dynamic = dynamic, backend = self.backend)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@pytest.fixture(autouse = True)
def _clean_torch(monkeypatch):
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising = False)
    monkeypatch.setattr(dit, "_compile_toolchain_missing", lambda: None)
    monkeypatch.setattr(dit, "_pin_reduction_choices", lambda kwargs: None)
    config = torch._dynamo.config
    monkeypatch.setattr(config, "disable", False)
    if hasattr(config, "suppress_errors"):
        monkeypatch.setattr(config, "suppress_errors", config.suppress_errors)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture
def triton_blocked(monkeypatch):
    """What core/_triton_guard.py leaves behind after Windows refused a Triton file."""
    monkeypatch.setattr(
        _triton_guard, "_OFF_REASON", "Windows Smart App Control blocked one of its files"
    )
    monkeypatch.setattr(torch._dynamo.config, "disable", True)


def _config(mode):
    return DiffusionLoraConfig(
        base_model = "b", data_dir = "d", output_dir = "o", compile_transformer = mode
    )


def _train_step(model):
    model(torch.ones(2, 4)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_blocked_triton_trains_without_compile(triton_blocked, mode):
    events = []
    model = _Denoiser()
    compiled = dit._maybe_compile_transformer(
        model, _config(mode), False, "cuda", events.append, base_precision = "bf16"
    )
    _train_step(model)
    assert compiled is False and model.asked == 0
    (warning,) = events
    assert "Windows Smart App Control blocked one of its files" in warning["message"]
    assert "continues without it" in warning["message"]


def test_blocked_triton_says_nothing_when_compile_is_off(triton_blocked):
    events = []
    dit._maybe_compile_transformer(
        _Denoiser(), _config("off"), False, "cuda", events.append, base_precision = "bf16"
    )
    assert events == []


def test_auto_precision_does_not_count_on_a_compile_that_is_off(monkeypatch, triton_blocked):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda *a, **k: object())
    assert dit._auto_run_compiles(_config("auto")) is False


@pytest.mark.parametrize("mode", ["auto", "on"])
@pytest.mark.parametrize("block_swap", [False, True])
def test_a_compile_that_fails_on_the_first_step_goes_on_eager(monkeypatch, mode, block_swap):
    builds = []

    def blocked(gm, example_inputs):
        builds.append(1)
        raise ImportError("DLL load failed: An Application Control policy has blocked this file")

    if block_swap:
        real = torch.compile
        monkeypatch.setattr(
            torch,
            "compile",
            lambda fn, fullgraph, dynamic, options = None: real(
                fn, fullgraph = fullgraph, dynamic = dynamic, backend = blocked
            ),
        )
    events = []
    model = _Denoiser(blocked)
    assert dit._maybe_compile_transformer(
        model,
        _config(mode),
        False,
        "cuda",
        events.append,
        base_precision = "bf16",
        block_swap = block_swap,
    )
    before = dit._dynamo_compile_counters()
    _train_step(model)
    _train_step(model)
    assert len(builds) == 1  # one failure is enough: the other blocks do not try again
    (warning,) = events
    assert "Application Control policy has blocked this file" in warning["message"]
    assert dit._compile_engagement_warning(before, dit._dynamo_compile_counters()) is None


class _OtherBlock(_Block):
    def forward(self, x):
        return torch.cat([self.linear(x), x], 0).tanh()[: x.shape[0]] * x


@pytest.mark.parametrize("broken", [_Block, _OtherBlock])
def test_one_block_kind_that_fails_trains_with_checkpointing(broken):
    """FLUX has two block kinds: the kind that did compile must recompute as it ran."""
    from torch.utils.checkpoint import checkpoint

    def blocked(gm, example_inputs):
        raise ImportError("DLL load failed: An Application Control policy has blocked this file")

    class Mixed(_Denoiser):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Block(), _Block(), _OtherBlock(), _Block()])

        def compile_repeated_blocks(self, fullgraph, dynamic, **_kwargs):
            for block in self.blocks:
                backend = blocked if type(block) is broken else "aot_eager_decomp_partition"
                block.compile(fullgraph = fullgraph, dynamic = dynamic, backend = backend)

        def forward(self, x):
            for block in self.blocks:
                x = checkpoint(block.__call__, x, use_reentrant = False)
            return x

    events = []
    model, plain = Mixed(), Mixed()
    plain.load_state_dict(model.state_dict())
    dit._maybe_compile_transformer(
        model, _config("auto"), False, "cuda", events.append, base_precision = "bf16"
    )
    for rows in (2, 3):
        x = torch.randn(rows, 4)
        model(x).square().sum().backward()
        plain(x).square().sum().backward()
    for got, want in zip(model.parameters(), plain.parameters()):
        torch.testing.assert_close(got.grad, want.grad)
    assert len(events) == 1


def test_a_triton_file_refused_when_its_kernel_starts_goes_on_eager():
    def backend(gm, example_inputs):
        def run(*_args):
            raise ImportError(
                "DLL load failed: An Application Control policy has blocked this file"
            )

        return run

    events = []
    model = _Denoiser(backend)
    dit._maybe_compile_transformer(
        model, _config("auto"), False, "cuda", events.append, base_precision = "bf16"
    )
    _train_step(model)
    (warning,) = events
    assert "has blocked this file" in warning["message"]


def test_a_working_compile_is_kept():
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return gm.forward

    events = []
    model = _Denoiser(backend)
    assert dit._maybe_compile_transformer(
        model, _config("auto"), False, "cuda", events.append, base_precision = "bf16"
    )
    _train_step(model)
    assert graphs and events == []


def test_an_error_of_the_step_itself_still_stops_the_run():
    def backend(gm, example_inputs):
        def run(*_args):
            raise torch.OutOfMemoryError("CUDA out of memory")

        return run

    events = []
    model = _Denoiser(backend)
    dit._maybe_compile_transformer(
        model, _config("auto"), False, "cuda", events.append, base_precision = "bf16"
    )
    with pytest.raises(torch.OutOfMemoryError):
        _train_step(model)
    assert events == []
