# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Where a model runs, when its first parameter sits in host RAM (offloaded embedding, int8 LoRA base) or on meta."""

from types import SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models._compute_device import compute_device, compute_parameter


def _parameter(place):
    return SimpleNamespace(device = torch.device(place), dtype = torch.bfloat16)


class _Placed:
    """A module whose parameters only say where they are."""

    def __init__(self, *places):
        self.placed = [_parameter(place) for place in places]

    def parameters(self, recurse = True):
        return iter(self.placed)

    def modules(self):
        return iter([self])


@pytest.mark.parametrize(
    "places, want",
    [
        (("cuda:0", "cuda:1"), "cuda:0"),
        (("cpu", "cuda:1", "cuda:0"), "cuda:1"),
        (("meta", "cpu", "cuda:0"), "cuda:0"),
        (("cpu", "cpu"), "cpu"),
        (("meta", "cpu"), "cpu"),
        (("meta", "meta"), "meta"),
        (("cpu", "xpu:0"), "xpu:0"),
    ],
)
def test_the_first_parameter_on_a_gpu_decides(places, want):
    assert compute_device(_Placed(*places)) == torch.device(want)


def test_modules_are_read_in_order_and_an_empty_one_is_skipped():
    embedding, model = _Placed("cuda:1"), _Placed("cuda:0", "cuda:1")
    assert compute_device(embedding, model) == torch.device("cuda:1")
    assert compute_device(_Placed("cpu"), model) == torch.device("cuda:0")
    assert compute_device(_Placed(), model) == torch.device("cuda:0")
    assert compute_device(_Placed()) is None and compute_parameter() is None


class _Stop(Exception):
    pass


class _Host(torch.nn.Module):
    """An embedding in host RAM in front of a decoder that says it is on a GPU."""

    config = SimpleNamespace(vocab_size = 64, torch_dtype = torch.bfloat16)

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(64, 4)

    def get_input_embeddings(self):
        return self.embedding

    def parameters(self, recurse = True):
        yield from self.embedding.parameters()
        yield _parameter("cuda:0")


def _asked_device(monkeypatch, run):
    """The device types the inputs are sent to before the forward; the tensors themselves stay on the CPU."""
    asked = set()

    def autocast(device_type, **kwargs):
        raise _Stop

    def to(
        tensor,
        target = None,
        *args,
        **kwargs,
    ):
        if isinstance(target, torch.device):
            asked.add(target.type)
        return tensor

    monkeypatch.setattr(torch, "autocast", autocast)
    monkeypatch.setattr(torch.amp, "autocast", autocast)
    monkeypatch.setattr(torch.Tensor, "to", to)
    real = {name: getattr(torch, name) for name in ("tensor", "arange", "zeros")}
    for name, make in real.items():
        monkeypatch.setattr(
            torch,
            name,
            lambda *args, _make = make, device = None, **kwargs: _make(*args, **kwargs),
        )
    try:
        run()
    except _Stop:
        pass
    monkeypatch.undo()
    return asked


def test_the_grpo_packing_probe_runs_on_the_decoders_gpu(monkeypatch):
    from unsloth.models.rl_replacements import _unsloth_grpo_packing_leaks

    trainer = SimpleNamespace(_autocast_enabled = True, _autocast_dtype = torch.bfloat16)
    asked = _asked_device(monkeypatch, lambda: _unsloth_grpo_packing_leaks(trainer, _Host()))
    assert asked == {"cuda"}


def test_the_sft_packing_check_runs_on_the_decoders_gpu(monkeypatch):
    import inspect

    from unsloth.models.rl import _packing_honored

    model = _Host()
    model.get_input_embeddings = None
    assert _asked_device(monkeypatch, lambda: inspect.unwrap(_packing_honored)(model)) == {"cuda"}


def test_a_distillation_teacher_is_scored_on_its_own_gpu(monkeypatch):
    from unsloth.models._on_policy_distillation import score_completion_logps

    ids = torch.ones((1, 4), dtype = torch.long)

    def run():
        score_completion_logps(_Host(), ids, ids, ids, ids, autocast_dtype = torch.bfloat16)

    assert _asked_device(monkeypatch, run) == {"cuda"}


def test_diffusion_inputs_go_to_the_decoders_gpu():
    from unsloth.models.diffusion_samplers import _device

    assert _device(_Placed("cpu", "cuda:0")) == torch.device("cuda:0")
    assert _device(_Placed("cpu")) == torch.device("cpu")
    assert _device(_Placed()) == torch.device("cpu")


def test_a_decision_model_sends_its_inputs_to_the_decoders_gpu():
    from unsloth.models._decision_fast import _on_gpu
    assert _on_gpu(_Placed("cpu", "cuda:0"))
    assert not _on_gpu(_Placed("cpu", "cpu"))
