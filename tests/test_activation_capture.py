# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Activation snapshots: which layers, steps and channels are recorded, and that each token counts once."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

_SRC = Path(__file__).resolve().parents[1] / "unsloth" / "activation_capture.py"
_spec = importlib.util.spec_from_file_location("activation_capture_under_test", _SRC)
ac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ac)


class _Layer(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(width))

    def forward(self, x):
        return (x * self.scale,)


class _Model(torch.nn.Module):
    def __init__(
        self,
        width = 4,
        reentrant = None,
    ):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Layer(width), _Layer(width)])
        self.reentrant = reentrant

    def forward(self, x):
        for layer in self.model.layers:
            if self.reentrant is None:
                x = layer(x)[0]
            else:
                x = checkpoint(lambda t, m = layer: m(t)[0], x, use_reentrant = self.reentrant)
        return x


def _run(
    model,
    batches,
    max_steps = None,
    start = 0,
    net = None,
    **kwargs,
):
    """Train-loop events around one list of micro-batches per step; returns ({step: snapshot}, hooked steps)."""
    seen, hooked = {}, []
    cb = ac.ActivationCaptureCallback(model, seen.__setitem__, **kwargs)
    state = SimpleNamespace(global_step = start, max_steps = max_steps or start + len(batches))
    for micro in batches:
        cb.on_step_begin(None, state, None)
        if any(m._forward_hooks for m in model.modules()):
            hooked.append(state.global_step)
        for x in micro:
            (net or model)(x.clone().requires_grad_()).sum().backward()
        state.global_step += 1
        cb.on_step_end(None, state, None)
        assert not any(m._forward_hooks or m._backward_hooks for m in model.modules())
    return seen, hooked


@pytest.mark.parametrize("reentrant", [None, True, False])
def test_every_token_of_every_micro_batch_counts_once(reentrant):
    # Different lengths: 1 token of 1.0 and 3 tokens of -5.0 average to 4.0, not 3.0.
    micro = [torch.full((1, 1, 4), 1.0), torch.full((1, 3, 4), -5.0)]
    seen, _ = _run(_Model(reentrant = reentrant), [micro])
    assert seen[0]["layers"] == {"0": [4.0] * 4, "1": [4.0] * 4}


def test_more_rows_than_one_chunk_in_half_precision():
    x = torch.full((1, ac._ROWS * 2 + 7, 4), 0.5, dtype = torch.float16)
    seen, _ = _run(_Model().half(), [[x]])
    assert seen[0]["layers"]["0"] == [0.5] * 4


def test_hooks_exist_only_on_the_evenly_spaced_steps_and_the_last_one():
    x = [torch.ones(1, 1, 4)]
    seen, hooked = _run(_Model(), [x] * 8, captures = 3)
    assert hooked == list(seen) == [0, 2, 4, 6, 7]


def test_a_resumed_run_keeps_the_same_schedule():
    seen, _ = _run(_Model(), [[torch.ones(1, 1, 4)]] * 3, max_steps = 10, start = 7, captures = 2)
    assert list(seen) == [9]


def test_a_run_that_raised_mid_step_leaves_no_second_set_of_hooks():
    model, seen = _Model(), {}
    cb = ac.ActivationCaptureCallback(model, seen.__setitem__)
    state = SimpleNamespace(global_step = 0, max_steps = 5)
    cb.on_step_begin(None, state, None)
    cb.on_step_begin(None, state, None)
    assert [len(layer._forward_hooks) for layer in model.model.layers] == [1, 1]
    cb.on_train_end(None, state, None)
    assert not any(m._forward_hooks for m in model.modules())


def test_outlier_channels_are_pinned_and_the_columns_never_change():
    first, later = torch.ones(1, 2, 100), torch.ones(1, 2, 100)
    first[..., [42, 97]] = 500.0
    later[..., 5] = 900.0
    seen, _ = _run(_Model(100), [[first], [later]], max_channels = 10, pinned_channels = 2)
    assert seen[0]["pinned"] == [42, 97]
    assert len(seen[0]["channels"]) == 10 and {42, 97} <= set(seen[0]["channels"])
    assert seen[1]["channels"] == seen[0]["channels"]
    assert seen[0]["layers"]["0"][seen[0]["channels"].index(42)] == 500.0


def test_a_non_finite_channel_is_null_and_is_not_pinned():
    x = torch.ones(1, 2, 100)
    x[..., 3], x[..., 4], x[..., 50] = float("nan"), float("inf"), 80.0
    seen, _ = _run(_Model(100), [[x]], max_channels = 100, pinned_channels = 1)
    assert seen[0]["layers"]["0"][3:6] == [None, None, 1.0]
    seen, _ = _run(_Model(100), [[x]], max_channels = 10, pinned_channels = 1)
    assert seen[0]["pinned"] == [50]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs two GPUs")
def test_data_parallel_replicas_match_one_gpu():
    x = torch.arange(4.0 * 2 * 4).reshape(4, 2, 4).cuda(0)
    model = _Model().cuda(0)
    one, _ = _run(model, [[x]])
    two, _ = _run(model, [[x]], net = torch.nn.DataParallel(model, [0, 1]))
    assert one == two


class _Text(torch.nn.Module):
    pass


class _Vision(torch.nn.Module):
    pass


def _stack(cls, n):
    return torch.nn.ModuleList([cls() for _ in range(n)])


def _node(**children):
    m = torch.nn.Module()
    for name, child in children.items():
        setattr(m, name, child)
    return m


LAYOUTS = {
    # Idefics3 / SmolVLM keep the text decoder under text_model.
    "text_model": _node(
        vision_model = _node(encoder = _node(layers = _stack(_Vision, 4))),
        text_model = _node(layers = _stack(_Text, 2)),
    ),
    "vision_first": _node(
        vision_tower = _node(layers = _stack(_Vision, 6)),
        language_model = _node(layers = _stack(_Text, 2)),
    ),
    "audio": _node(audio_tower = _node(layers = _stack(_Vision, 3)), layers = _stack(_Text, 2)),
    "plain": _node(layers = _stack(_Text, 2)),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_text_decoder_layers_are_hooked(layout):
    cb = ac.ActivationCaptureCallback(_node(model = LAYOUTS[layout]), None)
    assert {type(layer) for layer in cb._layers} == {_Text}


def test_a_model_without_a_text_stack_is_refused():
    with pytest.raises(ValueError, match = "no decoder"):
        ac.ActivationCaptureCallback(_node(vision_tower = _node(layers = _stack(_Vision, 2))), None)
