# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Activation snapshots: which layers, steps and channels are recorded, and that each token counts once."""

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers
from real_accelerator import has_real_cuda
from torch.utils.checkpoint import checkpoint


def _load_capture():
    """unsloth/activation_capture.py and the selectors it uses, without the unsloth package import."""
    package = types.ModuleType("_capture_under_test")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "unsloth")]
    sys.modules[package.__name__] = package
    return importlib.import_module("_capture_under_test.activation_capture")


ac = _load_capture()


class _Layer(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = torch.nn.Linear(width, width, bias = False)
        torch.nn.init.eye_(self.proj.weight)

    def forward(self, x):
        return (x * self.proj.weight.diagonal(),)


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


def test_a_channel_budget_below_the_pinned_count_still_records():
    x = torch.ones(1, 2, 100)
    x[..., 50] = 80.0
    seen, _ = _run(_Model(100), [[x]], max_channels = 4)
    assert len(seen[0]["channels"]) == 4 and 50 in seen[0]["pinned"]


@pytest.mark.skipif(not has_real_cuda() or torch.cuda.device_count() < 2, reason = "needs two GPUs")
def test_data_parallel_replicas_match_one_gpu():
    x = torch.arange(4.0 * 2 * 4).reshape(4, 2, 4).cuda(0)
    model = _Model().cuda(0)
    one, _ = _run(model, [[x]])
    two, _ = _run(model, [[x]], net = torch.nn.DataParallel(model, [0, 1]))
    assert one == two


TEXT = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
}
VISION = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "image_size": 28,
    "patch_size": 14,
}


def _llama():
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(**TEXT))


def _llava():
    return transformers.LlavaForConditionalGeneration(
        transformers.LlavaConfig(
            vision_config = transformers.CLIPVisionConfig(**VISION),
            text_config = transformers.LlamaConfig(**TEXT),
        )
    )


def _bart():
    return transformers.BartForConditionalGeneration(
        transformers.BartConfig(
            vocab_size = 64,
            d_model = 32,
            encoder_layers = 2,
            decoder_layers = 2,
            encoder_attention_heads = 2,
            decoder_attention_heads = 2,
            encoder_ffn_dim = 64,
            decoder_ffn_dim = 64,
        )
    )


@pytest.mark.parametrize(
    "build, layer",
    [(_llama, "LlamaDecoderLayer"), (_llava, "LlamaDecoderLayer"), (_bart, "BartDecoderLayer")],
)
def test_the_language_decoder_is_hooked(build, layer):
    with torch.device("meta"):
        model = build()
    cb = ac.ActivationCaptureCallback(model, None)
    assert [type(m).__name__ for m in cb._layers] == [layer] * 2


def test_a_model_without_decoder_layers_is_refused():
    with pytest.raises(ValueError, match = "no decoder"):
        ac.ActivationCaptureCallback(torch.nn.Linear(2, 2), None)
