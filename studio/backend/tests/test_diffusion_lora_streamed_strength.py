# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A new LoRA strength on a quantized image model that streams its blocks through the card."""

from __future__ import annotations

import threading
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from core.inference import diffusion as diff
from core.inference import diffusion_lora as dl
from core.inference.diffusion_block_graph import compile_pipe_below_offload_hooks


def _flux(streamed = True):
    from diffusers import FluxTransformer2DModel
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(0)
    model = FluxTransformer2DModel(
        patch_size = 1,
        in_channels = 4,
        num_layers = 1,
        num_single_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 32,
        pooled_projection_dim = 32,
        axes_dims_rope = [4, 4, 8],
    )
    for name, rank in (("a", 2), ("b", 3)):
        config = LoraConfig(
            r = rank,
            lora_alpha = 4,
            init_lora_weights = False,
            target_modules = ["to_q", "to_v", "proj_mlp"],
        )
        inject_adapter_in_model(config, model, adapter_name = name)
    for m in model.modules():
        if isinstance(m.__dict__.get("scaling"), dict):
            m.set_adapter(["a", "b"])
    model.eval().requires_grad_(False)
    return _stream(model) if streamed else model


def _stream(model):
    model.enable_group_offload(
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    return model


def _inputs():
    g = torch.Generator().manual_seed(1)
    return dict(
        hidden_states = torch.randn(1, 16, 4, generator = g),
        encoder_hidden_states = torch.randn(1, 6, 32, generator = g),
        pooled_projections = torch.randn(1, 32, generator = g),
        timestep = torch.tensor([0.5]),
        img_ids = torch.zeros(16, 3),
        txt_ids = torch.zeros(6, 3),
        return_dict = False,
    )


class _Pipe:
    def __init__(self, model):
        self.transformer = model
        self.components = {"transformer": model}

    def set_adapters(
        self,
        names,
        adapter_weights = None,
    ):
        for m in self.transformer.modules():
            if isinstance(m.__dict__.get("scaling"), dict):
                for name, weight in zip(names, adapter_weights):
                    m.set_scale(name, weight)


def _load(
    monkeypatch,
    *,
    graph,
    start = (1.0, 1.0),
):
    """load_pipeline's steps for a streamed INT8 load after LoRAs attach: pin, then compile blocks."""
    from torch._dynamo.testing import CompileCounter

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    resets = []
    monkeypatch.setattr(diff.cuda_graph, "reset_all", lambda handles: resets.append(handles))
    pipe = _Pipe(_flux())
    backend = diff.DiffusionBackend()
    state = types.SimpleNamespace(
        pipe = pipe,
        family = types.SimpleNamespace(name = "flux.1"),
        kind = "pipeline",
        transformer_quant = "int8",
        hf_token = None,
        cuda_graphs = (types.SimpleNamespace(placement = types.SimpleNamespace(mode = "group")),)
        if graph
        else (),
    )
    pipe._unsloth_loras = backend._resolve_lora_set(
        list(zip("ab", start)), family = "flux.1", hf_token = None
    )
    pipe.set_adapters(["a", "b"], start)
    pipe._unsloth_loras_baked = True
    assert diff._denoiser_hooked(pipe)
    pinned = diff._pin_baked_lora_scales(pipe, "cpu")
    torch._dynamo.reset()
    counter = CompileCounter()
    pipe.transformer._unsloth_regional_compile_kwargs = {"backend": counter}
    for block in (
        *pipe.transformer.transformer_blocks,
        *pipe.transformer.single_transformer_blocks,
    ):
        block.compile(backend = counter)
    assert compile_pipe_below_offload_hooks(pipe) == 3
    return backend, state, pipe, counter, resets, pinned


def _expected(wa, wb):
    plain = _flux(streamed = False)
    for m in plain.modules():
        if isinstance(m.__dict__.get("scaling"), dict):
            m.set_scale("a", wa)
            m.set_scale("b", wb)
    with torch.no_grad():
        return plain(**_inputs())[0]


@pytest.fixture(autouse = True)
def _clean_dynamo():
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("graph", [True, False], ids = ["recorded graph", "compiled blocks only"])
def test_a_new_strength_runs_without_a_reload_or_a_compile(monkeypatch, graph):
    backend, state, pipe, counter, resets, _pinned = _load(monkeypatch, graph = graph)
    with torch.no_grad():
        torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(1.0, 1.0))
    frames = counter.frame_count
    assert frames
    for loras, wa, wb in (
        ([("a", 0.5), ("b", 1.0)], 0.5, 1.0),
        ([("a", 2.0), ("b", 0.3)], 2.0, 0.3),
        ([("b", 0.8)], 0.0, 0.8),
        ([("a", 1.0), ("b", 1.0)], 1.0, 1.0),
    ):
        backend._apply_loras(state, loras, threading.Event())
        with torch.no_grad():
            torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(wa, wb))
    assert counter.frame_count == frames
    assert resets == []


@pytest.mark.parametrize("graph", [True, False], ids = ["recorded graph", "compiled blocks only"])
def test_a_lora_loaded_at_strength_zero_can_be_turned_up(monkeypatch, graph):
    backend, state, pipe, counter, resets, pinned = _load(
        monkeypatch, graph = graph, start = (1.0, 0.0)
    )
    assert pinned
    with torch.no_grad():
        torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(1.0, 0.0))
    frames = counter.frame_count
    backend._apply_loras(state, [("a", 0.4), ("b", 0.9)], threading.Event())
    with torch.no_grad():
        torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(0.4, 0.9))
    assert counter.frame_count == frames and resets == []


def test_a_new_strength_after_a_stopped_picture(monkeypatch):
    backend, state, pipe, counter, _resets, _pinned = _load(monkeypatch, graph = True)
    with torch.no_grad():
        pipe.transformer(**_inputs())
    frames = counter.frame_count

    def stop(*_args):
        raise InterruptedError

    hook = pipe.transformer.single_transformer_blocks[0].register_forward_pre_hook(stop)
    with torch.no_grad(), pytest.raises(InterruptedError):
        pipe.transformer(**_inputs())
    hook.remove()
    backend._apply_loras(state, [("a", 0.5), ("b", 1.5)], threading.Event())
    with torch.no_grad():
        torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(0.5, 1.5))
    assert counter.frame_count == frames


def test_off_and_on_again_without_a_graph(monkeypatch):
    backend, state, pipe, _counter, _resets, _pinned = _load(monkeypatch, graph = False)
    for loras, wa, wb in (([], 0.0, 0.0), ([("a", 0.5), ("b", 1.0)], 0.5, 1.0)):
        backend._apply_loras(state, loras, threading.Event())
        with torch.no_grad():
            torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(wa, wb))


def test_scales_held_before_the_model_starts_to_stream_stay_adjustable():
    # A large picture can move a whole-on-card model to block streaming.
    pipe = _Pipe(_flux(streamed = False))
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cpu")
    _stream(pipe.transformer)
    assert diff._denoiser_hooked(pipe) and diff._set_pinned_lora_scales(pipe, {"a": 0.5, "b": 2.0})
    with torch.no_grad():
        torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(0.5, 2.0))


def test_every_lora_off_and_on_again_on_a_recorded_graph(monkeypatch):
    # The page sends an empty list for a slider at 0 and for no LoRA at all.
    backend, state, pipe, counter, resets, pinned = _load(monkeypatch, graph = True)
    assert pinned
    with torch.no_grad():
        pipe.transformer(**_inputs())
    frames = counter.frame_count
    for loras, wa, wb in (
        ([("a", 0.0), ("b", 0.0)], 0.0, 0.0),
        ([("a", 0.5), ("b", 1.0)], 0.5, 1.0),
        ([], 0.0, 0.0),
        ([("b", 0.8)], 0.0, 0.8),
    ):
        backend._apply_loras(state, loras, threading.Event())
        assert [w for _n, _p, w in pipe._unsloth_loras] == [wa, wb]
        assert dict(diff._active_lora_pairs(pipe)) == {n: w for n, w in (("a", wa), ("b", wb)) if w}
        with torch.no_grad():
            torch.testing.assert_close(pipe.transformer(**_inputs())[0], _expected(wa, wb))
    # nothing may record or compile the streamed blocks again
    assert counter.frame_count == frames and resets == []


def test_steps_recorded_while_every_lora_was_off_ask_for_a_reload(monkeypatch):
    # Auto speed records on the third picture, so the LoRAs can be off by then.
    backend, state, pipe, _counter, resets, pinned = _load(monkeypatch, graph = False)
    assert pinned
    backend._apply_loras(state, [], threading.Event())
    resets.clear()
    state.cuda_graphs = (types.SimpleNamespace(placement = types.SimpleNamespace(mode = "group")),)
    before = pipe._unsloth_loras
    with pytest.raises(dl.LoraReloadRequiredError):
        backend._apply_loras(state, [("a", 0.5), ("b", 1.0)], threading.Event())
    assert pipe._unsloth_loras == before and resets == []


def test_a_lokr_file_on_a_recorded_graph_asks_for_a_reload(monkeypatch):
    # Its scales can be held when the model was whole on the card at load and streams since.
    backend, state, pipe, _counter, _resets, pinned = _load(monkeypatch, graph = True)
    assert pinned
    monkeypatch.setattr(diff.lora_files, "kron_names", lambda _pipe: {"b"})
    before = pipe._unsloth_loras
    with pytest.raises(dl.LoraReloadRequiredError):
        backend._apply_loras(state, [("a", 0.5), ("b", 1.0)], threading.Event())
    assert pipe._unsloth_loras == before


def test_a_scale_written_back_as_a_float_asks_for_a_reload(monkeypatch):
    backend, state, pipe, _counter, _resets, pinned = _load(monkeypatch, graph = True)
    assert pinned
    next(
        m for m in pipe.transformer.modules() if isinstance(m.__dict__.get("scaling"), dict)
    ).set_scale("a", 1.0)
    with pytest.raises(dl.LoraReloadRequiredError):
        backend._apply_loras(state, [("a", 0.5), ("b", 1.0)], threading.Event())


def test_blocks_on_two_cards_or_other_hooks_keep_float_scales(monkeypatch):
    pipe = _Pipe(_flux())
    pipe._unsloth_loras_baked = True
    from core.inference.diffusion_memory import _offload_groups

    groups = _offload_groups(pipe.transformer)
    groups[-1].onload_device = torch.device("meta")
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 0
    groups[-1].onload_device = torch.device("cpu")
    pipe.transformer.x_embedder._hf_hook = object()
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 0
    del pipe.transformer.x_embedder._hf_hook
    monkeypatch.setenv("UNSLOTH_DIFFUSION_STREAMED_LORA_SCALES", "0")
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 0
    monkeypatch.delenv("UNSLOTH_DIFFUSION_STREAMED_LORA_SCALES")
    assert diff._pin_baked_lora_scales(pipe, "cpu") > 0
