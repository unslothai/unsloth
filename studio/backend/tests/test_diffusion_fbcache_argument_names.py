# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""First-Block-Cache on blocks whose streams are not named ``hidden_states`` / ``encoder_hidden_states``.

diffusers registers Cosmos3's decoder layer (``forward(und_seq, gen_seq, rotary_emb)``) and Kandinsky 5's decoder
block (``forward(visual_embed, ...)``) with ``hidden_states_argument_name`` / ``encoder_hidden_states_argument_name``,
and MagCache / SeaCache read those names. The FBCache hooks look the literal ``"hidden_states"`` up instead, so every
cached Cosmos3 render raised ``ValueError: Parameter 'hidden_states' not found in function signature``.

Uses the REAL diffusers hooks and registry on a tiny CacheMixin model shaped like Cosmos3's stack (CPU, seconds).
"""

from __future__ import annotations

import inspect

import pytest

from core.inference import diffusion_cache as dc


def _diffusers():
    # Importing diffusers drags in optional integrations that can raise non-ImportErrors.
    try:
        import torch
        from diffusers.configuration_utils import ConfigMixin
        from diffusers.hooks._helpers import TransformerBlockMetadata, TransformerBlockRegistry
        from diffusers.hooks.first_block_cache import FBCBlockHook, FBCHeadBlockHook
        from diffusers.models.cache_utils import CacheMixin
        from diffusers.models.modeling_utils import ModelMixin
    except Exception as exc:  # noqa: BLE001
        pytest.skip(reason = f"diffusers is not importable here: {type(exc).__name__}")
    params = inspect.signature(TransformerBlockMetadata).parameters
    # 0.39 has hidden_states_argument_name only; the Cosmos3 entry needs both.
    if "encoder_hidden_states_argument_name" not in params:
        pytest.skip(reason = "this diffusers registers no per-block stream argument names")
    return (
        torch,
        ConfigMixin,
        TransformerBlockMetadata,
        TransformerBlockRegistry,
        FBCBlockHook,
        FBCHeadBlockHook,
        CacheMixin,
        ModelMixin,
    )


@pytest.fixture
def stock_hooks(monkeypatch):
    """Start from diffusers' own FBCache hook methods; put back whatever was there afterwards."""
    *_, FBCBlockHook, FBCHeadBlockHook, _, _ = _diffusers()
    for cls in (FBCBlockHook, FBCHeadBlockHook):
        for name in ("initialize_hook", "new_forward"):
            current = cls.__dict__.get(name)
            stock = current
            while getattr(stock, "_unsloth_original", None) is not None:
                stock = stock._unsloth_original
            monkeypatch.setattr(cls, name, stock)


def _mot_model():
    """Cosmos3-shaped: two streams through every layer, the generated one returned at index 1."""
    (
        torch,
        ConfigMixin,
        TransformerBlockMetadata,
        TransformerBlockRegistry,
        _,
        _,
        CacheMixin,
        ModelMixin,
    ) = _diffusers()

    class MoTLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.und = torch.nn.Linear(8, 8)
            self.gen = torch.nn.Linear(8, 8)

        def forward(self, und_seq, gen_seq, rotary_emb):
            return und_seq + self.und(und_seq).tanh(), gen_seq + self.gen(
                gen_seq * rotary_emb
            ).tanh()

    class MoTModel(ModelMixin, ConfigMixin, CacheMixin):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([MoTLayer() for _ in range(4)])

        def forward(self, und, gen, timestep):
            rotary_emb = torch.ones_like(gen)
            gen = gen * timestep
            for layer in self.layers:
                und, gen = layer(und, gen, rotary_emb)  # positional, as Cosmos3 calls its layers
            return und, gen

    # The metadata diffusers registers for Cosmos3VLTextMoTDecoderLayer.
    TransformerBlockRegistry.register(
        model_class = MoTLayer,
        metadata = TransformerBlockMetadata(
            return_hidden_states_index = 1,
            return_encoder_hidden_states_index = 0,
            hidden_states_argument_name = "gen_seq",
            encoder_hidden_states_argument_name = "und_seq",
        ),
    )
    torch.manual_seed(0)
    model = MoTModel().eval()
    inputs = dict(und = torch.randn(1, 5, 8), gen = torch.randn(1, 6, 8))
    return model, inputs, MoTLayer


class _Pipe:
    """Stands in for a pipeline whose denoise loop opens ``cache_context``."""

    def __init__(self, transformer, inputs):
        self.transformer = transformer
        self.inputs = inputs
        self.calls = 0

    def __call__(self, timesteps):
        import torch

        outs = []
        with torch.no_grad():
            for t in timesteps:
                with self.transformer.cache_context("cond"):
                    outs.append(self.transformer(**self.inputs, timestep = t))
        return outs


def _unregister(cls):
    from diffusers.hooks._helpers import TransformerBlockRegistry
    TransformerBlockRegistry._registry.pop(cls, None)


def _count_tail_calls(model):
    calls = []
    handle = model.layers[-1].gen.register_forward_hook(lambda *_: calls.append(1))
    return calls, handle


def test_stock_fbcache_on_named_streams_raises(stock_hooks):
    """The bug itself, pinned so a diffusers that reads the argument names upstream is noticed."""
    torch, *_ = _diffusers()
    from diffusers.hooks import FirstBlockCacheConfig

    model, inputs, layer = _mot_model()
    try:
        model.enable_cache(FirstBlockCacheConfig(threshold = 0.5))
        dc._invalidate_child_registry_cache(model)
        with pytest.raises(ValueError, match = "'hidden_states' not found"):
            _Pipe(model, inputs)((1.0,))
    finally:
        model.disable_cache()
        _unregister(layer)


def test_apply_step_cache_on_named_streams_skips_and_matches_the_full_pass(stock_hooks):
    torch, *_ = _diffusers()
    model, inputs, layer = _mot_model()
    try:
        pipe = _Pipe(model, inputs)
        steps = (1.0, 1.0, 1.0)
        full = pipe(steps)
        assert dc.apply_step_cache(pipe, mode = "fbcache", threshold = 0.5) == "fbcache"
        calls, handle = _count_tail_calls(model)
        try:
            cached = pipe(steps)
        finally:
            handle.remove()
            model.disable_cache()
        # Same input every step: steps 2 and 3 skip the stack and reapply the stored residuals.
        assert len(calls) == 1
        for a, b in zip(full[0], cached[0]):
            assert torch.equal(a, b)
        for got, want in zip(cached[1:], full[1:]):
            for a, b in zip(got, want):
                torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-5)
    finally:
        _unregister(layer)


def test_named_streams_recompute_when_the_residual_moves(stock_hooks):
    torch, *_ = _diffusers()
    model, inputs, layer = _mot_model()
    try:
        pipe = _Pipe(model, inputs)
        steps = (1.0, 0.5, 0.1)
        full = pipe(steps)
        assert dc.apply_step_cache(pipe, mode = "fbcache", threshold = 1e-9) == "fbcache"
        calls, handle = _count_tail_calls(model)
        try:
            cached = pipe(steps)
        finally:
            handle.remove()
            model.disable_cache()
        assert len(calls) == 3
        for got, want in zip(cached, full):
            for a, b in zip(got, want):
                assert torch.equal(a, b)
    finally:
        _unregister(layer)


def test_adopted_cache_on_named_streams_renders(stock_hooks):
    """An FBCache enabled before Studio's patch (hooks already initialised) must run too."""
    torch, *_ = _diffusers()
    from diffusers.hooks import FirstBlockCacheConfig

    model, inputs, layer = _mot_model()
    try:
        pipe = _Pipe(model, inputs)
        full = pipe((1.0, 1.0))
        model.enable_cache(FirstBlockCacheConfig(threshold = 0.5))
        try:
            assert dc.apply_step_cache(pipe, mode = "fbcache", threshold = 0.5) == "fbcache"
            cached = pipe((1.0, 1.0))
        finally:
            model.disable_cache()
        for got, want in zip(cached, full):
            for a, b in zip(got, want):
                torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-5)
    finally:
        _unregister(layer)


def test_a_block_without_the_registered_argument_is_refused(stock_hooks):
    """A registry entry naming an argument the block's forward does not take is refused at load, not per render."""
    (
        torch,
        ConfigMixin,
        TransformerBlockMetadata,
        TransformerBlockRegistry,
        _,
        _,
        CacheMixin,
        ModelMixin,
    ) = _diffusers()

    class XBlock(
        torch.nn.Module
    ):  # ZImageTransformerBlock's shape: forward(x, ...) under default names
        def forward(self, x, mask):
            return x + 1

    class XModel(ModelMixin, ConfigMixin, CacheMixin):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([XBlock(), XBlock(), XBlock()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x, None)
            return x

    TransformerBlockRegistry.register(
        model_class = XBlock,
        metadata = TransformerBlockMetadata(return_hidden_states_index = 0),
    )
    try:
        model = XModel()
        pipe = _Pipe(model, {"x": torch.zeros(1, 2)})
        assert not dc._transformer_blocks_registered(model)
        assert dc.step_cache_supported(pipe) is False
        assert dc.apply_step_cache(pipe, mode = "fbcache", threshold = 0.5) is None
        assert not getattr(model, "is_cache_enabled", False)
        assert torch.equal(model(torch.zeros(1, 2)), torch.full((1, 2), 3.0))
    finally:
        TransformerBlockRegistry._registry.pop(XBlock, None)


def test_every_registered_diffusers_block_takes_the_arguments_fbcache_reads():
    """Family scan over the real registry: every block either takes the names FBCache resolves, or is refused."""
    _diffusers()
    from diffusers.hooks._helpers import TransformerBlockRegistry

    TransformerBlockRegistry._register()
    dc.register_unregistered_transformer_blocks()
    refused = []
    for cls, meta in list(TransformerBlockRegistry._registry.items()):
        if cls.__module__.startswith("diffusers.") and not dc._block_takes_cache_arguments(
            cls, meta
        ):
            refused.append(cls.__name__)
    # ZImageTransformerBlock is registered upstream under the default names but takes ``x``: refused, never run.
    assert set(refused) <= {"ZImageTransformerBlock"}, refused
