# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An edit puts offload hooks on a compiled model: what is compiled already must stay in use."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")
pytest.importorskip("diffusers.hooks.group_offloading")

from core.inference import diffusion_block_graph as bg  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402

LAYERS = 3
CPU = torch.device("cpu")


@pytest.fixture
def compiled(monkeypatch):
    """(model, list of graphs compiled so far); every block compiled as Studio compiles it."""
    import diffusers.hooks as hooks

    torch._dynamo.reset()
    torch.manual_seed(0)
    model = qmod.QwenImage21Transformer2DModel(
        num_layers = LAYERS,
        attention_head_dim = 16,
        num_attention_heads = 2,
        context_in_dim = 24,
        in_channels = 8,
        out_channels = 8,
        axes_dims_rope = (4, 6, 6),
    ).eval()
    graphs = []

    def backend(gm, _inputs):
        graphs.append(gm)
        return gm

    model.compile_repeated_blocks(backend = backend, dynamic = True)
    # the card's part of the on-demand hooks, played by the CPU
    apply = hooks.apply_group_offloading

    def on_cpu(
        module,
        onload_device,
        offload_device,
        offload_type,
        num_blocks_per_group,
        use_stream = False,
    ):
        apply(module, CPU, offload_device, offload_type, num_blocks_per_group)

    monkeypatch.setattr(hooks, "apply_group_offloading", on_cpu)
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: True)
    monkeypatch.setattr(dm, "_streamed_pin_plan", lambda *a, **k: (True, True))
    monkeypatch.setattr(dm, "_pin_top_level_group", lambda *a, **k: True)
    keep = dm._keep_groups_resident
    monkeypatch.setattr(
        dm, "_keep_groups_resident", lambda m, room, device, *a, **k: keep(m, room, CPU, *a, **k)
    )
    yield model, graphs
    torch._dynamo.reset()


def _step(
    model,
    side = 8,
    text = 6,
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(1, text + side * side // 4, dtype = torch.bool)
    mask[:, text:] = True
    with torch.no_grad():
        return model(
            hidden_states = torch.randn(1, side * side, 8, generator = g),
            encoder_hidden_states = torch.randn(1, text, 24, generator = g),
            timestep = torch.tensor([0.5]),
            img_shapes = [[(1, side, side)]],
            img_mask = mask,
            return_dict = False,
        )[0]


def _hook(model):
    pipe = type("Pipe", (), {})()
    pipe.transformer, pipe.components = model, {"transformer": model}
    assert dm.hook_resident_denoiser(pipe, "cuda")
    assert len(dm._offload_groups(model)) >= LAYERS
    return pipe


def test_the_text_form_survives_the_hooks_and_every_release(compiled):
    model, graphs = compiled
    want = _step(model)
    _step(model, side = 12)
    known = len(graphs)
    assert known
    pipe = _hook(model)
    assert torch.equal(_step(model), want)
    assert len(graphs) == known
    restore = dm.release_resident_groups(pipe, 1 << 20)
    assert not any(getattr(g, "_unsloth_resident", False) for g in dm._offload_groups(model))
    assert torch.equal(_step(model), want)
    restore()
    assert torch.equal(_step(model), want)
    assert len(graphs) == known


def test_the_hooks_still_run_around_the_compiled_code(compiled):
    model, _graphs = compiled
    _step(model)
    _hook(model)
    seen = []
    for block in model.transformer_blocks:
        ref = bg._group_offload_hook(block).fn_ref
        before = ref.pre_forward

        def pre(
            module,
            *args,
            _before = before,
            **kwargs,
        ):
            seen.append(module)
            return _before(module, *args, **kwargs)

        ref.pre_forward = pre
    _step(model)
    assert seen == list(model.transformer_blocks)


def test_unhooking_and_hooking_again_keeps_the_compiled_code(compiled):
    model, graphs = compiled
    want = _step(model)
    known = len(graphs)
    for _ in range(2):
        _hook(model)
        assert torch.equal(_step(model), want)
        dm._unhook_and_return(model, CPU, None)
        assert not dm._offload_groups(model)
        assert torch.equal(_step(model), want)
    assert len(graphs) == known


def test_unhooked_blocks_are_as_they_were(compiled):
    import copy

    model, _graphs = compiled
    want = _step(model)
    before = [b._compiled_call_impl for b in model.transformer_blocks]
    for _ in range(2):
        _hook(model)
        dm._unhook_and_return(model, CPU, None)
        assert [b._compiled_call_impl for b in model.transformer_blocks] == before
        assert not any("forward" in vars(b) for b in model.transformer_blocks)
    twin = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.transformer_blocks.parameters():
            p.zero_()
    for block in twin.transformer_blocks:
        block._compiled_call_impl = None
    assert torch.equal(_step(twin), want)


def test_a_compile_that_fails_under_the_hooks_leaves_no_layer_behind(compiled):
    import copy

    from core.inference import diffusion_speed as ds

    model, _graphs = compiled
    ds.guard_compiled_blocks(model)
    want = _step(model)
    _hook(model)
    model._unsloth_compile_guard.fail(RuntimeError("compile"), model)
    assert torch.equal(_step(model), want)
    dm._unhook_and_return(model, CPU, None)
    assert not any("forward" in vars(b) for b in model.transformer_blocks)
    assert all(b._compiled_call_impl is None for b in model.transformer_blocks)
    twin = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.transformer_blocks.parameters():
            p.zero_()
    assert torch.equal(_step(twin), want)


def test_hooks_applied_again_by_diffusers_stay_in_use(compiled):
    """A LoKR change re-applies the hooks through diffusers."""
    from diffusers.hooks.group_offloading import _maybe_remove_and_reapply_group_offloading

    model, graphs = compiled
    want = _step(model)
    known = len(graphs)
    _hook(model)
    for _ in range(2):
        _maybe_remove_and_reapply_group_offloading(model)
        assert all(bg._group_offload_hook(b) for b in model.transformer_blocks)
        assert torch.equal(_step(model), want)
    assert len(graphs) == known
    dm._unhook_and_return(model, CPU, None)
    assert not any("forward" in vars(b) for b in model.transformer_blocks)


def test_an_interrupted_block_keeps_its_hook():
    class Stop(BaseException):
        pass

    class Block(torch.nn.Module):
        def forward(self, x):
            return x

    def stopped(_x):
        assert "forward" not in vars(block)
        raise Stop

    block = Block()
    below = bg._below_late_hook(block, stopped, block.forward)
    block.forward = below
    with pytest.raises(Stop):
        below(1)
    assert vars(block)["forward"] is below


def test_the_switch_leaves_the_hooks_inside_the_compiled_call(compiled, monkeypatch):
    model, graphs = compiled
    want = _step(model)
    known = len(graphs)
    monkeypatch.setenv(bg.COMPILE_BELOW_HOOKS_ENV, "0")
    _hook(model)
    assert torch.equal(_step(model), want)
    assert len(graphs) > known


def test_int8_weights_are_frozen_before_the_compile():
    """The hooks freeze them; a flag that flips after the compile would compile every block again."""
    quantization = pytest.importorskip("torchao.quantization")
    from core.inference import diffusion_speed

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x):
            return self.lin(x)

    class Net(torch.nn.Module):
        _repeated_blocks = ["Block"]

        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList(Block() for _ in range(2))

        def compile_repeated_blocks(self, **_kwargs):
            seen.extend(b.lin.weight.requires_grad for b in self.transformer_blocks)

    seen = []
    net = Net()
    quantization.quantize_(net, quantization.Int8DynamicActivationInt8WeightConfig())
    for block in net.transformer_blocks:
        block.lin.weight.requires_grad_(True)
    pipe = type("Pipe", (), {"transformer": net, "components": {"transformer": net}})()
    diffusion_speed._compile_repeated_blocks(pipe, None, offload_active = True)
    assert seen == [False, False]
