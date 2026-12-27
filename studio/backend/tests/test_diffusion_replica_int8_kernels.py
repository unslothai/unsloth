# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import copy
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_block_graph as bg  # noqa: E402
from core.inference import diffusion_flux_convrot_fused as flux  # noqa: E402
from core.inference import diffusion_int8_gemm as gemm  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402

CARD = torch.device("cuda", 1)


class Flux3Transformer2DModel(torch.nn.Sequential):
    pass


@pytest.fixture
def swaps(monkeypatch):
    calls = []
    monkeypatch.setattr(mg, "_copy_module", lambda module, device: copy.deepcopy(module))
    monkeypatch.setattr(mg, "_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(gemm, "int8_gemm_mode", lambda: "auto")

    def swap_on(
        transformer,
        logger,
        index,
        streamed = False,
        exact = False,
    ):
        calls.append(("gemm", transformer, index, exact))
        return 1

    monkeypatch.setattr(gemm, "_swap_on", swap_on)
    monkeypatch.setattr(flux, "_arm_cards", lambda t, logger = None: calls.append(("flux", t)))
    monkeypatch.setattr(mg, "_empty_cache_synced", lambda: None)
    return calls


def _model(cls = torch.nn.Sequential, **marks):
    model = cls(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    model[1].__dict__.update(marks)
    return model


@pytest.mark.parametrize("exact", [False, True])
def test_the_copy_is_set_up_for_its_own_card(swaps, exact):
    marks = {gemm._MARK: gemm._NO_PREV}
    if exact:
        marks[gemm._EXACT] = True
    model = _model(**marks)
    replica = mg.build_replica(model, CARD)
    assert swaps == [("gemm", replica, 1, exact)] and replica is not model


def test_a_flux_copy_also_arms_its_fused_rotation(swaps, monkeypatch):
    monkeypatch.setattr(flux, "_rotated_count", lambda t: 1)
    replica = mg.build_replica(_model(Flux3Transformer2DModel, **{gemm._MARK: None}), CARD)
    assert swaps == [("gemm", replica, 1, False), ("flux", replica)]


def test_nothing_to_set_up(swaps, monkeypatch):
    mg.build_replica(_model(), CARD)
    mg.build_replica(_model(**{gemm._MARK: None}), "cpu")
    monkeypatch.setattr(mg, "_rocm_torch", lambda: True)
    mg.build_replica(_model(**{gemm._MARK: None}), CARD)
    assert swaps == []


def test_a_failed_set_up_keeps_the_copy(swaps, monkeypatch):
    def fails(*args, **kwargs):
        raise RuntimeError("no kernel for this card")

    monkeypatch.setattr(gemm, "after_layer_split", fails)
    assert mg.build_replica(_model(**{gemm._MARK: None}), CARD) is not None


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(16, 16)

    def forward(self, x):
        return x + torch.nn.functional.silu(self.lin(x))


class Net(torch.nn.Module):
    _repeated_blocks = ["Block"]

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Block() for _ in range(2))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def _compiled(
    monkeypatch,
    cls = Net,
    streamed = True,
    fullgraph = False,
    prepare = None,
):
    """streamed: as a load with offload leaves the blocks, compiled inside the hook, _compiled_call_impl empty."""
    hooks = pytest.importorskip("diffusers.hooks")
    monkeypatch.setattr(torch.nn.Module, "compile", torch.nn.Module.compile)
    assert mg.install_compile_recorder()
    net = cls().eval()
    kwargs = {"backend": "eager", "fullgraph": fullgraph}
    try:
        if streamed:
            hooks.apply_group_offloading(
                net,
                onload_device = torch.device("cpu"),
                offload_type = "block_level",
                num_blocks_per_group = 1,
            )
    except RuntimeError as exc:
        pytest.skip(f"diffusers group offload unavailable here: {exc}")
    for block in net.blocks:
        block.compile(**kwargs)
    net._unsloth_regional_compile_kwargs = kwargs
    if prepare is not None:
        prepare(net)
    if not streamed:
        return net
    assert bg.compile_below_offload_hooks(net) == 2
    assert all(b._compiled_call_impl is None for b in net.blocks)
    return net


def test_the_copy_of_blocks_compiled_below_their_hooks_is_compiled(monkeypatch):
    net = _compiled(monkeypatch)
    x = torch.randn(3, 16)
    replica = mg.build_replica(net, "cpu")
    assert replica._unsloth_replica_compiled == 2
    for block in replica.blocks:
        assert block._compiled_call_impl is not None
        assert "_unsloth_below_hook_ref" not in block.__dict__
    with torch.no_grad():
        assert torch.equal(replica(x), net(x))


class LTX2VideoTransformerBlock(Block):
    def forward(
        self,
        x,
        all_perturbed = None,
    ):
        # fullgraph refuses this branch on a tensor
        return x if all_perturbed else super().forward(x)


class LtxNet(Net):
    _repeated_blocks = ["LTX2VideoTransformerBlock"]

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(LTX2VideoTransformerBlock() for _ in range(2))

    def forward(
        self,
        x,
        all_perturbed = None,
    ):
        for block in self.blocks:
            x = block(x, all_perturbed = all_perturbed)
        return x


@pytest.mark.parametrize("streamed", [True, False])
def test_a_video_copy_keeps_the_adapter_of_its_compiled_blocks(monkeypatch, streamed):
    from core.inference import diffusion_speed
    from core.inference.video_ltx2 import install_stg_compile_adapter

    def prepare(net):
        assert diffusion_speed.guard_compiled_blocks(net) == 2
        assert install_stg_compile_adapter(net) == 2

    net = _compiled(monkeypatch, LtxNet, streamed, fullgraph = True, prepare = prepare)
    replica = mg.build_replica(net, "cpu")
    x = torch.randn(3, 16)
    with torch.no_grad():
        for flag in (torch.tensor(False), torch.tensor(True)):
            want = x if flag else LtxNet.forward(net, x)
            assert torch.equal(replica(x, all_perturbed = flag), want)
    assert replica._unsloth_compile_guard.error is None


def test_a_flux_copy_keeps_the_slice_layout_of_a_block_compiled_below_its_hook(monkeypatch):
    from core.inference import diffusion_block_restride as restride

    net, installed = _compiled(monkeypatch), []
    monkeypatch.setattr(restride, "install", lambda t, logger = None: installed.append(t))
    mg.build_replica(net, "cpu")
    assert not installed
    ref = net.blocks[0]._unsloth_below_hook_ref
    ref.forward = restride.wrap(ref.forward)
    replica = mg.build_replica(net, "cpu")
    assert installed == [replica]


def test_a_source_whose_compile_was_taken_back_gives_an_eager_copy(monkeypatch):
    net = _compiled(monkeypatch)
    for block in net.blocks:
        block._unsloth_below_hook_ref.forward = types.MethodType(Block.forward, block)
    replica = mg.build_replica(net, "cpu")
    assert replica._unsloth_replica_compiled == 0


def test_the_stop_hooks_of_the_idle_pass_do_not_rule_the_copy_out(monkeypatch):
    from core.inference import diffusion_bg_compile

    net = _compiled(monkeypatch)
    stops = []
    restore = diffusion_bg_compile.stop_between(net.blocks, lambda *a: stops.append(1))
    assert mg._hooks_present(net) is None
    replica = mg.build_replica(net, "cpu")
    assert not any(b._forward_pre_hooks for b in replica.blocks)
    x = torch.randn(3, 16)
    with torch.no_grad():
        replica(x)
        assert not stops
        net(x)
    assert len(stops) == 2
    restore()


class _Router:
    disabled_reason = replica = None

    def __init__(
        self,
        refused = None,
        fails = None,
    ):
        self.refused, self.fails, self.built = refused, fails, 0

    def rows_pair_refusal(self):
        return self.refused

    def _build_replica(self, latent, *, at_load):
        assert at_load
        self.built += 1
        return self.fails


@pytest.mark.parametrize(
    "guided, router, pictures, built",
    [
        (True, _Router(refused = "no batch split"), 1, 1),
        (False, _Router(), 2, 1),
        (False, _Router(refused = "no room"), None, 0),
        (True, _Router(fails = "card is busy"), None, 1),
        (True, None, None, 0),
    ],
)
def test_which_loads_get_their_copy_while_idle(monkeypatch, guided, router, pictures, built):
    pipe = type("Pipe", (), {})()
    monkeypatch.setattr(mg, "_CFG_ROUTERS", {} if router is None else {pipe: router})
    mg.note_default_request(pipe, guided = guided, steps = 4, tokens = 64, why = "test")
    assert mg.prepare_copy_while_idle(pipe) == pictures
    assert (router.built if router else 0) == built
    monkeypatch.setenv(mg.REPLICA_AT_LOAD_ENV, "0")
    assert mg.prepare_copy_while_idle(pipe) is None
