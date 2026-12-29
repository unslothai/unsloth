# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF denoiser keeps its copy on the second card after its weights moved during a picture."""

import logging

import pytest
import torch

from core.inference import diffusion_multigpu as mg

gguf = pytest.importorskip("gguf")
utils = pytest.importorskip("diffusers.quantizers.gguf.utils")
Q8 = gguf.GGMLQuantizationType.Q8_0


class _GgufDit(torch.nn.Module):
    """Plain weights before the packed ones, as in Wan, LTX-2 and Z-Image."""

    def __init__(self, plain_first = True):
        super().__init__()
        if plain_first:
            self.table = torch.nn.Parameter(torch.ones(64), requires_grad = False)
        self.proj = utils.GGUFLinear(64, 64, True, compute_dtype = torch.float32)
        self.proj.requires_grad_(False)
        packed = torch.from_numpy(gguf.quantize(torch.randn(64, 64).numpy(), Q8))
        self.proj.weight = utils.GGUFParameter(packed, quant_type = Q8)

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        return_dict = False,
    ):
        out = self.proj(hidden_states) * getattr(self, "table", 1.0)
        return (out * timestep + encoder_hidden_states.sum(),)


def _move_in_a_render(dit):
    """What an offload move during a picture leaves behind: weights without a version counter."""
    with torch.inference_mode():
        for param in dit.parameters():
            param.data = param.data.clone()
    assert all(p.is_inference() for p in dit.parameters())


def _router(dit, **kw):
    built = []

    def factory():
        built.append(mg.build_replica(dit, torch.device("cpu")))
        return built[-1]

    router = mg.CfgParallelRouter(
        dit, primary = "cpu", secondary = "cpu", replica_factory = kw.pop("factory", factory)
    )
    dit.forward = router
    return router, built


def _render(
    dit,
    latents,
    steps = 3,
):
    cond, uncond = torch.full((3, 4), 0.25), torch.full((3, 4), -0.5)
    with torch.inference_mode():
        for i in range(steps):
            t = torch.tensor(1.0 - i / steps)
            a, b = (
                dit(hidden_states = latents, timestep = t, encoder_hidden_states = e)[0]
                for e in (cond, uncond)
            )
            latents = latents - 0.1 * (b + 4.0 * (a - b))
    return latents


@pytest.mark.parametrize("plain_first", [True, False])
def test_the_probe_reads_plain_and_packed_weights_together(plain_first):
    dit = _GgufDit(plain_first)
    assert mg.weights_probe(dit) is None
    _move_in_a_render(dit)
    probe = mg.weights_probe(dit)
    assert probe is not None and mg.weights_probe(dit) == probe
    with torch.inference_mode():
        dit.proj.weight.data.fill_(1)
    assert mg.weights_probe(dit) != probe


def test_a_copy_keeps_the_type_of_packed_weights():
    dit = _GgufDit()
    _move_in_a_render(dit)
    replica = mg.build_replica(dit, torch.device("cpu"))
    assert replica.proj.weight is not dit.proj.weight and replica.proj.weight.quant_type == Q8
    x = torch.randn(2, 64)
    assert torch.equal(replica(x, 1.0, x)[0], dit(x, 1.0, x)[0])


def test_the_second_card_keeps_working_after_the_weights_moved():
    dit = _GgufDit()
    latents = torch.randn(2, 64)
    reference = _render(dit, latents.clone())
    router, built = _router(dit)
    assert torch.equal(_render(dit, latents.clone()), reference)
    router.end_render()
    shared = router.stats["steps_parallel"]
    assert shared > 0 and len(built) == 1
    _move_in_a_render(dit)
    assert torch.equal(_render(dit, latents.clone()), reference)
    router.end_render()
    assert router.disabled_reason is None and len(built) == 2
    assert router.stats["steps_parallel"] > shared
    # nothing moved since: the same copy serves the next picture
    assert torch.equal(_render(dit, latents.clone()), reference)
    assert router.disabled_reason is None and len(built) == 2


@pytest.mark.parametrize(
    "error, wanted",
    [
        (KeyError(None), ("KeyError: None", "test_diffusion_replica_gguf_weights.py")),
        (AssertionError(), ("AssertionError", "test_diffusion_replica_gguf_weights.py")),
        (RuntimeError("weights stayed on cuda:0"), ("weights stayed on cuda:0",)),
    ],
    ids = ["no-text", "empty", "own-words"],
)
def test_the_log_names_the_cause_of_a_failed_copy(caplog, error, wanted):
    def factory():
        raise error

    dit = _GgufDit()
    router, _ = _router(dit, factory = factory)
    router.logger = logging.getLogger("test.replica")
    with caplog.at_level(logging.INFO, logger = "test.replica"):
        _render(dit, torch.randn(2, 64))
    assert router.disabled_reason.startswith("replica unavailable")
    for part in wanted:
        assert part in router.disabled_reason and part in caplog.text
    if isinstance(error, RuntimeError):
        assert router.disabled_reason == f"replica unavailable: {error}"
