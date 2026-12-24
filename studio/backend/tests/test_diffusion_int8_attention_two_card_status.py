# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A denoiser split over two cards keeps its attention modules outside the module tree. The INT8 attention status reads
the routes installed there, so it says "on" while the kernel runs and "off" once the routes are gone (no GPU)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_attention as I8  # noqa: E402
from core.inference import diffusion_int8_attention_dispatch as dispatch  # noqa: E402
from core.inference import diffusion_tp2 as tp2  # noqa: E402

BLOCKS = 3


class _Attn(torch.nn.Module):
    def __init__(self, processor):
        super().__init__()
        self.heads = 4
        self.processor = processor


class _Stack(torch.nn.Module):
    """One card's halves of every block per list; both halves of a block share its processor, as in diffusion_tp2."""

    def __init__(self, processors):
        super().__init__()
        cards = [[torch.nn.Sequential(_Attn(p)) for p in processors] for _ in range(2)]
        object.__setattr__(self, "_cards", cards)

    def shards(self):
        return self._cards


@pytest.fixture
def split():
    processors = [SimpleNamespace(_attention_backend = None) for _ in range(BLOCKS)]
    dit = torch.nn.Module()
    dit.transformer_blocks = torch.nn.ModuleList([_Stack(processors)])
    setattr(dit, tp2.TP_ATTR, (0, 1))
    return SimpleNamespace(transformer = dit), processors


def _route(processors):
    for p in processors:
        p._attention_backend = dispatch.Int8Route(
            None, 1, torch.float16, 0, 128, "cuda", {0: 1, 1: 1}
        )


def test_the_status_counts_the_routes_of_a_split_denoiser(split):
    pipe, processors = split
    assert not [m for m in pipe.transformer.modules() if isinstance(m, _Attn)]
    _route(processors)
    entry = I8.resolved_entry(None, pipe)
    assert entry[1] == "on"
    assert f"on {BLOCKS} attention modules" in entry[2]
    resolved = I8.annotate_resolved({"int8_attention": {}}, None, pipe)["int8_attention"]
    assert (resolved["engaged"], resolved["modules"], resolved["impl"]) == (True, BLOCKS, "cuda")


def test_the_status_is_off_when_no_route_is_installed(split):
    pipe, processors = split
    assert I8.resolved_entry(None, pipe)[1] == "off"
    _route(processors)
    assert dispatch.remove(pipe) == BLOCKS
    assert I8.resolved_entry(None, pipe)[1] == "off"
    assert (
        I8.annotate_resolved({"int8_attention": {}}, None, pipe)["int8_attention"]["engaged"]
        is False
    )
