# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU tests: a streamed image text encoder keeps its token table in RAM (same rows), tied tables keep streaming."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.hooks")

from core.inference import diffusion_memory as mem  # noqa: E402
from core.inference.diffusion_te_embed_host import EMBED_HOST_ENV  # noqa: E402


class _TinyLM(torch.nn.Module):
    def __init__(self, tied = False):
        super().__init__()
        torch.manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(50, 8).to(torch.bfloat16)
        self.proj = torch.nn.Linear(8, 8).to(torch.bfloat16)
        if tied:
            self.lm_head = torch.nn.Linear(8, 50, bias = False).to(torch.bfloat16)
            self.lm_head.weight = self.embed_tokens.weight

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids):
        return self.proj(self.embed_tokens(input_ids))


def _streamed(tied = False):
    from diffusers.hooks import apply_group_offloading

    m = _TinyLM(tied)
    apply_group_offloading(
        m,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "leaf_level",
        use_stream = False,
    )
    return m


@pytest.fixture(autouse = True)
def _tiny_tables_count(monkeypatch):
    monkeypatch.setattr(mem, "TOKEN_TABLE_HOST_MIN_MIB", 0)


def test_small_table_keeps_streaming(monkeypatch):
    monkeypatch.setattr(mem, "TOKEN_TABLE_HOST_MIN_MIB", 256)
    assert mem._keep_token_table_on_host(_streamed()) is False


def test_table_leaves_the_groups_and_the_rows_are_the_same(monkeypatch):
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    ref, m = _streamed(), _streamed()
    before = len(mem._offload_groups(m))
    assert mem._keep_token_table_on_host(m) is True
    assert len(mem._offload_groups(m)) == before - 1
    ids = torch.tensor([[0, 3, 49, 3]])
    with torch.no_grad():
        assert torch.equal(ref(ids), m(ids))


def test_tied_table_and_kill_switch_keep_streaming(monkeypatch):
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    tied = _streamed(tied = True)
    before = len(mem._offload_groups(tied))
    assert mem._keep_token_table_on_host(tied) is False
    assert len(mem._offload_groups(tied)) == before
    monkeypatch.setenv(EMBED_HOST_ENV, "0")
    assert mem._keep_token_table_on_host(_streamed()) is False


def test_encoder_without_a_token_table_is_left_alone():
    assert mem._keep_token_table_on_host(torch.nn.Linear(2, 2)) is False


def test_plain_host_table_without_a_file_mapping(monkeypatch):
    """Windows (and any table read into RAM): no mapping to check, the rows still come from the host table."""
    import sys

    from core.inference.diffusion_te_embed_host import file_mapped

    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    monkeypatch.setattr(sys, "platform", "win32")
    ref, m = _streamed(), _streamed()
    assert file_mapped(m.embed_tokens.weight.data) is False
    assert mem._keep_token_table_on_host(m) is True
    ids = torch.tensor([[7, 7, 1]])
    with torch.no_grad():
        assert torch.equal(ref(ids), m(ids))


def test_encoder_resident_on_the_card_is_unchanged(monkeypatch):
    """A card with room for the whole encoder installs no offload groups: its table stays with the other weights."""
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    m = _TinyLM()
    assert mem._keep_token_table_on_host(m) is False
    assert "forward" not in m.embed_tokens.__dict__


def test_a_forward_that_stops_halfway_leaves_the_next_one_right(monkeypatch):
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    ref, m = _streamed(), _streamed()
    assert mem._keep_token_table_on_host(m) is True
    ids = torch.tensor([[2, 9]])

    def stop(*_a):
        raise RuntimeError("stopped")

    handle = m.proj.register_forward_pre_hook(stop)
    with torch.no_grad(), pytest.raises(RuntimeError, match = "stopped"):
        m(ids)
    handle.remove()
    with torch.no_grad():
        assert torch.equal(ref(ids), m(ids))
