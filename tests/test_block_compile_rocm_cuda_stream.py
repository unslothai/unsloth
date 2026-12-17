# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import torch

from unsloth.models._block_compile import _enters_cuda_stream


class _StreamBlock(torch.nn.Module):
    def forward(self, hidden_states):
        # The Nemotron-H remote code block.
        with torch.cuda.stream(torch.cuda.default_stream(hidden_states.device)):
            return hidden_states * 2


class _PlainBlock(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states * 2


def test_a_block_entering_cuda_stream_is_detected():
    assert _enters_cuda_stream(_StreamBlock())


def test_a_plain_block_is_not():
    assert not _enters_cuda_stream(_PlainBlock())
