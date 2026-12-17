# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools

import pytest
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


def _checkpointing_wrapper(forward):
    # GradientCheckpointingLayer.__init_subclass__ on transformers >= 5.23 replaces the class forward with this.
    @functools.wraps(forward)
    def forward_with_checkpointing(self, *args, **kwargs):
        return forward(self, *args, **kwargs)

    return forward_with_checkpointing


@pytest.mark.parametrize("cls", [_StreamBlock, _PlainBlock])
def test_detection_sees_through_the_transformers_checkpointing_wrapper(cls):
    wrapped = type(cls.__name__, (cls,), {"forward": _checkpointing_wrapper(cls.forward)})
    assert _enters_cuda_stream(wrapped()) is (cls is _StreamBlock)


def _stream_decoder_layer():
    from transformers.modeling_layers import GradientCheckpointingLayer
    class StreamDecoderLayer(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            with torch.cuda.stream(torch.cuda.default_stream(hidden_states.device)):
                return self.proj(hidden_states) + hidden_states

    return StreamDecoderLayer


@pytest.mark.parametrize("hip", [None, "7.13"])
def test_patch_block_compile_routes_stream_block_by_backend(monkeypatch, capsys, hip):
    import unsloth.models._block_compile as M

    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    reached = []

    def stop(layers):
        reached.extend(layers)
        if layers:
            raise RuntimeError("stop before install")

    monkeypatch.setattr(M, "_set_block_peers", stop)
    text = torch.nn.Module()
    text.embed_tokens = torch.nn.Embedding(16, 8)
    text.layers = torch.nn.ModuleList([_stream_decoder_layer()()])
    if hip is None:
        with pytest.raises(RuntimeError, match = "stop before install"):
            M.patch_block_compile(text)
        assert reached == [text.layers[0]]
    else:
        assert M.patch_block_compile(text) == []
        assert reached == []
        assert text.layers[0]._unsloth_block_mode == M._OFF
        assert "not block compiled on ROCm" in capsys.readouterr().out
