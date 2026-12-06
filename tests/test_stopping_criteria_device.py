# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""create_stopping_criteria must not assume CUDA; non-CUDA builds failed at construction."""

import types

import pytest
from real_accelerator import (
    has_real_cuda,
)
import torch

from unsloth.chat_templates import create_stopping_criteria


class _FakeTokenizer:
    """Just enough surface for create_stopping_criteria; no network, no files."""

    def __init__(self, eos_token_id = 2):
        self.eos_token_id = eos_token_id

    def __call__(
        self,
        texts,
        add_special_tokens = False,
        return_tensors = "pt",
    ):
        # "\n" + stop_word -> [newline, stop, stop]; the caller drops the newline.
        return types.SimpleNamespace(input_ids = torch.tensor([[13, 100, 101]]))


def test_eos_criteria_builds_and_runs_on_cpu():
    criteria = create_stopping_criteria(_FakeTokenizer(eos_token_id = 2))

    assert criteria[0].stop_token.device.type == "cpu"
    assert criteria[0](torch.tensor([9, 9, 2]), None) is True
    assert criteria[0](torch.tensor([9, 9, 3]), None) is False


def test_multi_token_criteria_builds_and_runs_on_cpu():
    criteria = create_stopping_criteria(_FakeTokenizer(), stop_word = "<|stop|>")

    assert criteria[0].length == 2
    assert criteria[0].single_match is False
    assert criteria[0].stop_token.device.type == "cpu"
    assert criteria[0](torch.tensor([7, 100, 101]), None) is True
    assert criteria[0](torch.tensor([100, 101, 7]), None) is False


# Not cuda.is_available() (spoofed True) nor has_real_accelerator() (true on XPU-only hosts).
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a real CUDA device")
def test_stop_token_follows_the_input_device():
    criteria = create_stopping_criteria(_FakeTokenizer(eos_token_id = 2))

    assert criteria[0](torch.tensor([9, 9, 2], device = "cuda"), None) is True
    assert criteria[0].stop_token.device.type == "cuda"
    pointer = criteria[0].stop_token.data_ptr()

    assert criteria[0](torch.tensor([9, 9, 2], device = "cuda"), None) is True
    assert criteria[0].stop_token.data_ptr() == pointer

    assert criteria[0](torch.tensor([9, 9, 2]), None) is True
    assert criteria[0].stop_token.device.type == "cpu"


@pytest.mark.parametrize(
    "stop_word, rows, expected",
    [
        ("eos_token", [[7, 8, 2], [7, 8, 3]], [True, False]),
        ("eos_token", [[7, 8, 3], [7, 8, 2]], [False, True]),
        ("<|stop|>", [[7, 100, 101], [7, 100, 8]], [True, False]),
        ("<|stop|>", [[7, 100, 8], [7, 100, 101]], [False, True]),
        ("<|stop|>", [[100], [101]], [False, False]),
    ],
)
def test_stopping_criteria_matches_each_sequence(stop_word, rows, expected):
    criteria = create_stopping_criteria(_FakeTokenizer(), stop_word = stop_word)
    result = criteria(torch.tensor(rows), scores = None)
    torch.testing.assert_close(result, torch.tensor(expected))


def test_multi_eos_matches_any_final_id():
    criteria = create_stopping_criteria(_FakeTokenizer(eos_token_id = [128001, 128009]))

    assert criteria[0](torch.tensor([7, 128001]), None) is True
    assert criteria[0](torch.tensor([7, 128009]), None) is True
    assert criteria[0](torch.tensor([7, 8]), None) is False
    result = criteria(torch.tensor([[7, 128001], [7, 128009], [7, 8], [128001, 7]]), scores = None)
    torch.testing.assert_close(result, torch.tensor([True, True, False, False]))


@pytest.mark.parametrize("eos_token_id", [None, []])
def test_missing_or_empty_eos_raises(eos_token_id):
    with pytest.raises(ValueError, match = "eos_token_id"):
        create_stopping_criteria(_FakeTokenizer(eos_token_id = eos_token_id))


class _MappingTokenizer:
    eos_token_id = 2

    def __init__(self, mapping):
        self.mapping = mapping

    def __call__(
        self,
        texts,
        add_special_tokens = False,
        return_tensors = "pt",
    ):
        return types.SimpleNamespace(input_ids = torch.tensor([self.mapping[texts[0]]]))


def test_bpe_merged_newline_stop_word_uses_plain_encoding():
    tok = _MappingTokenizer({"\n#": [999], "\n": [10], "#": [42]})
    criteria = create_stopping_criteria(tok, stop_word = "#")

    assert criteria[0].length == 1
    torch.testing.assert_close(criteria[0].stop_token, torch.tensor([42]))
    assert criteria[0](torch.tensor([7, 42]), None) is True


def test_multi_token_newline_prefix_is_stripped():
    tok = _MappingTokenizer({"\nEND": [10, 11, 50, 51], "\n": [10, 11], "END": [50, 51]})
    criteria = create_stopping_criteria(tok, stop_word = "END")

    torch.testing.assert_close(criteria[0].stop_token, torch.tensor([50, 51]))
    assert criteria[0](torch.tensor([7, 50, 51]), None) is True


def test_empty_stop_word_raises():
    with pytest.raises(ValueError, match = "non-empty string"):
        create_stopping_criteria(_FakeTokenizer(), stop_word = "")
