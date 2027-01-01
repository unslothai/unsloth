# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""pp=2: the DPO / KTO reference is the model before training, also where the first stage trains its embeddings."""

import sys

import pytest
import torch
from tests.pp_gloo_train import checkpoint, same_training, train

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"),
    pytest.mark.skipif(
        tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 10),
        reason = "pipeline parallelism needs torch >= 2.10",
    ),
]


@pytest.fixture(scope = "module")
def path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("model") / "llama")
    checkpoint("llama", path)
    return path


@pytest.mark.parametrize(
    "kind, peft",
    [
        ("dpo", {"modules_to_save": ["embed_tokens"]}),
        ("kto", {"modules_to_save": ["embed_tokens", "lm_head"]}),
        ("dpo", {"trainable_token_indices": {"embed_tokens": list(range(5, 60))}}),
    ],
)
def test_the_reference_keeps_the_old_embeddings(path, tmp_path, kind, peft):
    one = train(str(tmp_path), "one", path, trainer = kind, peft = peft)
    ranks = train(str(tmp_path), "two", path, layout = "pp=2", world = 2, trainer = kind, peft = peft)
    same_training(ranks, one[0])


@pytest.mark.parametrize(
    "peft",
    [
        {"modules_to_save": ["embed_tokens"]},
        {"trainable_token_indices": {"embed_tokens": list(range(5, 60))}},
    ],
)
def test_the_reference_of_an_adapter_trained_before(path, tmp_path, peft):
    # Newer TRL scores it with a copy of the adapter ("ref"), older TRL with the base model.
    one = train(str(tmp_path), "one", path, trainer = "dpo", peft = peft, trained = True)
    ranks = train(
        str(tmp_path), "two", path, layout = "pp=2", world = 2, trainer = "dpo", peft = peft, trained = True
    )
    same_training(ranks, one[0])
