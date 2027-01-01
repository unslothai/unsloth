# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""pp=2: the DPO / KTO reference is the model before training, also where the first stage trains its embeddings."""

import sys

import pytest
from tests.pp_gloo_train import checkpoint, same_training, train

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"),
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
