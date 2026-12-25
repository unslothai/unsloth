# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed and padding-free SFTTrainer batches over two pipeline stages (UNSLOTH_PARALLEL=pp=2): the documents of
each batch are laid out as micro-batches of equal length, and losses, every gradient and the weights equal one
process. CPU gloo, fp32, tiny random checkpoints."""

import pytest
import torch
from tests.pp_gloo_train import checkpoint, same_training, train

MODES = {
    "padding_free": dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
    "packing": dict(packing = True, per_device_train_batch_size = 2, max_length = 48),
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("family", ["llama", "qwen3", "gemma3_text", "qwen3_moe", "qwen2_moe"])
def test_pp2_packed_sft_matches_one_process(family, mode, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    path = checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    moe = family.endswith("_moe")
    for ga, aux in ((1, 0.5 if moe else 0.0), (2, 0.0)):
        args = dict(MODES[mode], gradient_accumulation_steps = ga, router_aux_loss_coef = aux)
        kw = dict(trainer = "sft", args = args, rows = 80, eval = True)
        [one] = train(str(tmp_path), f"one{ga}", path, **kw)
        two = train(str(tmp_path), f"two{ga}", path, "pp=2", 2, **kw)
        if not any("position_ids" in s for s in one["seen"]):
            pytest.skip(
                "this transformers' model does not keep packed documents apart: Unsloth pads"
            )
        for res in (one, *two):
            assert all("position_ids" in s and "attention_mask" not in s for s in res["seen"]), res[
                "seen"
            ]
        for rank, res in enumerate(two):
            assert f"stage {rank}" in res["stage"], res["stage"]
            assert res["fold"]["packed"] >= 1, res["fold"]  # documents ran back to back, not padded
        same_training(two, one)


def test_pp2_x_ddp2_packed_replicas_match_one_process(tmp_path):
    # The replicas pack different numbers of documents, and plan the same schedule steps.
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(padding_free = True, packing = False, router_aux_loss_coef = 0.0)
    [one] = train(
        str(tmp_path),
        "one",
        path,
        trainer = "sft",
        rows = 80,
        args = dict(args, per_device_train_batch_size = 24),
    )
    four = train(
        str(tmp_path),
        "four",
        path,
        "pp=2,dp=2",
        4,
        trainer = "sft",
        rows = 80,
        args = dict(args, per_device_train_batch_size = 12),
    )
    stages = [[r for r in four if f"stage {k}" in r["stage"]] for k in range(2)]
    assert [len(s) for s in stages] == [2, 2]
    for res in four:
        assert res["fold"]["packed"] >= 1, res["fold"]
    for pair in zip(*stages):
        same_training(pair, one)


def _env():
    from unsloth.models import pp_env
    return pp_env


def test_documents_of_a_packed_batch():
    env = _env()
    ids = torch.arange(1, 13)[None]
    labels = ids.clone()
    lengths = torch.tensor([5, 4, 3])
    positions = torch.cat([torch.arange(n) for n in (5, 4, 3)])[None]
    want = [[(0, 5), (5, 4), (9, 3)]]
    assert env._packed_documents(ids, {"packed_seq_lengths": lengths}) == want
    assert env._packed_documents(ids, {"position_ids": positions}) == want
    ones = torch.ones_like(ids)
    assert env._packed_documents(ids, {"position_ids": positions, "attention_mask": ones}) == want
    # Ordinary rows, left padding and positions that never restart are not packed.
    assert env._packed_documents(ids, {"position_ids": torch.arange(12)[None]}) is None
    assert env._packed_documents(ids, {}) is None
    left = torch.tensor([[1, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
    mask = torch.tensor([[0, 0] + [1] * 10])
    assert env._packed_documents(ids, {"position_ids": left, "attention_mask": mask}) is None
    with pytest.raises(ValueError, match = "sum to 13"):
        env._packed_documents(ids, {"packed_seq_lengths": torch.tensor([10, 3])})
    with pytest.raises(ValueError, match = "cannot tell the documents apart"):
        env._packed_documents(ids.view(2, 6), {"packed_seq_lengths": lengths})
    rows = env._document_rows(ids, labels, want)
    assert [r[0] for r in rows] == [5, 4, 3] and all(int(r[2][0, 0]) == -100 for r in rows)
    assert torch.equal(torch.cat([r[1] for r in rows], dim = 1), ids)
    # The padding a collator appended as a document of its own, and a document without a target, are left out
    # (the router auxiliary loss still counts the latter).
    real = torch.tensor([[1] * 9 + [0] * 3])
    assert [r[0] for r in env._document_rows(ids, labels, want, real = real)] == [5, 4]
    labels[0, 5:9] = -100
    assert [r[0] for r in env._document_rows(ids, labels, want, real = real)] == [5]
    assert [r[0] for r in env._document_rows(ids, labels, want, True, real)] == [5, 4]


@pytest.mark.parametrize("rope", ["default", "longrope"])
def test_longest_document_without_a_target_still_sets_the_rope_length(rope):
    from types import SimpleNamespace as NS

    env = _env()
    ids = torch.arange(1, 13)[None]
    labels = ids.clone()
    labels[0, :7] = -100
    stage = NS(ctx = None, model = NS(config = NS(rope_scaling = {"rope_type": rope})))
    extra = {"packed_seq_lengths": torch.tensor([7, 5])}
    rows = env._batch_documents(NS(), stage, ids, labels, extra)
    assert [r[0] for r in rows] == ([7, 5] if rope == "longrope" else [5])


@pytest.mark.parametrize("pack", [True, False])
def test_pp2_padded_batch_packs_its_rows_when_cheaper(pack, tmp_path):
    # One padded batch per optimizer step: rows of very different lengths run back to back.
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    checkpoint("qwen3", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(
        trainer = "sft",
        rows = 60,
        args = dict(padding_free = False, packing = False, per_device_train_batch_size = 16),
    )
    [one] = train(str(tmp_path), "one", path, **kw)
    env = {} if pack else {"UNSLOTH_PP_PACK": "0"}
    two = train(str(tmp_path), "two", path, "pp=2", 2, env = env, **kw)
    for res in (one, *two):
        assert all("attention_mask" in s for s in res["seen"]), res["seen"]
    for res in two:
        assert bool(res["fold"].get("packed")) == pack, res["fold"]
    same_training(two, one)
