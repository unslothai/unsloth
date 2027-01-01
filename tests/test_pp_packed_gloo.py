# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace as NS

import pytest
import torch
from tests.pp_gloo_train import checkpoint, same_training, train

MODES = {
    "padding_free": dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
    "packing": dict(packing = True, per_device_train_batch_size = 2, max_length = 48),
}


def test_rows_that_share_one_row_of_positions_all_train(tmp_path):
    """The batch of a user's own collator: no row after the first may be left out."""
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(padding_free = True, packing = False, per_device_train_batch_size = 8)
    args.update(gradient_accumulation_steps = 1, router_aux_loss_coef = 0.0)
    kw = dict(trainer = "sft", args = args, rows = 80, shared_positions = True, eval = True)
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    for res in (one, *two):
        assert all(s["position_ids"] == (1, 16) for s in res["seen"])
        # Training has 4 rows per batch, evaluation 2 and then 1.
        assert {s["input_ids"] for s in res["seen"]} == {(4, 16), (2, 16), (1, 16)}
    same_training(two, one)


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
            assert res["fold"]["packed"] >= 1, res["fold"]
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
    # Appended padding and documents without a target are dropped; router aux loss still counts the latter.
    real = torch.tensor([[1] * 9 + [0] * 3])
    assert [r[0] for r in env._document_rows(ids, labels, want, real = real)] == [5, 4]
    labels[0, 5:9] = -100
    assert [r[0] for r in env._document_rows(ids, labels, want, real = real)] == [5]
    assert [r[0] for r in env._document_rows(ids, labels, want, True, real)] == [5, 4]


@pytest.mark.parametrize("scale", ["none", "longrope", "neftune"])
def test_longest_document_sets_the_length_even_without_a_target(scale):
    env = _env()
    ids = torch.arange(1, 28)[None]
    labels = ids.clone()
    labels[0, :20] = -100
    rope = {"rope_type": "longrope" if scale == "longrope" else "default"}
    stage = NS(ctx = None, model = NS(config = NS(rope_scaling = rope)), num_stages = 2)
    stage.__dict__.update(n_microbatches = 4, schedule = "1f1b", schedule_auto = True)
    trainer = NS(args = NS(neftune_noise_alpha = 5 if scale == "neftune" else None))
    extra = {"packed_seq_lengths": torch.tensor([20, 4, 3])}
    rows = env._batch_documents(trainer, stage, ids, labels, extra)
    assert [r[0] for r in rows] == ([4, 3] if scale == "none" else [20, 4, 3])
    if scale != "none":
        options = env._document_plan(trainer, stage, False)
        _, per_mb, plan, packed = env._window_rows(stage, [rows], **options)
        assert packed is None and plan == [(0, 3, 3)] and per_mb == 1


def test_filler_rows_of_a_micro_batch_stay_out_of_the_router_loss():
    env = _env()
    ids = torch.arange(1, 16)[None]
    documents = [[(0, 5), (5, 4), (9, 3), (12, 2), (14, 1)]]
    rows = env._document_rows(ids, ids.clone(), documents, True)
    input_ids, _, extra = env._stack_group(rows, 0, 5, 3, 2, True)
    assert input_ids.shape == (6, 5)
    assert extra[env._REAL_TOKENS].sum(dim = 1).tolist() == [5, 4, 3, 2, 1, 0]
    assert extra["attention_mask"][-1].tolist() == [1] * 5


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("n, divisor", [(None, 1.0), (15, 4.0)])
def test_accumulation_divides_the_router_loss_once(n, divisor, packed, monkeypatch):
    env = _env()
    ids = torch.arange(1, 16)[None]
    rows = env._document_rows(ids, ids.clone(), [[(0, 5), (5, 4), (9, 3), (12, 2), (14, 1)]], True)
    seen = []
    compute_loss = lambda self: None
    compute_loss._unsloth_cpu = True
    trainer = type("T", (), {"compute_loss": compute_loss})()
    trainer.args = NS(gradient_accumulation_steps = 4)
    trainer.aux_loss_enabled, trainer.router_aux_loss_coef = True, 0.5
    ctx = NS(moe = NS(config = NS(router_aux_loss_coef = 0.5)), trainer_aux = None)
    stage = NS(ctx = ctx, step = lambda *a, **k: seen.append((ctx.trainer_aux, k["loss_scale"])))
    layout = (1, 32, [0] * 5, 1) if packed else None
    monkeypatch.setattr(env, "_compute_loss_adds_router_aux", lambda fn: True)
    monkeypatch.setattr(env, "_cpu_chunked_ce_model", lambda *a: None)
    monkeypatch.setattr(env, "_refuse_split_router_aux", lambda *a: None)
    monkeypatch.setattr(env, "_print_rank0", lambda *a: None)
    monkeypatch.setattr(env, "_router_aux_on", lambda *a: True)
    monkeypatch.setattr(env, "_window_rows", lambda *a, **k: (rows, 5, [(0, 5, 1)], layout))
    env._pp_batch_step(trainer, None, stage, None, None, {}, n, rows, None)
    assert seen == [((0.5, divisor), 0.25 if n is None else 1.0)]


@pytest.mark.parametrize("pack, batch", [(True, 16), (False, 16), (True, 2)])
def test_pp2_padded_batch_packs_its_rows_when_cheaper(pack, batch, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    checkpoint("qwen3", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(
        trainer = "sft",
        rows = 60,
        args = dict(padding_free = False, packing = False, per_device_train_batch_size = batch),
    )
    [one] = train(str(tmp_path), "one", path, **kw)
    env = {} if pack else {"UNSLOTH_PP_PACK": "0"}
    two = train(str(tmp_path), "two", path, "pp=2", 2, env = env, **kw)
    for res in (one, *two):
        assert all("attention_mask" in s for s in res["seen"]), res["seen"]
    for res in two:
        assert res["fold"].get("packed", 0) == (len(res["loss"]) if pack else 0), res["fold"]
    same_training(two, one)


def test_pp2_moe_documents_as_padded_rows_match_one_process(tmp_path):
    # The filler row must reach neither the loss nor the router loss.
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    checkpoint("qwen3_moe", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(padding_free = True, packing = False, per_device_train_batch_size = 5)
    args["router_aux_loss_coef"] = 0.5
    kw = dict(trainer = "sft", rows = 40, args = args, eval = True)
    [one] = train(str(tmp_path), "one", path, **kw)
    if not any("position_ids" in s for s in one["seen"]):
        pytest.skip("this transformers' model does not keep packed documents apart: Unsloth pads")
    two = train(str(tmp_path), "two", path, "pp=2", 2, env = {"UNSLOTH_PP_PACK": "0"}, **kw)
    for res in two:
        assert not res["fold"]["packed"], res["fold"]
    same_training(two, one)
