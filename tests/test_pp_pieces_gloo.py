# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The default number of micro-batches of a pipeline step (models/pp_pieces.py): what it chooses, that both stages
choose the same, and that training with it equals one process. CPU gloo, the free memory and the work are made up."""

import types

import pytest
import torch
from tests import pp_gloo_train
from tests.pp_gloo_train import checkpoint, same_training, train

GIB = 1 << 30
# The ranks' free memory and the work of a layer, and a record of the micro-batches that really ran.
PATCH = """
from unsloth.models import pp_native, pp_pieces
free = [float(x) for x in os.environ["TEST_FREE_GIB"].split(",")][int(os.environ.get("RANK", "0"))]
pp_pieces._usable_bytes = lambda stage: int(free * (1 << 30))
pp_pieces.LAUNCH_WORK = float(os.environ["TEST_LAUNCH_WORK"])
ran, step = [], pp_native.PipelineParallel.step
def recorded(self, *args, **kwargs):
    ran.append(int(kwargs.get("n_microbatches") or self.n_microbatches))
    self.__dict__["_unsloth_driver_stats"] = {"ran": list(ran)}
    return step(self, *args, **kwargs)
pp_native.PipelineParallel.step = recorded
"""


def _two(
    tmp_path,
    monkeypatch,
    free = "64,64",
    launch = 4e10,
    env = None,
    **args,
):
    pytest.importorskip("trl")
    pytest.importorskip("torch.distributed.pipelining")
    path = str(tmp_path / "model")
    checkpoint("llama", path)
    run = pp_gloo_train.RUN
    assert run.count("\ntrainer.train()\n") == 1
    kw = dict(trainer = "sft", gc = True, rows = 80, eval = True, args = args)
    [one] = train(str(tmp_path), "one", path, **kw)
    monkeypatch.setattr(
        pp_gloo_train, "RUN", run.replace("\ntrainer.train()\n", PATCH + "\ntrainer.train()\n")
    )
    env = dict(env or {}, TEST_FREE_GIB = free, TEST_LAUNCH_WORK = str(launch))
    two = train(str(tmp_path), "two", path, "pp=2", 2, env = env, **kw)
    same_training(two, one)
    assert two[0]["driver"] == two[1]["driver"]
    return two[0]["driver"]["ran"]


@pytest.mark.parametrize(
    "free, launch, env, want",
    [
        ("64,64", 4e10, {}, 1),  # little work: one micro-batch
        ("64,64", 1e3, {}, 4),  # much work: the stages overlap
        ("64,2.0001", 4e10, {}, 4),  # one stage without memory keeps the default on both
        ("64,64", 4e10, {"UNSLOTH_PP_MICROBATCHES": "2"}, 2),  # a count somebody set stays
        ("64,64", 4e10, {"UNSLOTH_PP_SCHEDULE": "1f1b"}, 4),  # so does a schedule
    ],
)
def test_a_padded_batch(free, launch, env, want, tmp_path, monkeypatch):
    ran = _two(tmp_path, monkeypatch, free, launch, env)
    assert ran == [want] * 3, ran


def test_an_accumulation_window_runs_at_most_one_micro_batch_per_batch(tmp_path, monkeypatch):
    ran = _two(tmp_path, monkeypatch, gradient_accumulation_steps = 3)
    assert len(ran) == 3 and max(ran) <= 3, ran  # by default up to 12 a step, one for each row


@pytest.mark.parametrize("mode", ["padding_free", "packing"])
def test_packed_rows(mode, tmp_path, monkeypatch):
    args = {
        "padding_free": dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
        "packing": dict(packing = True, per_device_train_batch_size = 2, max_length = 48),
    }[mode]
    ran = _two(tmp_path, monkeypatch, **args)
    assert ran == [1] * 3, ran


def test_the_count_follows_the_measured_step_times():
    """Two RTX 3090, 4 rows, seconds per step with 1, 2 and 4 micro-batches; multiply-adds of a layer per token."""
    from unsloth.models.pp_pieces import LAUNCH_WORK_EXPERTS, pieces_worth
    for work, tokens, seconds in (
        (81e6, 2600, {1: 0.272, 2: 0.296, 4: 0.419}),  # Qwen4
        (81e6, 5120, {1: 0.484, 2: 0.456, 4: 0.521}),
        (103e6, 5120, {1: 0.567, 2: 0.538, 4: 0.607}),  # Gemma 4 MoE
    ):
        best = min(seconds, key = seconds.get)
        assert pieces_worth(work * tokens / LAUNCH_WORK_EXPERTS, seconds, 2) == best


def test_accumulated_batches_overlap_without_being_cut():
    from unsloth.models.pp_pieces import pieces_worth

    assert pieces_worth(6.0, (1, 2, 4), 2) == 2
    assert pieces_worth(6.0, (1, 2, 4), 2, batches = 8) <= 2
    assert pieces_worth(1.0, (1, 2, 4), 2, batches = 8) == 1


def test_the_work_of_a_layer_counts_the_experts_a_token_visits():
    from unsloth.models.pp_pieces import LAUNCH_WORK, LAUNCH_WORK_EXPERTS, layer_work

    layer = torch.nn.Module()
    layer.q_proj = torch.nn.Linear(8, 16)
    layer.q_proj.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(8, 4)})
    config = types.SimpleNamespace(hidden_size = 8, intermediate_size = 32)
    assert layer_work(layer, config) == 8 * 16 / LAUNCH_WORK
    layer.experts = torch.nn.ModuleList([torch.nn.Linear(8, 32) for _ in range(4)])
    config.top_k_experts, config.moe_intermediate_size = 2, 24
    assert layer_work(layer, config) == (8 * 16 + 3 * 2 * 8 * 24) / LAUNCH_WORK_EXPERTS


def _stage(**more):
    layout = types.SimpleNamespace(microbatches = None)
    return types.SimpleNamespace(
        env_layout = layout,
        n_microbatches = 4,
        num_stages = 2,
        schedule = "1f1b",
        schedule_auto = True,
        **more,
    )


def test_later_batches_keep_the_rows_of_a_micro_batch():
    from unsloth.models.pp_env import resolve_microbatches

    stage = _stage(_unsloth_pieces = (2, 2, 100, 200))
    assert [resolve_microbatches(stage, rows)[0] for rows in (4, 2, 1, 3, 8)] == [2, 1, 1, 3, 4]
    stage.env_layout.microbatches = 4
    assert resolve_microbatches(stage, 4) == (4, 0)


@pytest.mark.parametrize(
    "lengths, max_length, want",
    [
        ([100] * 40, 2048, 1),
        ([100] * 39 + [300], 2048, 2),  # the longest row decides what fits, wherever it comes
        ([100] * 39 + [9000], 2048, 4),
        ([100] * 39 + [9000], 200, 1),  # cut to max_length
        (None, 2048, 4),  # a stream: full rows
        (None, None, 4),  # and nothing cuts them
    ],
)
def test_the_longest_row_of_the_dataset_must_fit(lengths, max_length, want, monkeypatch):
    import torch.distributed as dist
    from datasets import Dataset
    from unsloth.models import pp_env, pp_pieces

    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(pp_pieces, "_applies", lambda stage: True)
    monkeypatch.setattr(pp_pieces, "_tokens_that_fit", lambda stage, config: 900)
    monkeypatch.setattr(pp_env, "_comm_device", lambda stage: torch.device("cpu"))
    layer = torch.nn.Linear(8, 8)
    layer.in_features, parts = 8, types.SimpleNamespace(decoder = None, layers = [layer])
    stage = _stage(parts = parts, start = 0, end = 1, group = None)
    data = Dataset.from_dict({"input_ids": [[1] * n for n in lengths]}) if lengths else None
    args = types.SimpleNamespace(per_device_train_batch_size = 4, max_length = max_length)
    trainer = types.SimpleNamespace(args = args, model = None, train_dataset = data, eval_dataset = None)
    pp_pieces.plan_pieces(trainer, stage, 100)
    assert pp_env.resolve_microbatches(stage, 4)[0] == want
    monkeypatch.setattr(pp_pieces, "_tokens_that_fit", lambda stage, config: 1 << 40)
    pp_pieces.plan_pieces(trainer, stage, 9000)  # decided once
    assert pp_env.resolve_microbatches(stage, 4)[0] == want


def test_a_second_trainer_on_the_model_plans_for_its_own_rows(monkeypatch):
    import torch.distributed as dist
    from datasets import Dataset
    from unsloth.models import pp_env, pp_pieces

    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(pp_pieces, "_applies", lambda stage: True)
    monkeypatch.setattr(pp_pieces, "_tokens_that_fit", lambda stage, config: 900)
    monkeypatch.setattr(pp_env, "_comm_device", lambda stage: torch.device("cpu"))
    parts = types.SimpleNamespace(decoder = None, layers = [torch.nn.Linear(8, 8)])
    stage = _stage(parts = parts, start = 0, end = 1, group = None)

    def trainer(tokens):
        data = Dataset.from_dict({"input_ids": [[1] * tokens] * 8})
        args = types.SimpleNamespace(per_device_train_batch_size = 4, max_length = 2048)
        return types.SimpleNamespace(args = args, model = None, train_dataset = data, eval_dataset = None)

    short, long = trainer(100), trainer(800)
    for one, want in ((short, 1), (long, 4), (short, 1)):
        pp_pieces.plan_pieces(one, stage, 100)
        assert pp_env.resolve_microbatches(stage, 4)[0] == want


@pytest.mark.parametrize("one_step", [True, False])
@pytest.mark.parametrize("packs", [True, False])
@pytest.mark.parametrize("pieces, rows", [(1, 2), (2, 1)])
def test_documents_stay_within_the_memory_that_was_checked(
    pieces, rows, packs, one_step, monkeypatch
):
    """Two packed rows of 2048 tokens. Documents that cannot be packed are padded to the longest of them."""
    from unsloth.models import pp_env

    monkeypatch.setattr(pp_env, "_packs_documents", lambda stage: packs)
    ids = torch.ones(1, 1500, dtype = torch.long)
    lengths = [1500, 1500] + [109] * 10
    documents = [(n, ids[:, :n], ids[:, :n], {}) for n in lengths]

    def largest(stage):
        _, per_mb, plan, packed = pp_env._window_rows(stage, [documents], one_step = one_step)
        if packed is not None:
            return packed[1], packed[0]
        return max(per_mb * lengths[start] for start, _, _ in plan), None

    held = rows * 2048
    tokens, m = largest(_stage(_unsloth_pieces = (pieces, rows, 10**6, held)))
    if packs:
        assert m == pieces and tokens <= held  # still as few as planned
    else:
        assert tokens <= max(held, largest(_stage())[0])


def test_launches_count_in_the_plans_of_packed_and_accumulated_batches():
    from unsloth.models import pp_env

    lengths = [100] * 8
    assert (
        pp_env._pack_plan(lengths, 4, 2, 1, None)[1] > 2
    )  # overlap alone: more, smaller micro-batches
    assert pp_env._pack_plan(lengths, 4, 2, 1, None, 10**6)[1:3] == (
        2,
        400,
    )  # as large as they may be
    for launch in (0, 50, 1000):  # the plan of a window and its cost count the same turns
        plan = pp_env._fold_plan(lengths, 2, 2, 1, None, launch)
        assert plan == [(0, 8, 4)]
        assert pp_env._fold_cost(plan, lengths, 2, 2, launch) == 5 * (200 + launch)
