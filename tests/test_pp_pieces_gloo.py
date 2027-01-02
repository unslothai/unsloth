# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch
from tests import pp_gloo_train
from tests.pp_gloo_train import checkpoint, same_training, train

GIB = 1 << 30
PATCH = """
from unsloth.models import pp_native, pp_pieces
free = [float(x) for x in os.environ["TEST_FREE_GIB"].split(",")][int(os.environ.get("RANK", "0"))]
pp_pieces._usable_bytes = lambda stage: int(free * (1 << 30))
pp_pieces.LAUNCH_WORK = float(os.environ["TEST_LAUNCH_WORK"])
stats, step = {"ran": [], "widths": [], "seen": []}, pp_native.PipelineParallel.step
def recorded(self, *args, **kwargs):
    stats["ran"].append(int(kwargs.get("n_microbatches") or self.n_microbatches))
    stats["widths"].append(args[0].shape[1])
    self.__dict__["_unsloth_driver_stats"] = stats
    return step(self, *args, **kwargs)
pp_native.PipelineParallel.step = recorded
"""


def _two(*args, **kwargs):
    return _driver(*args, **kwargs)["ran"]


def _driver(
    tmp_path,
    monkeypatch,
    free = "64,64",
    launch = 4e10,
    env = None,
    family = "llama",
    both = "",
    stages = "",
    gc = True,
    compile = False,
    limit = 2e-5,
    **args,
):
    pytest.importorskip("trl")
    pytest.importorskip("torch.distributed.pipelining")
    path = str(tmp_path / "model")
    checkpoint(family, path)
    run = pp_gloo_train.RUN
    assert run.count("\ntrainer.train(") == 1
    run = run.replace("\ntrainer.train(", both + "\ntrainer.train(")
    monkeypatch.setattr(pp_gloo_train, "RUN", run)
    kw = dict(trainer = "sft", gc = gc, rows = 80, eval = True, compile = compile, args = args)
    [one] = train(str(tmp_path), "one", path, **kw)
    monkeypatch.setattr(
        pp_gloo_train, "RUN", run.replace("\ntrainer.train(", PATCH + stages + "\ntrainer.train(")
    )
    env = dict(env or {}, TEST_FREE_GIB = free, TEST_LAUNCH_WORK = str(launch))
    two = train(str(tmp_path), "two", path, "pp=2", 2, env = env, **kw)
    same_training(two, one, limit = limit)
    assert two[0]["driver"] == two[1]["driver"]
    return two[0]["driver"]


@pytest.mark.parametrize(
    "free, launch, env, want",
    [
        ("64,64", 4e10, {}, 1),
        ("64,64", 1e3, {}, 4),
        ("64,2.0001", 4e10, {}, 4),  # one stage without memory keeps the default on both
        ("64,64", 4e10, {"UNSLOTH_PP_MICROBATCHES": "2"}, 2),
        ("64,64", 4e10, {"UNSLOTH_PP_SCHEDULE": "1f1b"}, 4),
    ],
)
def test_a_padded_batch(free, launch, env, want, tmp_path, monkeypatch):
    ran = _two(tmp_path, monkeypatch, free, launch, env)
    assert ran == [want] * 3, ran


def test_an_accumulation_window_runs_at_most_one_micro_batch_per_batch(tmp_path, monkeypatch):
    ran = _two(tmp_path, monkeypatch, gradient_accumulation_steps = 3)
    assert len(ran) == 3 and max(ran) <= 3, ran


@pytest.mark.parametrize("mode", ["padding_free", "packing"])
def test_packed_rows(mode, tmp_path, monkeypatch):
    args = {
        "padding_free": dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
        "packing": dict(packing = True, per_device_train_batch_size = 2, max_length = 48),
    }[mode]
    ran = _two(tmp_path, monkeypatch, **args)
    assert ran == [1] * 3, ran


ROUTER = """
if "router_aux_loss_coef" not in Config.__dataclass_fields__:
    model.config.output_router_logits, model.config.router_aux_loss_coef = True, 0.5
"""
NO_MASK = """
def no_mask(rows, collate = trainer.data_collator):
    batch = dict(collate(rows))
    mask = batch.pop("attention_mask")
    batch["position_ids"] = torch.arange(mask.shape[1]).expand_as(mask).clone()
    return batch
trainer.data_collator = no_mask
"""
GRAPH_ROWS = """
from unsloth.models import pp_env
from unsloth.models._block_compile import graph_bucket_length
pp_env.pipeline_row_length = graph_bucket_length
"""


@pytest.mark.parametrize(
    "family, both, args",
    [
        ("llama", "", {}),
        ("llama", "", dict(padding_free = True, packing = False, per_device_train_batch_size = 12)),
        ("qwen3_moe", ROUTER, dict(router_aux_loss_coef = 0.5)),
        ("qwen3_moe", ROUTER + NO_MASK, dict(router_aux_loss_coef = 0.5)),
    ],
    ids = ["padded", "packed", "router", "router_no_mask"],
)
def test_rows_at_a_graph_length_train_the_same(family, both, args, tmp_path, monkeypatch):
    from unsloth.models._block_compile import graph_bucket_length

    transformers = pytest.importorskip("transformers")
    if NO_MASK in both and transformers.__version__.startswith("5.5."):
        args = dict(args, limit = 4e-5)  # rounding reaches 2.5e-5 there
    driver = _driver(tmp_path, monkeypatch, family = family, both = both, stages = GRAPH_ROWS, **args)
    assert driver["ran"] == [1] * 3, driver
    assert [graph_bucket_length(n) for n in driver["widths"]] == driver["widths"], driver


LAUNCH_BOUND = """
from unsloth.models import _block_compile as bc
bc._CUDAGRAPH_MODE, bc._CUDAGRAPH_STATE = "auto", bc._new_cudagraph_state()
bc._auto_platform_reason = bc._auto_static_reason = lambda *args: None
bc._pipeline_local_reason = lambda layers, device: None if layers else "no layers"
bc._auto_time = lambda call, device: (call(), 3e-3, 1e-3)
bc._run_pays_for_graphs = lambda: True
torch.cuda.mem_get_info = lambda device = None: (40 << 30, 80 << 30)
observe, order = bc._auto_observe, {}
def observed(layer, *args):
    verdict = observe(layer, *args)
    if torch._C._current_graph_task_id() == -1 and layer.training:
        stats["seen"].append([trainer.state.global_step, order.setdefault(id(layer), len(order)), verdict])
    return "plain" if verdict == "graphs" else verdict  # nothing records on a CPU
bc._auto_observe = observed
"""


def test_every_layer_of_both_stages_takes_the_graphs(tmp_path, monkeypatch):
    """The whole way from the trainer to the layers, not the vote alone."""
    if torch.__version__ < "2.11":
        pytest.skip("one micro-batch over two stages")
    driver = _driver(
        tmp_path,
        monkeypatch,
        env = {"UNSLOTH_PP_MICROBATCHES": "1"},
        stages = LAUNCH_BOUND,
        gc = False,
        compile = True,
        max_steps = 10,
    )
    late = [(layer, verdict) for step, layer, verdict in driver["seen"] if step >= 7]
    assert late == [(0, "graphs"), (1, "graphs")] * 3, driver["seen"]


def test_the_count_follows_the_measured_step_times():
    """Two RTX 3090, 4 rows, seconds per step for 1, 2 and 4 micro-batches (Qwen4; Gemma 4 MoE)."""
    from unsloth.models.pp_pieces import LAUNCH_WORK_EXPERTS, pieces_worth
    for work, tokens, seconds in (
        (81e6, 2600, {1: 0.272, 2: 0.296, 4: 0.419}),
        (81e6, 5120, {1: 0.484, 2: 0.456, 4: 0.521}),
        (103e6, 5120, {1: 0.567, 2: 0.538, 4: 0.607}),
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
        ([100] * 39 + [300], 2048, 2),
        ([100] * 39 + [9000], 2048, 4),
        ([100] * 39 + [9000], 200, 1),
        (None, 2048, 4),  # a stream: full rows
        (None, None, 4),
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


@pytest.mark.parametrize(
    "length, padded, want",
    [
        (100, True, 1),
        (2048, True, 4),  # a collator that pads every batch to a fixed width
        (2048, False, 1),  # packed documents: the batch is as long as all of its tokens
    ],
)
def test_the_width_a_collator_pads_to_must_fit(length, padded, want, monkeypatch):
    import torch.distributed as dist
    from datasets import Dataset
    from unsloth.models import pp_env, pp_pieces

    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(pp_pieces, "_applies", lambda stage: True)
    monkeypatch.setattr(pp_pieces, "_tokens_that_fit", lambda stage, config: 900)
    monkeypatch.setattr(pp_env, "_comm_device", lambda stage: torch.device("cpu"))
    parts = types.SimpleNamespace(decoder = None, layers = [torch.nn.Linear(8, 8)])
    stage = _stage(parts = parts, start = 0, end = 1, group = None)
    data = Dataset.from_dict({"input_ids": [[1] * 100] * 8})
    args = types.SimpleNamespace(per_device_train_batch_size = 4, max_length = 2048)
    trainer = types.SimpleNamespace(args = args, model = None, train_dataset = data, eval_dataset = None)
    pp_pieces.plan_pieces(trainer, stage, length, padded = padded)
    assert pp_env.resolve_microbatches(stage, 4)[0] == want


@pytest.mark.parametrize(
    "targets, fused, whole",
    [(["q_proj"], "1", False), (["q_proj", "lm_head"], "1", True), (["q_proj"], "0", True)],
)
def test_logits_are_reserved_where_the_loss_needs_them_whole(targets, fused, whole, monkeypatch):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth.models import pp_pieces

    monkeypatch.setenv("UNSLOTH_PP_FUSED_CE", fused)
    monkeypatch.setattr(pp_pieces, "_usable_bytes", lambda stage: 64 * GIB)
    config = LlamaConfig(
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        vocab_size = 4096,
        tie_word_embeddings = False,
    )
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(r = 4, target_modules = targets))
    parts = types.SimpleNamespace(inner = model.get_base_model())
    stage = types.SimpleNamespace(is_last = True, parts = parts, module = model)
    state = sum(12 * p.numel() for p in model.parameters() if p.requires_grad)
    each = 512 * 32 + (10 * 4096 if whole else 0)
    assert pp_pieces._tokens_that_fit(stage, config) == (62 * GIB - state) // each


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
    """Rows of 2048 tokens; documents that cannot be packed are padded to the longest of them."""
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
        assert m == pieces and tokens <= held
    else:
        assert tokens <= max(held, largest(_stage())[0])


def test_documents_are_packed_when_padding_them_needs_more_than_was_checked(monkeypatch):
    from unsloth.models import pp_env

    monkeypatch.setattr(pp_env, "_packs_documents", lambda stage: True)
    ids = torch.ones(1, 256, dtype = torch.long)
    documents = [(n, ids[:, :n], ids[:, :n], {}) for n in (211, 200, 164, 147, 109, 92, 45, 41, 15)]
    # Five packed rows cost more turns than four padded ones of 3 x 211 tokens.
    stage = _stage(_unsloth_pieces = (4, 1, 2000, 256))
    packed = pp_env._window_rows(stage, [documents])[3]
    assert packed is not None and packed[1] <= 256


def test_launches_count_in_the_plans_of_packed_and_accumulated_batches():
    from unsloth.models import pp_env

    lengths = [100] * 8
    assert (
        pp_env._pack_plan(lengths, 4, 2, 1, None)[1] > 2
    )  # overlap alone: more, smaller micro-batches
    assert pp_env._pack_plan(lengths, 4, 2, 1, None, 10**6)[1:3] == (2, 400)
    for launch in (0, 50, 1000):
        plan = pp_env._fold_plan(lengths, 2, 2, 1, None, launch)
        assert plan == [(0, 8, 4)]
        assert pp_env._fold_cost(plan, lengths, 2, 2, launch) == 5 * (200 + launch)


def _forms(
    monkeypatch,
    batches,
    pieces,
    alone = True,
):
    from unsloth.models import pp_env

    monkeypatch.setattr(pp_env, "_packs_documents", lambda stage: True)
    stage, packs = _stage(_unsloth_pieces = pieces), []
    for lengths in batches:
        ids = torch.ones(len(lengths), max(lengths), dtype = torch.long)
        labels = ids.clone()
        for row, n in enumerate(lengths):
            labels[row, n:] = -100
        window = [(ids, labels, {"attention_mask": (labels != -100).long()})]
        if not alone:
            window = [(ids[i : i + 1, :n], ids[i : i + 1, :n], {}) for i, n in enumerate(lengths)]
        packed = pp_env._window_rows(stage, window, alone = alone)[3] is not None
        packs.append(packed)
        if packed:
            stage._unsloth_fold_stats = {"packed": 1}
    return packs


SHORT = [(512, 400, 200, 150), (512, 510, 505, 500), (500, 470, 460, 450), (512, 40, 30, 20)]
FULL, NEAR = (2048,) * 4, (2048, 2040, 2020, 2000)
PLANS = [(1, 4, 1000, None), (2, 2, 1000, None), None]


@pytest.mark.parametrize("pieces", PLANS)
def test_short_rows_keep_one_form(pieces, monkeypatch):
    for batches in (SHORT, SHORT[::-1], [b[:2] for b in SHORT]):
        assert _forms(monkeypatch, batches, pieces) == [True] * 4


def test_rounding_up_to_a_bucket_does_not_change_the_form(monkeypatch):
    batches = [(120, 60, 50, 40), *((n,) * 4 for n in (105, 97, 129))]
    assert _forms(monkeypatch, batches, (1, 4, 1000, None)) == [True] * 4


def _graph_rows(
    monkeypatch,
    extra,
    moe = None,
    limit = None,
    rope = "default",
    noise = None,
):
    from unsloth.models import pp_env

    monkeypatch.setattr(pp_env, "pipeline_row_length", lambda length: 64)
    config = types.SimpleNamespace(rope_scaling = {"rope_type": rope})
    stage = types.SimpleNamespace(
        model = types.SimpleNamespace(config = config, max_seq_length = limit),
        ctx = types.SimpleNamespace(moe = moe),
    )
    trainer = types.SimpleNamespace(args = types.SimpleNamespace(neftune_noise_alpha = noise))
    ids = torch.arange(1, 101).view(2, 50)
    return pp_env._to_graph_length(trainer, stage, ids, ids.clone(), extra, 1)


def test_padding_to_a_graph_length_adds_nothing_to_the_loss(monkeypatch):
    mask, positions = torch.ones(2, 50, dtype = torch.long), torch.arange(50).expand(2, -1)
    ids, labels, extra = _graph_rows(monkeypatch, dict(attention_mask = mask, position_ids = positions))
    assert ids.shape == labels.shape == (2, 64) and (labels[:, 50:] == -100).all()
    assert extra["attention_mask"].sum(1).tolist() == [50, 50]
    assert extra["position_ids"][0].tolist() == list(range(64))
    # Without a mask the router loss would count the padding.
    extra = _graph_rows(monkeypatch, {}, moe = object())[2]
    assert [v.sum(1).tolist() for v in extra.values()] == [[50, 50]]
    assert _graph_rows(monkeypatch, {})[2] == {}


@pytest.mark.parametrize("why", [dict(rope = "dynamic"), dict(noise = 5.0), dict(limit = 60)])
def test_rows_whose_length_matters_keep_it(why, monkeypatch):
    assert _graph_rows(monkeypatch, {}, **why)[0].shape == (2, 50)


@pytest.mark.parametrize("pieces", [(2, 2, 2545, None), (4, 1, 200, None), None])
def test_long_rows_pack_only_when_clearly_cheaper(pieces, monkeypatch):
    assert _forms(monkeypatch, [FULL, NEAR, FULL], pieces) == [False] * 3
    # Also in a run that has packed its short rows.
    assert _forms(monkeypatch, [*SHORT, FULL, NEAR], pieces) == [True] * 4 + [False] * 2
    assert _forms(monkeypatch, [(2048, 700, 500, 300)], pieces) == [True]


@pytest.mark.parametrize("pieces", PLANS)
def test_rows_without_padding_stay_padded_until_the_run_packs(pieces, monkeypatch):
    full = (512,) * 4
    assert _forms(monkeypatch, [full, full], pieces) == [False] * 2
    assert _forms(monkeypatch, [full, SHORT[0], full], pieces) == [False, True, True]


@pytest.mark.parametrize(
    "pieces, want", [(None, [False] * 4), ((1, 1, 50, None), [False, True, True, False])]
)
def test_accumulated_batches_stay_padded_where_that_is_cheaper(pieces, want, monkeypatch):
    batches = [(512, 512), (512, 400), (512, 512), (512, 40)]
    assert _forms(monkeypatch, batches, pieces, alone = False) == want
    assert not any(_forms(monkeypatch, [(2048, 2048), (2048, 2040)], pieces, alone = False))
