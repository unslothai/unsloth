# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Short MoE runs stay without block CUDA graphs: nothing extra is padded or compiled. CPU only; compile, timing and memory stubbed."""

import importlib.util
import os
import sys
import types

import pytest
import torch
from torch.utils.checkpoint import checkpoint

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_block_compile.py",
)
_SPEC = importlib.util.spec_from_file_location("_ublock_compile_cg_moe_short", _PATH)
bc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bc
_SPEC.loader.exec_module(bc)

BLOCKS, HOST, GPU, FIRST_COMPILE = 6, 1.6e-3, 0.4e-3, 16.5
needs_hooks_stack = pytest.mark.skipif(
    not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"),
    reason = "torch < 2.8 cannot tell a non-reentrant checkpoint",
)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 1.3)
    monkeypatch.setattr(bc, "_BUCKETS_PER_OCTAVE", 4)
    monkeypatch.setattr(bc, "_TRAINER", [None])
    monkeypatch.setattr(bc, "_auto_platform_reason", lambda: None)
    monkeypatch.setattr(bc, "BUCKET_STATS", dict.fromkeys(bc.BUCKET_STATS, 0))
    costs = {"compile": FIRST_COMPILE, "earlier": 0.0, "started": None, "graphs": 0, "seconds": 0.0}
    monkeypatch.setattr(bc, "_GRAPH_COSTS", costs)


class _Packed(types.ModuleType):
    BLOCK_VARLEN_KWARG = "_unsloth_block_varlen"
    never = False  # the kernel refuses every static row
    row = (None, None)

    @staticmethod
    def _static_enabled(impl, moe = False):
        return moe

    @staticmethod
    def block_varlen_kwargs(layer, hidden_states, kwargs):
        # One row is laid out once, for all its blocks (_BLOCK_PREP).
        lengths = kwargs["packed_seq_lengths"]
        if _Packed.row[0] is lengths:
            return _Packed.row[1]
        docs, static = lengths.numel(), bc.packed_graph_layout(hidden_states.shape[1])
        static = static and bc.in_moe_model(layer) and not _Packed.never
        cu = torch.zeros((bc.graph_doc_bucket(docs) if static else docs) + 1)
        cu.static = static
        _Packed.row = lengths, (None if layer.flex and not static else (cu, torch.empty(2)))
        return _Packed.row[1]

    @staticmethod
    def with_block_varlen(kwargs, varlen):
        return {**kwargs, _Packed.BLOCK_VARLEN_KWARG: varlen}

    @staticmethod
    def block_varlen_static(varlen):
        return varlen is not None and varlen[0].static


class _Trainer:
    pass


class BlockMask:
    """What transformers hands a flex block."""


class _Run:
    def __init__(
        self,
        monkeypatch,
        steps,
        ga = 4,
        packed = True,
        gpu = GPU,
        workers = 0,
        flex = False,
        dense = 0,
    ):
        self.regions, self.packed, self.flex, self.ga, self.lengths = [], packed, flex, ga, []
        self.checkpointed = not packed
        monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, _Packed(bc._PACKED_MODULE))
        monkeypatch.setattr(torch, "compile", self._compile)
        monkeypatch.setattr(bc, "_auto_static_reason", lambda layer, hs: None)
        monkeypatch.setattr(bc, "_moe_graphs_static_reason", lambda layer: None)
        monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), HOST, gpu))
        monkeypatch.setattr(bc, "_measure_saved", self._saved)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (40 << 30, 80 << 30))

        class MoeDecoderLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj, self.mlp = torch.nn.Linear(8, 8), torch.nn.Module()
                self.mlp.experts = torch.nn.Module()
                self.flex = flex

            def forward(self, hidden_states, **kwargs):
                return self.proj(hidden_states)

        bc._wrap(MoeDecoderLayer, dict(bc._COMPILE_OPTIONS))
        self.layers = torch.nn.ModuleList([MoeDecoderLayer() for _ in range(BLOCKS)]).train()
        for layer in self.layers[:dense]:
            del layer.mlp.experts
        bc._set_block_peers(self.layers)
        bc._CUDAGRAPH_STATE["auto"].update(moe = True, blocks = BLOCKS)
        self.model = torch.nn.Module().train()
        self.start(steps, workers)

    def start(
        self,
        steps,
        workers = 0,
    ):
        self.trainer = _Trainer()
        self.trainer.state = types.SimpleNamespace(max_steps = steps, global_step = 0)
        self.trainer.args = types.SimpleNamespace(
            gradient_accumulation_steps = self.ga, dataloader_num_workers = workers
        )
        self.trainer.model = self.model
        self.trainer.data_collator = lambda batch: batch
        bc.install_bucket_collator(self.trainer)
        self.collate = self.trainer.data_collator

    @staticmethod
    def _saved(layer, hidden_states, call):
        bc._CUDAGRAPH_STATE["plan"]["saved_per_token"] = 1.0
        return call()

    def _compile(self, fn, **options):
        region = "graphs" if options["options"].get("triton.cudagraphs") else "plain"

        def run(layer, hidden_states, **kwargs):
            varlen = kwargs.get(_Packed.BLOCK_VARLEN_KWARG)
            static = varlen is not None and varlen[0].static
            self.regions.append((region, "static" if static else "as is"))
            return fn(layer, hidden_states, **kwargs)

        return run

    def _batch(self, length):
        ids = torch.ones(1 if self.packed else 2, length, dtype = torch.long)
        if self.packed:
            docs = torch.tensor([length - 20, 20], dtype = torch.int32)
            position_ids = torch.cat([torch.arange(length - 20), torch.arange(20)])[None]
            return dict(
                input_ids = ids,
                labels = ids,
                position_ids = position_ids,
                packed_seq_lengths = docs,
            )
        return dict(input_ids = ids, labels = ids, attention_mask = ids)

    def train(
        self,
        steps,
        lengths = (100, 130, 170, 200, 250, 300, 140),
    ):
        total, queue, made = steps * self.ga, [], 0
        for step in range(steps):
            while made < min(total, (step + 1) * self.ga + 1):
                queue.append(self.collate(self._batch(lengths[made % len(lengths)])))
                made += 1
            for _ in range(self.ga):
                batch = queue.pop(0)
                self.lengths.append(batch["input_ids"].shape[1])
                h = torch.randn(*batch["input_ids"].shape, 8, requires_grad = True)
                extra = {"packed_seq_lengths": batch["packed_seq_lengths"]} if self.packed else {}
                if self.flex:
                    extra["attention_mask"] = BlockMask()
                for layer in self.layers:
                    if self.checkpointed:
                        h = checkpoint(layer, h, use_reentrant = False, **extra)
                    else:
                        h = layer(h, **extra)
                h.sum().backward()
            self.trainer.state.global_step += 1
        return bc._CUDAGRAPH_STATE["auto"]


ROWS = [
    pytest.param(True, id = "packed"),
    pytest.param(False, id = "checkpointed", marks = needs_hooks_stack),
]
PLAIN = {("plain", "as is")}
# Collated before the first forward, as on main: 4 micro batches and one more.
PADDED_FIRST = 5


@pytest.mark.parametrize("packed", ROWS)
@pytest.mark.parametrize("steps", [2, 60, 150])
def test_a_short_run_compiles_and_pads_nothing_extra(monkeypatch, packed, steps):
    run = _Run(monkeypatch, steps, packed = packed)
    auto = run.train(min(steps, 60))
    assert set(run.regions) == PLAIN
    assert bc.BUCKET_STATS["padded"] == PADDED_FIRST
    assert all(bc.graph_bucket_length(n) == n for n in run.lengths[:PADDED_FIRST])
    assert set(run.lengths[PADDED_FIRST:]) <= {100, 130, 170, 200, 250, 300, 140}
    assert auto["phase"] == "off" and auto["why"] == bc._SHORT_RUN_WHY


@pytest.mark.parametrize(
    "packed, flex",
    [
        *(pytest.param(*r.values, False, id = r.id, marks = r.marks) for r in ROWS),
        pytest.param(True, True, id = "packed flex"),
    ],
)
def test_a_long_run_still_switches_on(monkeypatch, packed, flex):
    run = _Run(monkeypatch, 3000, packed = packed, flex = flex)
    auto = run.train(20)
    assert auto["phase"] == "on" and bc._CUDAGRAPH_STATE["off"] is None
    first = next(i for i, region in enumerate(run.regions) if region[0] == "graphs")
    assert set(run.regions[:first]) <= PLAIN | {("plain", "static")}
    last = run.regions[-BLOCKS:] if packed else run.regions[-2 * BLOCKS : -BLOCKS]
    assert set(last) == {("graphs", "static" if packed else "as is")}
    assert bc.BUCKET_STATS["padded"] > 0
    assert all(bc.graph_bucket_length(n) == n for n in run.lengths[-8:])


@pytest.mark.parametrize("payback", [1.3, 0.0])
@pytest.mark.parametrize("lengths", [(256,), (2048,), (100, 256, 130)])
def test_rows_already_at_a_bucket_length_get_graphs(monkeypatch, payback, lengths):
    # The verdict falls inside a pass: the later blocks of that row still have the layout from before it.
    run = _Run(monkeypatch, 3000)
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", payback)
    auto = run.train(20, lengths = lengths)
    assert auto["phase"] == "on" and bc._CUDAGRAPH_STATE["off"] is None
    assert set(run.regions[-BLOCKS:]) == {("graphs", "static")}
    passes = [set(run.regions[i : i + BLOCKS]) for i in range(0, len(run.regions), BLOCKS)]
    assert all(len({layout for _, layout in one}) == 1 for one in passes)


@pytest.mark.parametrize("cuts_pad", [True, False])
def test_the_routers_loss_trl_turns_on_by_itself(monkeypatch, cuts_pad):
    """aux_loss_enabled only: rows keep their length until the verdict, later pads come with the real token count."""
    run = _Run(monkeypatch, 3000)
    run.trainer.aux_loss_enabled = True
    monkeypatch.setattr(bc, "_router_mask_cuts_pad", lambda model: cuts_pad)
    collate, rows = run.collate, []
    run.collate = lambda batch: rows.append((batch, collate(batch))) or rows[-1][1]
    auto = run.train(20)
    padded = [i for i, (a, b) in enumerate(rows) if a["input_ids"].shape != b["input_ids"].shape]
    if not cuts_pad:
        assert not padded and set(run.regions) == PLAIN and auto["phase"] == "off"
        return
    assert auto["phase"] == "on" and bc._CUDAGRAPH_STATE["off"] is None
    assert set(run.regions[-BLOCKS:]) == {("graphs", "static")}
    assert padded and padded[0] >= bc._SHORT_RUN_PASSES
    for i in padded:
        before, after = rows[i]
        assert after[bc._ROUTER_REAL_KEY] == before["input_ids"].shape[1]


def test_rows_that_never_get_the_static_layout_end_the_graphs(monkeypatch):
    run = _Run(monkeypatch, 3000)
    monkeypatch.setattr(_Packed, "never", True)
    auto = run.train(20)
    assert auto["phase"] == "off" and auto["why"] == "packed / padding-free rows"
    assert set(run.regions) == PLAIN and auto["late"] == 2 * run.ga + 9
    assert bc.graph_bucket_length(run.lengths[-1]) != run.lengths[-1]


@pytest.mark.parametrize("packed", ROWS)
def test_dense_first_blocks_of_a_moe_model_keep_the_graphs(monkeypatch, packed):
    # DeepSeek, GLM: the row of a dense block that is not static would end the graphs of every block.
    run = _Run(monkeypatch, 3000, packed = packed, dense = 2)
    auto = run.train(20)
    assert auto["phase"] == "on" and bc._CUDAGRAPH_STATE["off"] is None
    last = run.regions[-BLOCKS:] if packed else run.regions[-2 * BLOCKS : -BLOCKS]
    assert set(last) == {("graphs", "static" if packed else "as is")}


@pytest.mark.parametrize("packed", ROWS)
def test_a_long_gpu_bound_run_costs_nothing_either(monkeypatch, packed):
    run = _Run(monkeypatch, 3000, packed = packed, gpu = 2 * HOST)
    auto = run.train(12)
    assert auto["phase"] == "off" and auto["why"].startswith("GPU-bound")
    assert set(run.regions) == PLAIN and bc.BUCKET_STATS["padded"] == PADDED_FIRST


@pytest.mark.parametrize("packed", ROWS)
def test_the_blocks_compile_from_mains_first_row_and_later_runs_pad_nothing(monkeypatch, packed):
    run = _Run(monkeypatch, 6, packed = packed)
    run.train(6)
    assert bc.graph_bucket_length(run.lengths[0]) == run.lengths[0] == 112
    assert bc.BUCKET_STATS["padded"] == PADDED_FIRST
    run.start(6)
    run.train(6)
    assert bc.BUCKET_STATS["padded"] == PADDED_FIRST


def test_a_run_that_can_never_pay_is_not_even_probed(monkeypatch):
    run = _Run(monkeypatch, 6)
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: pytest.fail("timed a block"))
    assert run.train(1)["phase"] == "off"


@pytest.mark.parametrize("packed", ROWS)
@pytest.mark.parametrize("steps", [6, 60])
def test_nothing_of_the_watch_is_left_after_the_verdict(monkeypatch, packed, steps):
    run = _Run(monkeypatch, steps, packed = packed)
    phases = []

    def watched(name):
        inner = getattr(bc, name)

        def call(*args, **kwargs):
            phases.append(bc._CUDAGRAPH_STATE["auto"]["phase"])
            return inner(*args, **kwargs)

        monkeypatch.setattr(bc, name, call)

    for name in ("_auto_observe", "_note_shape_use", "_padded_key", "_measure_saved"):
        watched(name)
    assert run.train(min(steps, 30))["phase"] == "off"
    assert phases and set(phases) == {"probe"}


def test_an_unknown_length_keeps_the_later_decision(monkeypatch):
    run = _Run(monkeypatch, -1)
    auto = run.train(12)
    assert auto["phase"] == "probe" and set(run.regions) == PLAIN
    monkeypatch.setattr(bc, "_FORWARDS_UNKNOWN", 20000)
    assert run.train(8)["phase"] == "on"


def test_the_next_run_in_the_process_decides_again(monkeypatch):
    run = _Run(monkeypatch, 6)
    assert run.train(6)["phase"] == "off"
    run.start(3000)
    assert run.train(20)["phase"] == "on"


def test_unpadded_batches_of_changing_length_stay_plain(monkeypatch):
    # Loader workers: no batch is ever padded, as before.
    run = _Run(monkeypatch, 3000, workers = 2)
    assert run.train(12)["phase"] == "off"
    assert set(run.regions) == PLAIN


def test_distributed_moe_rows_keep_mains_layout(monkeypatch):
    assert bc.moe_packed_layout_ok()
    monkeypatch.setattr(bc, "_auto_world", lambda: 2)
    assert not bc.moe_packed_layout_ok()


def _switch_on(
    monkeypatch,
    blocks,
    gpu_share,
    graphs = 2,
    warm = True,
    shapes = 13,
):
    """First run length, in forward passes, whose verdict after 32 passes is "on"."""
    launch = 1.6e-3
    layers = [torch.nn.Linear(1, 1) for _ in range(blocks)]
    monkeypatch.setattr(bc, "_moe_layer", lambda layer: True)
    monkeypatch.setattr(bc, "_graphs_per_block", lambda layer: graphs)
    state = bc._CUDAGRAPH_STATE
    uses = {(1, n, 8, 5): 3 for n in _lengths(shapes)}
    state["plan"].update(uses = uses, seen = sum(uses.values()))
    state["plan"]["first"] = dict.fromkeys(uses, lambda: layers[0])
    state["plan"]["layers"].update(layers)
    saving = bc._SAVING_PER_LAUNCH * launch * (1 - gpu_share)
    state["auto"].update(moe = True, blocks = blocks, launch = launch, saving = saving)
    bc._GRAPH_COSTS["compile"] = 3.0 if warm else FIRST_COMPILE
    for left in range(1, 20000):
        monkeypatch.setattr(bc, "_forwards_left", lambda: left)
        if bc._run_pays_for_graphs():
            return left + bc._SHORT_RUN_PASSES
    return None


def _lengths(count):
    out = [128]
    while len(out) < count:
        out.append(bc.graph_bucket_length(out[-1] + 1))
    return out


def test_the_switch_on_point_is_past_the_measured_one(monkeypatch):
    # RTX 4090, 24 blocks, packed rows: graphs cost 19 s once and save 0.16 s per step of 4 passes: 120 steps.
    for warm in (True, False):
        passes = _switch_on(monkeypatch, 24, 0.25, warm = warm)
        assert 1.2 * 4 * 120 < passes < 2 * 4 * 120


# Seconds of a timed forward (launch, GPU) and what a graphed block then saved per pass: 24 blocks, Qwen3 MoE LoRA.
_MEASURED = {
    "RTX 3090, 16-bit": (2.115e-3, 0.541e-3, 2.15e-3),
    "RTX 3090, 4-bit": (2.524e-3, 0.848e-3, 2.67e-3),
    "RTX 3060, 16-bit": (1.986e-3, 1.077e-3, 0.69e-3),
}


def _decided(
    monkeypatch,
    cap,
    launch,
    gpu,
    left,
    recomputed = 0,
    moe = True,
    packed_recompute = False,
    shapes = 11,
):
    """_auto_decide with these timings on a card of capability `cap`, then the verdict for `left` passes."""
    layers = [torch.nn.Linear(1, 1) for _ in range(24)]
    for i, layer in enumerate(layers):
        layer.gradient_checkpointing = i < recomputed
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_moe_layer", lambda layer: moe)
    monkeypatch.setattr(bc, "_graphs_per_block", lambda layer: 2)
    monkeypatch.setattr(bc, "_forwards_left", lambda: left)
    monkeypatch.setattr(bc, "_auto_settle", lambda auto: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: cap)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (20 * 2**30, 24 * 2**30))
    uses = {(2, n, 1024): 3 for n in _lengths(shapes)}
    plan, auto = bc._CUDAGRAPH_STATE["plan"], bc._CUDAGRAPH_STATE["auto"]
    plan.update(uses = uses, seen = sum(uses.values()), first = dict.fromkeys(uses, lambda: layers[-1]))
    plan["layers"].update(layers)
    auto.update(moe = moe, packed_recompute = packed_recompute)
    auto["host"].extend([launch] * 4)
    auto["gpu"].extend([gpu] * 4)
    bc._auto_decide(auto, torch.device("cuda", 0))
    return auto["phase"] != "off" and bc._run_pays_for_graphs()


def _verdict_without_the_second_estimate(launch, gpu, left, moe, packed_recompute, shapes):
    """The rule of the cards that had graphs before RTX 30, written out: 24 blocks, each batch length seen 3 times."""
    if launch / gpu < 1.0:
        return False
    uses = left * 2.5 / (3 * shapes)
    gain = shapes * max(0.0, uses - 2) * 24 * 1.2 * max(0.0, launch - gpu)
    each = 10 * launch if moe else 0.012
    recording, compiling = shapes * 2 * 24 * each, 0.6 * FIRST_COMPILE
    if moe:
        compiling = max(compiling, 4500 * launch) * (2 if packed_recompute else 1)
    return gain > 1.3 * recording + compiling


@pytest.mark.parametrize("cap", [(8, 0), (8, 9), (12, 0)])
@pytest.mark.parametrize("moe", [True, False])
@pytest.mark.parametrize("recomputed", [0, 9, 24])
def test_cards_that_had_graphs_keep_their_rule(monkeypatch, cap, moe, recomputed):
    monkeypatch.setitem(bc._GRAPH_SECONDS, bc._FAST_RECORD, 0.012)
    verdicts = set()
    for steps in (20, 60, 100, 140, 180, 220, 260, 300, 400, 600, 1000, 3000, 10000):
        for launch in (0.8e-3, 1.6e-3, 3.2e-3, 5.8e-3):
            for ratio in (0.9, 1.1, 1.3, 1.8, 2.5, 4.0, 8.0):
                for packed_recompute in (False, True):
                    case = launch, launch / ratio, 4 * steps
                    want = _verdict_without_the_second_estimate(*case, moe, packed_recompute, 11)
                    got = _decided(monkeypatch, cap, *case, recomputed, moe, packed_recompute)
                    assert got == want, (steps, launch, ratio, packed_recompute)
                    assert bc._CUDAGRAPH_STATE["auto"].get("careful") is None
                    verdicts.add(got)
    assert verdicts == {True, False}


def test_rtx_30_moe_needs_both_estimates(monkeypatch):
    stricter = 0
    for steps in (100, 200, 300, 400, 700, 1000, 3000):
        for ratio in (0.9, 1.1, 1.4, 1.8, 2.5, 4.0, 8.0):
            for recomputed in (0, 9, 24):
                case = 2e-3, 2e-3 / ratio, 4 * steps, recomputed
                listed, new = (_decided(monkeypatch, cap, *case) for cap in ((8, 9), (8, 6)))
                assert listed or not new
                stricter += listed and not new
    assert stricter


@pytest.mark.parametrize("card", _MEASURED)
def test_rtx_30_saving_is_near_and_not_above_the_measured_one(card):
    launch, gpu, saved = _MEASURED[card]
    estimate = 1.2 * (launch - gpu) * bc._careful_share(launch, gpu)
    assert 0.7 * saved < estimate <= saved


@pytest.mark.parametrize(
    "card, recomputed, graphs",
    [("RTX 3090, 16-bit", 0, True), ("RTX 3060, 16-bit", 0, False), ("RTX 3060, 16-bit", 9, False)],
)
def test_400_steps_pay_on_a_3090_and_not_on_a_3060_with_a_fast_cpu(
    monkeypatch, card, recomputed, graphs
):
    launch, gpu, _ = _MEASURED[card]
    left = 1600 - bc._SHORT_RUN_PASSES
    assert _decided(monkeypatch, (8, 6), launch, gpu, left, recomputed) is graphs


def test_the_trainer_knows_its_length_before_the_first_batch(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    left = []

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 1)

        def forward(
            self,
            x = None,
            labels = None,
        ):
            left.append(("forward", bc._forwards_left()))
            return {"loss": self.proj(x).pow(2).mean()}

    class Trainer(transformers.Trainer):
        def get_train_dataloader(self):
            bc.install_bucket_collator(self)
            return super().get_train_dataloader()

    def collate(rows):
        left.append(("collate", bc._forwards_left()))
        return {"x": torch.stack([row["x"] for row in rows])}

    args = transformers.TrainingArguments(
        output_dir = str(tmp_path),
        num_train_epochs = 3,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        report_to = [],
        save_strategy = "no",
        use_cpu = True,
        remove_unused_columns = False,
    )
    data = [{"x": torch.ones(4)} for _ in range(80)]
    Trainer(Tiny(), args, data_collator = collate, train_dataset = data).train()
    assert left[0] == ("collate", 3 * 40)
    assert next(n for kind, n in left if kind == "forward") == 3 * 40
    assert left[-1][1] == 4
