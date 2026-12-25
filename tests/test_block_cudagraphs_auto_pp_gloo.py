# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Block CUDA graphs auto mode over two pipeline stages (gloo, CPU, SFTTrainer): the stages vote in the training step
and switch in the same step or not at all, both pad a batch to the same bucket, accumulation windows too, and the
losses equal the run without graphs. Inductor (aot_eager stands in), launch timing and the CUDA checks are stubbed."""

import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("torch.distributed.pipelining")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_moe_checkpoint_gloo import REPO, _checkpoint  # noqa: E402

RUN = r"""
import collections, json, os, sys
import torch
torch.set_num_threads(1)
import unsloth
from unsloth import FastLanguageModel
from unsloth.models import _block_compile as bc, _utils
from datasets import Dataset
from transformers import Trainer
from trl import SFTConfig, SFTTrainer
path, out, case = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
rank = int(os.environ["RANK"])
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["TEST_REPO"]))
model, tok = FastLanguageModel.from_pretrained(path, max_seq_length = 256, dtype = torch.float32, use_gradient_checkpointing = False)
model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], use_gradient_checkpointing = False)
steps, calls = [0], collections.Counter()
real, available = torch.compile, torch.cuda.is_available
def compile(fn, **kwargs):
    tag = "graphs" if (kwargs.pop("options", None) or {}).get("triton.cudagraphs") else "plain"
    region = real(fn, **{**kwargs, "backend": "aot_eager"})
    def run(layer, hidden_states, *args, **kw):
        calls[f"{trainer.state.global_step}:{tag}:{hidden_states.shape[1]}"] += 1
        return region(layer, hidden_states, *args, **kw)
    return run
torch.compile = compile
torch.cuda.is_available = lambda: True
assert bc.patch_block_compile(model)
torch.cuda.is_available = available
class Cuda:
    is_cuda = True
static = bc._auto_static_reason
bc._auto_platform_reason = lambda: None
bc._auto_is_cuda = lambda hidden_states: True
bc._auto_static_reason = lambda layer, hidden_states: static(layer, Cuda())
slow = case.get("gpu_bound_rank") == rank
bc._auto_time = lambda call, device: (call(), 1e-3 if slow else 3e-3, 3e-3 if slow else 1e-3)
torch.cuda.mem_get_info = lambda device = None: (40 * 2**30, 80 * 2**30)
bc._release_graph_pool = lambda: bc._CUDAGRAPH_STATE.__setitem__("release", "done")
_utils._install_bucket_dataloader_hook(Trainer)
lengths = [70, 75, 66, 71, 90, 82, 95, 88, 120, 101, 111, 125, 72, 79, 68, 77]
def words(start, n):
    return " ".join(f"t{5 + (start * 37 + j * (start % 7 + 3)) % 100}" for j in range(n))
rows = [dict(prompt = words(i, 4) + " ", completion = words(i + 50, lengths[i % 16] - 5)) for i in range(32)]
# The router loss needs non-reentrant checkpointing, which keeps graphs off by itself.
no_router_loss = {k: 0.0 for k in ("router_aux_loss_coef",) if k in SFTConfig.__dataclass_fields__}
args = SFTConfig(
    **no_router_loss,
    output_dir = out + "_run", per_device_train_batch_size = 2, gradient_accumulation_steps = case.get("ga", 1), max_steps = 6,
    learning_rate = 2e-3, lr_scheduler_type = "constant", warmup_steps = 0, logging_steps = 1, optim = "adamw_torch",
    seed = 3407, max_length = 256, report_to = "none", save_strategy = "no", fp16 = False, bf16 = False,
)
trainer = SFTTrainer(model = model, processing_class = tok, args = args, train_dataset = Dataset.from_list(rows))
if case.get("checkpoint", True):
    trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    trainer.model.enable_input_require_grads()
if case.get("swap_from_step") is not None and rank == 1:  # what offload_layers leaves on a stage's layer list
    from transformers import TrainerCallback
    from types import SimpleNamespace
    class Swap(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if state.global_step == case["swap_from_step"]:
                _utils.find_decoder_layers(model)._unsloth_block_swap = SimpleNamespace(indices = [0])
    trainer.add_callback(Swap())
trainer.train()
auto = bc._CUDAGRAPH_STATE["auto"]
session = auto["ddp"] or {}
# The memory planner: activations kept on a stage would end its graphs, so with graphs on it plans none.
class Sized(Exception):
    pass
def sized(*_):
    raise Sized
planner = object.__new__(_utils._AutoCheckpointSkip)
vars(planner).update(
    model = model, quiet = True, remove = lambda: None, _recheck_probes = lambda: None, _single_process = lambda: False,
    _distributed_layout = lambda: "pp", _default_layout = lambda layout: True, _pp_multi_stage = sized,
)
_utils._default_checkpoint_skip_allowed = lambda **kwargs: True
try:
    recomputes = planner.plan(None) == []
except Sized:
    recomputes = False
json.dump(
    dict(
        loss = [x["loss"] for x in trainer.state.log_history if "loss" in x], calls = calls, phase = auto["phase"],
        why = auto["why"], kind = session.get("kind"), done = session.get("done"), recomputes = recomputes, pending = auto.get("pending"), buckets = bc.BUCKET_STATS,
    ),
    open(f"{out}.{rank}", "w"),
)
"""


def _run(
    tmp,
    name,
    path,
    case,
    layout = "pp=2",
    world = 2,
    **extra,
):
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        HIP_VISIBLE_DEVICES = "",
        TEST_REPO = REPO,
        PYTHONPATH = os.pathsep.join([REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        TOKENIZERS_PARALLELISM = "false",
        UNSLOTH_BLOCK_CUDAGRAPHS_PAYBACK = "0",  # six steps never win the recording back
        UNSLOTH_PARALLEL = layout,
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(free_port()),
        WORLD_SIZE = str(world),
        LOCAL_WORLD_SIZE = str(world),
        **extra,
    )
    script, out = os.path.join(tmp, "run.py"), os.path.join(tmp, name)
    with open(script, "w") as f:
        f.write(RUN)
    logs = [open(f"{out}.{rank}.log", "w+") for rank in range(world)]
    procs = [
        subprocess.Popen(
            [sys.executable, script, path, out, json.dumps(case)],
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)),
            cwd = tmp,
            stdout = logs[rank],
            stderr = subprocess.STDOUT,
        )
        for rank in range(world)
    ]
    try:
        codes = [p.wait(600) for p in procs]
    except subprocess.TimeoutExpired:
        codes = [p.poll() for p in procs]  # the logs below say which stage stopped
    finally:
        text = []
        for p, log in zip(procs, logs):
            if p.poll() is None:
                p.kill()
            log.seek(0)
            text.append(log.read()[-3000:])
            log.close()
    assert codes == [0] * world, "\n".join(text)
    return [json.load(open(f"{out}.{rank}")) for rank in range(world)]


def _by_step(res):
    """{step: (kinds of region that ran, block input lengths)}"""
    out = {}
    for key in res["calls"]:
        step, tag, length = key.split(":")
        tags, lengths = out.setdefault(int(step), (set(), set()))
        tags.add(tag)
        lengths.add(int(length))
    return out


@pytest.fixture(scope = "module")
def path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("pp_graphs") / "model")
    _checkpoint("qwen3", path)
    return path


@pytest.mark.parametrize("ga", [1, 2])
def test_both_stages_switch_in_one_step_and_pad_alike(ga, path, tmp_path):
    pack = {"UNSLOTH_PP_PACK": "0"}  # windows of padded rows only
    off = _run(str(tmp_path), "off", path, {"ga": ga}, UNSLOTH_BLOCK_CUDAGRAPHS = "0", **pack)
    res = _run(str(tmp_path), "on", path, {"ga": ga}, **pack)
    steps = [_by_step(r) for r in res]
    assert steps[0] == steps[1]
    kinds = [steps[0][i][0] for i in range(6)]
    first = kinds.index({"graphs"})  # the vote falls before a step, so no step mixes both
    assert 0 < first <= 4 and kinds == [{"plain"}] * first + [{"graphs"}] * (6 - first), kinds
    from unsloth.models._block_compile import graph_bucket_length

    lengths = set().union(*(l for _, l in steps[0].values()))
    assert len(lengths) > 1 and all(graph_bucket_length(l) == l for l in lengths), lengths
    assert (
        "CUDA graphs on (" in res[0]["pending"]
    )  # printed at the first recorded graph: none on CPU ranks
    for a, b in zip(res, off):
        assert (a["kind"], a["phase"], a["why"], a["done"]) == ("PP", "on", None, False)
        assert a["recomputes"] and not b["recomputes"]  # kept activations would end the graphs
        assert a["loss"] == pytest.approx(b["loss"], abs = 1e-5)


def test_one_gpu_bound_stage_keeps_graphs_off_on_both(path, tmp_path):
    res = _run(str(tmp_path), "bound", path, {"gpu_bound_rank": 1})
    steps = [_by_step(r) for r in res]
    assert steps[0] == steps[1] and all(tags == {"plain"} for tags, _ in steps[0].values())
    assert res[0]["why"].startswith("rank 1") and res[1]["why"].startswith("GPU-bound")
    assert res[0]["buckets"] == res[1]["buckets"] and res[0]["done"] and res[1]["done"]
    assert not res[0]["recomputes"] and not res[1]["recomputes"]


def test_stages_that_keep_the_activations_of_waiting_micro_batches_stay_plain(path, tmp_path):
    res = _run(str(tmp_path), "keep", path, {"checkpoint": False})
    for r in res:
        assert r["phase"] == "off" and "reentrant gradient checkpointing" in r["why"]
        assert not any(":graphs:" in key for key in r["calls"])


def test_accumulation_windows_that_may_be_packed_record_no_graphs(path, tmp_path):
    off = _run(str(tmp_path), "off", path, {"ga": 2}, UNSLOTH_BLOCK_CUDAGRAPHS = "0")
    for r, plain in zip(_run(str(tmp_path), "packs", path, {"ga": 2}), off):
        assert (
            r["calls"] == plain["calls"] and r["loss"] == plain["loss"]
        )  # no bucket padding either
        assert r["phase"] == "off" and r["done"] and "may be packed" in r["why"], r["why"]
        assert not any(":graphs:" in key for key in r["calls"])


@pytest.mark.parametrize("step", [0, 5])
def test_a_stage_with_offloaded_layers_runs_without_graphs(step, path, tmp_path):
    first, second = _run(str(tmp_path), "swap", path, {"swap_from_step": step}, UNSLOTH_PP_PACK = "0")
    assert "offload_layers under PP" in second["why"], second["why"]
    graphs = [any(key.startswith(f"{i}:graphs:") for key in second["calls"]) for i in range(6)]
    assert not graphs[5] and any(graphs) == (step == 5), graphs
    if step == 0:
        assert first["phase"] == "off" and not any(":graphs:" in key for key in first["calls"])


def test_pipelines_beside_data_parallel_replicas_stay_plain(path, tmp_path):
    """Replica 0 went on and replica 1 stayed off: only one of them then entered the checkpoint plan's collective."""
    case = {"gpu_bound_rank": 3}
    for r in _run(str(tmp_path), "dp", path, case, "dp=2,pp=2", 4, UNSLOTH_PP_PACK = "0"):
        assert r["phase"] == "off" and r["done"] and "part of the ranks" in r["why"], r["why"]
        assert not r["recomputes"] and not any(":graphs:" in key for key in r["calls"])


def test_a_layer_list_of_another_name_trains(path, tmp_path):
    """transformer.h: find_decoder_layers does not find the list once other stages' layers are empty stand-ins."""
    from transformers import GPTJConfig, GPTJForCausalLM

    gptj = str(tmp_path / "gptj")
    shutil.copytree(path, gptj, ignore = shutil.ignore_patterns("*.safetensors*", "*config.json"))
    shutil.copy(os.path.join(path, "tokenizer_config.json"), gptj)
    config = GPTJConfig(
        vocab_size = 128, n_positions = 256, n_embd = 32, n_layer = 4, n_head = 4, rotary_dim = 4,
        resid_pdrop = 0.0, embd_pdrop = 0.0, attn_pdrop = 0.0, bos_token_id = 3, eos_token_id = 2,
    )  # fmt: skip
    GPTJForCausalLM(config).save_pretrained(gptj)
    for r in _run(str(tmp_path), "gptj", gptj, {}, UNSLOTH_PP_PACK = "0"):
        assert r["kind"] == "PP" and len(r["loss"]) == 6


def test_moe_stages_stay_plain(tmp_path):
    moe = str(tmp_path / "moe")
    _checkpoint("qwen3_moe", moe)
    for r in _run(str(tmp_path), "moe", moe, {}, UNSLOTH_BLOCK_COMPILE = "1"):
        assert r["phase"] == "off" and r["done"] and "MoE layers under PP" in r["why"], r["why"]
        assert r["calls"] and not any(":graphs:" in key for key in r["calls"])


def test_the_switch_restores_the_old_behaviour(path, tmp_path):
    for r in _run(str(tmp_path), "switch", path, {}, UNSLOTH_BLOCK_CUDAGRAPHS_PP = "0"):
        assert r["kind"] is None and r["why"] == "distributed, not DDP"
        assert not any(":graphs:" in key for key in r["calls"])


@pytest.mark.parametrize(
    "launch, gpu, keeps, pays, vote",
    [
        # Block launch and GPU time in ms, share of layers whose activations fit; measured step times in seconds.
        (
            2.23,
            0.59,
            0.5,
            True,
            2,
        ),  # 2x RTX 3090, Qwen3 0.6B shape: graphs 0.19, kept activations 0.32
        (3.37, 1.07, 0.68, True, 2),  # 2x T4, 4-bit: 0.47 against 0.64
        (2.22, 0.89, 0.68, True, 2),  # 2x T4, 16-bit: 0.41 against 0.45
        (2.16, 1.26, 0.6, True, 0),  # wider layers, more of them kept: nothing left to gain
        (2.16, 1.26, 0.0, True, 2),  # nothing fits: 0.30 against 0.46
        (2.23, 0.59, 0.5, False, 0),  # too few steps left
        (2.23, 0.59, None, True, 1),  # the first step's peak is not known yet
    ],
)
def test_graphs_must_beat_the_activations_the_plan_would_keep(
    launch, gpu, keeps, pays, vote, monkeypatch
):
    from unsloth.models import _block_compile, _utils

    auto = dict(launch = launch, launch_gpu = gpu, saving = 1.2 * (launch - gpu), phase = "probe")
    off = []
    monkeypatch.setattr(_utils, "checkpoint_keep_share", lambda: keeps)
    monkeypatch.setattr(_block_compile, "_run_pays_for_graphs", lambda: pays)
    monkeypatch.setattr(_block_compile, "_auto_ddp_veto", lambda state, why: off.append(why))
    assert _block_compile._pipeline_vote(auto) == vote
    assert bool(off) == (vote == 0)
