# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Layer-major gradient accumulation windows over sharded native FSDP2 units, two gloo ranks on CPU
(tests/_layer_major_fsdp2_worker.py, tests/_layer_major_fsdp2_trainer_worker.py):

- engine level, tiny Qwen3 LoRA (UNSLOTH_FSDP2_GA_SYNC=skip semantics), with dropout, and Qwen3-MoE with the router
  loss: losses, gradients and weights after 2 optimizer steps bitwise those of standard accumulation, with
  2 x L all-gathers per window step instead of N x 2 x L (root + L forward + L - 1 backward);
- full fine-tuning with a reduce-scatter every micro-batch (the sharded full fine-tune default): the window
  reduce-scatters each unit once, gradients within the derived floating-point bound of reordering the sum;
- dropping the provider's reductions makes the comparison fail;
- one rank stopping before the forward vote (it drains the gathers the other rank still issues), before the decoder
  backward, or at the commit vote: every rank rolls back and runs the step the standard way, bitwise, no hang;
- transformers.Trainer: UNSLOTH_FSDP2_LAYER_MAJOR=0 runs no window, =1 and auto run them, bitwise equal in logged
  losses, gradients at every optimizer step (GA 4, num_items_in_batch across ranks, clipping) and weights; a
  checkpoint written by a windowed run resumes bitwise."""

import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")


def _zoo_dir():
    explicit = os.environ.get("UNSLOTH_ZOO_DIR")
    if explicit:
        return explicit
    spec = importlib.util.find_spec("unsloth_zoo")
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.dirname(list(spec.submodule_search_locations)[0])


def _engine_provider(zoo_dir):
    path = os.path.join(zoo_dir, "unsloth_zoo", "block_swap_layer_major.py")
    if not os.path.exists(path):
        return False
    spec = importlib.util.spec_from_file_location("_lmfsdp2_engine_probe", path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return "provider" in inspect.signature(engine.run_layer_major).parameters


def _launch(worker, args, tag, tmp):
    from tests._rendezvous_port import free_port

    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", TMPDIR = str(tmp), OMP_NUM_THREADS = "1")
    for key in [
        k
        for k in env
        if k.startswith(("ACCELERATE_", "UNSLOTH_FSDP2_", "UNSLOTH_OFFLOAD_LAYER_MAJOR"))
    ]:
        env.pop(key)
    env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            "2",
            "--master_port",
            str(free_port()),
            str(Path(__file__).with_name(worker)),
            *args,
        ],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-6000:]
    found = {}
    for rank in (0, 1):
        path = Path(tmp) / f"{tag}_{rank}.json"
        assert path.exists(), out[-6000:]
        found[rank] = json.loads(path.read_text())
    return found


@pytest.fixture(scope = "module")
def zoo():
    if sys.platform == "win32":
        pytest.skip("torchrun's rendezvous needs libuv, which Windows torch builds lack")
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is not available")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("torch without FSDP2")
    zoo = _zoo_dir()
    if zoo is None or not _engine_provider(zoo):
        pytest.skip("unsloth_zoo without layer-major providers")
    return zoo


@pytest.fixture(scope = "module")
def engine_reports(zoo, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lmfsdp2")
    return _launch("_layer_major_fsdp2_worker.py", [zoo, str(tmp)], "RANK_REPORT", tmp)


@pytest.fixture(scope = "module")
def trainer_reports(zoo, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lmfsdp2_trainer")
    return _launch("_layer_major_fsdp2_trainer_worker.py", [str(tmp), zoo], "TRAINER_REPORT", tmp)


LAYERS, GA = 4, 4


@pytest.mark.parametrize("arm", ["skip", "prefetch2", "dropout", "moe", "full_mixed"])
def test_windows_are_bitwise_standard_with_one_gather_per_unit_and_pass(engine_reports, arm):
    for rank, r in engine_reports.items():
        a = r[arm]
        assert a["windows"] == 1 and a["aborts"] == 0, (rank, a)
        assert a["losses_equal"] and a["grads_bitwise"] and a["weights_bitwise"], (rank, a)
        assert a["fsdp2"]["unit_reduces"] == LAYERS and a["fsdp2"]["windows"] == 1, (rank, a)
        # Window step: root once, every unit once for the forward and once for the backward (the last one stays).
        assert [s["gathers"] for s in a["head_per_step"]][1] == 2 * LAYERS, (rank, a)
        if arm != "prefetch2":
            standard = GA * (1 + LAYERS + LAYERS - 1)  # root, forward, recompute, per micro-batch
            assert [s["gathers"] for s in a["base_per_step"]] == [standard, standard], (rank, a)
            assert [s["gathers"] for s in a["head_per_step"]][0] == standard, (rank, a)
        assert a["base_per_step"][1]["gathers"] >= GA * (1 + LAYERS + LAYERS - 1), (rank, a)
    if arm == "dropout":
        assert all(
            r[arm]["draws"] for r in engine_reports.values()
        )  # the arm really draws random numbers
    if arm == "full_mixed":
        # float32 norms replicated beside the bfloat16 units, all-reduced by the provider once per window.
        assert all(r[arm]["replicated"] > 0 for r in engine_reports.values())


def test_full_finetuning_reduces_once_per_unit_within_the_fp_bound(engine_reports):
    for rank, r in engine_reports.items():
        a = r["each"]
        assert a["windows"] == 1 and a["losses_equal"], (rank, a)
        # Standard: every unit and the root reduce every micro-batch; window: each unit once, the root once.
        assert [s["reduces"] for s in a["base_per_step"]] == [GA * (LAYERS + 1)] * 2, (rank, a)
        assert [s["reduces"] for s in a["head_per_step"]] == [GA * (LAYERS + 1), LAYERS + 1], (
            rank,
            a,
        )
        assert a["bound"] is not None and a["bound"]["within"], (rank, a)
        assert a["max_grad_diff"] > 0 or a["grads_bitwise"], (rank, a)


def test_dropping_the_reductions_fails_the_comparison(engine_reports):
    for rank, r in engine_reports.items():
        a = r["dropped_reduce"]
        assert a["windows"] == 1 and a["fsdp2"]["unit_reduces"] == 0, (rank, a)
        assert not a["grads_bitwise"] and not a["weights_bitwise"], (rank, a)


@pytest.mark.parametrize("arm", ["rank1_forward_abort", "rank1_backward_veto", "rank1_commit_veto"])
def test_a_rank_stopping_rolls_every_rank_back_to_the_standard_step(engine_reports, arm):
    for rank, r in engine_reports.items():
        a = r[arm]
        assert a["windows"] == 0 and a["aborts"] == 1 and a["fsdp2"]["rollbacks"] == 1, (rank, a)
        assert a["losses_equal"] and a["grads_bitwise"] and a["weights_bitwise"], (rank, a)
    # Rank 1 stopped at decoder layer 0: units 2 and 3 were not gathered yet; it drains them for rank 0's forward.
    assert engine_reports[1]["rank1_forward_abort"]["fsdp2"]["drained_gathers"] == 2
    assert engine_reports[0]["rank1_forward_abort"]["fsdp2"]["drained_gathers"] == 0


def test_trainer_kill_switch_and_windows_bitwise(trainer_reports):
    for rank, r in trainer_reports.items():
        assert r["off"]["windows"] == 0 and r["off"]["fsdp2"]["windows"] == 0, (rank, r)
        for mode in ("1", "auto"):
            a = r[mode]
            assert a["windows"] > 0 and a["aborts"] == 0 and a["printed_on"], (rank, mode, a)
            assert a["logs_equal"] and a["grads_bitwise"] and a["weights_bitwise"], (rank, mode, a)
            assert a["gathers"] < r["off"]["gathers"], (rank, mode, a)
        assert r["1"]["windows"] > r["auto"]["windows"], (rank, r)


def test_trainer_resume_from_a_windowed_checkpoint(trainer_reports):
    for rank, r in trainer_reports.items():
        a = r["resume"]
        assert a["windows_full"] > 0 and a["windows_resumed"] > 0, (rank, a)
        assert a["weights_bitwise_vs_uninterrupted"] and a["resumed_grads_bitwise"], (rank, a)
        assert a["weights_bitwise_vs_off"], (rank, a)


def test_trainer_refuses_a_tied_trainable_embedding_before_any_window(trainer_reports):
    for rank, r in trainer_reports.items():
        a = r["tied"]
        assert a["windows"] == 0 and a["aborts"] == 0, (rank, a)
        assert a["fsdp2"]["drains"] == 0 and a["fsdp2"]["rollbacks"] == 0, (rank, a)
    assert trainer_reports[0]["tied"]["printed"]
