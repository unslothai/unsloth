# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""MFU logging over a data parallel world (gloo, 2 CPU ranks): every rank reports the group's rate, which
does not depend on which replica got the longer rows."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_mfu_data_parallel_gloo")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import _init, _spawn  # noqa: E402

ELAPSED = (1.0, 2.0)  # seconds of training window per rank


class _State:
    def __init__(self):
        self.log_history = []
        self.global_step = 1


def _window(
    mfu,
    rank,
    tokens,
    peak,
    mark = False,
):
    from test_mfu_logging import _model

    calls = []

    def clock():  # window opens at 0, every later reading is the end of this rank's window
        calls.append(None)
        return 0.0 if len(calls) == 1 else ELAPSED[rank]

    mfu.time.perf_counter = clock
    callback = mfu.UnslothMFUCallback(peak_tflops = peak, gradient_checkpointing = False)
    model = _model().train()
    if mark:  # a composed-axis marker on this rank's modules only
        model.model.layers[0].__dict__["_unsloth_tp_local"] = True
    callback.on_train_begin(None, _State(), None, model = model)
    callback.on_step_begin(None, None, None)
    if tokens:
        ids = torch.randint(3, 64, (1, tokens), generator = torch.Generator().manual_seed(rank))
        model(input_ids = ids)
    callback.on_step_end(None, None, None)
    t, h, p = int(callback._tokens), int(callback._head_tokens), int(callback._pairs)
    local = (
        t * callback._linear_per_token
        + h * callback._head_per_token
        + p * callback._attention_per_pair
    )
    logs = {"loss": 1.0}
    callback.on_log(None, _State(), None, logs = logs)
    callback.on_train_end(None, None, None)
    return {"local_flops": local, "logs": logs}


def _worker(rank, world, port, out, path):
    import importlib.util
    dist = _init(rank, world, port)
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location(
            "_unsloth_mfu_dp", os.path.join(here, "..", "unsloth", "utils", "mfu.py")
        )
        mfu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mfu)
        res = {
            # First, so a rank skipping the agreement would desync every later collective.
            "marked": _window(mfu, rank, (8, 24)[rank], 1.0, mark = rank == 1),
            "a": _window(mfu, rank, (8, 24)[rank], 1.0),
            "b": _window(mfu, rank, (24, 8)[rank], 1.0),
            "empty": _window(mfu, rank, (0, 24)[rank], 1.0),
            "unknown_peak": _window(mfu, rank, (8, 24)[rank], (1.0, None)[rank]),
        }
        os.environ["UNSLOTH_TP_SIZE"] = (
            "2"  # a composed mesh: the data parallel scope is not the world
        )
        try:
            res["tp"] = _window(mfu, rank, (8, 24)[rank], 1.0)
        finally:
            os.environ.pop("UNSLOTH_TP_SIZE", None)
        torch.save(res, f"{path}.rank{rank}")
        out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope = "module")
def ranks(tmp_path_factory):
    pytest.importorskip("transformers")
    path = str(tmp_path_factory.mktemp("mfu_dp") / "res.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok", "ok"], payloads
    res = [torch.load(f"{path}.rank{r}") for r in range(2)]
    for r, run in enumerate(res):
        print("MFU_DP", r, {k: v["logs"] for k, v in run.items()})
    return res


def _expected(ranks, name):
    return sum(r[name]["local_flops"] for r in ranks) / 2 / max(ELAPSED) / 1e12


def test_rate_does_not_depend_on_which_rank_got_the_long_rows(ranks):
    a, b = ranks[0]["a"]["logs"], ranks[0]["b"]["logs"]
    assert a["train_tflops_per_gpu"] == pytest.approx(b["train_tflops_per_gpu"], rel = 1e-12)
    assert a["train_tflops_per_gpu"] == pytest.approx(_expected(ranks, "a"), rel = 1e-12)
    assert a["train_mfu"] == pytest.approx(
        a["train_tflops_per_gpu"], rel = 1e-12
    )  # peak 1 TFLOP/s each


def test_every_rank_reports_the_same_group_rate(ranks):
    for name in ("a", "b", "empty", "unknown_peak"):
        assert ranks[0][name]["logs"] == ranks[1][name]["logs"], name


def test_a_rank_with_no_tokens_still_reports(ranks):
    logs = ranks[0]["empty"]["logs"]
    assert logs["train_tflops_per_gpu"] == pytest.approx(_expected(ranks, "empty"), rel = 1e-12)


def test_unknown_peer_peak_keeps_the_rate_and_drops_mfu(ranks):
    logs = ranks[0]["unknown_peak"]["logs"]
    assert logs["train_tflops_per_gpu"] == pytest.approx(
        _expected(ranks, "unknown_peak"), rel = 1e-12
    )
    assert "train_mfu" not in logs and "train_hfu" not in logs, logs


@pytest.mark.parametrize("name", ["tp", "marked"])
def test_composed_meshes_keep_per_rank_rates(ranks, name):
    for rank, res in enumerate(ranks):
        logs = res[name]["logs"]
        own = res["tp"]["local_flops"] / ELAPSED[rank] / 1e12
        assert logs["train_tflops_per_gpu"] == pytest.approx(own, rel = 1e-12), logs
