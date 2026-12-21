# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A one-GPU (int-keyed) optimizer.pt whose groups carry param_names and the AdamW4bit embedding_bits = 32
marker resumes into a native FSDP2 torch AdamW: the names map every id exactly, so the split guard lets it
through and the regroup drops the saved param_names the live groups do not have."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys  # noqa: E402
import warnings  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_dcp_resume_gloo import _free_port, _init, _model  # noqa: E402


def _case(native, dist, rank, tmp):
    warnings.simplefilter("ignore")
    path = os.path.join(tmp, "optimizer.pt")
    torch.manual_seed(0)
    named = list(_model(1).named_parameters())
    groups = [
        {"params": [p for _, p in named[:-1]], "param_names": [n for n, _ in named[:-1]]},
        {"params": [named[-1][1]], "param_names": [named[-1][0]], "optim_bits": 32},
    ]
    source = torch.optim.AdamW(groups, lr = 1e-2, weight_decay = 0.0)
    for (_, p), value in zip(named, range(1, len(named) + 1)):
        p.grad = torch.full_like(p, float(value))
    source.step()
    saved = source.state_dict()
    assert all(isinstance(k, int) for k in saved["state"])
    if rank == 0:
        torch.save(saved, path)
    dist.barrier()
    model = native.shard_model(_model(1), native.FSDP2Config(param_dtype = torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr = 3e-3, weight_decay = 0.0)
    try:
        native.native_load_optimizer(model, opt, path)
    except Exception as exc:
        return {"load_error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    want = {n: 0.1 * v for (n, _), v in zip(named, range(1, len(named) + 1))}
    wrong = []
    for n, p in model.named_parameters():
        m = opt.state[p]["exp_avg"]
        m = m.full_tensor() if hasattr(m, "full_tensor") else m
        if not torch.allclose(m, torch.full_like(m, want[n])):
            wrong.append(n)
    return {
        "groups": len(opt.param_groups),
        "keys": sorted(opt.param_groups[0]),
        "steps": sorted({int(e["step"]) for e in opt.state.values()}),
        "wrong": wrong,
    }


def _worker(rank, world, port, out, tmp):
    dist = _init(rank, world, port, timeout = 120)
    try:
        out.put((rank, _case(_load_native(), dist, rank, tmp)))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


@pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)
def test_param_names_positional_state_crosses_fp32_embedding_split(tmp_path, monkeypatch):
    import queue

    import torch.multiprocessing as mp

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _worker, args = (r, 2, port, out, str(tmp_path))) for r in range(2)]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = 600)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        assert "crash" not in r and "load_error" not in r, (rank, r)
        assert r["groups"] == 1 and r["steps"] == [1] and r["wrong"] == [], (rank, r)
        assert "param_names" not in r["keys"] and "optim_bits" not in r["keys"], (rank, r)
