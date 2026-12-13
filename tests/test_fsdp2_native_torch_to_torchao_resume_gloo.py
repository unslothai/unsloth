# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 resume of a torch AdamW optimizer.pt into torchao AdamW4bit / AdamW8bit (gloo CPU
world of 2). torch's AdamW saves group keys torchao lacks (maximize, foreach, ...) and a float lr;
the full-state load matched them against torchao's groups and raised KeyError
'param_groups.0.maximize' on every rank. Now each moment comes back exactly as torchao packs the
saved float32 shard, the saved lr is restored as torchao's tensor lr, and the next step runs."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import warnings  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_dcp_resume_gloo import _free_port, _init, _model, _step  # noqa: E402

_MOMENTS = {"exp_avg": True, "exp_avg_sq": False}


def _case(native, dist, rank, tmp, width):
    from torch.distributed.tensor import DTensor, distribute_tensor
    import torchao.optim

    warnings.simplefilter("ignore")
    cls = {4: torchao.optim.AdamW4bit, 8: torchao.optim.AdamW8bit}[width]
    path = os.path.join(tmp, "optimizer.pt")
    cfg = native.FSDP2Config(param_dtype = torch.float32)
    src = native.shard_model(_model(1), cfg)
    src_opt = torch.optim.AdamW(src.parameters(), lr = 1e-2, weight_decay = 0.01)
    for step in (1, 2):
        _step(src, src_opt, step, rank)
    native.native_save_optimizer(src, src_opt, path)
    dist.barrier()
    full = torch.load(path, map_location = "cpu", weights_only = True)

    model = native.shard_model(_model(1), cfg)
    opt = cls(model.parameters(), lr = 3e-3, weight_decay = 0.01)
    res = {"packed": 0, "dense": 0, "mismatch": []}
    try:
        native.native_load_optimizer(model, opt, path)
    except Exception as exc:
        res["load_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return res
    res["lr"] = [(type(g["lr"]).__name__, float(g["lr"])) for g in opt.param_groups]
    for n, p in model.named_parameters():
        entry = opt.state[p]
        res.setdefault("steps", set()).add(int(entry["step"]))
        for key, signed in _MOMENTS.items():
            saved = full["state"][n][key]
            got = entry[key]
            got = got.to_local() if isinstance(got, DTensor) else got
            expected = opt._new_buffer(p, signed)
            shard = distribute_tensor(saved, p.device_mesh, p.placements)
            local = expected.to_local() if isinstance(expected, DTensor) else expected
            if type(local) is torch.Tensor:
                res["dense"] += 1
                ok = type(got) is torch.Tensor and torch.equal(got, shard.to_local())
            else:
                expected.copy_(shard)
                res["packed"] += 1
                ok = type(got) is type(local) and all(
                    torch.equal(getattr(got, f), getattr(local, f))
                    for f in ("codes", "scale", "qmap")
                )
            if not ok:
                res["mismatch"].append(f"{n}.{key}")
    res["steps"] = sorted(res["steps"])
    try:
        res["loss"] = _step(model, opt, 3, rank).item()
    except Exception as exc:
        res["step_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return res


def _worker(rank, world, port, out, tmp, width):
    dist = _init(rank, world, port, timeout = 120)
    try:
        out.put((rank, _case(_load_native(), dist, rank, tmp, width)))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    tmp,
    width,
    world = 2,
    timeout = 600,
):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, out, tmp, width)) for r in range(world)
    ]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = timeout)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == list(range(world)), f"ranks did not report: {results}"
    for rank, r in results.items():
        print("TORCH_TO_TORCHAO", width, rank, r)
        assert "crash" not in r, r["crash"]
    return results


@pytest.mark.parametrize("width", [4, 8])
def test_torch_adamw_optimizer_resumes_into_torchao_low_bit(tmp_path, monkeypatch, width):
    pytest.importorskip("transformers")
    pytest.importorskip("torchao.optim")
    # torchao compiles each step; a private inductor cache keeps other runs' graphs out.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    for rank, r in _run(str(tmp_path), width).items():
        assert "load_error" not in r, (rank, r)
        assert r["packed"] and r["dense"] and r["mismatch"] == [], (rank, r)
        assert r["steps"] == [2], (rank, r)
        # The saved lr (1e-2), not the receiver's 3e-3, as torchao's tensor lr.
        assert all(t == "Tensor" and abs(v - 1e-2) < 1e-8 for t, v in r["lr"]), r["lr"]
        assert "step_error" not in r and torch.isfinite(torch.tensor(r["loss"])), r
