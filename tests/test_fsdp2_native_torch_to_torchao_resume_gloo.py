# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
from test_fsdp2_native_dcp_resume_gloo import _free_port, _init, _model, _step  # noqa: E402

_MOMENTS = {"exp_avg": True, "exp_avg_sq": False}


def _groups(module, count):
    params = list(module.parameters())
    if count == 1:
        return params
    half = len(params) // 2
    return [{"params": params[:half]}, {"params": params[half:]}]


def _reverse_case(native, dist, rank, tmp, width, mode):
    # torchao saves a tensor lr: torch's foreach AdamW refuses it, and dcp.load refused it into a float.
    import torchao.optim

    warnings.simplefilter("ignore")
    cls = {4: torchao.optim.AdamW4bit, 8: torchao.optim.AdamW8bit}[width]
    path = os.path.join(tmp, "optimizer.pt" if mode == "reverse_pt" else "optimizer_dcp")
    cfg = native.FSDP2Config(param_dtype = torch.float32)
    src = native.shard_model(_model(1), cfg)
    src_opt = cls(src.parameters(), lr = 1e-2, weight_decay = 0.01)
    for step in (1, 2):
        _step(src, src_opt, step, rank)
    save = (
        native.native_save_optimizer
        if mode == "reverse_pt"
        else native.native_save_optimizer_sharded
    )
    save(src, src_opt, path)
    dist.barrier()
    model = native.shard_model(_model(1), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr = 3e-3, weight_decay = 0.01, foreach = True)
    res = {}
    try:
        native.native_load_optimizer(model, opt, path)
    except Exception as exc:
        res["load_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return res
    res["lr"] = [(type(g["lr"]).__name__, float(g["lr"])) for g in opt.param_groups]
    res["steps"] = sorted({int(e["step"]) for e in opt.state.values()})
    try:
        res["loss"] = _step(model, opt, 3, rank).item()
    except Exception as exc:
        res["step_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return res


def _case(native, dist, rank, tmp, width, mode):
    if mode.startswith("reverse"):
        return _reverse_case(native, dist, rank, tmp, width, mode)
    sharded = mode == "dcp_dir"
    # split: one saved group becomes two live ones (mixed groups split under FSDP2); merge: the reverse.
    from torch.distributed.tensor import DTensor, distribute_tensor
    import torchao.optim

    warnings.simplefilter("ignore")
    cls = {4: torchao.optim.AdamW4bit, 8: torchao.optim.AdamW8bit}[width]
    path = os.path.join(tmp, "optimizer.pt")
    cfg = native.FSDP2Config(param_dtype = torch.float32)
    src = native.shard_model(_model(1), cfg)
    src_opt = torch.optim.AdamW(
        _groups(src, 2 if mode == "merge" else 1), lr = 1e-2, weight_decay = 0.01
    )
    for step in (1, 2):
        _step(src, src_opt, step, rank)
    native.native_save_optimizer(src, src_opt, path)
    if sharded:
        native.native_save_optimizer_sharded(src, src_opt, os.path.join(tmp, "optimizer_dcp"))
    dist.barrier()
    full = torch.load(path, map_location = "cpu", weights_only = True)

    model = native.shard_model(_model(1), cfg)
    opt = cls(_groups(model, 2 if mode == "split" else 1), lr = 3e-3, weight_decay = 0.01)
    res = {"packed": 0, "dense": 0, "mismatch": []}
    try:
        native.native_load_optimizer(
            model, opt, os.path.join(tmp, "optimizer_dcp") if sharded else path
        )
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


def _worker(rank, world, port, out, tmp, width, mode):
    dist = _init(rank, world, port, timeout = 120)
    try:
        out.put((rank, _case(_load_native(), dist, rank, tmp, width, mode)))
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
    mode,
    world = 2,
    timeout = 600,
):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, out, tmp, width, mode))
        for r in range(world)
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
        print("TORCH_TO_TORCHAO", width, mode, rank, r)
        assert "crash" not in r, r["crash"]
    return results


@pytest.mark.parametrize("mode", ["optimizer_pt", "dcp_dir", "split", "merge"])
@pytest.mark.parametrize("width", [4, 8])
def test_torch_adamw_optimizer_resumes_into_torchao_low_bit(tmp_path, monkeypatch, width, mode):
    pytest.importorskip("transformers")
    pytest.importorskip("torchao.optim")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    for rank, r in _run(str(tmp_path), width, mode).items():
        assert "load_error" not in r, (rank, r)
        assert r["packed"] and r["dense"] and r["mismatch"] == [], (rank, r)
        assert r["steps"] == [2], (rank, r)
        assert all(t == "Tensor" for t, _ in r["lr"]), r["lr"]
        # DCP gives a split saved group to one live group; the Trainer's scheduler remap sets the others.
        lrs = [v for _, v in r["lr"]]
        assert (
            any(abs(v - 1e-2) < 1e-8 for v in lrs)
            if mode == "split"
            else all(abs(v - 1e-2) < 1e-8 for v in lrs)
        ), r["lr"]
        assert "step_error" not in r and torch.isfinite(torch.tensor(r["loss"])), r


@pytest.mark.parametrize("mode", ["reverse_pt", "reverse_dcp"])
def test_torchao_low_bit_optimizer_resumes_into_torch_foreach_adamw(tmp_path, monkeypatch, mode):
    pytest.importorskip("transformers")
    pytest.importorskip("torchao.optim")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    for rank, r in _run(str(tmp_path), 8, mode).items():
        assert "load_error" not in r, (rank, r)
        assert r["steps"] == [2], (rank, r)
        assert all(t == "float" and abs(v - 1e-2) < 1e-8 for t, v in r["lr"]), r["lr"]
        assert "step_error" not in r and torch.isfinite(torch.tensor(r["loss"])), r
