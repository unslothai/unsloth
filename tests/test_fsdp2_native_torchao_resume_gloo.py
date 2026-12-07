# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 resume of one GPU's torchao AdamW8bit optimizer.pt (gloo CPU world of 2):
as_named_state hands native_load_optimizer the moments as float32, and they come back packed as
torchao allocates them (else the resumed run steps full-precision Adam), close to the saved values,
and they step."""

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


def _case(native, dist, rank, tmp):
    from torch.distributed.tensor import DTensor
    from torchao.optim import AdamW8bit

    warnings.simplefilter("ignore")
    ckpt = os.path.join(tmp, "ckpt")
    one = _model(1)
    opt1 = AdamW8bit(one.parameters(), lr = 1e-2)
    for step in (1, 2):
        _step(one, opt1, step, 0)
    if rank == 0:
        os.makedirs(ckpt, exist_ok = True)
        one.save_pretrained(ckpt, safe_serialization = True)
        torch.save(opt1.state_dict(), os.path.join(ckpt, "optimizer.pt"))
    dist.barrier()
    saved = {n: opt1.state[p] for n, p in one.named_parameters() if p in opt1.state}
    model = native.shard_model(_model(2), native.FSDP2Config(param_dtype = torch.float32))
    opt = AdamW8bit(model.parameters(), lr = 1e-2)
    native.native_load_model_checkpoint(model, ckpt)
    native.native_load_optimizer(model, opt, os.path.join(ckpt, "optimizer.pt"))
    res = {"packed": [], "dense": [], "drift": []}
    for n, p in model.named_parameters():
        for key, signed in _MOMENTS.items():
            got = opt.state[p][key].to_local()
            want = type(opt._new_buffer(p, signed).to_local())
            if want is torch.Tensor:
                continue  # torchao keeps this shard's moment in float32
            res["packed" if type(got) is want else "dense"].append(f"{n}.{key}")
            full = DTensor.from_local(
                got.dequantize() if type(got) is want else got,
                p.device_mesh,
                p.placements,
                run_check = False,
                shape = p.shape,
                stride = p.stride(),
            ).full_tensor()
            ref = saved[n][key].dequantize().float()
            if (full - ref).abs().max() > 0.1 * ref.abs().max():
                res["drift"].append(f"{n}.{key}")
    try:
        res["loss"] = _step(model, opt, 3, rank).item()
    except Exception as exc:
        res["step_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return res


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


def _run(
    tmp,
    world = 2,
    timeout = 600,
):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _worker, args = (r, world, port, out, tmp)) for r in range(world)]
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
        print("TORCHAO_RESUME", rank, r)
        assert "crash" not in r, r["crash"]
    return results


def test_one_gpu_optimizer_resumes_into_packed_torchao_moments(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("torchao.optim")
    for rank, r in _run(str(tmp_path)).items():
        assert r["packed"] and r["dense"] == [], r
        assert r["drift"] == [], r
        assert "step_error" not in r and torch.isfinite(torch.tensor(r["loss"])), r
