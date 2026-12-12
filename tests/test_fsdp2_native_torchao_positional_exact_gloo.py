# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One GPU's optimizer.pt (keyed by position) resumed into native FSDP2 with torchao AdamW8bit / AdamW4bit
(gloo world of 2): each rank's packed moment shard holds the saved codes and block scales exactly, as a
name-keyed resume already does. Requantizing the float32 copy moves the block scales."""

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


def _case(native, dist, rank, tmp, class_name):
    import torchao.optim as ao
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    warnings.simplefilter("ignore")
    cls = getattr(ao, class_name)
    ckpt = os.path.join(tmp, "ckpt")
    one = _model(1)
    opt1 = cls(one.parameters(), lr = 1e-2)
    for step in (1, 2):
        _step(one, opt1, step, 0)
    if rank == 0:
        os.makedirs(ckpt, exist_ok = True)
        one.save_pretrained(ckpt, safe_serialization = True)
        torch.save(opt1.state_dict(), os.path.join(ckpt, "optimizer.pt"))
    dist.barrier()
    saved = {n: opt1.state[p] for n, p in one.named_parameters() if p in opt1.state}
    model = native.shard_model(_model(2), native.FSDP2Config(param_dtype = torch.float32))
    opt = cls(model.parameters(), lr = 1e-2)
    native.native_load_model_checkpoint(model, ckpt)
    native.native_load_optimizer(model, opt, os.path.join(ckpt, "optimizer.pt"))
    res = {"exact": 0, "inexact": []}
    for n, p in model.named_parameters():
        shape, offset = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
        for key in ("exp_avg", "exp_avg_sq"):
            got = opt.state[p][key]
            got = got.to_local() if isinstance(got, DTensor) else got
            whole = saved[n][key]
            if type(got) is torch.Tensor or type(got) is not type(whole):
                continue
            try:
                piece = whole[offset[0] : offset[0] + shape[0]]
            except ValueError:
                continue  # this shard does not start on a quantization block
            names, _ = got.__tensor_flatten__()
            if all(torch.equal(getattr(got, a), getattr(piece, a)) for a in names):
                res["exact"] += 1
            else:
                res["inexact"].append(f"{n}.{key}")
    res["loss"] = _step(model, opt, 3, rank).item()
    return res


def _worker(rank, world, port, out, tmp, class_name):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmp, "inductor")
    dist = _init(rank, world, port, timeout = 120)
    try:
        out.put((rank, _case(_load_native(), dist, rank, tmp, class_name)))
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
    class_name,
    world = 2,
    timeout = 600,
):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, out, tmp, class_name))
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
    for rank, r in results.items():
        print("TORCHAO_POSITIONAL", class_name, rank, r)
    assert sorted(results) == list(range(world)), f"ranks did not report: {results}"
    for r in results.values():
        assert "crash" not in r, r["crash"]
    return results


@pytest.mark.parametrize("class_name", ["AdamW8bit", "AdamW4bit"])
def test_positional_optimizer_pt_restores_exact_torchao_blocks(tmp_path, class_name):
    pytest.importorskip("transformers")
    pytest.importorskip("torchao.optim")
    for rank, r in _run(str(tmp_path), class_name).items():
        assert r["exact"] > 0 and r["inexact"] == [], r
        assert torch.isfinite(torch.tensor(r["loss"])), r
