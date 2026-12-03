# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 save and resume of torchao AdamW8bit / AdamW4bit state on the same world (gloo CPU world of 2).

native_save_optimizer wrote torchao's packed moments with unwaited AsyncCollectiveTensor codes / scales, so
torch.load(weights_only = True) refused the optimizer.pt (UnpicklingError); and torch cannot shard a whole
packed moment (no aten.split). The file now loads, the moments come back packed, and the resumed steps equal
the uninterrupted run."""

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


def _full_params(model):
    from torch.distributed.tensor import DTensor
    return {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
    }


def _case(native, dist, rank, tmp, class_name):
    import torchao.optim as ao
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        set_model_state_dict,
    )

    warnings.simplefilter("ignore")
    cls = getattr(ao, class_name)
    path = os.path.join(tmp, f"{class_name}.pt")
    config = native.FSDP2Config(param_dtype = torch.float32)
    model = native.shard_model(_model(2), config)
    opt = cls(model.parameters(), lr = 1e-2)
    for step in (1, 2):
        _step(model, opt, step, rank)
    weights = get_model_state_dict(model, options = StateDictOptions(full_state_dict = True))
    weights = {k: v.detach().clone() for k, v in weights.items()}
    res = {}
    try:
        native.native_save_optimizer(model, opt, path)
    except Exception as exc:
        res["save_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return res
    ref_losses = [_step(model, opt, step, rank).item() for step in (3, 4)]
    ref = _full_params(model)

    resumed = native.shard_model(_model(2), config)
    set_model_state_dict(
        resumed, weights, options = StateDictOptions(full_state_dict = True, broadcast_from_rank0 = False)
    )
    opt2 = cls(resumed.parameters(), lr = 1e-2)
    try:
        native.native_load_optimizer(resumed, opt2, path)
    except Exception as exc:
        res["load_error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        return res
    packed = 0
    for p, entry in opt2.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            local = entry[key].to_local()
            want = type(opt2._new_buffer(p, key == "exp_avg").to_local())
            assert type(local) is want, (key, type(local), want)
            packed += want is not torch.Tensor
    res["packed"] = packed
    try:
        res["losses_equal"] = [
            _step(resumed, opt2, step, rank).item() for step in (3, 4)
        ] == ref_losses
    except Exception as exc:
        res["step_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return res
    got = _full_params(resumed)
    res["max_diff"] = max((got[n] - ref[n]).abs().max().item() for n in ref)
    return res


def _worker(rank, world, port, out, tmp, class_name):
    # Own compile cache: torch's AOTAutograd cache keys a DTensor without its local class, so another
    # state class's cached step would load here.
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
    assert sorted(results) == list(range(world)), f"ranks did not report: {results}"
    for rank, r in results.items():
        print("TORCHAO_SAVE_RESUME", class_name, rank, r)
        assert "crash" not in r, r["crash"]
    return results


@pytest.mark.parametrize("class_name", ["AdamW8bit", "AdamW4bit"])
def test_native_optimizer_pt_resumes_torchao_state(tmp_path, class_name):
    pytest.importorskip("transformers")
    pytest.importorskip("torchao.optim")
    for rank, r in _run(str(tmp_path), class_name).items():
        assert set(r) == {"packed", "losses_equal", "max_diff"}, r
        assert r["packed"] > 0, r
        assert r["losses_equal"] and r["max_diff"] == 0, r
