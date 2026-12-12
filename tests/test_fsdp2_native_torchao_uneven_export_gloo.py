# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 optimizer.pt save of torchao AdamW8bit / AdamW4bit state when a parameter's rows do not split
evenly over the mesh (gloo world of 2). torchao packs a moment shard only when its local element count is
whole quantization blocks, so one rank holds codes + scales and its peer float32: the full gather must
still agree. The saved moments equal the gathered (dequantized) live state and the resume repacks them."""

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

VOCAB = 32001  # embed_tokens / lm_head rows split 16001 + 16000: only the 16000-row shards are whole blocks


def _odd_vocab_model(seed):
    import transformers

    real = transformers.AutoConfig.from_pretrained

    def patched(*args, **kwargs):
        config = real(*args, **kwargs)
        config.vocab_size = VOCAB
        return config

    transformers.AutoConfig.from_pretrained = patched
    try:
        return _model(seed)
    finally:
        transformers.AutoConfig.from_pretrained = real


def _case(native, dist, rank, tmp, class_name):
    import torchao.optim as ao
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        set_model_state_dict,
    )
    from torch.distributed.tensor import DTensor

    warnings.simplefilter("ignore")
    cls = getattr(ao, class_name)
    path = os.path.join(tmp, f"{class_name}.pt")
    config = native.FSDP2Config(param_dtype = torch.float32)
    model = native.shard_model(_odd_vocab_model(2), config)
    opt = cls(model.parameters(), lr = 1e-2)
    for step in (1, 2):
        _step(model, opt, step, rank)
    names = {p: n for n, p in model.named_parameters()}
    live, mixed = {}, set()
    for p, entry in opt.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            local = entry[key].to_local()
            if type(local) is not torch.Tensor:
                mixed.add(names[p])
                local = local.dequantize()
            live[f"{names[p]}.{key}"] = DTensor.from_local(
                local.float(),
                p.device_mesh,
                p.placements,
                run_check = False,
                shape = p.shape,
                stride = p.stride(),
            ).full_tensor()
    weights = get_model_state_dict(model, options = StateDictOptions(full_state_dict = True))
    weights = {k: v.detach().clone() for k, v in weights.items()}
    res = {"uneven_packed": sorted(n for n in mixed if p_rows(model, n) % 2)}
    try:
        native.native_save_optimizer(model, opt, path)
    except Exception as exc:
        res["save_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return res
    dist.barrier()
    saved = torch.load(path, weights_only = True)["state"]
    res["saved_mismatch"] = sorted(
        k
        for k, v in live.items()
        if not torch.equal(saved[k.rsplit(".", 1)[0]][k.rsplit(".", 1)[1]].float(), v)
    )
    ref_losses = [_step(model, opt, step, rank).item() for step in (3, 4)]

    resumed = native.shard_model(_odd_vocab_model(2), config)
    set_model_state_dict(
        resumed, weights, options = StateDictOptions(full_state_dict = True, broadcast_from_rank0 = False)
    )
    opt2 = cls(resumed.parameters(), lr = 1e-2)
    native.native_load_optimizer(resumed, opt2, path)
    res["repacked"] = all(
        type(entry[key].to_local()) is type(opt2._new_buffer(p, key == "exp_avg").to_local())
        for p, entry in opt2.state.items()
        for key in ("exp_avg", "exp_avg_sq")
    )
    losses = [_step(resumed, opt2, step, rank).item() for step in (3, 4)]
    res["loss_diff"] = max(abs(a - b) for a, b in zip(losses, ref_losses))
    return res


def p_rows(model, name):
    return dict(model.named_parameters())[name].shape[0]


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
        print("TORCHAO_UNEVEN", class_name, rank, r)
    assert sorted(results) == list(range(world)), f"ranks did not report: {results}"
    for r in results.values():
        assert "crash" not in r, r["crash"]
    return results


@pytest.mark.parametrize("class_name", ["AdamW8bit", "AdamW4bit"])
def test_native_optimizer_pt_saves_uneven_torchao_shards(tmp_path, class_name):
    pytest.importorskip("transformers")
    pytest.importorskip("torchao.optim")
    results = _run(str(tmp_path), class_name)
    # The layout under test: an unevenly split moment that one rank holds packed.
    assert any(r.get("uneven_packed") for r in results.values()), results
    for r in results.values():
        assert "save_error" not in r, r
        assert r["saved_mismatch"] == [], r
        assert r["repacked"], r
        assert r["loss_diff"] < 1e-2, r
