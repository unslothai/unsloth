# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ["HIP_VISIBLE_DEVICES"] = ""

import importlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(HERE, "_shared")]

_SHAPES = (64, 96, 128)


def _equal(a, b):
    if torch.is_tensor(a):
        return (
            torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        )
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _case(rank, root):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor
    from test_fsdp2_native_adamw_4bit_gloo import _load_adamw_4bit
    from unsloth_models_loader import load_models_module

    tp = load_models_module("tp_native")
    portable = importlib.import_module("unsloth.models.portable_resume")
    assert os.path.abspath(tp.__file__).startswith(
        os.path.join(REPO, "unsloth") + os.sep
    ), tp.__file__
    A = _load_adamw_4bit()
    A._NATIVE_CPU_STEP[:] = [None]
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(44)
    model = torch.nn.ModuleList([torch.nn.Linear(128, n, bias = False) for n in _SHAPES])
    for layer in model:
        layer.weight = torch.nn.Parameter(
            distribute_tensor(layer.weight.detach(), mesh, [Shard(0)])
        )
    model.__dict__["_unsloth_tp_mesh"] = mesh
    optimizer = A.AdamW4bit(model.parameters(), lr = 2e-3, min_4bit_numel = 256)
    trainer = types.SimpleNamespace(
        model = model,
        optimizer = optimizer,
        args = types.SimpleNamespace(should_save = False),
        lr_scheduler = None,
    )
    for i in range(3):
        for j, p in enumerate(model.parameters()):
            p.grad = p.detach() * (i + j + 1) + 0.01
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    assert all("m_codes" in s for s in optimizer.state.values())

    decode = A._dequantize_4bit
    decodes = []

    def counted(*args):
        decodes.append(1)
        return decode(*args)

    A._dequantize_4bit = counted
    res, files = {}, {}
    for tag in ("shared", "hooked"):
        decodes.clear()
        calls = []
        handle = (
            optimizer.register_state_dict_post_hook(lambda opt, sd: calls.append(1))
            if tag == "hooked"
            else None
        )
        out = os.path.join(root, tag)
        tp._tp_save_optimizer_and_scheduler(trainer, out)
        if handle is not None:
            handle.remove()
        res[tag] = (len(decodes), len(calls))
        files[tag] = (
            torch.load(tp._ckpt_path(out, rank), weights_only = True, map_location = "cpu"),
            torch.load(os.path.join(out, "optimizer.pt"), weights_only = True, map_location = "cpu"),
        )
    A._dequantize_4bit = decode
    shared, hooked = files["shared"][0], files["hooked"][0]
    assert shared["layout"].pop("packed_adam_shards", None) == 1
    fresh = A.AdamW4bit(model.parameters(), lr = 2e-3, min_4bit_numel = 256)
    trainer.optimizer = fresh
    tp._tp_load_optimizer_and_scheduler(trainer, os.path.join(root, "shared"))
    assert all(_equal(fresh.state[p], optimizer.state[p]) for p in model.parameters())
    # A different optimizer sees the same dense shard as the unmodified, hooked export.
    saved = tp._tp_unpack_adam_shards(torch.optim.AdamW(model.parameters()), shared["optimizer"])
    assert len(saved.pop("packed_shapes")) == len(_SHAPES)
    shared["optimizer"] = saved
    res["files_equal"] = _equal(files["shared"], files["hooked"])
    res["rank_dtensors"] = len(files["shared"][0]["optimizer"]["dtensor"])
    res["portable_entries"] = len(files["shared"][1]["state"])
    return res


def _worker(rank, root, out):
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method = "file://" + os.path.join(root, "store"),
        rank = rank,
        world_size = 2,
        timeout = datetime.timedelta(seconds = 240),
    )
    try:
        out.put((rank, _case(rank, root)))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        dist.destroy_process_group()


def test_tp_checkpoint_decodes_low_bit_moments_once_for_both_files(tmp_path):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target = _worker, args = (r, str(tmp_path), out)) for r in range(2)]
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
        assert "crash" not in r, r["crash"]
        assert r["rank_dtensors"] == 2 * len(_SHAPES) and r["portable_entries"] == len(_SHAPES), r
        assert r["shared"] == (len(_SHAPES), 0), r
        # A state_dict hook still fires once per file.
        assert r["hooked"] == (2 * len(_SHAPES), 2), r
        assert r["files_equal"], r
