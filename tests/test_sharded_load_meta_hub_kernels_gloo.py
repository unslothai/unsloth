# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Sharded loading builds a meta skeleton, which kernelize refuses; transformers 5.25+ defaults use_kernels on.
The spy refuses kernels on meta like kernelize, so this holds without the `kernels` package."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port, _save_checkpoint  # noqa: E402
from test_tp_native_oracle import skip_unsupported, tpn  # noqa: E402


def _kernels_arg_supported():
    import transformers
    from packaging.version import Version
    return Version(transformers.__version__) >= Version("4.53.0")


def _case_load(rank, world, tmp, ckpt):
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForCausalLM, PreTrainedModel

    seen = []
    descriptor = PreTrainedModel.__dict__["from_pretrained"]
    real = descriptor.__func__

    def spy(cls, name, *args, **kwargs):
        if kwargs.get("device_map") == "meta":
            seen.append(kwargs.get("use_kernels", "absent"))
        return real(cls, name, *args, **kwargs)

    real_set = getattr(PreTrainedModel, "set_use_kernels", None)  # transformers 5.x

    def set_use_kernels(self, use_kernels, *args, **kwargs):
        if use_kernels and any(p.device.type == "meta" for p in self.parameters()):
            raise ValueError("Unsupported device type 'meta'")  # kernelize on a meta skeleton
        return real_set(self, use_kernels, *args, **kwargs)

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    PreTrainedModel.from_pretrained = classmethod(spy)  # sharded_loading wraps this one
    if real_set is not None:
        PreTrainedModel.set_use_kernels = set_use_kernels
    error = None
    try:
        model = tpn.load_tensor_parallel(
            ckpt,
            mesh["tp"],
            loader = AutoModelForCausalLM.from_pretrained,
            torch_dtype = torch.float32,
            attn_implementation = "eager",
            use_kernels = True,
        )
        stats = dict(model._unsloth_tp_load_stats)
    except Exception as e:
        error, stats = f"{type(e).__name__}: {e}", None
    finally:
        PreTrainedModel.from_pretrained = descriptor
        if real_set is not None:
            PreTrainedModel.set_use_kernels = real_set
    return {"seen": seen, "error": error, "stats": stats}


def _worker(rank, world, port, tmp, ckpt):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    finished = False
    try:
        torch.save(_case_load(rank, world, tmp, ckpt), os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def test_tensor_parallel_sharded_load_keeps_hub_kernels_off_on_meta():
    skip_unsupported("llama")
    if not _kernels_arg_supported():
        pytest.skip(reason = "transformers before 4.53 has no use_kernels argument")
    world = 2
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as ckpt, tempfile.TemporaryDirectory() as tmp:
        _save_checkpoint("llama", ckpt)
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, ckpt)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        assert [p.exitcode for p in procs] == [0] * world
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]
    for res in results:
        assert res["error"] is None, res["error"]
        assert res["seen"] == [False], res["seen"]  # the meta skeleton never asks for hub kernels
        assert res["stats"]["sharded_numel"] > 0, res["stats"]  # the sharded path ran


def test_meta_load_kwargs_drops_kernel_config():
    import importlib

    meta_load_kwargs = importlib.import_module("unsloth.models.bnb_sharded_load").meta_load_kwargs

    out = meta_load_kwargs({"kernel_config": object(), "use_kernels": True, "dtype": "x"})
    assert "kernel_config" not in out and out["dtype"] == "x"
    if _kernels_arg_supported():
        assert out["use_kernels"] is False
