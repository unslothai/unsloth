# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A rank that stops a layer-major window early drains the decoder gathers with the payload dtype the ranks still in
their window send (float16 under fsdp2_half_gather), though the engine drains outside autocast. Two gloo ranks."""

from __future__ import annotations

import datetime
import importlib.util
import multiprocessing
import os
import sys
import types

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
fsdp_pkg = pytest.importorskip("torch.distributed.fsdp")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("gloo backend unavailable", allow_module_level = True)
if not hasattr(torch.cpu.current_stream(), "record_event"):
    pytest.skip("this torch has no CPU FSDP2 path", allow_module_level = True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYERS = 3


def _load():
    for name, path in (
        ("unsloth", "unsloth"),
        ("unsloth.models", os.path.join("unsloth", "models")),
    ):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [os.path.join(ROOT, path)]
            sys.modules[name] = pkg
    out = []
    for name in ("fsdp2_half_gather", "_layer_major_fsdp2"):
        full = f"unsloth.models.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                full, os.path.join(ROOT, "unsloth", "models", f"{name}.py")
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
        out.append(sys.modules[full])
    return out


class _Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up_proj = torch.nn.Linear(d, 2 * d, bias = False)
        self.down_proj = torch.nn.Linear(2 * d, d, bias = False)

    def forward(self, x):
        return x + self.down_proj(torch.nn.functional.silu(self.up_proj(x)))


class _Inner(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(31, d)
        self.layers = torch.nn.ModuleList([_Block(d) for _ in range(LAYERS)])


class _Model(torch.nn.Module):
    def __init__(self, d = 16):
        super().__init__()
        self.model = _Inner(d)
        self.lm_head = torch.nn.Linear(d, 31, bias = False)

    def forward(self, ids):
        h = self.model.embed_tokens(ids)
        for block in self.model.layers:
            h = block(h)
        return self.lm_head(h).float()


def _worker(rank, world, queue, store):
    dist.init_process_group(
        "gloo",
        init_method = "file://" + store,
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        half, lmf = _load()
        half._SKIP_DEVICE_TYPES = ()
        torch.manual_seed(0)
        model = _Model()
        kw = dict(mp_policy = MixedPrecisionPolicy(param_dtype = None, reduce_dtype = torch.float32))
        layers = list(model.model.layers)
        for block in layers:
            fully_shard(block, **kw)
        fully_shard(model, **kw)
        half.install_half_gather(model, None, agree = lambda flag: flag)
        # One standard float16-autocast step: every unit's forward gathers ran in float16.
        ids = torch.randint(0, 31, (2, 5), generator = torch.Generator().manual_seed(rank))
        with torch.autocast("cpu", dtype = torch.float16):
            loss = model(ids).sum()
        loss.backward()
        model.zero_grad(set_to_none = True)
        before = dict(half.half_gather_stats())
        if rank == 0:
            # Still in its window: decoder units 1 and 2 gather inside the micro-step's float16 autocast.
            with torch.autocast("cpu", dtype = torch.float16):
                for unit in layers[1:]:
                    unit.unshard()
                    unit.reshard()
        else:
            # Stopped at decoder layer 0: the engine drains the rest on its own thread, outside autocast.
            provider = lmf.FSDP2LayerMajorProvider(model, layers)
            provider.issued, provider.root_was_sharded = {0, 1}, False
            provider.drain()
        after = half.half_gather_stats()
        queue.put((rank, {k: after[k] - before[k] for k in ("half_gathers", "fp32_gathers")}))
    except BaseException as error:  # noqa: BLE001
        import traceback
        queue.put((rank, {"error": repr(error), "tb": traceback.format_exc()}))
    finally:
        dist.destroy_process_group()


def test_a_draining_rank_gathers_in_the_window_s_float16(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = str(tmp_path / "store")
    procs = [ctx.Process(target = _worker, args = (r, 2, queue, store)) for r in range(2)]
    for p in procs:
        p.start()
    out = {}
    try:
        for _ in procs:
            rank, value = queue.get(timeout = 120)
            out[rank] = value
    finally:
        for p in procs:
            p.join(timeout = 30)
            if p.is_alive():
                p.kill()
    for rank, value in out.items():
        assert "error" not in value, (rank, value)
    # Units 1 and 2: two Linears each, float16 on both ranks (a float32 drain aborts gloo on a size mismatch).
    assert out[0] == {"half_gathers": 2 * (LAYERS - 1), "fp32_gathers": 0}, out
    assert out[1] == out[0], out
