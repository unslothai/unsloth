# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Native FSDP2 (2 gloo CPU ranks) resume of an 8-bit Unsloth Muon on bfloat16 weights from a portable
optimizer.pt (the pipeline / expert parallel writer decodes the 8-bit momentum into a float32 momentum_buffer
and keeps momentum_8bit_step).

The loader used to cast that float32 momentum to the weights' bfloat16 before the first step packed it back
into 8-bit codes, so the block scales and codes moved and the resumed weights left the uninterrupted run; it
also dropped the saved momentum_8bit_step. Now the sharded momentum stays float32, the step is kept, and the
next step matches the uninterrupted run bit for bit."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy  # noqa: E402
import datetime  # noqa: E402
import importlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402

SAVE_AT = 3
# 256-aligned rows (8-bit per shard on both layouts) and a float32-routed norm.
SHAPES = {"a": (48, 256), "b": (8, 512), "c": (4, 16, 24), "d": (3, 8, 40), "norm": (48,)}
MUON = [k for k in SHAPES if k != "norm"]


def _initial(dtype):
    g = torch.Generator().manual_seed(0)
    return {k: (torch.randn(s, generator = g) * 0.1).to(dtype) for k, s in SHAPES.items()}


def _grads(step, dtype):
    g = torch.Generator().manual_seed(100 + step)
    return {k: torch.randn(s, generator = g).to(dtype) for k, s in SHAPES.items()}


def _worker(rank, world, port, out, dtype_name):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
        # The CPU fallback draws its stochastic rounding per call: round to nearest for a bitwise comparison.
        os.environ["UNSLOTH_MUON_8BIT_SR"] = "0"
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.tensor import distribute_tensor

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        from test_muon_fsdp2_8bit_checkpoint_gloo import Net, _load_native_with_optimizers

        native = _load_native_with_optimizers()
        M = importlib.import_module("unsloth.optimizers.muon")
        portable = importlib.import_module("unsloth.models.portable_resume")
        dtype = getattr(torch, dtype_name)

        def setup(weights, shard):
            model = Net(weights)
            if shard:
                fully_shard(model)
                setattr(model, native._NATIVE_FLAG, True)
            params = dict(model.named_parameters())
            groups = [
                {"params": [params[k] for k in MUON], "use_muon": True},
                {"params": [params["norm"]], "use_muon": False},
            ]
            opt = M.UnslothMuon(groups, lr = 0.02, weight_decay = 0.1, momentum_8bit = True)
            return model, opt

        def step(model, opt, i):
            for k, p in model.named_parameters():
                g = _grads(i, dtype)[k]
                p.grad = (
                    distribute_tensor(g, p.device_mesh, p.placements) if M._is_dtensor(p) else g
                )
            opt.step()
            opt.zero_grad(set_to_none = True)

        def full(model):
            return {
                k: (p.full_tensor() if M._is_dtensor(p) else p).detach().clone()
                for k, p in model.named_parameters()
            }

        # One layout without sharding (every rank the same): 8-bit momentum, then the portable optimizer.pt the
        # pipeline / expert parallel writer saves (name keyed, momentum decoded to float32, step kept).
        source, opt = setup(_initial(dtype), False)
        for i in range(SAVE_AT):
            step(source, opt, i)
        weights = full(source)
        raw = copy.deepcopy(opt.state_dict())
        names = [n for n, _ in source.named_parameters()]
        order = [names.index(k) for k in MUON] + [names.index("norm")]
        flat = [names[i] for i in order]
        saved = {
            "state": {flat[i]: portable._normalize_entry(e) for i, e in raw["state"].items()},
            "param_groups": [
                {**g, "params": [flat[i] for i in g["params"]]} for g in raw["param_groups"]
            ],
        }
        saved_steps = {
            k: int(saved["state"][k]["momentum_8bit_step"])
            for k in MUON
            if "momentum_8bit_step" in saved["state"][k]
        }
        assert all(saved["state"][k]["momentum_buffer"].dtype == torch.float32 for k in MUON)
        step(source, opt, SAVE_AT)
        uninterrupted = full(source)

        model, opt = setup(weights, True)
        native.native_load_optimizer(model, opt, copy.deepcopy(saved))
        params = dict(model.named_parameters())
        loaded = {}
        for k in MUON:
            buf = opt.state[params[k]]["momentum_buffer"]
            local = M._local_of(buf)
            want = M._local_of(
                distribute_tensor(
                    saved["state"][k]["momentum_buffer"], buf.device_mesh, buf.placements
                )
            )
            loaded[k] = {
                "dtype": str(local.dtype),
                "exact": bool(local.dtype == torch.float32 and torch.equal(local, want)),
                "step": (
                    int(opt.state[params[k]]["momentum_8bit_step"])
                    if "momentum_8bit_step" in opt.state[params[k]]
                    else None
                ),
            }
        step(model, opt, SAVE_AT)
        resumed = full(model)
        result = {
            "loaded": loaded,
            "saved_steps": saved_steps,
            "mismatch": [k for k in SHAPES if not torch.equal(resumed[k], uninterrupted[k])],
            "kinds": {k: sorted(opt.state[params[k]]) for k in MUON},
        }
        torch.save(result, os.path.join(out, f"r{rank}.pt"))
        dist.destroy_process_group()
    except BaseException:
        Path(os.path.join(out, f"r{rank}.err")).write_text(traceback.format_exc())
        raise


def _launch(world, dtype_name):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, dtype_name))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        errors = [Path(tmp, f"r{r}.err") for r in range(world)]
        assert not any(e.exists() for e in errors), "\n".join(
            e.read_text() for e in errors if e.exists()
        )
        assert [p.exitcode for p in procs] == [0] * world
        return [torch.load(os.path.join(tmp, f"r{r}.pt")) for r in range(world)]


@pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails",
)
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
def test_fsdp2_8bit_muon_resumes_portable_float32_momentum(dtype_name):
    for rank, r in enumerate(_launch(2, dtype_name)):
        print(rank, r)
        for k, row in r["loaded"].items():
            # The decoded momentum stays float32 until the first step packs it into the saved codes.
            assert row["exact"], (rank, k, row)
            assert row["step"] == r["saved_steps"].get(k), (rank, k, row, r["saved_steps"])
        assert all("momentum_q" in v for v in r["kinds"].values()), (rank, r["kinds"])
        assert not r["mismatch"], (rank, r["mismatch"])
