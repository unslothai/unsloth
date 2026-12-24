# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import multiprocessing
import os
import sys
import types

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ACCELERATE_USE_CPU"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_dcp_resume_gloo import _free_port, _init, _model, _step  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_adamw_4bit():
    """unsloth/optimizers/adamw_4bit.py without importing the unsloth package (which needs a GPU)."""
    _load_native()
    if "unsloth.optimizers" not in sys.modules:
        pkg = types.ModuleType("unsloth.optimizers")
        pkg.__path__ = [os.path.join(REPO, "unsloth", "optimizers")]
        sys.modules["unsloth.optimizers"] = pkg
    name = "unsloth.optimizers.adamw_4bit"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(REPO, "unsloth", "optimizers", "adamw_4bit.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _full_params(model):
    from torch.distributed.tensor import DTensor
    return {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
    }


def _kinds(opt):
    # Low-bit state: 4-bit codes, or the 8-bit blockwise state embeddings keep by default.
    four = sum("m_codes" in st or "state1" in st for st in opt.state.values())
    return four, len(opt.state) - four


def _case(native, rank, tmp):
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        set_model_state_dict,
    )
    from torch.distributed.tensor import DTensor

    A = _load_adamw_4bit()
    config = native.FSDP2Config(param_dtype = torch.float32)
    res = {}

    ref_model = native.shard_model(_model(2), config)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr = 1e-3, weight_decay = 0.01)
    ref_losses = [_step(ref_model, ref_opt, step, rank).item() for step in range(1, 7)]

    model = native.shard_model(_model(2), config)
    assert any(isinstance(p, DTensor) for p in model.parameters())
    opt = A.AdamW4bit(model.parameters(), lr = 1e-3, weight_decay = 0.01, min_4bit_numel = 256)
    losses = [_step(model, opt, step, rank).item() for step in (1, 2, 3, 4)]
    res["state_4bit"], res["state_32bit"] = _kinds(opt)
    shard_sized = all(
        st["m_codes"].numel() * 2 == p._local_tensor.numel()
        for p, st in opt.state.items()
        if "m_codes" in st
    )
    res["shard_sized"] = shard_sized

    weights = get_model_state_dict(model, options = StateDictOptions(full_state_dict = True))
    weights = {k: v.detach().clone() for k, v in weights.items()}
    path = os.path.join(tmp, "optimizer.pt")
    native.native_save_optimizer(model, opt, path)
    after = [_step(model, opt, step, rank).item() for step in (5, 6)]
    losses += after
    res["max_rel_vs_adamw"] = max(abs(a - b) / abs(b) for a, b in zip(losses, ref_losses))
    ref = _full_params(model)

    if rank == 0:
        saved = torch.load(path, weights_only = True)
        entries = list(saved["state"].values())
        res["file_keys"] = sorted({k for e in entries for k in e})
        res["file_float32"] = all(e["exp_avg"].dtype == torch.float32 for e in entries)

    resumed = native.shard_model(_model(2), config)
    set_model_state_dict(
        resumed, weights, options = StateDictOptions(full_state_dict = True, broadcast_from_rank0 = False)
    )
    opt2 = A.AdamW4bit(resumed.parameters(), lr = 1e-3, weight_decay = 0.01, min_4bit_numel = 256)
    native.native_load_optimizer(resumed, opt2, path)
    res["resumed_4bit"], res["resumed_32bit"] = _kinds(opt2)
    res["resumed_step"] = sorted({int(st["step"]) for st in opt2.state.values()})
    resumed_losses = [_step(resumed, opt2, step, rank).item() for step in (5, 6)]
    res["resume_max_rel"] = max(abs(a - b) / abs(b) for a, b in zip(resumed_losses, after))
    got = _full_params(resumed)
    res["resume_max_param_diff"] = max((got[n] - ref[n]).abs().max().item() for n in ref)
    res["param_scale"] = max(ref[n].abs().max().item() for n in ref)
    return res


def _tp_case(rank):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.parallel import (
        ColwiseParallel,
        RowwiseParallel,
        parallelize_module,
    )

    A = _load_adamw_4bit()
    mesh = init_device_mesh("cpu", (2,))
    out = {}
    for name in ("adamw", "adamw_4bit"):
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 512, bias = False),
            torch.nn.GELU(),
            torch.nn.Linear(512, 256, bias = False),
        )
        parallelize_module(model, mesh, {"0": ColwiseParallel(), "2": RowwiseParallel()})
        opt = (
            torch.optim.AdamW(model.parameters(), lr = 1e-3, weight_decay = 0.01)
            if name == "adamw"
            else A.AdamW4bit(model.parameters(), lr = 1e-3, weight_decay = 0.01)
        )
        losses = []
        for step in range(8):
            g = torch.Generator().manual_seed(step)
            x, y = torch.randn(32, 256, generator = g), torch.randn(32, 256, generator = g)
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(loss.item())
        out[name] = losses
        if name == "adamw_4bit":
            out["state_4bit"] = _kinds(opt)[0]
    out["max_rel_vs_adamw"] = max(
        abs(a - b) / abs(b) for a, b in zip(out["adamw_4bit"], out["adamw"])
    )

    from torch.distributed.tensor import DTensor, Partial, Replicate, distribute_tensor

    for name in ("partial", "reduced"):
        w = torch.nn.Parameter(distribute_tensor(torch.ones(64, 128), mesh, [Replicate()]))
        local = torch.full((64, 128), 2.0 if rank == 0 else -1.0)
        grad = DTensor.from_local(local, mesh, [Partial()], run_check = False)
        w.grad = grad.redistribute(mesh, [Replicate()]) if name == "reduced" else grad
        A.AdamW4bit([w], lr = 0.1, weight_decay = 0.0, min_4bit_numel = 4096).step()
        out[f"replica_{name}"] = w._local_tensor[0, 0].item()

    # The DTensor weight's own version advances (autograd may have saved the DTensor, not its local tensor), and a
    # backward through a graph saved before the step raises.
    from torch.distributed.tensor import Shard

    w = torch.nn.Parameter(distribute_tensor(torch.randn(256, 128), mesh, [Shard(0)]))
    loss = (w * w).sum()
    w.grad = distribute_tensor(torch.ones(256, 128), mesh, [Shard(0)])
    before = w._version
    A.AdamW4bit([w], lr = 1e-2, min_4bit_numel = 4096).step()
    out["dtensor_version_bumped"] = w._version > before
    try:
        loss.backward()
        out["stale_backward_raised"] = False
    except RuntimeError as error:
        out["stale_backward_raised"] = "modified by an inplace operation" in str(error)

    # Shards of one bfloat16 weight with equal values and gradients: stochastic rounding must not repeat one noise
    # sequence on every shard (a shard offset in the seed); replicas of a replicated weight must round alike.
    torch.manual_seed(0)
    half = torch.randn(128, 128).to(torch.bfloat16)
    full = torch.cat([half, half])
    gfull = torch.cat([torch.randn(128, 128).to(torch.bfloat16)] * 2) * 1e-3
    for name, placement in (("sharded", [Shard(0)]), ("replicated", [Replicate()])):
        w = torch.nn.Parameter(distribute_tensor(full.clone(), mesh, placement))
        w.grad = distribute_tensor(gfull.clone(), mesh, placement)
        opt = A.AdamW4bit([w], lr = 1e-3, min_4bit_numel = 4096)
        for _ in range(3):
            opt.step()
        local = w._local_tensor.float().contiguous()
        peers = [torch.empty_like(local) for _ in range(2)]
        torch.distributed.all_gather(peers, local)
        out[f"{name}_ranks_equal"] = bool(torch.equal(peers[0], peers[1]))
        # Loading float32 moments requantizes v stochastically under the same per shard seeds.
        state = opt.state_dict()
        moments = torch.rand(256, 128) * 1e-3
        for key in ("exp_avg", "exp_avg_sq"):
            state["state"][0][key] = distribute_tensor(
                torch.cat([moments[:128]] * 2), mesh, placement
            )
        opt.load_state_dict(state)
        codes = opt.state[w]["v_codes"].contiguous()
        peers = [torch.empty_like(codes) for _ in range(2)]
        torch.distributed.all_gather(peers, codes)
        out[f"{name}_loaded_codes_equal"] = bool(torch.equal(peers[0], peers[1]))
    return out


def _trainer_run(
    A,
    tmp,
    resume_from = None,
):
    from datasets import Dataset
    from test_fsdp2_native_trainer_args_gloo import _install_wrapped_trainer_init
    from test_fsdp2_native_trainer_ckpt_gloo import _model as _ckpt_model
    from transformers import Trainer, TrainingArguments

    _install_wrapped_trainer_init()
    rows = [{"input_ids": list(range(5, 37)), "labels": list(range(5, 37))}] * 8
    args = TrainingArguments(
        output_dir = os.path.join(tmp, "out"),
        report_to = [],
        use_cpu = True,
        optim = "adamw_torch",
        max_steps = 4,
        learning_rate = 1e-3,
        per_device_train_batch_size = 1,
        lr_scheduler_type = "linear",
        save_strategy = "steps",
        save_steps = 2,
        logging_steps = 1,
        seed = 0,
        data_seed = 0,
    )
    A.mark_adamw_4bit(args)  # what UnslothTrainingArguments(optim = "adamw_4bit_unsloth") does
    trainer = Trainer(
        model = _ckpt_model(False, 1, tmp), args = args, train_dataset = Dataset.from_list(rows)
    )
    trainer.train(resume_from_checkpoint = resume_from)
    return trainer


def _trainer_case(native, rank, tmp):
    import torch.distributed as dist
    from test_fsdp2_native_trainer_ckpt_gloo import _stub_unsloth_save

    A = _load_adamw_4bit()
    _stub_unsloth_save()
    trainer = _trainer_run(A, tmp)
    inner = native._inner_optimizer(trainer.optimizer)
    model = native._native_root(trainer.model)
    res = {
        "cls": type(inner).__name__,
        "native": native.is_native_fsdp2(trainer.model),
        "losses": [h["loss"] for h in trainer.state.log_history if "loss" in h],
        "state_4bit": _kinds(inner)[0],
    }
    final = _full_params(model)
    ckpt = os.path.join(tmp, "out", "checkpoint-2")
    res["ckpt"] = os.path.isfile(os.path.join(ckpt, "optimizer.pt"))
    dist.barrier()
    resumed = _trainer_run(A, tmp, resume_from = ckpt)
    again = _full_params(native._native_root(resumed.model))
    res["resume_state_4bit"] = _kinds(native._inner_optimizer(resumed.optimizer))[0]
    res["resume_max_diff"] = max((again[n] - final[n]).abs().max().item() for n in final)
    res["param_scale"] = max(final[n].abs().max().item() for n in final)
    res["resume_steps"] = resumed.state.global_step
    return res


def _worker(rank, world, port, out, tmp):
    dist = _init(rank, world, port, timeout = 120)
    try:
        if tmp is None:
            r = _tp_case(rank)
        elif tmp.endswith("trainer"):
            r = _trainer_case(_load_native(), rank, tmp)
        else:
            r = _case(_load_native(), rank, tmp)
        out.put((rank, r))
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
        print("ADAMW_4BIT_FSDP2", rank, r)
        assert "crash" not in r, r["crash"]
    return results


_CPU_FSDP2 = pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)


@_CPU_FSDP2
def test_native_fsdp2_steps_saves_and_resumes_4bit_adamw(tmp_path):
    pytest.importorskip("transformers")
    results = _run(str(tmp_path))
    for rank, r in results.items():
        assert r["state_4bit"] > 0 and r["shard_sized"], r
        assert r["max_rel_vs_adamw"] < 2e-2, r
        assert (r["resumed_4bit"], r["resumed_32bit"]) == (r["state_4bit"], r["state_32bit"]), r
        assert r["resumed_step"] == [4], r
        # The resume requantizes the saved float32 moments: close to, not bitwise, the uninterrupted run.
        assert r["resume_max_rel"] < 1e-3, r
        assert r["resume_max_param_diff"] < 1e-3 * r["param_scale"], r
    assert results[0]["file_keys"] == ["exp_avg", "exp_avg_sq", "step"], results[0]
    assert results[0]["file_float32"], results[0]


def test_tensor_parallel_steps_4bit_adamw_on_local_shards():
    results = _run(None)
    for rank, r in results.items():
        assert r["state_4bit"] == 2, r
        assert r["max_rel_vs_adamw"] < 2e-2, r
        # a pending Partial gradient on a replicated weight is reduced first: replicas stay equal
        assert r["replica_partial"] == r["replica_reduced"], r
        assert r["dtensor_version_bumped"] and r["stale_backward_raised"], r
        assert not r["sharded_ranks_equal"] and r["replicated_ranks_equal"], r
        assert not r["sharded_loaded_codes_equal"] and r["replicated_loaded_codes_equal"], r
    assert results[0]["replica_partial"] == results[1]["replica_partial"], results


@_CPU_FSDP2
def test_trainer_4bit_adamw_checkpoints_and_resumes_under_native_fsdp2(tmp_path):
    pytest.importorskip("datasets")
    tmp = tmp_path / "trainer"
    tmp.mkdir()
    for rank, r in _run(str(tmp)).items():
        assert r["native"] and r["cls"] == "AdamW4bitFromTrainer", r
        assert r["state_4bit"] > 0 and r["resume_state_4bit"] == r["state_4bit"], r
        assert len(r["losses"]) == 4 and all(x == x for x in r["losses"]), r
        assert r["ckpt"] and r["resume_steps"] == 4, r
        assert r["resume_max_diff"] < 1e-3 * r["param_scale"], r
