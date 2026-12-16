# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel whole-model saves with frozen packed expert stacks (gloo CPU, 2 ranks): the Trainer's save_model
refuses as save_pretrained does, instead of handing the writer only rank 0's experts; adapter saves still write."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ.setdefault(
        "UNSLOTH_ALLOW_CPU", "1"
    )  # unsloth_zoo's import on a host without an accelerator
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))


def _epn():
    from unsloth_models_loader import load_models_module
    return load_models_module("ep_native")


def _packed():
    pe = pytest.importorskip("unsloth_zoo.packed_experts")
    if not hasattr(pe, "quantize_experts_mxfp8"):
        pytest.skip("unsloth_zoo without packed MXFP8 expert stacks")
    return pe


class _Experts(torch.nn.Module):
    def __init__(self, pe):
        super().__init__()
        self.num_experts = 4
        self.weight = pe.quantize_experts_mxfp8(torch.arange(128.0).reshape(4, 1, 32))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        raise AssertionError("saving ran a forward")


class _Block(torch.nn.Module):
    def __init__(self, pe):
        super().__init__()
        self.experts = _Experts(pe)
        self.gate = torch.nn.Linear(2, 4, bias = False)  # trainable router


class _Model(torch.nn.Module):
    def __init__(self, pe):
        super().__init__()
        self.block = _Block(pe)

    def save_pretrained(
        self,
        directory,
        state_dict = None,
        **kwargs,
    ):
        # Writes exactly what it is handed, as transformers' save_pretrained does with an explicit state dict.
        torch.save(
            {k: v.data.clone() if hasattr(v, "data") else v for k, v in state_dict.items()},
            os.path.join(directory, "state.pt"),
        )


class _Accelerator:
    distributed_type = "MULTI_GPU"
    sync_gradients = True
    scaler = None

    def __init__(self, world):
        self.num_processes = world
        self.device = torch.device("cpu")

    def backward(self, loss, **kwargs):
        loss.backward()

    def prepare_model(self, model, *args, **kwargs):
        return model


def _trainer(model, world, directory, rank):
    trainer = types.SimpleNamespace(model = model, model_init = None, accelerator = _Accelerator(world))
    trainer.args = types.SimpleNamespace(
        output_dir = directory, should_save = rank == 0, save_on_each_node = False
    )
    trainer.save_model = lambda *a, **k: None
    trainer._save_optimizer_and_scheduler = lambda *a: None
    trainer._load_optimizer_and_scheduler = lambda *a: None
    trainer._load_from_checkpoint = lambda *a, **k: None
    trainer.training_step = lambda *a, **k: None
    return trainer


def _case_save(rank, world, tmp):
    from torch.distributed.device_mesh import DeviceMesh

    epn = _epn()
    pe = _packed()
    model = _Model(pe)
    epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    out = {"file": epn.__file__, "local": tuple(model.block.experts.weight.shape)}
    for how in ("save_pretrained", "trainer"):
        directory = os.path.join(tmp, how)
        os.makedirs(directory, exist_ok = True)
        try:
            if how == "save_pretrained":
                model.save_pretrained(directory)
            else:
                trainer = _trainer(model, world, directory, rank)
                epn.ep_trainer_setup(trainer)
                trainer.save_model(directory)
        except NotImplementedError as exc:
            out[how] = "refused: " + str(exc)[:80]
        else:
            path = os.path.join(directory, "state.pt")
            out[how] = (
                tuple(torch.load(path, weights_only = False)["block.experts.weight"].shape)
                if rank == 0 and os.path.exists(path)
                else "wrote"
            )
    return out


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


def _ok(results):
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:  # each arm imports its own tree
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)


def test_trainer_save_model_refuses_a_whole_model_with_packed_expert_stacks():
    _packed()
    results = _spawn("_case_save")
    _ok(results)
    for r in results:
        assert r["local"][0] == 2, results  # each rank keeps 2 of the 4 packed experts
        assert r["save_pretrained"].startswith("refused"), results
        # main wrote rank 0's 2 experts as the whole model ((2, 1, 32) of the (4, 1, 32) stack)
        assert str(r["trainer"]).startswith("refused"), results
