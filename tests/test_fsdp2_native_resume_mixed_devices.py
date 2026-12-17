# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch
from real_accelerator import has_real_cuda

if __import__("multiprocessing").parent_process() is not None or getattr(
    __import__("multiprocessing").current_process(), "_inheriting", False
):
    if os.environ.get("UNSLOTH_TEST_MIXED_DEVICES_BACKEND", "gloo") == "gloo":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _model(lora, seed):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 256,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).float()
    if lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear"))
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed)
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, generator = g) * 0.02)
    return model


def _batch(step, rank, device):
    g = torch.Generator().manual_seed(100 * step + rank)
    ids = torch.randint(3, 256, (2, 16), generator = g).to(device)
    return {"input_ids": ids, "labels": ids.clone(), "use_cache": False}


def _step(model, opt, step, rank, device):
    loss = model(**_batch(step, rank, device)).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none = True)
    return loss.detach().float().item()


def _full(value):
    from torch.distributed.tensor import DTensor
    value = value.full_tensor() if isinstance(value, DTensor) else value
    return value.detach().float().cpu().clone()


def _full_params(model):
    return {n: _full(p) for n, p in model.named_parameters() if p.requires_grad}


def _full_optimizer_state(model, opt):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict
    state = get_optimizer_state_dict(model, opt, options = StateDictOptions(full_state_dict = True))
    return {
        (fqn, k): _full(v) if v.dim() > 0 else v.detach().float().cpu()
        for fqn, entry in state["state"].items()
        for k, v in entry.items()
        if isinstance(v, torch.Tensor)
    }


def _max_diff(a, b):
    assert sorted(a) == sorted(b), (sorted(a)[:3], sorted(b)[:3])
    return max((a[k] - b[k]).abs().max().item() for k in a)


def _worker(rank, world, port, backend, lora, sharded_optimizer, tmp, amsgrad, out):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        UNSLOTH_FSDP2 = "1",
    )
    import torch.distributed as dist

    if backend == "nccl":
        torch.cuda.set_device(rank)
        os.environ["UNSLOTH_FSDP2_LAYOUT"] = "sharded"
    dist.init_process_group(backend, rank = rank, world_size = world)
    try:
        # Import after CUDA setup: the import blanks CUDA_VISIBLE_DEVICES in spawned ranks.
        from test_fsdp2_native_units import _load_native

        native = _load_native()
        device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
        engaged = {"model": 0, "optimizer": 0}
        if backend == "gloo":
            native._tensor_devices = lambda values: {"first", "second"}
        distribute = getattr(native, "_distribute_like", None)

        def _counting(value, target):
            engaged["calls"] = engaged.get("calls", 0) + 1
            return distribute(value, target)

        if distribute is not None:
            native._distribute_like = _counting
        for key, name in (
            ("model", "_mixed_device_model"),
            ("optimizer", "_mixed_device_optimizer_state"),
        ):
            if not hasattr(native, name):
                continue

            def _seen(
                *args,
                _original = getattr(native, name),
                _key = key,
            ):
                result = _original(*args)
                if result is not None:
                    engaged[_key] += 1
                return result

            setattr(native, name, _seen)
        cfg = native.FSDP2Config(param_dtype = torch.float32)

        def _new(seed, amsgrad = False):
            m = _model(lora, seed)
            if backend == "nccl":
                m = m.to(device)
            m = native.shard_model(m, cfg)
            o = torch.optim.AdamW(
                [p for p in m.parameters() if p.requires_grad],
                lr = 1e-2,
                foreach = False,
                amsgrad = amsgrad,
            )
            return m, o

        model, opt = _new(1, amsgrad)
        embed = model.get_input_embeddings().weight
        devices = sorted({str(p.device) for p in model.parameters()})
        for step in (1, 2):
            _step(model, opt, step, rank, device)
        ckpt = os.path.join(tmp, "ckpt")
        state = native.native_full_state_dict(model, trainable_only = lora)
        if rank == 0:
            os.makedirs(ckpt, exist_ok = True)
            model.save_pretrained(ckpt, state_dict = state, safe_serialization = True)
        if sharded_optimizer:
            opt_path = os.path.join(ckpt, "optimizer_dcp")
            native.native_save_optimizer_sharded(model, opt, opt_path)
        else:
            opt_path = os.path.join(ckpt, "optimizer.pt")
            native.native_save_optimizer(model, opt, opt_path, should_save = rank == 0)
        dist.barrier()
        want_state = _full_optimizer_state(model, opt)
        want = [_step(model, opt, step, rank, device) for step in (3, 4)]
        want_params = _full_params(model)

        resumed, ropt = _new(2)
        native.native_load_model_checkpoint(resumed, ckpt)
        native.native_load_optimizer(resumed, ropt, opt_path)
        got_state = _full_optimizer_state(resumed, ropt)
        got = [_step(resumed, ropt, step, rank, device) for step in (3, 4)]
        out.put(
            (
                rank,
                {
                    "file": native.__file__,
                    "embed_device": str(embed.device),
                    "devices": devices,
                    "want": want,
                    "got": got,
                    "param_diff": _max_diff(_full_params(resumed), want_params),
                    "state_diff": _max_diff(got_state, want_state),
                    "engaged": engaged,
                },
            )
        )
    except Exception as exc:
        import traceback
        out.put((rank, {"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        dist.destroy_process_group()


def _run(
    backend,
    lora,
    sharded_optimizer,
    tmp_path,
    amsgrad = False,
):
    import torch.multiprocessing as mp

    os.environ["UNSLOTH_TEST_MIXED_DEVICES_BACKEND"] = backend
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    args = (backend, lora, sharded_optimizer, str(tmp_path), amsgrad)
    procs = [ctx.Process(target = _worker, args = (r, 2, port) + args + (out,)) for r in range(2)]
    for p in procs:
        p.start()
    results = dict(out.get(timeout = 600) for _ in procs)
    for p in procs:
        p.join(timeout = 60)
    for rank, r in sorted(results.items()):
        print("MIXED_DEVICES_RESUME", backend, rank, r)
        assert "error" not in r, r["error"]
        assert r["got"] == r["want"], (rank, r)
        assert r["param_diff"] == 0.0, (rank, r)
        assert r["state_diff"] == 0.0, (rank, r)
    return results


@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "full"])
def test_native_resume_spanning_devices_replays_exactly_gloo(lora, tmp_path):
    pytest.importorskip("transformers")
    if lora:
        pytest.importorskip("peft")
    results = _run("gloo", lora, False, tmp_path)
    for r in results.values():
        assert r["engaged"]["optimizer"] == 1 and r["engaged"]["calls"] > 0, r
        assert r["engaged"]["model"] == (1 if lora else 0), r


def test_native_resume_spanning_devices_amsgrad_into_fresh_adamw_gloo(tmp_path):
    # The fresh optimizer has no max_exp_avg_sq: the saved one must still be sharded like its parameter.
    pytest.importorskip("peft")
    results = _run("gloo", True, False, tmp_path, amsgrad = True)
    for r in results.values():
        assert r["engaged"]["optimizer"] == 1, r


@pytest.mark.skipif(
    not has_real_cuda()
    or torch.cuda.device_count() < 2
    or not torch.distributed.is_nccl_available(),
    reason = "needs two CUDA GPUs with NCCL",
)
@pytest.mark.parametrize("sharded_optimizer", [False, True], ids = ["optimizer_pt", "optimizer_dcp"])
def test_native_resume_untied_lora_with_cpu_embedding_nccl(sharded_optimizer, tmp_path):
    pytest.importorskip("peft")
    results = _run("nccl", True, sharded_optimizer, tmp_path)
    for r in results.values():
        assert r["embed_device"] == "cpu" and len(r["devices"]) == 2, r
        assert r["engaged"]["model"] == 1, r
