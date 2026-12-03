# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 resume of a model whose weights span two devices.

On CUDA, native FSDP2 keeps an untied model's frozen input embedding on the CPU (replicate_io_tables, the
default) next to the CUDA shards. torch's full_state_dict load moves the whole checkpoint to one device and
refused that model with "Multiple devices found", so every resume (and load_best_model_at_end) of an untied
LoRA model crashed; the optimizer load refused partial CPU / state offload with "Device mismatch" the same
way. native_load_model_checkpoint / native_load_optimizer now place each saved tensor as its local tensor is
placed when the model or state spans devices.

gloo (CPU) has one device, so the gloo test forces that branch and checks the resumed run replays the
uninterrupted one exactly: same losses, parameters and optimizer state. The NCCL test (two GPUs) is the real
case: an untied LoRA Llama with the CPU input embedding, save at step 2, resume, identical next steps."""

import os
import sys

import pytest
import torch

# Spawned gloo ranks re-import this module: keep them on the CPU.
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
    torch.manual_seed(0)  # identical base weights on every build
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


def _worker(rank, world, port, backend, lora, sharded_optimizer, tmp, out):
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
        # The sharded layout a model too big for one GPU gets (Qwen3-8B / Llama-3-8B LoRA on 16 GB cards): this
        # tiny one would fit and keep its frozen tables in the replicated fit layout instead.
        os.environ["UNSLOTH_FSDP2_LAYOUT"] = "sharded"
    dist.init_process_group(backend, rank = rank, world_size = world)
    try:
        # After CUDA is set up: importing it in a spawned rank hides the GPUs (its gloo ranks stay on the CPU).
        from test_fsdp2_native_units import _load_native

        native = _load_native()
        device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
        engaged = {"model": 0, "optimizer": 0}
        if backend == "gloo":
            # One device on CPU: force the mixed-device branch the CUDA layout takes.
            native._tensor_devices = lambda values: {"first", "second"}
        # Counters on the mixed-device branch (absent before it existed: the NCCL test then shows the crash).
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

        def _new(seed):
            m = _model(lora, seed)
            if backend == "nccl":
                m = m.to(device)
            m = native.shard_model(m, cfg)
            o = torch.optim.AdamW(
                [p for p in m.parameters() if p.requires_grad], lr = 1e-2, foreach = False
            )
            return m, o

        model, opt = _new(1)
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

        resumed, ropt = _new(2)  # different fresh trainable values: the load must replace them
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


def _run(backend, lora, sharded_optimizer, tmp_path):
    import torch.multiprocessing as mp

    os.environ["UNSLOTH_TEST_MIXED_DEVICES_BACKEND"] = backend
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    args = (backend, lora, sharded_optimizer, str(tmp_path))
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
        # The PEFT load always takes the full path; a full finetune reads its safetensors sharded and only
        # the optimizer.pt load is the full one.
        assert r["engaged"]["optimizer"] == 1 and r["engaged"]["calls"] > 0, r
        assert r["engaged"]["model"] == (1 if lora else 0), r


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not torch.distributed.is_nccl_available(),
    reason = "needs two CUDA GPUs with NCCL",
)
@pytest.mark.parametrize("sharded_optimizer", [False, True], ids = ["optimizer_pt", "optimizer_dcp"])
def test_native_resume_untied_lora_with_cpu_embedding_nccl(sharded_optimizer, tmp_path):
    pytest.importorskip("peft")
    results = _run("nccl", True, sharded_optimizer, tmp_path)
    for r in results.values():
        # The layout under test: the frozen input embedding on the CPU next to CUDA shards.
        assert r["embed_device"] == "cpu" and len(r["devices"]) == 2, r
        assert r["engaged"]["model"] == 1, r
