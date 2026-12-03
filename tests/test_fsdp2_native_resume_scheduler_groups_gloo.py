# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 Trainer resume of a checkpoint whose optimizer has other param groups (gloo CPU world of 2).

One GPU's checkpoint has one group holding the bfloat16 linears and the float32 norms; native FSDP2 splits that
group in two (sharded and replicated kinds, _split_mixed_param_groups). The optimizer load maps the state by
name, but the scheduler was loaded as saved, with one base LR for two groups, and LambdaLR.step raised
"zip() argument 2 is shorter than argument 1". It is now read through the saved groups
(portable_resume.remap_scheduler_state): both live groups continue the saved schedule."""

import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402


def _model(seed):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    for module in model.modules():
        if "norm" in type(module).__name__.lower():
            module.float()  # Unsloth full finetuning: float32 norms next to 16-bit linears
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed)
        for p in model.parameters():
            p.add_((torch.randn(p.shape, generator = g) * 0.02).to(p.dtype))
    return model


def _schedule(step):
    return 1.0 / (1 + step)


def _worker(rank, world, port, tmp, out):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        UNSLOTH_FSDP2 = "1",
    )
    import torch.distributed as dist

    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        native = _load_native()
        ckpt = os.path.join(tmp, "ckpt")
        # One GPU: a single group, two steps, then the Trainer's optimizer.pt / scheduler.pt.
        plain = _model(1)
        opt = torch.optim.AdamW(list(plain.parameters()), lr = 1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _schedule)
        for _ in range(2):
            for p in plain.parameters():
                g = torch.Generator().manual_seed(p.numel())
                p.grad = torch.randn(p.shape, generator = g).to(p.dtype)
            opt.step()
            sched.step()
            opt.zero_grad()
        if rank == 0:
            os.makedirs(ckpt, exist_ok = True)
            torch.save(opt.state_dict(), os.path.join(ckpt, "optimizer.pt"))
            torch.save(sched.state_dict(), os.path.join(ckpt, "scheduler.pt"))
        dist.barrier()
        sched.step()
        want = sched.get_last_lr()[0]

        from transformers import Trainer, TrainingArguments

        model = native.shard_model(_model(2), native.FSDP2Config())
        args = TrainingArguments(
            output_dir = os.path.join(tmp, "out"), report_to = [], use_cpu = True, learning_rate = 1e-3
        )
        trainer = Trainer(model = model, args = args)
        trainer.optimizer = torch.optim.AdamW(
            native.split_param_groups([{"params": list(model.parameters())}]), lr = 1e-3
        )
        trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, _schedule)
        res = {"file": native.__file__, "groups": len(trainer.optimizer.param_groups)}
        try:
            trainer._load_optimizer_and_scheduler(ckpt)
            trainer.lr_scheduler.step()
            res["lrs"] = trainer.lr_scheduler.get_last_lr()
            res["group_lrs"] = [g["lr"] for g in trainer.optimizer.param_groups]
            res["want"] = want
        except Exception as exc:
            res["error"] = f"{type(exc).__name__}: {exc}"
        out.put((rank, res))
    except Exception:
        import traceback
        out.put((rank, {"error": traceback.format_exc()}))
    finally:
        dist.destroy_process_group()


def test_native_resume_reads_the_scheduler_through_the_saved_groups(tmp_path):
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target = _worker, args = (r, 2, port, str(tmp_path), out)) for r in range(2)]
    for p in procs:
        p.start()
    results = dict(out.get(timeout = 300) for _ in procs)
    for p in procs:
        p.join(timeout = 60)
    for rank, r in sorted(results.items()):
        print("SCHED_RESUME", rank, r)
        assert "error" not in r, r["error"]
        assert r["lrs"] == [r["want"]] * r["groups"], r
        assert r["group_lrs"] == [r["want"]] * r["groups"], r
    if any(r["groups"] != 2 for r in results.values()):
        # torch without fully_shard(ignored_params) shards every parameter: nothing to split.
        pytest.skip("no mixed sharded / replicated group to split on this torch")
