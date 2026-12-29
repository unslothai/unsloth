# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

from __future__ import annotations

import os
import types

from _ddp_comm_defaults_worker import load_defaults


def build(rank, peft):
    import torch

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Embedding(32, 8), torch.nn.Linear(8, 4))
    model[0].weight.requires_grad_(False)
    with torch.no_grad():
        # Rank-valued weights show whether DDP's start broadcast overwrote rank 1.
        model[0].weight.fill_(float(rank))
        model[1].weight.fill_(float(rank))
    if peft:
        model.peft_config = {"default": object()}
    return model


def run_rank(rank, port, queue, cases):
    import torch

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = "2",
        LOCAL_WORLD_SIZE = "2",
        ACCELERATE_USE_CPU = "true",
    )
    torch.set_num_threads(1)
    from accelerate import Accelerator

    out = {}
    accelerator = Accelerator(cpu = True)
    try:
        defaults = load_defaults()
        for name, peft, env in cases:
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                accelerator.ddp_handler = None
                accelerator.prepare_model = types.MethodType(
                    type(accelerator).prepare_model, accelerator
                )
                trainer = types.SimpleNamespace(
                    accelerator = accelerator, args = types.SimpleNamespace()
                )
                defaults.install_unsloth_ddp_comm_defaults(trainer)
                import torch._dynamo

                torch._dynamo.config.optimize_ddp = True  # torch's default
                ddp = accelerator.prepare_model(build(rank, peft))
                x = torch.tensor([[1, 2, 3]])
                ddp(x).sum().backward()
                out[name] = dict(
                    frozen = float(ddp.module[0].weight.mean()),
                    trainable = float(ddp.module[1].weight.mean()),
                    grad = ddp.module[1].weight.grad.tolist(),
                    optimize_ddp = torch._dynamo.config.optimize_ddp,
                )
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        queue.put((rank, out))
    except BaseException:
        import traceback
        queue.put((rank, {"error": traceback.format_exc()}))


def build_towers(
    seed,
    tower = "vision_tower",
    targets = None,
):
    import peft
    import torch
    from transformers import PretrainedConfig

    class Towers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(vision_config = {})
            self.add_module(tower, torch.nn.Linear(8, 8))
            self.text = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.text(getattr(self, tower)(x))

    torch.manual_seed(seed)
    config = peft.LoraConfig(r = 2, target_modules = targets or [tower, "text"])
    return peft.get_peft_model(Towers(), config), config


def adapter_rank_gap(model, adapter):
    import torch
    import torch.distributed as dist

    named = [(n, p) for n, p in model.named_parameters() if f".{adapter}." in n and p.requires_grad]
    assert named and all(p.grad is not None for _, p in named), adapter
    grads = torch.cat([p.grad.flatten() for _, p in named])
    gathered = [torch.empty_like(grads) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, grads)
    return float((gathered[0] - gathered[1]).abs().max()), float(grads.abs().max())


def run_second_trainer(rank, port, queue):
    import torch

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = "2",
        LOCAL_WORLD_SIZE = "2",
        ACCELERATE_USE_CPU = "true",
    )
    torch.set_num_threads(1)
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    out = {}
    try:
        defaults = load_defaults()

        def trainer(model, find_unused):
            accelerator = Accelerator(cpu = True)
            accelerator.ddp_handler = DistributedDataParallelKwargs(
                find_unused_parameters = find_unused
            )
            defaults.install_unsloth_ddp_comm_defaults(
                types.SimpleNamespace(accelerator = accelerator, args = types.SimpleNamespace())
            )
            return accelerator, accelerator.prepare_model(model)

        def step(accelerator, ddp, adapter):
            ddp.zero_grad(set_to_none = True)
            x = torch.full((2, 8), 1.0 + rank)
            accelerator.backward(ddp(x).square().sum())
            return adapter_rank_gap(ddp.module, adapter)

        for find_unused in (False, True):
            model, config = build_towers(0)
            model.add_adapter("other", config)
            first = trainer(model, False)
            out[f"first_{find_unused}"] = step(*first, "default")
            model.set_adapter("other")
            out[f"second_{find_unused}"] = step(*trainer(model, find_unused), "other")
            model.set_adapter("default")
            out[f"first_again_{find_unused}"] = step(*first, "default")

        model, config = build_towers(0)
        step(*trainer(model, False), "default")
        model.add_adapter("other", config)
        model.set_adapter("other")
        model.delete_adapter("default")
        model.add_adapter("default", config)
        model.set_adapter("default")
        out["added_again"] = step(*trainer(model, True), "default")

        # Nothing but a tower trains, as with finetune_language_layers = False.
        for tower in ("vision_tower", "audio_tower", "multi_modal_projector"):
            model, _ = build_towers(0, tower, [tower])
            out[f"only_{tower}"] = step(*trainer(model, False), "default")
        model, _ = build_towers(0)
        step(*trainer(model, False), "default")
        model.get_base_model().text.requires_grad_(False)
        out["only_tower_later"] = step(*trainer(model, False), "default")
        queue.put((rank, out))
    except BaseException:
        import traceback
        queue.put((rank, {"error": traceback.format_exc()}))
