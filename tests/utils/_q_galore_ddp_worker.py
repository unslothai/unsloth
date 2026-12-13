# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""One DDP rank for test_q_galore_ddp_requant: rank-sized batches make global RNG use differ per rank."""

import importlib.util
import inspect
import os
import sys
import types

import torch
import torch.distributed as dist


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(root, out, steps, weight_quant):
    # Stub unsloth_zoo: the real package import needs an accelerator; only device_synchronize is used.
    zoo = types.ModuleType("unsloth_zoo")
    device_type = types.ModuleType("unsloth_zoo.device_type")
    device_type.device_synchronize = lambda: None
    zoo.device_type = device_type
    sys.modules["unsloth_zoo"] = zoo
    sys.modules["unsloth_zoo.device_type"] = device_type
    optim_dir = os.path.join(root, "unsloth", "optimizers")
    proj = _load(
        "unsloth.optimizers.q_galore_projector", os.path.join(optim_dir, "q_galore_projector.py")
    )
    adamw = _load("unsloth.optimizers.q_galore_adamw", os.path.join(optim_dir, "q_galore_adamw.py"))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(3407)
    model = torch.nn.Linear(64, 64, bias = False)
    p = model.weight
    groups = [
        {
            "params": [p],
            "rank": 4,
            "update_proj_gap": 200,
            "scale": 0.25,
            "proj_type": "std",
            "quant": False,
            "weight_quant": weight_quant,
            "stochastic_round": True,
            "weight_group_size": 64,
        }
    ]
    kwargs = (
        {"seed": 3407}
        if "seed" in inspect.signature(adamw.QGaLoreAdamW8bit.__init__).parameters
        else {}
    )
    opt = adamw.QGaLoreAdamW8bit(groups, lr = 1e-2, weight_decay = 0.0, **kwargs)
    if weight_quant:
        adamw.QGaLoreAdamW8bit.init_weight_quantization(model, groups, group_size = 64)
    data = torch.Generator().manual_seed(1000 + rank)
    for _ in range(steps):
        if weight_quant:
            adamw._materialize_weight(p)
        x = torch.randn(4 + 3 * rank, 64, generator = data)
        x = torch.nn.functional.dropout(x, 0.1, training = True)
        grad = x.T @ x / x.shape[0]
        dist.all_reduce(grad)
        p.grad = grad / dist.get_world_size()
        opt.step()
        opt.zero_grad(set_to_none = True)
    if weight_quant:
        torch.save({"weight": adamw._dequantized(p), "q": p._q_data.clone()}, out)
    else:
        torch.save({"weight": p.detach().clone()}, out)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1")
