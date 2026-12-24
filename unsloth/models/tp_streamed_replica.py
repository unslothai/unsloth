# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate under tensor parallel with offload_layers, on GPUs too small for the whole model.

tp_replica gathers the whole model on every GPU for generate. Here the layers offload_layers keeps in host RAM stay
there: the training swap pauses with this rank's shards in place, each of its layers is gathered through the GPU into
a whole host copy, and a second swap streams those copies while the replica is in. After it, the second swap is
dropped and the first one resumes. Every generated token streams those layers again, so this runs only when the
whole model does not fit; UNSLOTH_TP_STREAM_GENERATE = 1 / 0 forces it on / off."""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from . import tp_native as tpn

_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def _agree(ok, group, device):
    import torch.distributed as dist

    from .tp_replica import _comm_device

    flag = torch.tensor([int(bool(ok))], device = _comm_device(group, device))
    dist.all_reduce(flag, op = dist.ReduceOp.MIN, group = group)
    return bool(flag.item())


def _wanted(root, swapper, device):
    """None: this rank cannot stream. Else whether it wants to: the whole model does not fit beside the shards."""
    from .layout_offload import StageHost
    from .tp_replica import _bytes, _free_bytes, _items, _margin

    if swapper is None or not swapper.indices or not hasattr(swapper, "host_weights"):
        return None
    weights = swapper.host_weights()
    if any(type(h) is not torch.Tensor or h.dtype not in _FLOATS for *_, h in weights):
        return None  # packed and quantized layers gather with companions
    if not swapper.can_extend():
        return None
    whole = {id(m._parameters[n]): m._parameters[n] for m, n, *_ in weights}
    whole = sum(p.numel() * p.element_size() if tpn._is_dtensor(p) else 0 for p in whole.values())
    budget = StageHost._budget()
    if budget is not None and whole > budget:
        return None
    need = sum(_bytes(p) for p, _ in _items(root, "all")) + swapper.host_bytes()
    free = _free_bytes(device)[0] + swapper.pool_bytes()
    return need + _margin(need) > free


def start(root, group):
    """A Streamed with the training swap paused, or None: every rank then brings its layers back to the GPU."""
    from .layout_offload import _swapper, installed
    from .tp_replica import _device

    if not installed(root):
        return None
    mode = os.environ.get("UNSLOTH_TP_STREAM_GENERATE", "").strip().lower()
    if mode in ("0", "false", "off", "no"):
        return None
    swapper, device = _swapper(root), _device(root)
    want = _wanted(root, swapper, device)
    can = _agree(want is not None, group, device)
    force = mode in ("1", "true", "on", "yes")
    if not can or _agree(not (want or force), group, device):
        return None
    paused = swapper.pause()
    if not _agree(paused, group, device):
        if paused:
            swapper.resume(_layers(root))
        return None
    return Streamed(root, swapper, device)


def _layers(root):
    from ._utils import find_decoder_layers
    return find_decoder_layers(root)


class Streamed:
    def __init__(self, root, swapper, device):
        self.root, self.training, self.device, self.replica = root, swapper, device, None
        self.shards = {}  # id(parameter in the model) -> (tensor block swap rebinds, its host copy)
        self.plain = []  # (module, name, parameter, host copy) the layout did not cut: norms
        for module, name, held, host in swapper.host_weights():
            param = module._parameters[name]
            if tpn._is_dtensor(param):
                self.shards[id(param)] = held, host
            else:
                self.plain.append((module, name, param, host))

    def __contains__(self, param):
        return id(param) in self.shards

    def slot_bytes(self):
        """The GPU slots the whole layers stream through."""
        import torch.distributed as dist

        blocks = self.training.blocks
        largest = max(b.nbytes() for b in blocks) * dist.get_world_size(
            tpn._tp_meshes(self.root)[0].get_group()
        )
        return largest * min(len(blocks), self.training.depth + 1)

    def gather(self, param, layout, device):
        """Collective: the whole weight in host RAM; the shard visits the GPU for the gather alone."""
        held, host = self.shards[id(param)]
        empty = held.data
        held.data = host.to(device)
        try:
            full = tpn._full(param, param, layout).detach().to("cpu")
        finally:
            held.data = empty
        return nn.Parameter(full, requires_grad = False)

    def attach(self, replica):
        from ._utils import _attach_block_swap
        from .layout_offload import _point_at

        for module, name, param, host in self.plain:
            replica.swaps.append((module, name, param))
            module._parameters[name] = nn.Parameter(host.clone(), requires_grad = False)
        swapper = self.training
        self.replica = _attach_block_swap(
            self.root, list(swapper.indices), swapper.depth, device = self.device
        )
        _point_at(self.root, self.replica)

    def detach(self):
        """Before the sharded parameters return: the whole copies go."""
        if self.replica is not None:
            self.replica.discard()
            self.replica = None

    def stop(self):
        """The training swap again, over the sharded parameters."""
        from .layout_offload import _point_at

        self.training.resume(_layers(self.root))
        _point_at(self.root, self.training)
