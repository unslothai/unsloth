# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Inkling 2 short convolutions under Ulysses on CPU gloo ranks, shards shorter than the convolution history
included: each rank's output, input gradient and (summed) weight / dynamic tap gradients match one process in
float64, with and without right padding. Toy modules follow the Inkling 2 forward signature (masked causal
depthwise convolution, static or per-token taps); no transformers needed."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from unsloth.utils import ulysses_inkling2 as ui

C = 6


def _mask(x, conv_mask):
    return x if conv_mask is None else x * conv_mask[:, :, None].to(x.dtype)


class Inkling2ShortConvolution(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv_kernel_size = width
        self.weight = torch.nn.Parameter(torch.randn(C, width, dtype = torch.float64))

    def forward(
        self,
        hidden_states,
        dynamic_input = None,
        cache = None,
        conv_mask = None,
        cache_offset = 0,
        **kw,
    ):
        x = _mask(hidden_states, conv_mask).transpose(1, 2)
        x = F.pad(x, (self.conv_kernel_size - 1, 0))
        return F.conv1d(x, self.weight[:, None], groups = C).transpose(1, 2)


class Inkling2DynamicShortConvolution(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv_kernel_size = width
        self.static_weight = torch.nn.Parameter(torch.randn(width, C, dtype = torch.float64))
        self.weight_proj = torch.nn.Linear(C, width, bias = False, dtype = torch.float64)

    def forward(
        self,
        hidden_states,
        dynamic_input,
        cache = None,
        conv_mask = None,
        cache_offset = 0,
        **kw,
    ):
        W = self.conv_kernel_size
        seq = hidden_states.shape[1]
        taps = (
            self.static_weight.T[None, None] + self.weight_proj(dynamic_input)[:, :, None, :]
        )  # [B, T, C, W]
        x = F.pad(_mask(hidden_states, conv_mask).transpose(1, 2), (W - 1, 0))
        windows = x.unfold(-1, W, 1).flip(-1).transpose(1, 2)[:, :seq]  # [B, T, C, W], lag order
        return (windows * taps).sum(-1)


_CASES = [
    # (dynamic, width, local tokens per rank, right padding)
    (False, 4, 1, 0),
    (False, 4, 2, 0),
    (True, 4, 2, 0),
    (True, 6, 1, 0),
    (False, 6, 4, 3),
    (True, 4, 2, 3),
    (False, 4, 3, 0),  # local == history: the neighbour halo path
    (True, 4, 5, 2),
]


def _worker(rank, world):
    for dynamic, width, local, pad in _CASES:
        torch.manual_seed(width * 100 + local)
        module = (Inkling2DynamicShortConvolution if dynamic else Inkling2ShortConvolution)(width)
        T = local * world
        x = torch.randn(2, T, C, dtype = torch.float64)
        d = torch.randn(2, T, C, dtype = torch.float64)
        g = torch.randn(2, T, C, dtype = torch.float64)
        mask = None
        if pad:
            mask = torch.ones(2, T, dtype = torch.long)
            mask[1, T - pad :] = 0
        xr, dr = x.clone().requires_grad_(), d.clone().requires_grad_()
        (module(xr, dr, conv_mask = mask) * g).sum().backward()
        ref = {n: p.grad.clone() for n, p in module.named_parameters()}
        module.zero_grad(set_to_none = True)

        sl = slice(rank * local, (rank + 1) * local)
        xl, dl = x[:, sl].clone().requires_grad_(), d[:, sl].clone().requires_grad_()
        out = ui.ulysses_inkling2_conv_forward(
            module,
            module.forward,
            xl,
            dl,
            conv_mask = None if mask is None else mask[:, sl],
            group = None,
        )
        (out * g[:, sl]).sum().backward()
        tag = (dynamic, width, local, pad, world)
        tol = dict(rtol = 1e-12, atol = 1e-12)
        with torch.no_grad():
            want = module(x, d, conv_mask = mask)[:, sl]
        torch.testing.assert_close(out, want, **tol, msg = lambda m: f"{tag} output {m}")
        torch.testing.assert_close(xl.grad, xr.grad[:, sl], **tol, msg = lambda m: f"{tag} dx {m}")
        if dynamic:
            torch.testing.assert_close(
                dl.grad, dr.grad[:, sl], **tol, msg = lambda m: f"{tag} dtaps {m}"
            )
        for name, p in module.named_parameters():
            grad = p.grad.clone()
            dist.all_reduce(grad)
            torch.testing.assert_close(grad, ref[name], **tol, msg = lambda m: f"{tag} {name} {m}")


def _entry(rank, world, init_file):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method = f"file://{init_file}", rank = rank, world_size = world)
    try:
        _worker(rank, world)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3, 4])
def test_short_conv_matches_one_process(world):
    if "fork" not in mp.get_all_start_methods():
        pytest.skip(
            "gloo ranks share the toy modules through fork; spawn would re-import this test module"
        )
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            _entry,
            args = (world, os.path.join(d, "init")),
            nprocs = world,
            join = True,
            start_method = "fork",
        )
