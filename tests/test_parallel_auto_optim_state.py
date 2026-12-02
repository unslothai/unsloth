# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PARALLEL=auto charges the optimizer state the run keeps on the GPU: the Trainer's `optim` (SGD keeps
nothing, Adagrad / RMSprop / Lion one buffer, AdEMAMix three) and UNSLOTH_OFFLOAD_OPTIMIZER_STATE=1 (one staged
chunk plus a fixed resident budget). Unknown optimizers keep the AdamW charge."""

import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_auto import (  # noqa: E402
    _auto_env,
    _stub_loader_facts,
    clean,  # noqa: F401  (fixture)
)

_OFFLOAD = "UNSLOTH_OFFLOAD_OPTIMIZER_STATE"


@pytest.fixture
def opt(clean):  # noqa: F811
    mp, env, auto = clean
    for key in (_OFFLOAD, _OFFLOAD + "_CHUNK_MB", _OFFLOAD + "_RESIDENT"):
        mp.delenv(key, raising = False)
    mp.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "0")  # keeps the bucket copy on every torch
    mp.setenv(
        "UNSLOTH_PARALLEL_AUTO_EP", "0"
    )  # no expert parallel probe (no Hub config for these names)
    yield mp, env, auto


def _trainer_choice(
    mp,
    auto,
    optim,
    budget_mib = 20,
    optim_args = None,
    parts = 10,
):
    """1000 x 1000 float32 weights in `parts` Linear layers (4 MB weights, 8 MB grads + buckets), full finetune."""
    auto._STATE.update(choice = None, reason = None)
    _auto_env(mp, auto, budget_mib = budget_mib)
    model = torch.nn.Sequential(
        *(torch.nn.Linear(1000 // parts, 1000, bias = False) for _ in range(parts))
    )
    args = types.SimpleNamespace(optim = optim, optim_args = optim_args)
    return auto.resolve_for_trainer(model, args)


@pytest.mark.parametrize(
    "optim, optim_args, want",
    [
        ("adamw_torch", None, "fsdp2"),  # 3.8 + 15.3 + 4 MiB > 20 MiB
        ("sgd", None, "ddp"),  # 3.8 + 7.6 + 4 MiB
        ("sgd", "momentum=0.9", "ddp"),  # + 3.8 MiB momentum buffer
        ("adagrad", None, "ddp"),
        ("rmsprop", "momentum=0.9,centered=True", "fsdp2"),  # three buffers: 12 B like AdamW + 4
        ("ademamix", None, "fsdp2"),
        ("some_future_optimizer", None, "fsdp2"),  # unknown: AdamW charge
    ],
)
def test_trainer_charges_the_optimizers_own_state(opt, optim, optim_args, want):
    mp, _, auto = opt
    assert _trainer_choice(mp, auto, optim, optim_args = optim_args) == want, auto._STATE["reason"]


def test_optimizer_state_table(opt):
    _, _, auto = opt
    f = auto.optimizer_state_bytes
    assert (
        f() == 8 and f("adamw_torch") == 8 and f("adamw_8bit") == 2 and f("paged_adamw_8bit") == 2
    )
    assert f("sgd") == 0 and f("sgd", "momentum=0.9") == 4 and f("sgd", "momentum=0") == 0
    assert (
        f("adagrad") == 4 and f("rmsprop") == 4 and f("rmsprop", "momentum=0.9,centered=True") == 12
    )
    assert (
        f("lion_32bit") == 4
        and f("lion_8bit") == 1
        and f("ademamix") == 12
        and f("ademamix_8bit") == 3
    )
    assert f(types.SimpleNamespace(value = "sgd")) == 0  # an OptimizerNames enum
    # Matches torch's persistent state for the names the Trainer maps to torch.optim.
    for cls, kw, name, args in (
        (torch.optim.SGD, {"lr": 0.1}, "sgd", None),
        (torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}, "sgd", "momentum=0.9"),
        (torch.optim.Adagrad, {}, "adagrad", None),
        (
            torch.optim.RMSprop,
            {"momentum": 0.9, "centered": True},
            "rmsprop",
            "momentum=0.9,centered=True",
        ),
        (torch.optim.AdamW, {}, "adamw_torch", None),
    ):
        p = torch.nn.Parameter(torch.randn(1000))
        o = cls([p], **kw)
        p.grad = torch.randn(1000)
        o.step()
        real = sum(
            v.numel() * v.element_size()
            for s in o.state.values()
            for v in s.values()
            if torch.is_tensor(v) and v.numel() > 1
        )
        assert real == 1000 * f(name, args), (name, real)


@pytest.mark.parametrize(
    "env, optim, want",
    [
        ({}, "adamw_torch", "fsdp2"),
        (
            {_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "1"},
            "adamw_torch",
            "ddp",
        ),  # 7.6 MiB moments -> 1 MiB
        (
            {_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "0"},
            "adamw_torch",
            "fsdp2",
        ),  # unchunked: all staged
        (
            {_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "1"},
            "paged_adamw_32bit",
            "fsdp2",
        ),  # paged: not offloaded
        # A fixed resident budget stays on the GPU beside the chunk.
        (
            {_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "1", _OFFLOAD + "_RESIDENT": "0.01"},
            "adamw_torch",
            "fsdp2",
        ),
        (
            {_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "1", _OFFLOAD + "_RESIDENT": "auto"},
            "adamw_torch",
            "ddp",
        ),
        ({_OFFLOAD: "0", _OFFLOAD + "_CHUNK_MB": "1"}, "adamw_torch", "fsdp2"),
        # schedulefree steps unchunked: the whole state stages on the GPU.
        ({_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "1"}, "schedule_free_adamw", "fsdp2"),
        ({_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "1"}, "adamw_8bit", "ddp"),
    ],
)
def test_trainer_credits_optimizer_state_offload(opt, env, optim, want):
    mp, _, auto = opt
    for key, value in env.items():
        mp.setenv(key, value)
    assert _trainer_choice(mp, auto, optim) == want, auto._STATE["reason"]


@pytest.mark.parametrize("parts, want", [(10, "ddp"), (1, "fsdp2")])
def test_offload_chunk_holds_the_largest_parameter(opt, parts, want):
    """A chunk never splits a parameter: one 7.6 MiB state stages whole past a 1 MiB chunk."""
    mp, _, auto = opt
    mp.setenv(_OFFLOAD, "1")
    mp.setenv(_OFFLOAD + "_CHUNK_MB", "1")
    assert _trainer_choice(mp, auto, "adamw_torch", parts = parts) == want, auto._STATE["reason"]


@pytest.mark.parametrize(
    "offload, parts, want", [(False, 8, "fsdp2"), (True, 8, "ddp"), (True, 1, "fsdp2")]
)
def test_load_credits_optimizer_state_offload(opt, offload, parts, want):
    """Full finetuning 16 Mi parameters on a T4 (float32 masters): 64 MiB weights + 256 MiB grads, buckets and
    moments do not fit 350 MiB; with the moments on the host and a 16 MiB chunk staged, 64 + 144 MiB does. One
    4096 x 4096 tensor stages its whole 128 MiB state, so it does not."""
    mp, _, auto = opt
    _stub_loader_facts(auto, mp.setattr, supports_bf16 = False)
    tensors = [
        (f"model.layers.{i}.mlp.up_proj.weight", "BF16", (4096 // parts, 4096))
        for i in range(parts)
    ]
    _auto_env(mp, auto, budget_mib = 350)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)
    if offload:
        mp.setenv(_OFFLOAD, "1")
        mp.setenv(_OFFLOAD + "_CHUNK_MB", "16")

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        full_finetuning = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, ("org/model",), {"full_finetuning": True})
    assert got == want, auto._STATE["reason"]
    state = "0.14 GiB" if offload and parts > 1 else "0.25 GiB"
    assert f"training state {state}" in auto._STATE["reason"], auto._STATE["reason"]
