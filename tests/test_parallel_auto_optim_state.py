# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
_CREDIT = "UNSLOTH_PARALLEL_AUTO_OFFLOAD_CREDIT"


@pytest.fixture
def opt(clean):  # noqa: F811
    mp, env, auto = clean
    for key in (_OFFLOAD, _OFFLOAD + "_CHUNK_MB", _OFFLOAD + "_RESIDENT", _CREDIT):
        mp.setenv(key, "")  # restored (removed) after the test
        mp.delenv(key)
    mp.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "0")  # keeps the bucket copy on every torch
    mp.setenv(
        "UNSLOTH_PARALLEL_AUTO_EP", "0"
    )  # no expert-parallel probe: these names have no Hub config
    yield mp, env, auto


def _trainer_choice(
    mp,
    auto,
    optim,
    budget_mib = 20,
    optim_args = None,
    parts = 10,
):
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
        ("adamw_torch", None, "fsdp2"),
        ("sgd", None, "ddp"),
        ("sgd", "momentum=0.9", "ddp"),
        ("adagrad", None, "ddp"),
        ("rmsprop", "momentum=0.9,centered=True", "fsdp2"),
        ("ademamix", None, "fsdp2"),
        ("some_future_optimizer", None, "fsdp2"),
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
    assert f(types.SimpleNamespace(value = "sgd")) == 0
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
        ),
        (
            {_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "0"},
            "adamw_torch",
            "fsdp2",
        ),
        (
            {_OFFLOAD: "1", _OFFLOAD + "_CHUNK_MB": "1"},
            "paged_adamw_32bit",
            "fsdp2",
        ),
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
    mp, _, auto = opt
    mp.setenv(_OFFLOAD, "1")
    mp.setenv(_OFFLOAD + "_CHUNK_MB", "1")
    assert _trainer_choice(mp, auto, "adamw_torch", parts = parts) == want, auto._STATE["reason"]


def _load(mp, auto, offload, parts, **kwargs):
    """Full finetune, 16 Mi params in `parts` tensors, T4 precision, 350 MiB per rank."""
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

    return auto.resolve_for_load(
        from_pretrained, ("org/model",), {"full_finetuning": True, **kwargs}
    )


@pytest.mark.parametrize(
    "offload, parts, want", [(False, 8, "fsdp2"), (True, 8, "ddp"), (True, 1, "fsdp2")]
)
def test_load_credits_optimizer_state_offload(opt, offload, parts, want):
    """A 16 MiB offload chunk fits 350 MiB, but one 128 MiB tensor's state stages whole and does not."""
    mp, _, auto = opt
    got = _load(mp, auto, offload, parts)
    assert got == want, auto._STATE["reason"]
    state = "0.14 GiB" if offload and parts > 1 else "0.25 GiB"
    assert f"training state {state}" in auto._STATE["reason"], auto._STATE["reason"]


@pytest.mark.parametrize(
    "offload, optim, raises",
    [
        (True, "adamw_torch", False),
        (True, types.SimpleNamespace(value = "adamw_8bit"), False),
        (True, "schedule_free_adamw", True),
        (True, "galore_adamw", True),
        (False, "schedule_free_adamw", False),  # FSDP2, sized without any credit
    ],
)
def test_trainer_refuses_an_unchunked_optimizer_after_a_credited_load(opt, offload, optim, raises):
    """DDP fit at load only through the chunked offload credit: an optimizer that stages its whole state fails
    at Trainer init, not at the first optimizer step."""
    mp, _, auto = opt
    choice = _load(mp, auto, offload, 8)
    args = types.SimpleNamespace(optim = optim, optim_args = None)
    model = torch.nn.Linear(4, 4)
    if raises:
        with pytest.raises(ValueError, match = "does not fit"):
            auto.resolve_for_trainer(model, args)
    else:
        assert auto.resolve_for_trainer(model, args) == choice


@pytest.mark.parametrize(
    "shape, want",
    [
        ((4096, 4096), 16 * 4096),
        ((64, 768, 2048), 64 * 16 * 2048),
    ],  # dense; fused [E, in, out] stack
)
def test_lora_load_charges_its_largest_adapter_matrix(opt, shape, want):
    """A fresh r = 16 adapter: its largest factor (E x r x max(in, out) on a fused expert stack) stages whole."""
    mp, _, auto = opt
    seen = []
    real = auto._state_with_offload
    mp.setattr(
        auto, "_state_with_offload", lambda *a, **k: seen.append(k.get("largest")) or real(*a, **k)
    )
    _stub_loader_facts(auto, mp.setattr, supports_bf16 = False)
    _auto_env(mp, auto, budget_mib = 350)
    tensors = [("model.layers.0.mlp.up_proj.weight", "BF16", shape)]
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        **kwargs,
    ):
        return model_name

    auto.resolve_for_load(from_pretrained, ("org/model",), {})
    assert seen and seen[0] == want * 8, seen


def test_trainer_sizes_flash_adamw_by_its_own_name(opt):
    """adamw_flash is optim="adamw_torch" plus an optim_args marker; its step is not chunked by state_offload."""
    mp, _, auto = opt
    mp.setenv(_OFFLOAD, "1")
    mp.setenv(_OFFLOAD + "_CHUNK_MB", "1")
    flash = "unsloth_adamw_flash=1"
    assert _trainer_choice(mp, auto, "adamw_torch", optim_args = flash) == "fsdp2"
    assert (
        _trainer_choice(mp, auto, "sgd", optim_args = flash) == "ddp"
    )  # marker inert off adamw_torch


def test_trainer_refuses_flash_adamw_after_a_credited_load(opt):
    mp, _, auto = opt
    assert _load(mp, auto, True, 8) == "ddp"
    args = types.SimpleNamespace(optim = "adamw_torch", optim_args = "unsloth_adamw_flash=1")
    with pytest.raises(ValueError, match = "adamw_flash"):
        auto.resolve_for_trainer(torch.nn.Linear(4, 4), args)


@pytest.mark.parametrize("trainable_mi, raises", [(2, False), (40, True)])
def test_trainer_refuses_an_unchunked_optimizer_after_a_credited_ep_load(opt, trainable_mi, raises):
    """Expert parallel chosen with the offload credit is re-charged like DDP."""
    mp, _, auto = opt
    auto._STATE.update(choice = None, reason = None)
    _auto_env(mp, auto, budget_mib = 350)
    mib = 2**20
    credit = dict(trainable = trainable_mi * mib, largest = mib, charged = 8 * mib)
    probe = {"ep": dict(size = 2, experts = 8, weights = 100 * mib, state = 10 * mib, credit = credit)}
    assert auto._resolve(lambda: (2000 * mib, 10 * mib, 0), False, probe) == "ep"
    args = types.SimpleNamespace(optim = "schedule_free_adamw", optim_args = None)
    if raises:
        with pytest.raises(ValueError, match = "chose ep"):
            auto.resolve_for_trainer(torch.nn.Linear(4, 4), args)
    else:
        assert auto.resolve_for_trainer(torch.nn.Linear(4, 4), args) == "ep"


@pytest.mark.parametrize("optim, raises", [("adamw_torch", False), ("ademamix", True)])
def test_trainer_recharges_the_staged_parameter_for_a_larger_state(opt, optim, raises):
    """Two 8 Mi tensors, 16 MiB chunks: each stages whole, 64 MiB as AdamW but 96 MiB as AdEMAMix (12 B)."""
    mp, _, auto = opt
    assert _load(mp, auto, True, 2) == "ddp", auto._STATE["reason"]
    args = types.SimpleNamespace(optim = optim, optim_args = None)
    if raises:
        with pytest.raises(ValueError, match = "'ademamix'"):
            auto.resolve_for_trainer(torch.nn.Linear(4, 4), args)
    else:
        assert auto.resolve_for_trainer(torch.nn.Linear(4, 4), args) == "ddp"


class _UnchunkedOptimizer(torch.optim.SGD):
    """Steps outside torch.optim / bitsandbytes / transformers / unsloth, like schedulefree: state_offload restores
    its whole state for the step."""

    def step(self, closure = None):
        return super().step(closure)


@pytest.mark.parametrize(
    "supplied, raises",
    [
        (lambda p: torch.optim.AdamW(p), False),
        (lambda p: _UnchunkedOptimizer(p, lr = 0.1), True),
        (lambda p: _UnchunkedOptimizer, True),  # optimizer_cls_and_kwargs[0]
        (lambda p: torch.optim.AdamW, False),
        (lambda p: torch.optim.Adafactor(p), False),  # __module__ == "torch.optim"
    ],
)
def test_trainer_checks_a_supplied_optimizer_after_a_credited_load(opt, supplied, raises):
    """Trainer(optimizers = (opt, None)) or optimizer_cls_and_kwargs: `optim` does not name what runs."""
    mp, _, auto = opt
    assert _load(mp, auto, True, 8) == "ddp"
    model = torch.nn.Linear(4, 4)
    args = types.SimpleNamespace(optim = "adamw_torch", optim_args = None)
    optimizer = supplied(model.parameters())
    if raises:
        with pytest.raises(ValueError, match = "'custom'"):
            auto.resolve_for_trainer(model, args, optimizer)
    else:
        assert auto.resolve_for_trainer(model, args, optimizer) == "ddp"


def test_trainer_sizes_a_supplied_unchunked_optimizer_without_credit(opt):
    mp, _, auto = opt
    mp.setenv(_OFFLOAD, "1")
    mp.setenv(_OFFLOAD + "_CHUNK_MB", "1")
    auto._STATE.update(choice = None, reason = None)
    _auto_env(mp, auto, budget_mib = 20)
    model = torch.nn.Sequential(*(torch.nn.Linear(100, 1000, bias = False) for _ in range(10)))
    args = types.SimpleNamespace(optim = "adamw_torch", optim_args = None)
    assert auto.resolve_for_trainer(model, args, torch.optim.AdamW) == "ddp"
    auto._STATE.update(choice = None, reason = None)
    assert auto.resolve_for_trainer(model, args, _UnchunkedOptimizer) == "fsdp2"


@pytest.mark.parametrize("choice", ["ddp", "ep"])
def test_child_process_inherits_the_offload_credit_check(opt, choice):
    """A child adopting the parent's layout (check_auto_env) keeps the parent's offload credit check."""
    mp, _, auto = opt
    assert _load(mp, auto, True, 8) == "ddp"
    exported = os.environ.get(_CREDIT)
    assert exported and len(exported.split(",")) == 4, exported
    environ = {
        "UNSLOTH_PARALLEL": "auto",
        "UNSLOTH_FSDP2": "0",
        "UNSLOTH_PARALLEL_AUTO_RESOLVED": choice,
        **({"UNSLOTH_EP_SIZE": "2"} if choice == "ep" else {}),
        "WORLD_SIZE": "2",
        _CREDIT: exported,
    }
    auto._STATE.update(choice = None, reason = None, offload_credit = None)
    auto.check_auto_env(environ)
    assert auto._STATE["choice"] == choice
    args = types.SimpleNamespace(optim = "schedule_free_adamw", optim_args = None)
    with pytest.raises(ValueError, match = "does not fit"):
        auto.resolve_for_trainer(torch.nn.Linear(4, 4), args)
    auto._STATE.update(choice = None, reason = None)
    auto.check_auto_env({**environ, _CREDIT: ""})
    assert auto.resolve_for_trainer(torch.nn.Linear(4, 4), args) == choice


@pytest.mark.parametrize(
    "cls, kw",
    [
        (torch.optim.SGD, {"lr": 0.1}),
        (torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}),
        (torch.optim.Adagrad, {}),
        (torch.optim.RMSprop, {"momentum": 0.9, "centered": True}),
        (torch.optim.AdamW, {}),
        (torch.optim.AdamW, {"amsgrad": True}),
    ],
)
def test_supplied_optimizer_state_matches_torch(opt, cls, kw):
    _, _, auto = opt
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
    assert real == 1000 * auto._custom_state_bytes(o) == 1000 * auto._custom_state_bytes((cls, kw))


@pytest.mark.parametrize(
    "supplied, raises",
    [
        (lambda p: torch.optim.AdamW(p), False),
        (lambda p: torch.optim.RMSprop(p, momentum = 0.9, centered = True), True),
        (lambda p: (torch.optim.RMSprop, {"momentum": 0.9, "centered": True}), True),
        (lambda p: (torch.optim.RMSprop, {}), False),
    ],
)
def test_trainer_recharges_a_supplied_optimizers_own_state(opt, supplied, raises):
    """Two 8 Mi tensors staged whole: centered RMSprop with momentum keeps 96 MiB where AdamW keeps 64."""
    mp, _, auto = opt
    assert _load(mp, auto, True, 2) == "ddp"
    model = torch.nn.Linear(4, 4)
    args = types.SimpleNamespace(optim = "adamw_torch", optim_args = None)
    if raises:
        with pytest.raises(ValueError, match = "does not fit"):
            auto.resolve_for_trainer(model, args, supplied(model.parameters()))
    else:
        assert auto.resolve_for_trainer(model, args, supplied(model.parameters())) == "ddp"


def test_trainer_init_reads_a_positional_optimizer():
    """The Trainer.__init__ wrapper binds `optimizers` passed by position (native_fsdp2_trainer_init_arguments)."""
    import ast
    import inspect

    transformers = pytest.importorskip("transformers")
    from unsloth.models.fsdp2_native import native_fsdp2_trainer_init_arguments

    init = transformers.Trainer.__init__
    names = [n for n in inspect.signature(init).parameters if n != "self"]
    supplied = (object(), None)
    args = [None] * names.index("optimizers") + [supplied]
    assert native_fsdp2_trainer_init_arguments(init, args, {})["optimizers"] is supplied
    src = open(
        os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_utils.py"),
        encoding = "utf-8",
    ).read()
    calls = {
        n.func.id
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "native_fsdp2_trainer_init_arguments" in calls


_SHIM_PAGED = type("PagedAdamW8bit", (torch.optim.AdamW,), {"_unsloth_state_not_paged": True})


@pytest.mark.parametrize(
    "supplied, want",
    [
        (torch.optim.AdamW, "custom:chunked"),
        ((torch.optim.AdamW, {"lr": 1e-3}), "custom:chunked"),
        (type("PagedAdamW", (torch.optim.AdamW,), {}), "custom"),  # a bitsandbytes Paged* class
        ((torch.optim.AdamW, {"is_paged": True}), "custom"),  # bnb.optim.AdamW(is_paged = True)
        (_SHIM_PAGED, "custom:chunked"),
        ((_SHIM_PAGED, {"is_paged": True}), "custom:chunked"),
    ],
)
def test_supplied_paged_optimizer_gets_no_offload_credit(opt, supplied, want):
    """offload_optimizer_state skips paged optimizers, also when supplied as a class with its kwargs."""
    _, _, auto = opt
    assert auto._custom_optim(supplied) == want


_SCHEDULE_FREE = type(
    "AdamWScheduleFree",
    (torch.optim.AdamW,),
    {"step": lambda self, closure = None: None, "__module__": "schedulefree.adamw_schedulefree"},
)


@pytest.mark.parametrize("cls", [torch.optim.Adafactor, torch.optim.Muon, _SCHEDULE_FREE])
def test_supplied_optimizer_chunks_as_state_offload_does(opt, cls):
    """torch.optim Muon / Adafactor (__module__ "torch.optim") and schedule-free step chunked in state_offload."""
    from unsloth.optimizers import state_offload

    _, _, auto = opt
    assert state_offload._chunk_safe(cls([torch.nn.Parameter(torch.zeros(4, 4))]))
    for supplied in (cls([torch.nn.Parameter(torch.zeros(4, 4))]), cls, (cls, {"lr": 1e-3})):
        assert auto._custom_optim(supplied) == "custom:chunked"
