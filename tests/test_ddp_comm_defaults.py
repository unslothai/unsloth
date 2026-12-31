# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

from __future__ import annotations

import ast
import os
import pathlib
import sys

import pytest
import torch

pytest.importorskip("accelerate")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # spawned ranks inherit sys.path
import _ddp_comm_defaults_worker as worker  # noqa: E402

pytestmark = [
    pytest.mark.xdist_group("test_ddp_comm_defaults"),
    pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost"),
]


def _bf16_hook_supported():
    # Mirrors DDP._check_comm_hook, a torch build check: CPU wheels refuse bf16 hook even on gloo.
    try:
        import torch.distributed as dist
        built = torch.version.cuda is not None or torch.version.hip is not None
        return built and dist.is_nccl_available() and torch.cuda.nccl.version() >= (2, 10)
    except Exception:
        return False


CASES = [
    ("full", "full", {}, {}),
    ("full_off", "full", {"UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW": "0"}, {}),
    ("peft", "peft", {}, {}),
    ("peft_large", "peft", {}, {}),
    ("peft_large_off", "peft", {"UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW": "0"}, {}),
    ("grpo_peft_large", "peft", {}, {}),
    ("ep_peft_large", "peft", {}, {}),
    ("fp16_hook", "peft", {"UNSLOTH_DDP_COMM_HOOK": "fp16"}, {}),
]
_HAS_LAZY = (
    "lazy_bucket_allocation"
    in __import__("inspect")
    .signature(torch.nn.parallel.DistributedDataParallel.__init__)
    .parameters
)
if _HAS_LAZY:
    CASES.append(("full_lazy", "full", {"UNSLOTH_DDP_LAZY_BUCKETS": "1"}, {}))
    CASES.append(("peft_lazy", "peft", {"UNSLOTH_DDP_LAZY_BUCKETS": "1"}, {}))
    CASES.append(("grpo_peft", "peft", {}, {}))
# Lazy buckets default on only for full finetuning with accumulation >= 2 (torch >= 2.15).
CASES.append(("full_ga2", "full", {}, {"gradient_accumulation_steps": 2}))
CASES.append(
    ("full_ga2_off", "full", {"UNSLOTH_DDP_LAZY_BUCKETS": "0"}, {"gradient_accumulation_steps": 2})
)
CASES.append(("peft_ga2", "peft", {}, {"gradient_accumulation_steps": 2}))
if _bf16_hook_supported():
    CASES.append(("bf16_hook", "full", {"UNSLOTH_DDP_COMM_HOOK": "bf16"}, {}))
_UTILS = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_utils.py"


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


@pytest.fixture(scope = "module")
def ranks():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = worker.run_rank, args = (rank, port, queue, CASES)) for rank in range(2)
    ]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout = 600) for _ in procs)
    for rank, out in results.items():
        assert "error" not in out, out["error"]
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    return results


def _reference(kind):
    """The mean of two equal-size rank means is the global mean."""
    model = worker.build(kind)
    opt = torch.optim.SGD(model.parameters(), lr = 0.1)
    xs, ys = zip(*(worker.batch(rank) for rank in range(2)))
    loss = worker.loss_fn(model, torch.cat(xs), torch.cat(ys))
    loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    opt.step()
    return grads, [p.detach().clone() for p in model.parameters()]


def _assert_parity(
    case,
    kind,
    exact = True,
):
    ref_grads, ref_params = _reference(kind)
    tol = {} if exact else dict(rtol = 2e-2, atol = 2e-3)
    for g, r in zip(case["grads"], ref_grads):
        torch.testing.assert_close(
            torch.tensor(g), r, **({"rtol": 1e-6, "atol": 1e-7} if exact else tol)
        )
    for p, r in zip(case["params"], ref_params):
        torch.testing.assert_close(
            torch.tensor(p), r, **({"rtol": 1e-6, "atol": 1e-7} if exact else tol)
        )


def test_full_finetune_gets_bucket_view(ranks):
    for rank in (0, 1):
        case = ranks[rank]["full"]
        assert case["installed"] and case["is_ddp"]
        assert case["view"] is True
        assert case["n_grad_storages"] == 1
        assert case["hooks"] == 0
        _assert_parity(case, "full")


def test_kill_switch_restores_torch_default_bitwise(ranks):
    for rank in (0, 1):
        on, off = ranks[rank]["full"], ranks[rank]["full_off"]
        assert off["view"] is False
        assert off["n_grad_storages"] > 1
        assert on["losses"] == off["losses"]
        assert on["grads"] == off["grads"]
        assert on["params"] == off["params"]


def test_lora_keeps_gradients_unaliased(ranks):
    case = ranks[0]["peft"]
    assert case["view"] is False
    _assert_parity(case, "peft")


def test_large_lora_keeps_one_copy_of_its_gradients(ranks):
    """offload_layers = "auto" plans for one copy; the second one was 2.4 GiB for a LoRA on Qwen3-30B-A3B's experts."""
    for rank in (0, 1):
        on, off = ranks[rank]["peft_large"], ranks[rank]["peft_large_off"]
        assert on["view"] is True and on["n_grad_storages"] == 1
        assert off["view"] is False and off["n_grad_storages"] > 1
        assert on["grads"] == off["grads"] and on["params"] == off["params"]
        assert ranks[rank]["grpo_peft_large"]["view"] is False  # it averages its gradients itself
        assert ranks[rank]["ep_peft_large"]["view"] is False


def test_comm_hook_opt_in(ranks):
    hook_cases = [(name, kind) for name, kind, *_ in CASES if name.endswith("_hook")]
    for name, kind in hook_cases:
        case = ranks[0][name]
        assert case["hooks"] >= 1, name
        _assert_parity(case, kind, exact = False)
    assert ranks[0]["full"]["hooks"] == 0


@pytest.mark.skipif(not _HAS_LAZY, reason = "torch < 2.15: DDP has no lazy_bucket_allocation")
def test_lazy_buckets_opt_in_is_bitwise(ranks):
    for rank in (0, 1):
        on, off = ranks[rank]["full_lazy"], ranks[rank]["full"]
        assert on["lazy"] is True and off["lazy"] is False
        assert on["view"] is True
        assert on["losses"] == off["losses"]
        assert on["grads"] == off["grads"]
        assert on["params"] == off["params"]
        peft_on, peft_off = ranks[rank]["peft_lazy"], ranks[rank]["peft"]
        assert peft_on["lazy"] is True and peft_off["lazy"] is False
        assert peft_on["grads"] == peft_off["grads"] and peft_on["params"] == peft_off["params"]


def test_lazy_buckets_default_full_finetune_with_accumulation(ranks):
    for rank in (0, 1):
        on, off = ranks[rank]["full_ga2"], ranks[rank]["full_ga2_off"]
        assert on["lazy"] is _HAS_LAZY  # torch < 2.15 lacks the kwarg.
        assert off["lazy"] is False
        assert ranks[rank]["full"]["lazy"] is False
        assert ranks[rank]["peft_ga2"]["lazy"] is False
        assert on["view"] is True and off["view"] is True
        assert on["losses"] == off["losses"]
        assert on["grads"] == off["grads"]
        assert on["params"] == off["params"]
        _assert_parity(on, "full")


def test_lazy_buckets_kwarg_composes_with_other_handler_subclasses(monkeypatch):
    from accelerate.utils import DistributedDataParallelKwargs

    defaults = worker.load_defaults()
    monkeypatch.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "1")

    class Other(DistributedDataParallelKwargs):
        def to_kwargs(self):
            return {**super().to_kwargs(), "batched_grad_copy": True}

    handler = defaults._lazy_buckets_handler(Other())
    assert handler.to_kwargs() == {"batched_grad_copy": True, "lazy_bucket_allocation": True}
    assert defaults._lazy_buckets_handler(handler) is handler
    plain = defaults._lazy_buckets_handler(
        DistributedDataParallelKwargs(gradient_as_bucket_view = True)
    )
    assert plain.to_kwargs() == {"gradient_as_bucket_view": True, "lazy_bucket_allocation": True}


def test_lazy_buckets_reason(monkeypatch):
    defaults = worker.load_defaults()
    reason = defaults._ddp_lazy_buckets_reason
    monkeypatch.delenv("UNSLOTH_DDP_LAZY_BUCKETS", raising = False)
    monkeypatch.delenv("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", raising = False)
    assert reason(True, 1) == "off"
    assert reason(False, 4) == "off"
    assert reason(True, 4) == (None if _HAS_LAZY else "off")
    monkeypatch.setenv("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", "0")
    assert reason(True, 4) == "off"
    monkeypatch.delenv("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW")
    monkeypatch.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "0")
    assert reason(True, 4) == "off"
    monkeypatch.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "1")
    for args in ((True, 1), (False, 1), (True, 4)):
        if _HAS_LAZY:
            assert reason(*args) is None
        else:
            assert "lazy_bucket_allocation" in reason(*args)


def test_grad_accum_steps_reads_the_trainer_args():
    import types

    defaults = worker.load_defaults()
    ns = types.SimpleNamespace
    assert defaults._grad_accum_steps(ns(args = ns(gradient_accumulation_steps = 4)), None) == 4
    assert defaults._grad_accum_steps(ns(args = None), ns(gradient_accumulation_steps = 3)) == 3
    assert defaults._grad_accum_steps(ns(), ns()) == 1


def test_trainer_init_installs_the_defaults():
    tree = ast.parse(_UTILS.read_text(encoding = "utf-8"))
    init = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_trainer_init"
    ]
    assert len(init) == 1
    calls = [ast.unparse(n.func) for n in ast.walk(init[0]) if isinstance(n, ast.Call)]
    assert "install_unsloth_ddp_comm_defaults" in calls
    assert calls.index("_original_trainer_init") < calls.index("install_unsloth_ddp_comm_defaults")


def test_lazy_buckets_grpo_peft(monkeypatch):
    from types import SimpleNamespace

    defaults = worker.load_defaults()
    monkeypatch.delenv("UNSLOTH_DDP_LAZY_BUCKETS", raising = False)

    def lazy(grpo):
        accelerator = SimpleNamespace(
            distributed_type = SimpleNamespace(value = "MULTI_CPU"),
            ddp_handler = None,
            prepare_model = lambda model: model,
        )
        step = SimpleNamespace(_unsloth_grpo_ddp_sync_wrapped = grpo)
        trainer = SimpleNamespace(accelerator = accelerator, training_step = step)
        assert defaults.install_unsloth_ddp_comm_defaults(trainer)
        accelerator.prepare_model(worker.build("peft"))
        handler = accelerator.ddp_handler
        return bool(handler and handler.to_kwargs().get("lazy_bucket_allocation"))

    assert not lazy(False)
    assert lazy(True) is _HAS_LAZY
    monkeypatch.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "0")
    assert not lazy(True)


@pytest.mark.skipif(not _HAS_LAZY, reason = "torch < 2.15: DDP has no lazy_bucket_allocation")
def test_grpo_peft_builds_lazy_ddp_with_the_same_gradients(ranks):
    for rank in (0, 1):
        plain, grpo = ranks[rank]["peft"], ranks[rank]["grpo_peft"]
        assert grpo["is_ddp"] and grpo["lazy"] and not plain["lazy"]
        for key in ("losses", "grads", "params"):
            assert grpo[key] == plain[key]


@pytest.mark.skipif(not _HAS_LAZY, reason = "torch < 2.15: DDP has no lazy_bucket_allocation")
def test_users_ddp_handler_values_win(monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from accelerate.utils import DistributedDataParallelKwargs

    defaults = worker.load_defaults()
    monkeypatch.delenv("UNSLOTH_DDP_LAZY_BUCKETS", raising = False)

    @dataclass
    class Field(DistributedDataParallelKwargs):
        lazy_bucket_allocation: bool = False

    class Kwarg(DistributedDataParallelKwargs):
        def to_kwargs(self):
            return {**super().to_kwargs(), "lazy_bucket_allocation": False}

    def kwargs(handler):
        accelerator = SimpleNamespace(ddp_handler = handler)
        defaults._prepare_ddp_handler(accelerator, worker.build("peft"), grpo_peft = True)
        return accelerator.ddp_handler.to_kwargs()

    assert not kwargs(Field()).get("lazy_bucket_allocation")
    assert not kwargs(Kwarg()).get("lazy_bucket_allocation")
    options = dict(find_unused_parameters = True, static_graph = True, bucket_cap_mb = 7)
    assert kwargs(DistributedDataParallelKwargs(**options)) == {
        **options,
        "lazy_bucket_allocation": True,
    }
    monkeypatch.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "1")
    assert kwargs(Field())["lazy_bucket_allocation"] is True
