# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT=1 moves optimizer state and grads to host around GRPO
generation and puts them back unchanged. Unset, only a generate that lacks room for its offloaded layers does. The helpers are lifted from rl.py with ast and run on
CPU: a torch shim stands in for pinned memory and CUDA sync, and every tensor counts as parkable.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from _rl_source import load_rl_wrapper  # noqa: E402


NAMES = (
    "_park_optimizer_enabled",
    "_is_parkable_tensor",
    "_optimizer_state_is_flat",
    "_park_optimizer_to_host",
    "_restore_optimizer_from_host",
    "_parkable_optimizer_bytes",
    "_start_rollout_parking",
    "_end_rollout_parking",
    "_wrap_grpo_generate_and_score",
)


def _load():
    fns = load_rl_wrapper(NAMES)
    namespace = fns["_wrap_grpo_generate_and_score"].__globals__
    cuda = types.SimpleNamespace(
        calls = [],
        is_available = lambda: True,
    )
    cuda.synchronize = lambda device = None: cuda.calls.append("synchronize")
    cuda.empty_cache = lambda: cuda.calls.append("empty_cache")

    def empty_like(
        tensor,
        pin_memory = False,
        **kwargs,
    ):
        return torch.empty_like(tensor, **kwargs)

    namespace["torch"] = types.SimpleNamespace(
        Tensor = torch.Tensor,
        empty_like = empty_like,
        cuda = cuda,
        strided = torch.strided,
        inference_mode = torch.inference_mode,
        no_grad = torch.no_grad,
    )
    namespace["_is_parkable_tensor"] = lambda value: isinstance(value, torch.Tensor)
    namespace["_decode_promote"] = lambda: types.SimpleNamespace(
        _live_swap = lambda model: getattr(model, "swapper", None),
        demote_for_training = lambda model: cuda.calls.append("demote"),
    )
    namespace["_host_ram_left"] = lambda: 1 << 40
    return fns, cuda


class _Model:
    training = True


def _trainer_after_one_step():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-2)
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    # Mid-accumulation: a fresh grad is pending while the next rollout happens.
    model(torch.randn(2, 4)).sum().backward()
    trainer = types.SimpleNamespace(model = _Model(), optimizer = optimizer)
    return trainer, model, optimizer


def _snapshot(optimizer, model):
    state = {
        (id(p), k): v.clone()
        for p, s in optimizer.state.items()
        for k, v in s.items()
        if isinstance(v, torch.Tensor)
    }
    grads = {id(p): p.grad.clone() for p in model.parameters()}
    return state, grads


def _run(monkeypatch, enabled):
    fns, cuda = _load()
    trainer, model, optimizer = _trainer_after_one_step()
    before = _snapshot(optimizer, model)
    original_state = {(id(p), k): v for p, s in optimizer.state.items() for k, v in s.items()}
    seen = {}

    class Trainer:
        def _generate_and_score_completions(self, inputs):
            seen["grads"] = [p.grad for p in model.parameters()]
            seen["state_objects_kept"] = all(
                v is original_state[(id(p), k)]
                for p, s in optimizer.state.items()
                for k, v in s.items()
            )
            return inputs

    fns["_wrap_grpo_generate_and_score"](Trainer)
    instance = Trainer()
    instance.__dict__.update(vars(trainer))
    if enabled:
        monkeypatch.setenv("UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT", "1")
    else:
        monkeypatch.delenv("UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT", raising = False)
    assert instance._generate_and_score_completions("x") == "x"
    return instance, model, optimizer, before, seen, cuda


def test_park_moves_state_and_grads_then_restores_exact_values(monkeypatch):
    instance, model, optimizer, (state_before, grads_before), seen, cuda = _run(monkeypatch, True)
    assert getattr(instance, "_unsloth_park_count", 0) == 1
    assert seen["grads"] == [None, None], "grads must be released during generation"
    assert seen["state_objects_kept"] is False, "state tensors must be swapped for host buffers"
    assert cuda.calls == ["synchronize", "empty_cache", "demote"]
    for p, s in optimizer.state.items():
        for k, v in s.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, state_before[(id(p), k)])
    for p in model.parameters():
        assert torch.equal(p.grad, grads_before[id(p)])

    optimizer.step()


def test_park_off_by_default_leaves_everything_alone(monkeypatch):
    instance, model, optimizer, _, seen, cuda = _run(monkeypatch, False)
    assert getattr(instance, "_unsloth_park_count", 0) == 0
    assert all(g is not None for g in seen["grads"])
    assert seen["state_objects_kept"] is True
    assert cuda.calls == []


def test_shared_state_tensor_stays_shared(monkeypatch):
    fns, _ = _load()
    params = [torch.nn.Parameter(torch.zeros(3)) for _ in range(2)]
    optimizer = torch.optim.SGD(params, lr = 0.1)
    qmap = torch.arange(4.0)
    for p in params:
        optimizer.state[p] = {"qmap1": qmap, "state1": torch.ones(3)}
    trainer = types.SimpleNamespace(optimizer = optimizer)
    record = fns["_park_optimizer_to_host"](trainer)
    fns["_restore_optimizer_from_host"](record)
    a, b = (optimizer.state[p]["qmap1"] for p in params)
    assert a is b and torch.equal(a, qmap)


def test_first_step_without_state_or_grads_is_a_noop(monkeypatch):
    fns, cuda = _load()
    model = torch.nn.Linear(2, 2)
    trainer = types.SimpleNamespace(optimizer = torch.optim.AdamW(model.parameters()))
    assert fns["_park_optimizer_to_host"](trainer) is None
    assert cuda.calls == []


def test_gate_skips_without_optimizer_or_under_deepspeed():
    fns, _ = _load()
    enabled = fns["_park_optimizer_enabled"]
    assert enabled(types.SimpleNamespace(optimizer = None)) is False
    assert enabled(types.SimpleNamespace(optimizer = object(), is_deepspeed_enabled = True)) is False
    assert enabled(types.SimpleNamespace(optimizer = object())) is True
    multi = types.SimpleNamespace(world_size = 2)
    assert enabled(types.SimpleNamespace(optimizer = object(), args = multi)) is False


def test_no_parked_tensor_is_alive_at_empty_cache():
    import weakref

    fns, cuda = _load()
    trainer, model, optimizer = _trainer_after_one_step()
    refs = [weakref.ref(p.grad) for p in model.parameters()]
    refs += [
        weakref.ref(v)
        for s in optimizer.state.values()
        for v in s.values()
        if isinstance(v, torch.Tensor)
    ]
    alive = []
    cuda.empty_cache = lambda: alive.append(sum(r() is not None for r in refs))
    record = fns["_park_optimizer_to_host"](trainer)
    assert record is not None and alive == [0]


def test_restored_state_keeps_the_source_strides():
    fns, _ = _load()
    trainer, model, optimizer = _trainer_after_one_step()
    param = model.weight
    state = optimizer.state[param]
    state["exp_avg"] = state["exp_avg"].t().contiguous().t()
    strides = state["exp_avg"].stride()
    record = fns["_park_optimizer_to_host"](trainer)
    assert state["exp_avg"].stride() == strides
    fns["_restore_optimizer_from_host"](record)
    assert state["exp_avg"].stride() == strides


def test_nested_or_layerwise_optimizer_state_is_declined():
    fns, cuda = _load()
    trainer, model, optimizer = _trainer_after_one_step()
    optimizer.state[model.weight]["projector"] = types.SimpleNamespace(ortho_matrix = torch.ones(2))
    before = _snapshot(optimizer, model)
    assert fns["_park_optimizer_to_host"](trainer) is None
    assert cuda.calls == []
    after = _snapshot(optimizer, model)
    assert all(torch.equal(before[0][k], after[0][k]) for k in before[0])
    layerwise = types.SimpleNamespace(optimizer_dict = {}, param_groups = [], state = {})
    trainer = types.SimpleNamespace(model = _Model(), optimizer = layerwise)
    assert fns["_park_optimizer_to_host"](trainer) is None


def test_park_under_outer_inference_mode_restores_ordinary_tensors(monkeypatch):
    # An eval loop wrapped in torch.inference_mode() around the rollout must not turn the
    # optimizer moments / grads into inference tensors, or the next optimizer.step() raises.
    fns, _ = _load()
    trainer, model, optimizer = _trainer_after_one_step()
    state_before, grads_before = _snapshot(optimizer, model)

    class Trainer:
        def _generate_and_score_completions(self, inputs):
            return inputs

    fns["_wrap_grpo_generate_and_score"](Trainer)
    instance = Trainer()
    instance.__dict__.update(vars(trainer))
    monkeypatch.setenv("UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT", "1")
    with torch.inference_mode():
        assert instance._generate_and_score_completions("x") == "x"
    assert getattr(instance, "_unsloth_park_count", 0) == 1
    for p, s in optimizer.state.items():
        for k, v in s.items():
            if isinstance(v, torch.Tensor):
                assert not v.is_inference(), k
                assert torch.equal(v, state_before[(id(p), k)])
    for p in model.parameters():
        assert not p.grad.is_inference()
        assert torch.equal(p.grad, grads_before[id(p)])
    for host in instance._unsloth_park_buffers.values():
        assert not host.is_inference()
    optimizer.step()
    # A second rollout reuses the pinned buffers outside inference mode as well.
    with torch.inference_mode():
        instance._generate_and_score_completions("x")
    optimizer.step()


def _flat_adamw8bit_on_cpu(monkeypatch):
    import importlib.util

    bnb = pytest.importorskip("bitsandbytes")
    if getattr(bnb, "__unsloth_shim__", False):
        pytest.skip("needs the native bitsandbytes")
    path = Path(__file__).resolve().parents[1] / "unsloth" / "optimizers" / "flat_adamw8bit.py"
    spec = importlib.util.spec_from_file_location("_unsloth_flat_adamw8bit_park", path)
    flat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flat)
    monkeypatch.setattr(flat, "_DEVICE_TYPE", "cpu")
    monkeypatch.setattr(flat, "_on_default_stream", lambda device: True)
    monkeypatch.setenv("UNSLOTH_FLAT_ADAMW8BIT_CHUNK", "12288")
    monkeypatch.setenv("UNSLOTH_FLAT_ADAMW8BIT", "1")
    monkeypatch.delenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE", raising = False)
    try:
        p = torch.nn.Parameter(torch.zeros(4096))
        p.grad = torch.ones(4096)
        bnb.optim.AdamW8bit([p], lr = 1e-3).step()
    except Exception:
        pytest.skip("bitsandbytes < 0.50 has no CPU 8-bit kernels")
    return bnb, flat


@pytest.mark.parametrize("pending_grads", [False, True])
def test_flat_adamw8bit_fused_again_after_park_and_bitwise_stock(monkeypatch, pending_grads):
    # Regression: parking used to leave _unsloth_flat_disabled set, so every later step ran stock.
    bnb, flat = _flat_adamw8bit_on_cpu(monkeypatch)
    fns, _ = _load()
    shapes = [(16, 256), (256, 16), (16, 512), (32, 256), (16, 256), (512, 16)] * 2

    def params():
        g = torch.Generator().manual_seed(0)
        return [torch.nn.Parameter(torch.randn(s, generator = g) * 0.02) for s in shapes]

    def grads(ps, step):
        g = torch.Generator().manual_seed(1000 + step)
        for p in ps:
            p.grad = torch.randn(p.shape, generator = g) * 1e-3

    def make(ps):
        half = len(ps) // 2
        return bnb.optim.AdamW8bit(
            [
                {"params": ps[:half], "weight_decay": 0.01},
                {"params": ps[half:], "weight_decay": 0.0},
            ],
            lr = 2e-4,
        )

    pa, pb = params(), params()
    stock, fused = make(pa), make(pb)
    assert flat.install_flat_adamw8bit(fused) is fused

    class Trainer:
        def _generate_and_score_completions(self, inputs):
            assert fused.__dict__.get("_unsloth_flat_disabled") == "rollout parking"
            return inputs

    fns["_wrap_grpo_generate_and_score"](Trainer)
    trainer = Trainer()
    trainer.model = _Model()
    trainer.optimizer = fused
    monkeypatch.setenv("UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT", "1")

    def fused_steps():
        return fused.__dict__.get("_unsloth_flat_fused_steps", 0)

    park_steps = (2, 3, 5)
    for step in range(6):
        if step in park_steps and not pending_grads:
            assert trainer._generate_and_score_completions("x") == "x"
        grads(pa, step)
        grads(pb, step)
        if step in park_steps and pending_grads:
            assert trainer._generate_and_score_completions("x") == "x"
        stock.step()
        fused.step()
        stock.zero_grad(set_to_none = True)
        fused.zero_grad(set_to_none = True)
        assert fused_steps() == step + 1, f"step {step} ran stock after rollout parking"

    assert trainer._unsloth_park_count == len(park_steps)
    assert "_unsloth_flat_disabled" not in fused.__dict__
    for a, b in zip(pa, pb):
        assert torch.equal(a, b)
        sa, sb = stock.state[a], fused.state[b]
        assert sa["step"] == sb["step"] == 6
        for key in ("state1", "state2", "absmax1", "absmax2"):
            assert torch.equal(sa[key], sb[key]), key


def test_restore_keeps_a_flat_adamw8bit_refusal_set_elsewhere():
    fns, _ = _load()
    trainer, model, optimizer = _trainer_after_one_step()
    optimizer.__dict__["_unsloth_flat_disabled"] = "set by someone else"
    record = fns["_park_optimizer_to_host"](trainer)
    fns["_restore_optimizer_from_host"](record)
    assert optimizer.__dict__["_unsloth_flat_disabled"] == "set by someone else"


def _rollouts(
    monkeypatch,
    generate,
    setting = None,
    host_ram = 1 << 40,
    count = 1,
):
    """Rollouts with an offloaded model; `generate(make_room, optimizer)` stands for the model's generate."""
    fns, cuda = _load()
    fns["_wrap_grpo_generate_and_score"].__globals__["_host_ram_left"] = lambda: host_ram
    trainer, model, optimizer = _trainer_after_one_step()
    size = fns["_parkable_optimizer_bytes"](trainer)
    swapper = types.SimpleNamespace()

    class Trainer:
        def _generate_and_score_completions(self, inputs):
            return generate(swapper.__dict__.get("_unsloth_make_room"), size, model)

    fns["_wrap_grpo_generate_and_score"](Trainer)
    instance = Trainer()
    instance.__dict__.update(vars(trainer))
    instance.model.swapper = swapper
    if setting is None:
        monkeypatch.delenv("UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT", setting)
    before = _snapshot(optimizer, model)
    results = []
    for _ in range(count):
        results.append(instance._generate_and_score_completions("x"))
        assert "_unsloth_make_room" not in swapper.__dict__
        after = _snapshot(optimizer, model)
        for old, new in zip(before, after):
            assert old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)
    return results, instance, cuda


def test_parkable_bytes_are_what_parking_frees():
    fns, _ = _load()
    trainer, model, optimizer = _trainer_after_one_step()
    expected = sum(p.nbytes for p in model.parameters()) * 3
    expected += sum(s["step"].nbytes for s in optimizer.state.values())
    assert fns["_parkable_optimizer_bytes"](trainer) == expected


def test_auto_parks_once_when_the_offloaded_layers_then_fit(monkeypatch):
    def generate(make_room, size, model):
        first = make_room(size)
        released = all(p.grad is None for p in model.parameters())
        return first, released, make_room(1)

    results, trainer, cuda = _rollouts(monkeypatch, generate, count = 2)
    assert results == [(True, True, False)] * 2
    assert trainer._unsloth_park_count == 2
    # The layers leave the GPU before the optimizer comes back.
    assert cuda.calls == ["synchronize", "empty_cache", "demote"] * 2


def test_auto_leaves_the_optimizer_when_parking_would_not_be_enough(monkeypatch):
    generate = lambda make_room, size, model: make_room(size + 1)
    results, trainer, cuda = _rollouts(monkeypatch, generate)
    assert results == [False] and cuda.calls == []


def test_auto_leaves_the_optimizer_when_host_ram_is_short(monkeypatch):
    generate = lambda make_room, size, model: make_room(size)
    results, trainer, cuda = _rollouts(monkeypatch, generate, host_ram = 64)
    assert results == [False] and cuda.calls == []


def test_auto_goes_on_without_parking_when_the_copy_fails(monkeypatch):
    def generate(make_room, size, model):
        def no_memory(*args, **kwargs):
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")

        shim = make_room.__globals__["torch"]
        empty_like, shim.empty_like = shim.empty_like, no_memory
        try:
            return make_room(size), all(p.grad is not None for p in model.parameters())
        finally:
            shim.empty_like = empty_like

    results, trainer, cuda = _rollouts(monkeypatch, generate)
    assert results == [(False, True)] and cuda.calls == []
    assert "_unsloth_park_buffers" not in trainer.__dict__


def test_zero_turns_parking_off(monkeypatch):
    generate = lambda make_room, size, model: make_room
    results, trainer, cuda = _rollouts(monkeypatch, generate, setting = "0")
    assert results == [None] and cuda.calls == []


def test_optimizer_comes_back_when_the_rollout_fails(monkeypatch):
    seen = []

    def generate(make_room, size, model):
        make_room(size)
        seen.append(model)
        raise ValueError("reward function failed")

    with pytest.raises(ValueError, match = "reward function failed"):
        _rollouts(monkeypatch, generate)
    assert all(p.grad is not None for p in seen[0].parameters())
