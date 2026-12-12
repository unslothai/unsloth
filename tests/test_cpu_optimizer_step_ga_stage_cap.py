# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB caps the bfloat16 accumulation staging ring: a gradient larger than the ring
goes through it in pieces, with weights and optimizer state bitwise those of a ring that holds it whole. Runs on the
CPU with the CUDA streams and events replaced by synchronous stand-ins."""

import contextlib
import importlib.util
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT / "unsloth" / "optimizers" / "cpu_offload_step.py"
ENV = "UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB"
MIB = 1 << 19  # bfloat16 elements in one MiB


def _load():
    pkg = types.ModuleType("_gastage_opt")
    pkg.__path__ = [str(PATH.parent)]
    sys.modules.setdefault("_gastage_opt", pkg)
    spec = importlib.util.spec_from_file_location("_gastage_opt.cpu_offload_step", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert pathlib.Path(module.__file__).resolve() == PATH.resolve()
    return module


def _zoo_or_skip():
    try:
        from unsloth_zoo.cpu import stochastic_rounding as zoo
    except ModuleNotFoundError as exc:
        if not str(exc.name).startswith("unsloth_zoo"):
            raise
        pytest.skip(f"unsloth_zoo without the CPU stochastic rounding step ({exc})")
    if not hasattr(zoo, "_slice_size"):
        pytest.skip("unsloth_zoo older than #3001")


class _Stream:
    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass

    def synchronize(self):
        pass


class _Event:
    def record(self, stream = None):
        pass

    def synchronize(self):
        pass


@pytest.fixture
def host_cuda(monkeypatch):
    """Synchronous CPU stand-ins for the streams, events and record_stream the engine uses."""
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _Event())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None, raising = False)
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "8bit")


def test_requested_stage_budget_is_not_raised_to_the_largest_weight(monkeypatch):
    """131072 x 4096 bfloat16 weight with 256 MiB asked: the ring stays 256 MiB (main pinned 1024 MiB)."""
    m = _load()
    monkeypatch.setenv(ENV, "256")
    big = 131072 * 4096
    assert m._ring_numel([big], sliced = True) * 2 == 256 << 20
    # float32 accumulators round into a whole-weight region at the step: they keep the floor
    assert m._ring_numel([big]) * 2 == 1024 << 20
    monkeypatch.delenv(ENV)
    # the default sizing is unchanged
    assert m._ring_numel([big], sliced = True) == m._ring_numel([big]) == 2 * big


def _train(
    m,
    ga,
    steps,
    shape,
    stage_mb,
    clip = None,
    fail_piece = None,
):
    torch.manual_seed(0)
    if stage_mb is None:
        m.os.environ.pop(ENV, None)
    else:
        m.os.environ[ENV] = str(stage_mb)
    engine = m.CpuStepEngine(device = "cuda:0", threads = 2)
    weights = [
        torch.nn.Parameter((torch.randn(shape) * 0.05).to(torch.bfloat16)),
        torch.nn.Parameter((torch.randn(1024, 64) * 0.05).to(torch.bfloat16)),
    ]
    engine.enable_accumulation(torch.bfloat16, sizes = [w.numel() for w in weights])
    hp = dict(lr = 1e-3, beta1 = 0.9, beta2 = 0.99, eps = 1e-8, weight_decay = 0.01)
    norms = []

    def policy(key, square):
        norms.append((key, square))
        if clip is None:
            return None
        return m._DEFER

    for step in range(steps):
        for micro in range(ga):
            final = micro == ga - 1
            for i, w in enumerate(weights):
                g = torch.randn(w.shape).to(torch.bfloat16)
                engine.accumulate_async(w, g, final = final, hparams = hp, policy = policy, key = i)
            if micro == 0:
                engine._wait()  # the next micro-batch finds the slot idle: its first copy went straight in
        if clip is not None:
            engine._wait()
            coef = torch.tensor(clip, dtype = torch.float32)
            for w in weights:
                engine.step_accumulated_async(w, hp, coef = coef)
        engine._wait()
    out = (engine, weights, norms)
    return out


def _state(engine, weights):
    out = []
    for w in weights:
        s = engine.slot(w)
        out.append(
            (w.detach().clone(), s.master.clone(), float(s.step))
            + tuple(t.clone() for t in m_tensors(s.exp_avg) + m_tensors(s.exp_avg_sq))
        )
    return out


def m_tensors(moment):
    return list(moment) if isinstance(moment, tuple) else [moment]


@pytest.mark.parametrize("clip", [None, 0.5], ids = ["unclipped", "deferred_clip"])
@pytest.mark.parametrize("shape", [(1024, 1536), (1001, 1100)], ids = ["even_pieces", "uneven_tail"])
def test_sliced_accumulation_is_bitwise_the_whole_ring(monkeypatch, host_cuda, shape, clip):
    _zoo_or_skip()
    m = _load()
    takes = []
    real_take = m._Ring.take

    def counting_take(self, n):
        takes.append(n)
        assert n <= self.size, "the capped ring must never grow"
        return real_take(self, n)

    ref_engine, ref_w, ref_norms = _train(m, 4, 3, shape, None, clip = clip)
    assert ref_engine._ring.size >= shape[0] * shape[1]
    ref = _state(ref_engine, ref_w)
    ref_engine.close()

    monkeypatch.setattr(m._Ring, "take", counting_take)
    engine, weights, norms = _train(m, 4, 3, shape, 1, clip = clip)
    try:
        assert engine._ring.size == MIB  # the 1 MiB asked for, not the 2.1-3 MiB weight
        assert engine._ring.buffer.numel() == MIB
        n = shape[0] * shape[1]
        assert max(takes) <= MIB // 2 and len(takes) > 3 * 3 * -(-n // (MIB // 2)) - 1
        assert engine.acc_direct == 3 * 2  # the first micro-batch still copies straight in
        assert norms == ref_norms
        for a, b in zip(_state(engine, weights), ref):
            assert a[2] == b[2]
            for x, y in zip(a[:2] + a[3:], b[:2] + b[3:]):
                assert torch.equal(x, y)
    finally:
        engine.close()


def test_failed_piece_drops_the_incomplete_accumulation(monkeypatch, host_cuda):
    _zoo_or_skip()
    m = _load()
    monkeypatch.setenv(ENV, "1")
    engine = m.CpuStepEngine(device = "cuda:0", threads = 1)
    w = torch.nn.Parameter(torch.zeros(1024, 1536, dtype = torch.bfloat16))
    engine.enable_accumulation(torch.bfloat16, sizes = [w.numel()])
    hp = dict(lr = 1e-3, beta1 = 0.9, beta2 = 0.99, eps = 1e-8, weight_decay = 0.0)
    try:
        engine.accumulate_async(w, torch.ones_like(w), hparams = hp)
        engine._wait()
        assert engine.slot(w).acc_n == 1
        real = engine._process_part
        calls = {"n": 0}

        class Broken(_Event):
            def synchronize(self):
                raise RuntimeError("boom")

        def failing(*args):
            calls["n"] += 1
            if calls["n"] == 2:  # the second piece's copy fails
                args = args[:9] + (Broken(),) + args[10:]
            return real(*args)

        engine._process_part = failing
        engine.accumulate_async(w, torch.ones_like(w), hparams = hp)
        with pytest.raises(RuntimeError, match = "boom"):
            engine._wait()
        s = engine.slot(w)
        assert calls["n"] > 2 and s.acc_n == 0 and not s.acc_bad and not engine._ring.live
        # the next micro-batch starts a fresh accumulation
        engine.accumulate_async(w, torch.full_like(w, 2.0), hparams = hp)
        engine._wait()
        assert s.acc_n == 1 and bool((s.acc == 2.0).all())
        # a take that raises midway queues a drop after the pieces already sent
        real_take, seen = m._Ring.take, {"n": 0}

        def take(self, n):
            seen["n"] += 1
            if seen["n"] == 3:
                raise KeyboardInterrupt
            return real_take(self, n)

        monkeypatch.setattr(m._Ring, "take", take)
        with pytest.raises(KeyboardInterrupt):
            engine.accumulate_async(w, torch.ones_like(w), hparams = hp)
        engine._wait()
        assert s.acc_n == 0 and not engine._ring.live
    finally:
        engine.close()


def test_auto_fit_charges_the_staging_ring(monkeypatch):
    spec = importlib.util.find_spec("unsloth.optimizers.auto_fit")
    if spec is None or not str(spec.origin).startswith(str(ROOT)):
        pytest.skip("auto_fit is not importable from this tree")
    from unsloth.optimizers import auto_fit as af

    assert pathlib.Path(af.__file__).resolve().is_relative_to(ROOT)
    monkeypatch.setenv(ENV, "1")
    w = torch.empty(1024, 1536, dtype = torch.bfloat16, device = "meta")
    base = af._cpu_step_host_bytes(None, [w])
    assert af._cpu_step_host_bytes(None, [w], ga_offload = True) - base == 1 << 20
