# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A render pauses the background compile; freeze parks it mid-trace via sys.monitoring."""

from __future__ import annotations

import logging
import sys
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_bg_compile as bg  # noqa: E402
from core.inference import diffusion_speed as ds  # noqa: E402

LOG = logging.getLogger("test_bg_compile_idle")

needs_monitoring = pytest.mark.skipif(
    not hasattr(sys, "monitoring"), reason = "mid-trace freeze needs sys.monitoring (3.12+)"
)


@pytest.fixture(autouse = True)
def _idle_env(monkeypatch):
    for env in (bg.IDLE_ENV, bg.STARVED_ENV, bg.IDLE_GRACE_ENV, bg.FREEZE_ENV, bg.YIELD_ENV):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "0.3")
    yield
    torch._dynamo.reset()


def _wait_for(pred, timeout = 30.0):
    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.005)


class _LongBlock(torch.nn.Module):
    """Many small ops make its dynamo trace take about a second, like a U-Net block."""

    def __init__(self, ops: int) -> None:
        super().__init__()
        self.ops = ops
        self.lin = torch.nn.Linear(8, 8)
        self.traced = 0

    def forward(self, x):
        for i in range(self.ops):
            x = torch.tanh(self.lin(x) * (1.0 + i * 1e-4)) + x * 0.5
        return x


class _Net(torch.nn.Module):
    def __init__(
        self,
        n: int = 3,
        ops: int = 400,
        fullgraph: bool = True,
    ) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(_LongBlock(ops) for _ in range(n))
        for blk in self.blocks:
            blk.compile(backend = "eager", fullgraph = fullgraph, dynamic = False)
        ds.guard_compiled_blocks(self, LOG)
        self._unsloth_bg_yield = True

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


def _compiled_frames() -> int:
    from torch._dynamo.utils import counters
    return int(counters["stats"]["unique_graphs"])


def _armed(net):
    job = bg.arm(net, logger = LOG)
    assert job is not None and job.idle
    with torch.no_grad(), bg.force_eager():
        net(torch.randn(2, 8))
    assert len(job.samples) == 1
    return job


def _render(net):
    with torch.no_grad(), bg.force_eager():
        return net(torch.randn(2, 8))


def _in_dynamo(job) -> bool:
    frame = sys._current_frames().get(job._thread.ident)
    while frame is not None:
        if (frame.f_globals.get("__name__") or "").startswith("torch._dynamo."):
            return True
        frame = frame.f_back
    return False


def test_switches(monkeypatch):
    assert bg.idle_only_enabled() is True
    assert bg.idle_grace_seconds() == pytest.approx(0.3)
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "junk")
    assert bg.idle_grace_seconds() == pytest.approx(1.0)
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "1e9")
    assert bg.idle_grace_seconds() == pytest.approx(60.0)
    monkeypatch.setenv(bg.IDLE_ENV, "0")
    assert bg.idle_only_enabled() is False
    assert bg.freeze_enabled() is False
    monkeypatch.delenv(bg.IDLE_ENV)
    monkeypatch.setenv(bg.FREEZE_ENV, "0")
    assert bg.freeze_enabled() is False
    assert bg.BackgroundCompile(torch.nn.Linear(2, 2)).idle is True


@needs_monitoring
def test_a_render_freezes_the_compile_mid_trace_without_waiting():
    net = _Net(n = 3, ops = 500)
    job = _armed(net)
    assert job.kick()
    _wait_for(lambda: _in_dynamo(job))
    time.sleep(0.05)
    graphs = _compiled_frames()
    waited, paused = job.pause(budget_s = 5.0, freeze = True)
    assert paused
    # The bound only absorbs a CPU-starved runner; a starved thread looks quiet, so freeze stops it.
    assert waited < 2.0, waited
    _wait_for(lambda: job._frozen, timeout = 5.0)
    assert job.freezes == 1
    assert _in_dynamo(job)
    assert sys.monitoring.get_events(bg._FREEZE_TOOL[0]) == 0
    t0 = time.perf_counter()
    _render(net)
    eager_s = time.perf_counter() - t0
    time.sleep(0.5)
    assert _compiled_frames() == graphs and job.compiling()
    job.resume()
    _wait_for(lambda: job.state == "done")
    assert job.error is None
    assert _compiled_frames() >= graphs + 1
    assert eager_s < 5.0
    x = torch.randn(2, 8)
    with torch.no_grad():
        compiled = net(x)
        with bg.force_eager():
            eager = net(x)
    torch.testing.assert_close(compiled, eager)


@needs_monitoring
def test_resume_waits_for_the_idle_grace(monkeypatch):
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "0.8")
    net = _Net(n = 2, ops = 500)
    job = _armed(net)
    job.kick()
    _wait_for(lambda: _in_dynamo(job))
    _, paused = job.pause(freeze = True)
    assert paused
    _wait_for(lambda: job._frozen, timeout = 2.0)
    job.resume()
    t0 = time.perf_counter()
    time.sleep(0.4)
    assert job._frozen
    _, paused = job.pause(freeze = True)
    assert paused and time.perf_counter() - t0 < 0.6
    job.resume()
    _wait_for(lambda: job.state == "done")


def test_back_to_back_renders_never_wait_and_owe_nothing():
    net = _FakeBlocks(n = 5, compile_s = 0.3)
    job = bg.arm(net, logger = LOG)
    with torch.no_grad(), bg.force_eager():
        net(torch.randn(2, 4))
    job.kick()
    time.sleep(0.4)
    waits = []
    for _ in range(12):
        waited, paused = job.pause(freeze = False)
        assert paused
        waits.append(waited)
        time.sleep(0.05)
        job.resume()
        time.sleep(0.02)
    # Without freeze, the first pause waits out the block graph in flight.
    assert waits[0] < 0.4 and max(waits[1:]) < 0.05, waits
    done_during_renders = len(net.compiled_blocks)
    assert done_during_renders <= 2
    _wait_for(lambda: job.state == "done")
    assert len(net.compiled_blocks) == 5


def test_without_freeze_the_compile_parks_at_the_next_block_boundary():
    net = _FakeBlocks(n = 6, compile_s = 0.2)
    job = bg.arm(net, logger = LOG)
    with torch.no_grad(), bg.force_eager():
        net(torch.randn(2, 4))
    job.kick()
    _wait_for(lambda: len(net.compiled_blocks) >= 1)
    waited, paused = job.pause(freeze = False)
    # Unfrozen pause returns once parked; no offloaded block runs beside the render.
    assert paused and job._parked and waited < 1.0
    held = len(net.compiled_blocks)
    time.sleep(0.5)
    assert len(net.compiled_blocks) == held and not job._frozen
    job.resume()
    _wait_for(lambda: job.state == "done")


def test_close_ends_an_idle_parked_compile():
    net = _FakeBlocks(n = 6, compile_s = 0.15)
    job = bg.arm(net, logger = LOG)
    with torch.no_grad(), bg.force_eager():
        net(torch.randn(2, 4))
    job.kick()
    job.pause(freeze = False)
    _wait_for(lambda: job._parked, timeout = 2.0)
    thread = job._thread
    job.close(timeout = 5.0)
    assert not thread.is_alive()
    assert job.state == "failed" and "closed" in (job.error or "")


@needs_monitoring
def test_close_ends_a_frozen_compile():
    net = _Net(n = 3, ops = 500)
    job = _armed(net)
    job.kick()
    _wait_for(lambda: _in_dynamo(job))
    job.pause(freeze = True)
    _wait_for(lambda: job._frozen, timeout = 2.0)
    thread = job._thread
    job.close(timeout = 30.0)
    assert not thread.is_alive()
    assert job.state == "failed"


@needs_monitoring
def test_a_compile_elsewhere_thaws_a_frozen_compile_instead_of_deadlocking():
    """The frozen trace holds dynamo's compile_lock; a render compiling must not wait forever."""
    net = _Net(n = 2, ops = 500)
    job = _armed(net)
    job.kick()
    _wait_for(lambda: _in_dynamo(job))
    job.pause(freeze = True)
    _wait_for(lambda: job._frozen, timeout = 2.0)

    other = torch.compile(lambda t: t * 2 + 1, backend = "eager")
    out: list = []
    worker = threading.Thread(target = lambda: out.append(other(torch.ones(3))), daemon = True)
    worker.start()
    worker.join(30.0)
    assert not worker.is_alive(), "deadlock: the render's compile waited on the frozen trace"
    torch.testing.assert_close(out[0], torch.full((3,), 3.0))
    # At least one thaw: a refreeze before the waiter's next 50 ms poll is thawed again.
    assert job.thaws >= 1
    # It runs only to the end of the lock-holding frame, then freezes again.
    _wait_for(lambda: job._frozen, timeout = 30.0)
    assert job.freezes >= 2
    job.resume()
    _wait_for(lambda: job.state == "done")
    assert job.error is None


def test_freeze_safe_refuses_a_lock_taking_frame():
    def inner():
        return sys._getframe()

    # no compile-thread entry below: never safe
    assert bg._freeze_safe(inner()) is False

    code = bg.BackgroundCompile._run.__code__
    assert code.co_name == "_run"

    class _F:
        def __init__(
            self,
            name,
            back,
            code = None,
        ):
            self.f_globals = {"__name__": name}
            self.f_back = back
            self.f_code = code if code is not None else inner.__code__

    run = _F(bg.__name__, None, code)
    unet = _F("diffusers.models.unets.unet_2d_condition", run)
    trace = _F("torch._dynamo.symbolic_convert", _F("torch._dynamo.convert_frame", unet))
    assert bg._freeze_safe(trace) is True
    assert bg._freeze_safe(unet) is False  # outside the compile: Studio / diffusers eager code
    assert bg._freeze_safe(_F("logging", trace)) is False
    assert bg._freeze_safe(_F("logging.handlers", trace)) is False
    assert bg._freeze_safe(_F("torch._inductor.compile_worker.subproc_pool", trace)) is False
    # Handing kernels to the pool holds no lock, so it must not be refused.
    assert bg._freeze_safe(_F("torch._inductor.async_compile", trace)) is True
    assert bg._freeze_safe(_F("core.inference.diffusion_compile_config", trace)) is False


_HELD_LOCK = threading.Lock()


def _studio_like(record):
    record.append(sys._getframe().f_lineno)
    with _HELD_LOCK:
        record.append(sys._getframe().f_lineno)
    record.append(sys._getframe().f_lineno)


def test_a_studio_frame_is_refused_only_inside_its_lock_block():
    """Only a Studio frame inside a lock block is refused, not every Studio frame."""
    lines: list = []
    _studio_like(lines)
    before, held, after = lines
    code = _studio_like.__code__

    class _F:
        def __init__(self, line):
            self.f_globals = {"__name__": "core.inference.some_module"}
            self.f_code = code
            self.f_lineno = line
            self.f_back = None

    assert bg._frame_refusal(_F(before)) is None
    assert bg._frame_refusal(_F(after)) is None
    assert bg._frame_refusal(_F(held)) == "core.inference.some_module:_studio_like"
    from core.inference import diffusion_cuda_graph as cg

    assert bg._lock_spans(cg.GraphedForward._eager.__code__) == ()
    assert bg._lock_spans(cg.run_if_capture_idle.__code__) is True


def test_freeze_refusal_memo_matches_a_fresh_walk():
    def leaf(memo):
        return bg._freeze_refusal(sys._getframe(), memo), bg._freeze_refusal(sys._getframe())

    memo: dict = {}
    first = leaf(memo)
    again = leaf(memo)
    assert first[0] == first[1] == again[0] == again[1] == "not the compile thread"
    assert memo


def test_compile_lock_proxy_is_the_same_lock():
    from torch._dynamo import convert_frame

    lock = convert_frame.compile_lock
    if not getattr(lock, "_unsloth_bg_proxy", False):
        assert bg._install_compile_lock_proxy()
    proxy = convert_frame.compile_lock
    assert proxy._unsloth_bg_proxy and bg._install_compile_lock_proxy()
    with proxy:
        with proxy:  # reentrant, like the RLock it wraps
            assert proxy._is_owned()
    got = []
    with proxy:
        t = threading.Thread(target = lambda: got.append(proxy.acquire(False)))
        t.start()
        t.join()
    assert got == [False]


class _FakeBg:
    def __init__(self) -> None:
        self.idle = True
        self.calls: list = []
        self._freeze_ok = False
        self._frozen = False
        self._parked = False

    def compiling(self):
        return True

    def starved(self, warm = False):
        return False

    def yields(self):
        return True

    def pause(
        self,
        cancel = None,
        budget_s = 0.0,
        freeze = False,
    ):
        self.calls.append(("pause", budget_s, freeze))
        return 0.0, True

    def wait(self, cancel = None):
        self.calls.append(("wait",))
        return 9.0


@pytest.mark.parametrize("policy, freeze", [("none", True), ("group", False)])
def test_render_stops_an_idle_compile_without_a_slice(policy, freeze):
    from core.inference import diffusion as d

    fake = _FakeBg()
    pipe = SimpleNamespace(_unsloth_loras = (), _unsloth_eager_render_s = 9.9)
    state = SimpleNamespace(pipe = pipe, speed_optims = (), offload_policy = policy)
    assert d.OFFLOAD_NONE == "none"
    assert d._wait_or_pause_bg_compile(fake, state, None, threading.Event()) is fake
    assert fake.calls == [("pause", 0.0, freeze)]


def test_model_offloaded_render_waits_for_an_idle_compile():
    from core.inference import diffusion as d

    fake = _FakeBg()
    pipe = SimpleNamespace(_unsloth_loras = (), _unsloth_eager_render_s = 9.9)
    state = SimpleNamespace(pipe = pipe, speed_optims = (), offload_policy = d.OFFLOAD_MODEL)
    # Parking would let offload hooks move the half-traced compile's weights to the host.
    assert d._wait_or_pause_bg_compile(fake, state, None, threading.Event()) is None
    assert fake.calls == [("wait",)]


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("lora_beside", [False, True])
@pytest.mark.parametrize("policy", ["none", "group", "model", "sequential"])
@pytest.mark.parametrize("yields", [False, True])
def test_only_a_lora_that_runs_uncompiled_ends_the_compile(yields, policy, lora_beside, stopped):
    from core.inference import diffusion as d

    assert (d.OFFLOAD_NONE, d.OFFLOAD_GROUP, d.OFFLOAD_MODEL) == ("none", "group", "model")
    fake = _FakeBg()
    fake.stopped = stopped
    fake.yields = lambda: yields
    fake.stop = lambda cancel = None: fake.calls.append(("stop",)) or 0.1
    pipe = SimpleNamespace(_unsloth_loras = (), _unsloth_eager_render_s = 9.9)
    state = SimpleNamespace(pipe = pipe, speed_optims = (), offload_policy = policy)
    loras = [("a/lora", 1.0)]
    assert d._wait_or_pause_bg_compile(fake, state, loras, threading.Event(), lora_beside) is None
    ends = stopped or (lora_beside and policy != "sequential")
    assert fake.calls == [("stop",) if ends else ("wait",)]


@needs_monitoring
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("unet", [False, True])
@pytest.mark.parametrize("by", ["lora", "unload"])
def test_a_long_block_is_left_in_the_middle_and_nothing_stays_behind(by, unet, frozen):
    from core.inference import diffusion as d

    net = _Net(n = 2, ops = 1500).eval()
    net._unsloth_bg_yield = unet  # only a U-Net parks between its blocks
    job = _armed(net)
    assert job.kick()
    _wait_for(lambda: _in_dynamo(job))
    time.sleep(0.2)
    if frozen:
        job.pause(freeze = True)
        _wait_for(lambda: job._frozen, timeout = 5.0)
    graphs = _compiled_frames()
    state = SimpleNamespace(
        pipe = SimpleNamespace(_unsloth_loras = ()), speed_optims = (), offload_policy = "none"
    )
    t0 = time.perf_counter()
    if by == "lora":
        d._wait_or_pause_bg_compile(job, state, [("a/lora", 1.0)], threading.Event(), True)
    else:
        job.close()
    waited = time.perf_counter() - t0
    assert waited < 3.0 and not job.compiling() and job.state == "failed", waited
    assert _compiled_frames() == graphs
    assert bg._STOP_TARGET[0] is None
    tool = bg._FREEZE_TOOL[0]
    assert not any(sys.monitoring.get_local_events(tool, code) for code in bg._stop_codes())
    if frozen:
        job.resume()
    job.close()
    with torch.no_grad(), bg.force_eager():
        x = torch.ones(2, 8)
        want = net(x)
    again = _armed(net)
    again.idle = False
    again.kick()
    again.wait()
    assert again.state == "done", again.error
    with torch.no_grad():
        assert torch.equal(net(x), want)
    assert _compiled_frames() > graphs


class _StopJob(bg.BackgroundCompile):
    """Its thread calls one stop point until the stop fires, then runs ``unwind``."""

    def __init__(self, unwind = lambda step: None) -> None:
        super().__init__(torch.nn.Linear(2, 2))
        self.unwind = unwind
        self.state = "compiling"
        self._thread = threading.Thread(target = self._steps, daemon = True)
        self._thread.start()
        _wait_for(lambda: self._tid is not None)

    @staticmethod
    def _step() -> None:
        from torch._dynamo.symbolic_convert import InstructionTranslatorBase
        try:
            InstructionTranslatorBase.step(None)
        except Exception:  # noqa: BLE001 - no translator: only the call's start matters
            pass

    def _steps(self) -> None:
        self._tid = threading.get_ident()
        try:
            while True:
                self._step()
        except bg._Closed:
            self.unwind(self._step)
        self.state = "failed"


@needs_monitoring
def test_a_stop_that_fires_while_its_events_go_on_leaves_none_on(monkeypatch):
    import torch._inductor.graph  # noqa: F401 - more than one stop point to turn on

    tool = bg._freeze_tool()
    turn = bg._set_stop_events

    def slow(on):
        if not on:
            return turn(on)
        codes = sorted(bg._STOP_CODES[0], key = lambda code: code.co_name != "step")
        assert len(codes) > 1
        for code in codes:  # the call the job is in comes first
            sys.monitoring.set_local_events(tool, code, sys.monitoring.events.PY_START)
            time.sleep(0.05)

    monkeypatch.setattr(bg, "_set_stop_events", slow)
    job = _StopJob()
    job.stop()
    assert not job.compiling() and bg._STOP_TARGET[0] is None
    assert not any(sys.monitoring.get_local_events(tool, code) for code in bg._stop_codes())


@needs_monitoring
def test_a_second_stop_does_not_end_the_clean_up_of_the_first():
    unwinding, again, cleaned = threading.Event(), threading.Event(), []

    def unwind(step):
        unwinding.set()
        again.wait(10)
        step()
        cleaned.append(True)

    job = _StopJob(unwind)
    job.stop(SimpleNamespace(is_set = unwinding.is_set))  # a cancelled picture leaves the wait
    job._end_early()
    again.set()
    job._thread.join(10)
    assert cleaned == [True] and bg._STOP_TARGET[0] is None


@needs_monitoring
@pytest.mark.parametrize("with_kwargs", [False, True])
def test_an_ended_compile_runs_the_hooks_that_undo_a_pre_hook(with_kwargs):
    from core.inference.diffusion_offload_prefetch import forward_raised

    net = _Net(n = 2, ops = 1500).eval()
    entered, raised = [], []

    def undo(*args):
        entered.pop()
        raised.append(forward_raised(args[-1]))

    net.register_forward_pre_hook(lambda _m, _a: entered.append(1))
    net.register_forward_hook(undo, always_call = True, with_kwargs = with_kwargs)
    job = _armed(net)
    raised.clear()
    assert job.kick()
    _wait_for(lambda: entered and _in_dynamo(job))
    job.stop()
    assert job.state == "failed" and not entered and raised == [True]
    job.close()


@needs_monitoring
@pytest.mark.parametrize("by", ["lora", "unload"])
@pytest.mark.parametrize("prefetched", [False, True])
def test_a_streamed_block_leaves_the_card_with_the_ended_compile(monkeypatch, by, prefetched):
    group_offloading = pytest.importorskip("diffusers.hooks.group_offloading")
    from core.inference import diffusion as d
    from core.inference import diffusion_offload_prefetch as prefetch

    on_card: set = set()
    monkeypatch.setattr(
        group_offloading.ModuleGroup,
        "onload_",
        torch.compiler.disable(lambda g: on_card.add(id(g))),
    )
    monkeypatch.setattr(
        group_offloading.ModuleGroup,
        "offload_",
        torch.compiler.disable(lambda g: on_card.discard(id(g))),
    )
    net = _Net(n = 2, ops = 1500, fullgraph = False).eval()  # the hooks break the graph
    cpu = torch.device("cpu")
    config = dict(offload_type = "block_level", num_blocks_per_group = 1)
    group_offloading.apply_group_offloading(net, cpu, cpu, **config)
    ended = []
    if prefetched:  # its groups go through end(), which knows what else it has copied ahead
        from core.inference.diffusion_memory import _offload_groups

        def end(aborted = False):
            ended.append(aborted)
            on_card.clear()

        pf = SimpleNamespace(end = end)
        setattr(net, prefetch.PREFETCHER_ATTR, pf)
        for group in _offload_groups(net):
            group._unsloth_prefetcher = pf
    job = _armed(net)
    assert job.kick()
    _wait_for(lambda: _in_dynamo(job) and on_card)
    state = SimpleNamespace(
        pipe = SimpleNamespace(_unsloth_loras = ()), speed_optims = (), offload_policy = "group"
    )
    if by == "lora":
        d._wait_or_pause_bg_compile(job, state, [("a/lora", 1.0)], threading.Event(), True)
    else:
        job.close()
    assert not job.compiling() and job.state == "failed"
    assert not on_card and ended == ([True] if prefetched else [])
    job.close()


@pytest.mark.parametrize("unet", [True, False])
@pytest.mark.parametrize("idle", [True, False])
@pytest.mark.parametrize("held", [False, True])
def test_a_stop_takes_one_block_and_the_next_compile_ends_the_rest(monkeypatch, held, idle, unet):
    net, job, _state = _fake_job(monkeypatch, None, n = 6, compile_s = 0.4)
    net._unsloth_bg_yield = unet
    job.idle = idle
    if held:
        job.pause()
    else:
        job.finish(cancel = SimpleNamespace(is_set = lambda: bool(net.compiled_blocks)))
    waited = job.stop()
    assert waited < 1.2 and not job.compiling() and job.state == "failed" and job.stopped
    done = set(net.compiled_blocks)
    assert len(done) < 4
    if held:
        job.resume()
    job.close()
    again = bg.arm(net, logger = LOG)
    again.idle = False
    with torch.no_grad(), bg.force_eager():
        net(torch.randn(2, 4))
    assert net.compiled_blocks == done
    again.kick()
    again.wait()
    assert again.state == "done" and len(net.compiled_blocks) == 6


def test_lora_render_still_waits_for_an_idle_compile():
    from core.inference import diffusion as d

    fake = _FakeBg()
    pipe = SimpleNamespace(_unsloth_loras = (), _unsloth_eager_render_s = 9.9)
    state = SimpleNamespace(pipe = pipe, speed_optims = (), offload_policy = "none")
    assert d._wait_or_pause_bg_compile(fake, state, [("a/lora", 1.0)], threading.Event()) is None
    assert fake.calls == [("wait",)]


class _FakeBlocks(torch.nn.Module):
    def __init__(self, n: int, compile_s: float) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(n))
        self.compiled_blocks: set = set()
        for i, blk in enumerate(self.blocks):
            blk._compiled_call_impl = self._fake(i, blk, compile_s)
        ds.guard_compiled_blocks(self, LOG)
        self._unsloth_bg_yield = True

    def _fake(self, index, blk, compile_s):
        def compiled(*args, **kwargs):
            if index not in self.compiled_blocks:
                time.sleep(compile_s)
                self.compiled_blocks.add(index)
            return blk.forward(*args, **kwargs)

        return compiled

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


def _session(
    job,
    state,
    renders,
    render_s = 0.05,
):
    from core.inference import diffusion as d

    out = []
    for _ in range(renders):
        t0 = time.perf_counter()
        paused = d._wait_or_pause_bg_compile(job, state, None, threading.Event())
        out.append((time.perf_counter() - t0, job.pending()))
        time.sleep(render_s)
        if paused is not None:
            paused.resume()
        time.sleep(0.01)
    return out


def _fake_job(
    monkeypatch,
    starved_s,
    n = 4,
    compile_s = 0.05,
):
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "5")
    if starved_s is not None:
        monkeypatch.setenv(bg.STARVED_ENV, starved_s)
    net = _FakeBlocks(n = n, compile_s = compile_s)
    job = bg.arm(net, logger = LOG)
    with torch.no_grad(), bg.force_eager():
        net(torch.randn(2, 4))
    job.kick()
    pipe = SimpleNamespace(_unsloth_loras = ())
    return (
        net,
        job,
        SimpleNamespace(pipe = pipe, speed_optims = (), offload_policy = "none", compile_cache_ctx = None),
    )


def test_back_to_back_renders_get_the_compiled_denoiser(monkeypatch):
    net, job, state = _fake_job(monkeypatch, "0.3")
    got = _session(job, state, 12)
    eager = [e for _, e in got]
    assert eager[0] is True and eager[-1] is False
    first = eager.index(False)
    assert 1 <= first <= 7, eager
    assert not any(eager[first:]) and job.state == "done" and len(net.compiled_blocks) == 4
    assert got[first][0] < 3.0
    assert max(w for i, (w, _) in enumerate(got) if i != first) < 4.0, got


def test_a_starved_compile_never_waits_when_switched_off(monkeypatch):
    net, job, state = _fake_job(monkeypatch, "0")
    got = _session(job, state, 10)
    assert all(e for _, e in got) and max(w for w, _ in got) < 4.0
    job.close(timeout = 5.0)


def test_a_cancelled_render_leaves_the_starved_compile_running(monkeypatch):
    from core.inference import diffusion as d

    net, job, state = _fake_job(monkeypatch, "0.04", n = 6, compile_s = 0.5)
    _session(job, state, 1)
    assert job.pending() and job.starved()
    cancel = threading.Event()
    cancel.set()
    assert d._wait_or_pause_bg_compile(job, state, None, cancel) is None
    assert job.pending()
    _wait_for(lambda: job.state == "done")


def test_starved_limits(monkeypatch):
    whole = bg.BackgroundCompile(torch.nn.Linear(2, 2))
    blocks = bg.BackgroundCompile(_FakeBlocks(n = 1, compile_s = 0.0))
    assert not whole.yields() and blocks.yields()
    whole.held_s = blocks.held_s = 30.0
    assert whole.starved(warm = True) and not whole.starved() and not blocks.starved(warm = True)
    whole.held_s = blocks.held_s = 100.0
    assert whole.starved() and not blocks.starved()
    blocks.held_s = 1000.0
    assert blocks.starved()
    blocks.held_s = 100.0
    monkeypatch.setenv(bg.STARVED_ENV, "junk")
    assert whole.starved() and not blocks.starved()
    monkeypatch.setenv(bg.STARVED_ENV, "0")
    assert not whole.starved()
    monkeypatch.setenv(bg.STARVED_ENV, "90")
    assert whole.starved() and blocks.starved()
    monkeypatch.setenv(bg.IDLE_ENV, "0")
    assert not bg.BackgroundCompile(torch.nn.Linear(2, 2)).starved()


def _count_finishes(monkeypatch, job):
    calls, finish = [], job.finish
    monkeypatch.setattr(job, "finish", lambda cancel = None: calls.append(1) or finish(cancel))
    return calls


def test_pauses_between_images_never_cost_one_a_wait(monkeypatch):
    from core.inference import diffusion as d

    net, job, state = _fake_job(monkeypatch, "0.5", n = 10, compile_s = 0.3)
    job._idle_grace_s = 0.1
    waits = _count_finishes(monkeypatch, job)
    t_end = time.time() + 60
    while job.pending() and time.time() < t_end:
        paused = d._wait_or_pause_bg_compile(job, state, None, threading.Event())
        time.sleep(0.3)
        if paused is not None:
            paused.resume()
        time.sleep(0.5)
    assert job.state == "done" and not waits


def test_held_seconds_count_each_stopped_second_once(monkeypatch):
    net, job, state = _fake_job(monkeypatch, None)
    _wait_for(lambda: job._parked)
    time.sleep(0.2)
    assert job.held_s == 0.0
    t0 = time.perf_counter()
    job.pause()
    job.pause()
    time.sleep(0.2)
    job.resume()
    assert job.held_s == 0.0
    time.sleep(0.2)
    job.resume()
    assert 0.4 <= job.held_s <= time.perf_counter() - t0
    job.close(timeout = 5.0)


def test_a_render_that_never_stopped_the_compile_did_not_hold_it_up(monkeypatch):
    net, job, state = _fake_job(monkeypatch, None, n = 1, compile_s = 1.5)
    with job._cv:
        job._release_at = 0.0
        job._cv.notify_all()
    _wait_for(lambda: not job._parked)
    job._lock_proxy = True
    assert job.pause(freeze = True)[1]
    time.sleep(0.3)
    assert not job._parked
    job.resume()
    assert job.held_s == 0.0
    job.close(timeout = 10.0)


def test_a_render_under_a_held_pause_or_stance_does_not_wait_for_the_compile(monkeypatch):
    from core.inference import diffusion_batch_race as race

    net, job, state = _fake_job(monkeypatch, "0.04")
    _session(job, state, 1)
    assert job.starved()
    job.pause()
    assert not job.starved()
    job.resume()
    with race.dynamo_stance(True):
        assert not job.starved()
    assert job.starved()
    job.close(timeout = 5.0)


@pytest.mark.parametrize("ends", ["failed", "closed", "done"])
def test_the_wait_happens_once_however_the_compile_ends(monkeypatch, ends):
    from core.inference import diffusion as d

    net, job, state = _fake_job(monkeypatch, "0.04", n = 2, compile_s = 0.3)
    if ends == "failed":

        def boom(*args, **kwargs):
            raise RuntimeError("no compiler")

        net.blocks[1].forward = boom
    waits = _count_finishes(monkeypatch, job)
    _session(job, state, 1)
    got: list = []
    threads = [
        threading.Thread(
            target = lambda: got.append(
                d._wait_or_pause_bg_compile(job, state, None, threading.Event())
            ),
            daemon = True,
        )
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    _wait_for(lambda: len(waits) == 2)
    if ends == "closed":
        job.close(timeout = 10.0)
    for t in threads:
        t.join(20.0)
    assert got == [None, None]
    assert job.state == ("done" if ends == "done" else "failed")
    assert _session(job, state, 3) and len(waits) == 2


def test_a_cancelled_wait_leaves_the_rest_to_the_next_render(monkeypatch):
    from core.inference import diffusion as d

    net, job, state = _fake_job(monkeypatch, "0.04", n = 6, compile_s = 0.3)
    waits = _count_finishes(monkeypatch, job)
    _session(job, state, 1)
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    t0 = time.perf_counter()
    d._wait_or_pause_bg_compile(job, state, None, cancel)
    assert job.pending() and time.perf_counter() - t0 < 1.5
    d._wait_or_pause_bg_compile(job, state, None, threading.Event())
    assert job.state == "done" and len(waits) == 2
