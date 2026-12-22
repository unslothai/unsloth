# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import sys
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_bg_compile as bg  # noqa: E402

LOG = logging.getLogger("test_bg_compile_whole_module")

needs_monitoring = pytest.mark.skipif(
    not hasattr(sys, "monitoring"), reason = "mid-trace freeze needs sys.monitoring (3.12+)"
)


@pytest.fixture(autouse = True)
def _idle_env(monkeypatch):
    for env in (
        bg.IDLE_ENV,
        bg.STARVED_ENV,
        bg.BESIDE_ENV,
        bg.IDLE_GRACE_ENV,
        bg.FREEZE_ENV,
        bg.YIELD_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "0.3")
    yield
    torch._dynamo.reset()


def _wait_for(pred, timeout = 60.0):
    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.005)


class _WholeNet(torch.nn.Module):
    def __init__(self, ops: int = 1500) -> None:
        super().__init__()
        self.ops = ops
        self.lin = torch.nn.Linear(8, 8)

    def forward(self, x):
        for i in range(self.ops):
            x = torch.tanh(self.lin(x) * (1.0 + i * 1e-4)) + x * 0.5
        return x


def _net(ops: int = 1500) -> _WholeNet:
    torch.manual_seed(0)
    net = _WholeNet(ops)
    net.compile(backend = "eager", fullgraph = True, dynamic = False)
    return net


def _armed(net):
    job = bg.arm(net, logger = LOG)
    assert job is not None and job.idle and not job.yields()
    with torch.no_grad(), bg.force_eager():
        net(torch.randn(2, 8))
    assert len(job.samples) == 1
    return job


def _in_dynamo(job) -> bool:
    frame = sys._current_frames().get(job._thread.ident)
    while frame is not None:
        if (frame.f_globals.get("__name__") or "").startswith("torch._dynamo."):
            return True
        frame = frame.f_back
    return False


class _WholeModuleBg:
    def __init__(self) -> None:
        self.idle = True
        self.calls: list = []
        self._freeze_ok = True
        self._frozen = True
        self._parked = True
        self.beside = False

    def compiling(self):
        return True

    def starved(
        self,
        warm = False,
        beside = False,
    ):
        return False

    def yields(self):
        return False

    def stoppable(self):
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
        return 21.0


def test_a_render_does_not_wait_for_a_whole_module_compile():
    from core.inference import diffusion as d

    fake = _WholeModuleBg()
    state = SimpleNamespace(
        pipe = SimpleNamespace(_unsloth_loras = ()), speed_optims = (), offload_policy = "none"
    )
    assert d._wait_or_pause_bg_compile(fake, state, None, threading.Event()) is fake
    assert fake.calls == [("pause", 0.0, True)]


@pytest.mark.parametrize("policy", ["group", "model"])
def test_an_offloaded_whole_module_compile_still_waits(policy):
    from core.inference import diffusion as d

    fake = _WholeModuleBg()
    state = SimpleNamespace(
        pipe = SimpleNamespace(_unsloth_loras = ()), speed_optims = (), offload_policy = policy
    )
    assert d._wait_or_pause_bg_compile(fake, state, None, threading.Event()) is None
    assert fake.calls == [("wait",)]


@needs_monitoring
def test_a_render_freezes_a_whole_module_compile_and_runs_eager_bit_identical():
    net = _net(ops = 5000)
    x = torch.randn(2, 8)
    with torch.no_grad(), bg.force_eager():
        ref = net(x)
    job = _armed(net)
    assert job.stoppable()
    assert job.kick()
    _wait_for(lambda: job._thread.ident is not None and _in_dynamo(job))
    waited, paused = job.pause(budget_s = 0.0, freeze = True)
    assert paused
    assert waited < 2.0, waited
    _wait_for(lambda: job._frozen, timeout = 5.0)
    with torch.no_grad(), bg.force_eager():
        during = net(x)
    assert torch.equal(during, ref)
    time.sleep(0.3)
    assert job.compiling() and job.state == "compiling"
    job.resume()
    _wait_for(lambda: job.state == "done")
    assert job.error is None and job.freezes >= 1
    with torch.no_grad():
        torch.testing.assert_close(net(x), ref)


def test_the_compiled_forward_never_goes_live_while_a_render_holds_a_pause():
    net = _net(ops = 300)
    job = _armed(net)
    assert job.kick()
    _wait_for(lambda: job._thread.ident is not None)
    waited, paused = job.pause(budget_s = 0.0, freeze = False)
    assert paused
    _wait_for(lambda: job._parked, timeout = 60.0)
    time.sleep(0.5)
    assert job.state == "compiling"
    t_release = time.perf_counter()
    job.resume()
    _wait_for(lambda: job.state == "done")
    assert time.perf_counter() - t_release >= 0.25
    assert job.error is None


def test_a_compile_kicked_under_another_renders_stance_still_compiles():
    """A render's process-wide stance (another backend's eager batch) held when the compile starts would run every
    recorded call eager: the job must not report done with nothing compiled."""
    if not callable(getattr(torch.compiler, "set_stance", None)):
        pytest.skip("torch has no compiler.set_stance")
    from core.inference import diffusion_batch_race

    graphs: list = []

    def counting(gm, _inputs):
        graphs.append(gm)
        return gm.forward

    class _Img(torch.nn.Module):
        def forward(self, x):
            return x * 4

    torch._dynamo.reset()
    img = _Img()
    img.compile(backend = counting)
    job = bg.BackgroundCompile(img)
    held: list = []
    x = torch.ones(2)
    job.samples.append((bg._flatten_sample(((x,), {}), held), held, True, False, None))
    stance = diffusion_batch_race.process_stance("force_eager")
    stance.__enter__()
    released = False
    try:
        assert job.kick()
        time.sleep(0.3)
        assert job.state == "compiling"
        stance.__exit__(None, None, None)
        released = True
        job.wait()
    finally:
        if not released:
            stance.__exit__(None, None, None)
    assert job.state == "done", job.error
    assert len(graphs) == 1
    with torch.inference_mode():
        img(x)
    assert len(graphs) == 1


def test_a_stance_taken_right_after_the_wait_does_not_count_as_compiled():
    """A stance held at the first mark and dropped mid-call ran the call eager: retry, not done."""
    if not callable(getattr(torch.compiler, "set_stance", None)):
        pytest.skip("torch has no compiler.set_stance")
    from core.inference import diffusion_batch_race

    graphs: list = []

    def counting(gm, _inputs):
        graphs.append(gm)
        return gm.forward

    class _Img(torch.nn.Module):
        def forward(self, x):
            return x * 5

    torch._dynamo.reset()
    img = _Img()
    stances: list = []

    @torch._dynamo.disable
    def _drop_stance(_mod, _args):
        while stances:
            stances.pop().__exit__(None, None, None)

    img.register_forward_pre_hook(_drop_stance)
    img.compile(backend = counting)
    job = bg.BackgroundCompile(img)
    wait_out = job._wait_out_stance
    taken: list = []

    def _wait_then_render_takes_stance():
        wait_out()
        if not taken:
            taken.append(1)
            stance = diffusion_batch_race.process_stance("force_eager")
            stance.__enter__()
            stances.append(stance)

    job._wait_out_stance = _wait_then_render_takes_stance
    held: list = []
    x = torch.ones(2)
    job.samples.append((bg._flatten_sample(((x,), {}), held), held, True, False, None))
    try:
        assert job.kick()
        job.wait()
    finally:
        while stances:
            stances.pop().__exit__(None, None, None)
    assert taken == [1]
    assert job.state == "done", job.error
    assert len(graphs) >= 1, "the job reported done after running every sample eager"


def _starved_session(monkeypatch, fits):
    """Back-to-back renders of a resident whole-module denoiser: (waits, ran beside, job)."""
    from core.inference import diffusion as d

    monkeypatch.setenv(bg.STARVED_ENV, "0.2")
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "30")
    monkeypatch.setattr(bg, "beside_fits", lambda device: fits)
    net = _net()
    job = bg.arm(net, logger = LOG)
    x = torch.randn(2, 8)
    with torch.no_grad(), bg.force_eager():
        want = net(x)
    job.kick()
    state = SimpleNamespace(
        pipe = SimpleNamespace(_unsloth_loras = ()),
        speed_optims = (),
        offload_policy = "none",
        compile_cache_ctx = None,
    )
    waits, beside, t_end = [], 0, time.time() + 120
    while job.pending() and time.time() < t_end:
        t0 = time.perf_counter()
        paused = d._wait_or_pause_bg_compile(job, state, None, threading.Event())
        waits.append(time.perf_counter() - t0)
        beside += bool(job.beside and job.compiling())
        with torch.no_grad(), bg.force_eager():
            torch.testing.assert_close(net(x), want)
        time.sleep(0.05)
        if paused is not None:
            paused.resume()
    assert job.state == "done" and job.error is None
    with torch.no_grad():
        torch.testing.assert_close(net(x), want)
    return waits, beside, job


def test_a_starved_whole_module_compile_runs_beside_the_renders(monkeypatch):
    before = sys.getswitchinterval()
    waits, beside, job = _starved_session(monkeypatch, True)
    assert beside >= 1 and job.describe()["beside"] is True
    assert max(waits) < 1.0, waits  # no render sat the compile out
    _wait_for(lambda: not job._thread.is_alive())
    assert sys.getswitchinterval() == pytest.approx(before)


@pytest.mark.parametrize("why", ["no room", "switched off"])
def test_a_starved_compile_without_room_makes_one_render_wait(monkeypatch, why):
    if why == "switched off":
        monkeypatch.setenv(bg.BESIDE_ENV, "0")
    waits, beside, job = _starved_session(monkeypatch, why == "switched off")
    assert beside == 0 and job.beside is False
    assert waits[-1] == max(waits)  # the last one waited, and then ran compiled


def test_beside_fits_is_false_without_a_card():
    if torch.cuda.is_available():
        pytest.skip("needs a host without CUDA")
    assert bg.beside_fits(None) is False
