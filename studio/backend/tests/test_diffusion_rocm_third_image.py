# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Radeon load compiles between two images, not inside its third one. Drives ``DiffusionBackend.generate`` on CPU
with a real module, a real ``torch.compile`` and a card that only says it is a Radeon."""

from __future__ import annotations

import ast
import gc
import threading
import time
import types
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as dmod  # noqa: E402
from core.inference import diffusion_autoopt as autoopt  # noqa: E402
from core.inference import diffusion_bg_compile as bg  # noqa: E402
from core.inference import diffusion_rocm_compile as rc  # noqa: E402
from core.inference import diffusion_speed as ds  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

RENDER = "MainThread"
COMPILE = "unsloth-diffusion-bg-compile"
PROBE = "unsloth-rocm-compile-probe"


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(8, 8)

    def forward(self, x):
        return x + torch.tanh(self.lin(x))


class _Net(torch.nn.Module):
    _repeated_blocks = ["_Block"]

    def __init__(self) -> None:
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_Block(), _Block()])

    def forward(self, x):
        for block in self.transformer_blocks:
            x = block(x)
        return x


class _Pipe:
    def __init__(self, log: list) -> None:
        self.transformer = _Net().eval()
        self.components = {"transformer": self.transformer}
        self.log = log
        self.latents = torch.linspace(-1, 1, 32).reshape(1, 4, 8)
        self.outputs: list = []

    def __call__(
        self,
        *,
        prompt = None,
        num_inference_steps = 2,
        **kwargs,
    ):
        self.log.append(("render", threading.current_thread().name, bg.eager_forced()))
        x = self.latents.clone()  # made inside the render, as a pipeline makes its latents
        with torch.no_grad():
            for _ in range(int(num_inference_steps)):
                x = self.transformer(x)
        self.outputs.append(x.clone())
        return types.SimpleNamespace(images = [object()])


def _engine(
    monkeypatch,
    backend_name = "rocm",
    *,
    slow_compile = 0.0,
    hold_compile = None,
):
    """An engine whose loaded model defers its compile to the third image, on a card of ``backend_name``."""
    log: list = []
    for name in (bg._ENV, bg.IDLE_ENV, rc.ENV, "UNSLOTH_DIFFUSION_ROCM_BG_COMPILE"):
        monkeypatch.delenv(name, raising = False)
    target = types.SimpleNamespace(
        device = "cuda", backend = backend_name, dtype = torch.bfloat16, ordinal = 0, torch_device = "cuda:0"
    )
    rc._reset_for_tests()
    monkeypatch.setattr(rc, "_IDLE_S", 0.05, raising = False)
    monkeypatch.setattr(rc, "_slot", lambda torch, index: None)
    monkeypatch.setattr("core.inference.rocm_bf16.is_rocm_torch", lambda torch: True)

    def probe(torch, index):
        log.append(("probe", threading.current_thread().name, index))
        return True, "ok"

    monkeypatch.setattr(rc, "_probe", probe)

    def compiler(gm, inputs):
        log.append(("compile", threading.current_thread().name, None))
        time.sleep(slow_compile)
        if hold_compile is not None:
            hold_compile.wait(60)

        def run(*args):
            log.append(("compiled", threading.current_thread().name, None))
            return gm(*args)

        return run

    def speed_layer(pipe, target, **kwargs):
        # compile_eligible's question, then the regional compile
        if not ds.rocm_compile_probe_passes(target):
            return {}
        for block in pipe.transformer.transformer_blocks:
            block.compile(backend = compiler)
            inner = block._compiled_call_impl
            block._compiled_call_impl = lambda *a, _b = block, _i = inner, **k: (
                _b._call_impl(*a, **k) if bg.eager_forced() else _i(*a, **k)
            )
        return {"compiled": True}

    monkeypatch.setattr(autoopt, "install_patches", lambda *a, **k: None)
    monkeypatch.setattr(autoopt, "run_speed_layer", speed_layer)
    monkeypatch.setattr(dmod, "apply_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "_compile_cache_wanted", lambda *a, **k: False)
    monkeypatch.setattr(dmod, "_deferred_profile_headroom_short", lambda state: None)
    monkeypatch.setattr(dmod.DiffusionBackend, "_state_device_target", lambda self, state: target)
    monkeypatch.setattr(bg, "start_deferred_prewarm", lambda logger = None: False)

    engine = dmod.DiffusionBackend()
    family = detect_family("Tongyi-MAI/Z-Image-Turbo")
    engine._state = dmod._LoadState(
        _Pipe(log), family, "r", "b", "cpu", "bfloat16", False, kind = "pipeline", speed_deferred = True
    )
    return engine, log


def _render(engine) -> list:
    engine.generate(prompt = "a red fox", steps = 2, seed = 1)
    return engine._state.pipe.outputs[-1]


def _wait(check, seconds = 20.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def _threads(log, what) -> set:
    return {name for kind, name, _ in log if kind == what}


def test_the_third_image_neither_checks_nor_compiles(monkeypatch):
    engine, log = _engine(monkeypatch)
    first = _render(engine)
    assert _wait(lambda: _threads(log, "probe"))  # the user looks at the first image
    _render(engine)
    before = len(log)
    third = _render(engine)
    in_third = [row for row in log[before:] if row[1] == RENDER]
    assert in_third == [("render", RENDER, True)]  # eager: nothing was compiled or checked in it
    assert _threads(log, "probe") == {PROBE}
    bg_job = engine._state.bg_compile
    assert bg_job is not None and _wait(lambda: bg_job.state == "done")
    assert _threads(log, "compile") == {COMPILE}
    before = len(log)
    fourth = _render(engine)
    assert ("compiled", RENDER, None) in log[before:]
    assert not [row for row in log[before:] if row[0] in ("compile", "probe")]
    assert torch.equal(first, third) and torch.equal(first, fourth)


def test_a_render_that_meets_the_compile_waits_for_it(monkeypatch):
    # Back-to-back requests: the fourth image is compiled, and nothing renders beside the compile.
    engine, log = _engine(monkeypatch, slow_compile = 0.3)
    for _ in range(4):
        _render(engine)
    assert engine._state.bg_compile.state == "done"
    assert _threads(log, "compile") == {COMPILE}
    last_compile = max(i for i, row in enumerate(log) if row[0] == "compile")
    renders = [i for i, row in enumerate(log) if row[0] == "render"]
    assert renders[2] < min(i for i, row in enumerate(log) if row[0] == "compile")
    assert renders[3] > last_compile
    assert ("compiled", RENDER, None) in log[renders[3] :]


def test_the_switch_restores_the_compile_inside_the_third_image(monkeypatch):
    engine, log = _engine(monkeypatch)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ROCM_BG_COMPILE", "0")
    for _ in range(3):
        _render(engine)
        time.sleep(0.2)
    assert engine._state.bg_compile is None
    assert _threads(log, "probe") == _threads(log, "compile") == {RENDER}


def test_an_nvidia_load_keeps_its_pausable_compile_and_never_asks(monkeypatch):
    engine, log = _engine(monkeypatch, "cuda")
    for _ in range(3):
        _render(engine)
    job = engine._state.bg_compile
    assert job is not None and getattr(job, "waits", False) is False and job.idle is True
    assert _threads(log, "probe") == set()
    engine._state.bg_compile.close()


def test_an_offloaded_radeon_denoiser_still_compiles_inline(monkeypatch):
    pipe = types.SimpleNamespace(transformer = _Net())
    kwargs = dict(
        speed_optims = ("compiled",),
        default_tier = True,
        quantized = False,
        gguf = False,
        step_cache = False,
        device = "cuda",
        backend = "rocm",
    )
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ROCM_BG_COMPILE", raising = False)
    assert bg.select_module(pipe, denoiser_hooked = False, **kwargs) is pipe.transformer
    assert bg.select_module(pipe, denoiser_hooked = True, **kwargs) is None


def _ask(
    lock,
    wanted = lambda: True,
    mark = lambda: 0,
    busy = lambda: False,
) -> bool:
    return rc.probe_when_idle(0, lock = lock, busy = busy, wanted = wanted, mark = mark)


def test_the_idle_check_waits_for_the_render_lock_and_ends_with_its_load(monkeypatch):
    _engine_unused, log = _engine(monkeypatch)
    lock = threading.Lock()
    live = [True]
    with lock:
        assert _ask(lock, wanted = lambda: live[0]) is True
        assert _ask(lock) is False  # one thread per card
        time.sleep(0.3)
        assert _threads(log, "probe") == set()
        live[0] = False
        thread = rc._IDLE_THREADS[0]
        thread.join(5)
        assert not thread.is_alive()
    assert _ask(lock) is True
    assert _wait(lambda: rc.rocm_block_compile_known(0) is True)
    assert not lock.locked() or _wait(lambda: not lock.locked())
    assert _ask(lock) is False  # known: nothing to run


def test_an_out_of_memory_answer_leaves_the_check_to_the_third_image(monkeypatch):
    _engine_unused, log = _engine(monkeypatch)
    monkeypatch.setattr(
        rc, "_probe", lambda torch, index: (False, "OutOfMemoryError: HIP out of memory")
    )
    lock = threading.Lock()
    assert _ask(lock) is True
    rc._IDLE_THREADS[0].join(10)
    assert rc.rocm_block_compile_known(0) is None and not lock.locked()


def test_an_unload_right_after_an_image_frees_the_model(monkeypatch):
    # The idle check still sleeps then: a pipeline it held would keep its memory reserved past the unload.
    engine, _log = _engine(monkeypatch)
    wake = threading.Event()
    idle = types.SimpleNamespace(sleep = lambda _s: wake.wait(60), perf_counter = time.perf_counter)
    monkeypatch.setattr(rc, "time", idle)
    _render(engine)
    thread = rc._IDLE_THREADS[0]
    pipe = weakref.ref(engine._state.pipe)
    engine.unload()
    assert thread.is_alive()
    gc.collect()
    assert pipe() is None
    wake.set()
    thread.join(10)
    assert not thread.is_alive()


def test_every_place_that_arms_a_compile_makes_a_radeon_wait():
    for name in ("diffusion.py", "video.py"):
        tree = ast.parse((Path(dmod.__file__).parent / name).read_text(encoding = "utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "bg_compile.arm"
        ]
        assert calls and all("waits" in {k.arg for k in call.keywords} for call in calls)


def test_stop_and_unload_during_the_compile_end_cleanly(monkeypatch):
    release = threading.Event()
    engine, _log = _engine(monkeypatch, hold_compile = release)
    for _ in range(3):
        _render(engine)
    job = engine._state.bg_compile
    assert job.compiling()
    renders = len(engine._state.pipe.outputs)
    errors: list = []

    def fourth() -> None:
        try:
            _render(engine)
        except RuntimeError as exc:
            errors.append(str(exc))

    waiting = threading.Thread(target = fourth)
    waiting.start()
    assert _wait(lambda: engine._active_generate_cancel is not None)
    engine.cancel_generate()
    waiting.join(60)
    assert errors == [dmod.DIFFUSION_CANCELLED_MSG]
    assert job.compiling() and len(engine._state.pipe.outputs) == renders
    pipe = weakref.ref(engine._state.pipe)
    threading.Timer(0.3, release.set).start()
    engine.unload()
    assert not job._thread.is_alive() and engine._state is None
    gc.collect()
    assert pipe() is None
