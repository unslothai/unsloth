# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import re
import sys
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.attention as torch_attention  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from core.inference import diffusion_sdpa_pin as pin  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]

dispatch = pytest.importorskip("diffusers.models.attention_dispatch")


def _setting() -> tuple:
    b = torch.backends.cuda
    return (
        b.flash_sdp_enabled(),
        b.mem_efficient_sdp_enabled(),
        b.math_sdp_enabled(),
        b.cudnn_sdp_enabled(),
    )


@pytest.fixture(autouse = True)
def _restore():
    registry = dict(dispatch._AttentionBackendRegistry._backends)
    before = torch_attention._cur_sdpa_kernel_backends()
    yield
    torch_attention._sdpa_kernel(before)
    dispatch._AttentionBackendRegistry._backends.clear()
    dispatch._AttentionBackendRegistry._backends.update(registry)


def _attention(
    q,
    k,
    v,
    name = "NATIVE_MATH",
    **kwargs,
):
    return dispatch.dispatch_attention_fn(
        q, k, v, backend = getattr(dispatch.AttentionBackendName, "_" + name), **kwargs
    )


def _entry(name = "NATIVE_MATH"):
    """What the dispatcher runs; older torch cannot trace its own enum lookup."""
    return dispatch._AttentionBackendRegistry._backends[
        getattr(dispatch.AttentionBackendName, "_" + name)
    ]


def _two_threads(call, calls = 1500) -> list:
    errors: list = []
    start = threading.Barrier(2)

    def work():
        start.wait()
        try:
            for _ in range(calls):
                call()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target = work) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_two_threads_leave_the_setting_as_it_was():
    assert pin.install() >= 1
    before = _setting()
    q = torch.randn(1, 64, 4, 16)
    want = _attention(q, q, q)
    wrong = []

    def call():
        if not torch.equal(_attention(q, q, q), want):
            wrong.append(1)

    assert _two_threads(call) == []
    assert not wrong
    assert _setting() == before


def test_a_pinned_call_never_switches(monkeypatch):
    pin.install()
    switched = []
    monkeypatch.setattr(torch_attention, "_sdpa_kernel", lambda *a, **k: switched.append(a))
    q = torch.randn(1, 8, 2, 16)
    _attention(q, q, q)
    assert switched == []


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("mask", [None, "bool", "float"])
@pytest.mark.parametrize("scale", [None, 0.5])
def test_math_is_bitwise_torchs(monkeypatch, mask, scale, dtype):
    q = torch.randn(2, 3, 12, 16, dtype = dtype)
    k, v = (torch.randn(2, 3, 20, 16, dtype = dtype) for _ in range(2))
    if mask is not None:
        mask = (
            torch.rand(2, 1, 12, 20) > 0.3
            if mask == "bool"
            else torch.randn(2, 1, 12, 20).to(dtype)
        )
    monkeypatch.setattr(pin, "_switched", lambda *a: pytest.fail("the switch ran"))
    with sdpa_kernel(SDPBackend.MATH):
        want = F.scaled_dot_product_attention(q, k, v, attn_mask = mask, scale = scale)
    assert torch.equal(pin.pinned_sdpa(pin.MATH, q, k, v, attn_mask = mask, scale = scale), want)


def test_compiled_block_holds_no_switch():
    pin.install()
    seen = []

    def backend(gm, _example):
        seen.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm

    q = torch.randn(1, 8, 2, 16)
    entry = _entry()
    fn = torch.compile(lambda x: entry(x, x, x) + 1, backend = backend, fullgraph = True)
    assert torch.equal(fn(q), _attention(q, q, q) + 1)
    assert seen and not [t for t in seen if "_sdpa_kernel" in t]


@pytest.mark.parametrize("kind", [pin.CUDNN, pin.FLASH, pin.EFFICIENT, pin.MATH])
@pytest.mark.parametrize("dynamic", [False, True])
def test_every_operator_can_be_compiled(kind, dynamic):
    torch._dynamo.reset()
    q = torch.zeros(1, 4, 64, 16, device = "meta", dtype = torch.bfloat16)
    fn = torch.compile(
        lambda x: pin._direct(kind, x, x, x, None, False, None),
        backend = "eager",
        fullgraph = True,
        dynamic = dynamic,
    )
    assert fn(q).shape == q.shape


@pytest.mark.parametrize("capability", [(7, 5), (8, 9)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_trace_asks_what_the_card_can_run(monkeypatch, capability, dtype):
    """An RTX 20 or T4 has no flash or cuDNN attention, and no bf16 in the memory efficient one."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
    assert pin._known(pin.MATH)
    q = torch.zeros(1, 4, 64, 16, device = "meta", dtype = dtype)
    new = capability >= (8, 0)
    want = {
        pin.CUDNN: new,
        pin.FLASH: new,
        pin.EFFICIENT: new or dtype == torch.float16,
        pin.MATH: True,
    }
    for kind, expected in want.items():
        torch._dynamo.reset()
        fn = torch.compile(
            lambda x, kind = kind: x + 1 if pin._traceable(kind, x, x, x) else x[0],
            backend = "eager",
            fullgraph = True,
        )
        assert (fn(q).dim() == 4) == expected, kind


def test_switch_kept_when_turned_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")
    monkeypatch.setattr(pin, "_KNOWN", {})
    monkeypatch.setattr(pin, "_direct", lambda *a: pytest.fail("the operator ran"))
    entries = dict(dispatch._AttentionBackendRegistry._backends)
    assert pin.install() == 0
    assert dispatch._AttentionBackendRegistry._backends == entries
    q = torch.randn(1, 2, 8, 16)
    assert torch.isfinite(pin.pinned_sdpa(pin.MATH, q, q, q)).all()
    torch._dynamo.reset()
    fn = torch.compile(lambda x: pin.pinned_sdpa(pin.MATH, x, x, x), backend = "eager")
    assert torch.isfinite(fn(q)).all()


def test_calls_that_must_switch_take_turns():
    """A gradient call still switches: two at once must leave the setting as it was."""
    before = _setting()
    q = torch.randn(1, 2, 32, 16, requires_grad = True)
    assert _two_threads(lambda: pin.pinned_sdpa(pin.MATH, q, q, q), calls = 500) == []
    assert _setting() == before


def test_install_is_idempotent_and_keeps_arguments():
    first = pin.install()
    entries = dict(dispatch._AttentionBackendRegistry._backends)
    assert pin.install() == first
    assert dispatch._AttentionBackendRegistry._backends == entries
    q = torch.randn(1, 8, 2, 16)
    with pytest.raises(ValueError, match = "return_lse"):
        entries[dispatch.AttentionBackendName._NATIVE_MATH](q, q, q, return_lse = True)


def test_cudnn_and_flash_arguments(monkeypatch):
    calls = {}

    def record(name):
        def op(*a, **k):
            calls[name] = (a[3:], k)
            return (a[0],)

        return op

    for name in ("cudnn", "flash"):
        monkeypatch.setattr(torch, f"_scaled_dot_product_{name}_attention", record(name))
    q = torch.zeros(1, 2, 8, 16, dtype = torch.bfloat16)
    mask = torch.eye(8, dtype = torch.bool)
    for version, low in (((2, 11), -65504.0), ((2, 12), float("-inf"))):
        monkeypatch.setattr(pin, "_torch_version", lambda v = version: v)
        pin._direct(pin.CUDNN, q, q, q, mask, False, None)
        sent = calls["cudnn"][0][0]
        assert sent.dtype == torch.bfloat16 and sent[0, 0] == 0
        assert sent[0, 1] == torch.tensor(low, dtype = torch.bfloat16)
    pin._direct(pin.FLASH, q, q, q, None, False, 0.25)
    assert calls["flash"] == ((0.0, False, False), {"scale": 0.25})


def test_an_unknown_operator_keeps_the_switch_one_thread_at_a_time(monkeypatch):
    before = _setting()
    monkeypatch.setattr(pin, "_KNOWN", {})
    monkeypatch.setattr(pin, "_direct", lambda *a: pytest.fail("the operator ran"))
    name, arguments = pin._OPERATORS[pin.MATH]
    q = torch.randn(1, 2, 32, 16)
    for entry in ((name + "_gone", arguments), (name, arguments + " another")):
        pin._KNOWN.clear()
        monkeypatch.setitem(pin._OPERATORS, pin.MATH, entry)
        assert _two_threads(lambda: pin.pinned_sdpa(pin.MATH, q, q, q), calls = 500) == []
        assert pin._KNOWN == {pin.MATH: False}
        assert _setting() == before


def test_this_torch_has_the_operators():
    assert all(pin._known(kind) for kind in pin._OPERATORS) or pin._is_rocm()


@pytest.mark.parametrize("name", ["NATIVE_CUDNN", "NATIVE_FLASH"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_call_the_kernel_cannot_run_ends_as_before(monkeypatch, name, dtype):
    def outcome():
        q = torch.ones(1, 8, 2, 16, dtype = dtype)
        try:
            return _attention(q, q, q, name).tolist()
        except Exception as exc:  # noqa: BLE001
            return type(exc), str(exc)

    want = outcome()
    pin.install()
    assert outcome() == want


def test_a_grouped_or_unusual_call_is_left_to_torch(monkeypatch):
    seen = []
    monkeypatch.setattr(pin, "_switched", lambda kind, q, k, v, kwargs: seen.append(kwargs) or q)
    monkeypatch.setattr(pin, "_direct", lambda *a: pytest.fail("the operator ran"))
    q, k = torch.randn(1, 4, 8, 16), torch.randn(1, 2, 8, 16)
    pin.pinned_sdpa(pin.MATH, q, k, k, enable_gqa = True)
    pin.pinned_sdpa(pin.MATH, q, q, q, dropout_p = 0.1)
    pin.pinned_sdpa(pin.MATH, q[0], q[0], q[0])
    pin.pinned_sdpa(pin.MATH, q, q.double(), q)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        pin.pinned_sdpa(pin.MATH, q, q, q)
    assert [s["enable_gqa"] for s in seen] == [True, False, False, False, False]
    assert seen[1]["dropout_p"] == 0.1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("autocast", [torch.bfloat16, torch.float16])
def test_autocast_answers_as_torch(dtype, autocast):
    q = torch.randn(1, 2, 8, 16, dtype = dtype)
    with torch.autocast("cpu", dtype = autocast):
        with sdpa_kernel(SDPBackend.MATH):
            want = F.scaled_dot_product_attention(q, q, q)
        got = pin.pinned_sdpa(pin.MATH, q, q, q)
    assert got.dtype == want.dtype and torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_a_mask_torch_refuses_is_still_refused(dtype):
    q = torch.randn(1, 2, 8, 16)
    with pytest.raises(RuntimeError, match = "Expected attn_mask dtype"):
        pin.pinned_sdpa(pin.MATH, q, q, q, attn_mask = torch.ones(8, 8, dtype = dtype))


def test_compiled_blocks_do_not_break_or_recompile_more(monkeypatch):
    def compiles():
        count = []
        torch._dynamo.reset()

        def backend(gm, _example):
            count.append(1)
            return gm

        entry = _entry()
        fn = torch.compile(
            lambda x: entry(x, x, x) * 2, backend = backend, fullgraph = True, dynamic = True
        )
        out = [fn(torch.ones(1, n, 2, 16)) for n in (8, 12, 20)]
        monkeypatch.setenv("UNSLOTH_TEST_UNRELATED", str(len(out)))
        fn(torch.ones(1, 8, 2, 16))
        monkeypatch.delenv("UNSLOTH_TEST_UNRELATED")
        return len(count), out

    n_old, old = compiles()
    pin.install()
    n_new, new = compiles()
    assert n_new == n_old
    assert all(torch.equal(a, b) for a, b in zip(old, new))


_MAY_SWITCH = {
    "core/inference/diffusion_sdpa_pin.py": "the calls no operator serves, one thread at a time",
    "core/inference/diffusion_attention.py": "ROCm guard: turns a broken kernel off for good at load",
    "core/inference/rocm_sdpa_probe.py": "ROCm probe, runs in a child process",
    "core/_rocm_wide_head_sdpa.py": "ROCm wide-head guard with its own lock and count",
    "core/inference/native_audio.py": "audio models, in the chat worker's process",
    "core/training/diffusion_train_common.py": "training, in its own process",
}
_SWITCHES = re.compile(r"_?sdpa_kernel|sdp_kernel|enable_\w*_?sdp|_set_sdp_\w+")


def _switches(path) -> list:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding = "utf-8"))):
        if isinstance(node, ast.Call):
            names = [getattr(node.func, "attr", None) or getattr(node.func, "id", None)]
        elif isinstance(node, ast.ImportFrom):
            names = [a.name for a in node.names]
        else:
            continue
        found += [f"{n}:{node.lineno}" for n in names if n and _SWITCHES.fullmatch(n)]
    return found


def test_no_render_path_switches_the_setting():
    """``sdpa_kernel`` and ``enable_*_sdp`` act on every thread: use ``diffusion_sdpa_pin.pinned_sdpa`` instead."""
    using = {}
    for path in [*(BACKEND / "core").rglob("*.py"), *(BACKEND / "routes").rglob("*.py")]:
        found = _switches(path)
        if found:
            using[path.relative_to(BACKEND).as_posix()] = found
    assert not {k: v for k, v in using.items() if k not in _MAY_SWITCH}
    assert "core/inference/diffusion_sdpa_pin.py" in using
    assert not [
        f for f in using.get("core/inference/diffusion_attention.py", ()) if "sdpa_kernel" in f
    ]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "name", ["NATIVE_CUDNN", "NATIVE_FLASH", "NATIVE_EFFICIENT", "NATIVE_MATH"]
)
def test_on_a_card_two_threads_match_diffusers_alone(name):
    if not torch.cuda.is_available() or pin._is_rocm():
        pytest.skip("needs an NVIDIA card")
    if name == "NATIVE_CUDNN" and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("cuDNN attention needs an RTX 30 or newer")
    before = _setting()
    q = torch.randn(2, 1024, 12, 64, device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        want = _attention(q, q, q, name)
    pin.install()
    wrong = []

    def call():
        with torch.no_grad():
            if not torch.equal(_attention(q, q, q, name), want):
                wrong.append(1)

    assert _two_threads(call, calls = 300) == []
    assert not wrong
    assert _setting() == before


def test_a_compile_never_holds_the_lock(monkeypatch):
    monkeypatch.setitem(pin._KNOWN, pin.MATH, False)
    q = torch.randn(1, 2, 8, 16)
    done = []

    def compile_one():
        fn = torch.compile(
            lambda x: pin.pinned_sdpa(pin.MATH, x, x, x), backend = lambda gm, _: done.append(1) or gm
        )
        torch._dynamo.reset()
        try:
            fn(q)
        except Exception as exc:  # noqa: BLE001
            done.append(exc)

    with pin._SWITCH_LOCK:
        thread = threading.Thread(target = compile_one, daemon = True)
        thread.start()
        thread.join(60)
        assert done == [1]
    thread.join(60)
    assert not thread.is_alive()


@pytest.mark.parametrize("where", ["_switched", "_torch_takes"])
def test_a_compile_is_not_frozen_while_it_holds_the_lock(monkeypatch, where):
    """A render freezes the background compile at a Python call; frozen inside this lock it would hang the render."""
    import sys
    from types import SimpleNamespace

    from core.inference import diffusion_bg_compile as bg

    refused = []

    def probe(*args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None and frame.f_globals.get("__name__") != pin.__name__:
            frame = frame.f_back
        refused.append(bg._frame_refusal(frame))
        return args[1] if where == "_switched" else False

    q = torch.randn(1, 2, 8, 16)
    if where == "_switched":
        monkeypatch.setattr(pin, "_switched", probe)
        monkeypatch.setitem(pin._KNOWN, pin.MATH, False)
        pin.pinned_sdpa(pin.MATH, q, q, q)
        assert refused and all(refused)
    else:
        monkeypatch.setattr(torch.backends.cuda, "SDPAParams", lambda *a: SimpleNamespace())
        monkeypatch.setattr(torch.backends.cuda, "can_use_cudnn_attention", probe)
        pin._torch_takes(pin.CUDNN, q, q, q, None, False)
        assert refused[0] is None and refused[1]


def test_a_rocm_build_named_only_in_its_version_gets_no_pin(monkeypatch):
    # AMD SDK / Radeon wheels leave torch.version.hip unset.
    monkeypatch.setattr(pin, "_KNOWN", {})
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.10.0+rocm7.1")
    assert not any(pin._known(kind) for kind in pin._OPERATORS)


def test_a_torch_without_a_compiler_is_not_remembered(monkeypatch):
    monkeypatch.setattr(pin, "_KNOWN", {})
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    pin.install()
    assert pin._KNOWN == {}
