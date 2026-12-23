# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The native W8A8 fused-dequant GEMM (diffusion_native_w8a8_cuda) on the TMA kernel: dispatch (M >= _SHAPE_MIN_M,
probed card, epilogue probed too, fallback for good on a failure, kill switch, measured archs only) on CPU, and on an
sm90+ GPU with Triton host descriptors the TMA kernel equal bit for bit to the pointer-load kernel and the reference."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import inspect
import sys
import types

import pytest

# One group, so one worker fills _MEMO for every test.
pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason = "needs torch"),
    pytest.mark.xdist_group("diffusion_native_w8a8_tma"),
]

_TILE = (128, 128, 64, 8, 4, 4)
_PTR = (128, 128, 64, 8, 4, 3)


@pytest.fixture
def cr(monkeypatch):
    from core.inference import diffusion_int8_gemm as g8
    from core.inference import diffusion_native_w8a8_cuda as mod

    for name in ("UNSLOTH_NATIVE_INT8_ROTQ", "UNSLOTH_NATIVE_INT8_GEMM", g8.INT8_GEMM_TMA_ENV):
        monkeypatch.delenv(name, raising = False)
    saved = {
        k: (dict(v) if isinstance(v, dict) else (set(v) if isinstance(v, set) else v))
        for k, v in mod._STATE.items()
    }
    yield mod
    mod._STATE.clear()
    mod._STATE.update(saved)


def _arm(
    cr,
    monkeypatch,
    tma = _TILE,
    res = False,
    act = False,
    tma_raises = False,
):
    """CPU tensors (device index None) on an armed card: records which kernel each GEMM takes."""
    from core.inference import diffusion_int8_gemm as g8

    calls = []
    cr._STATE["gemm"][None] = True
    cr._STATE["gemm_cfg"][None] = _PTR
    cr._STATE["res"][None] = res
    cr._STATE["act"][None] = act
    cr._STATE.setdefault("tma", {})[None] = tma
    cr._STATE.setdefault("tma_res", {})[None] = res
    cr._STATE.setdefault("tma_act", {})[None] = act
    monkeypatch.setattr(g8, "_DEVICE_CFG", {})

    def tma_launch(
        a,
        w,
        xs,
        ws,
        bias,
        cfg,
        native = False,
        residual = None,
        gate = None,
        tokens = 1,
        act = 0,
    ):
        calls.append(("tma", cfg, native, residual is not None, act))
        if tma_raises:
            raise RuntimeError("descriptor refused")
        return "tma-out"

    def ptr_launch(
        a,
        w,
        xs,
        ws,
        bias,
        cfg,
        native = False,
        residual = None,
        gate = None,
        tokens = 1,
        act = 0,
    ):
        calls.append(("ptr", cfg, native, residual is not None, act))
        return "ptr-out"

    monkeypatch.setattr(g8, "_launch_tma", tma_launch)
    monkeypatch.setattr(g8, "_launch", ptr_launch)
    return calls


def _ops(
    m,
    k = 256,
    n = 128,
):
    import torch
    return (
        torch.zeros(m, k, dtype = torch.int8),
        torch.zeros(n, k, dtype = torch.int8),
        torch.ones(m, 1),
        torch.ones(n),
        None,
    )


def test_large_m_takes_the_tma_kernel_with_the_native_epilogue(cr, monkeypatch):
    from core.inference import diffusion_int8_gemm as g8

    calls = _arm(cr, monkeypatch)
    before = cr.tma_call_count()
    assert cr._gemm_launch(*_ops(g8._SHAPE_MIN_M)) == "tma-out"
    assert calls == [("tma", _TILE, True, False, 0)]
    assert cr.tma_call_count() == before + 1


def test_small_m_keeps_the_pointer_kernel(cr, monkeypatch):
    from core.inference import diffusion_int8_gemm as g8

    calls = _arm(cr, monkeypatch)
    assert cr._gemm_launch(*_ops(g8._SHAPE_MIN_M - 1)) == "ptr-out"
    assert calls == [("ptr", _PTR, True, False, 0)]


def test_deep_k_keeps_the_pointer_kernel(cr, monkeypatch):
    """FFN-out class K (14336 / 16384) lost up to 5% on TMA on an RTX 5090: those GEMMs stay on pointer loads."""
    from core.inference import diffusion_int8_gemm as g8

    calls = _arm(cr, monkeypatch)
    assert cr._gemm_launch(*_ops(4096, k = cr._TMA_MAX_K)) == "tma-out"
    assert cr._gemm_launch(*_ops(4096, k = cr._TMA_MAX_K + 16)) == "ptr-out"
    assert cr._gemm_launch(*_ops(g8._SHAPE_MIN_M, k = 14336)) == "ptr-out"
    assert [c[0] for c in calls] == ["tma", "ptr", "ptr"]


def test_unarmed_tma_keeps_the_pointer_kernel(cr, monkeypatch):
    calls = _arm(cr, monkeypatch, tma = None)
    assert cr._gemm_launch(*_ops(4096)) == "ptr-out"
    assert calls == [("ptr", _PTR, True, False, 0)]


@pytest.mark.parametrize("tma_fold", [False, True])
def test_epilogue_folds_take_tma_only_once_probed_there(cr, monkeypatch, tma_fold):
    import torch

    calls = _arm(cr, monkeypatch, res = True, act = True)
    cr._STATE["tma_res"][None] = tma_fold
    cr._STATE["tma_act"][None] = tma_fold
    a, w, xs, ws, b = _ops(2048)
    r = torch.zeros(2048, 128, dtype = torch.bfloat16)
    gate = torch.zeros(2, 1, 128, dtype = torch.bfloat16)
    cr._gemm_launch(a, w, xs, ws, b, r, gate, 1024)
    cr._gemm_launch(a, w, xs, ws, b, act = 1)
    kind = "tma" if tma_fold else "ptr"
    cfg = _TILE if tma_fold else _PTR
    assert calls == [(kind, cfg, True, True, 0), (kind, cfg, True, False, 1)]


def test_tma_failure_falls_back_to_pointer_loads_for_good(cr, monkeypatch):
    calls = _arm(cr, monkeypatch, tma_raises = True)
    before = cr.tma_call_count()
    assert cr._gemm_launch(*_ops(2048)) == "ptr-out"
    assert cr._STATE["tma"][None] is None
    assert cr._STATE["gemm"][None] is True  # the pointer kernel stays armed
    assert cr._gemm_launch(*_ops(2048)) == "ptr-out"
    assert [c[0] for c in calls] == ["tma", "ptr", "ptr"]
    assert cr.tma_call_count() == before


def test_tma_oom_propagates(cr, monkeypatch):
    import torch

    from core.inference import diffusion_int8_gemm as g8

    _arm(cr, monkeypatch)

    def oom(*a, **kw):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(g8, "_launch_tma", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        cr._gemm_launch(*_ops(2048))


# The probe operands are seeded, so every test draws the same tensors and asks for the same products (up to 300 x 4096 x
# 16384). Copies are handed out: a probe must be able to free its operands.
_MEMO: dict = {}


@pytest.fixture(scope = "module", autouse = True)
def _drop_memo():
    yield
    _MEMO.clear()


def _drawn_once(randint):
    """``torch.randint``, once per generator state; a repeat leaves the generator where the draw would."""

    def run(*args, generator, **kw):
        key = (args, repr(kw), generator.get_state().numpy().tobytes())
        if key not in _MEMO:
            _MEMO[key] = (randint(*args, generator = generator, **kw), generator.get_state())
        drawn, after = _MEMO[key]
        generator.set_state(after)
        return drawn.clone()

    return run


def _computed_once(reference):
    """``reference_gemm``, once per distinct operands, keyed on their contents."""
    import torch

    def run(*operands):
        digest = hashlib.sha1()
        for x in operands:
            digest.update(repr(None if x is None else (x.shape, x.dtype)).encode())
            if x is not None:
                digest.update(x.contiguous().reshape(-1).view(torch.uint8).numpy())
        key = digest.digest()
        if key not in _MEMO:
            _MEMO[key] = reference(*operands)
        return _MEMO[key].clone()

    return run


class _Probe:
    """``_gemm_probe`` / ``_tma_probe`` on fake CUDA: every launch is the reference, so the probes pass."""

    def __init__(
        self,
        cr,
        monkeypatch,
        cap,
        tma_equal = True,
        descriptor = True,
    ):
        import torch

        from core.inference import diffusion_int8_gemm as g8

        self.tma_calls = []
        monkeypatch.setattr(torch, "randint", _drawn_once(torch.randint))
        monkeypatch.setattr(cr, "reference_gemm", _computed_once(cr.reference_gemm))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda dev = None: None)
        monkeypatch.setattr(torch, "device", lambda kind, index = None: "cpu")
        monkeypatch.setattr(g8, "_kernels", lambda: object())
        monkeypatch.setattr(g8, "_triton_version_ok", lambda: True)
        monkeypatch.setattr(g8, "device_config", lambda index: None)
        monkeypatch.setattr(g8, "arch_config", lambda cap, mode = None: _PTR)
        monkeypatch.setattr(g8, "_tensor_descriptor", lambda: object() if descriptor else None)
        monkeypatch.setattr(
            g8,
            "tie_operands",
            lambda dev: (
                torch.zeros(64, 256, dtype = torch.int8),
                torch.zeros(32, 256, dtype = torch.int8),
            ),
        )

        def ptr(
            a,
            w,
            xs,
            ws,
            b,
            cfg,
            native = False,
            residual = None,
            gate = None,
            tokens = 1,
            act = 0,
        ):
            y = cr.reference_gemm(a, w, xs.reshape(-1, 1), ws, b)
            if residual is not None:
                y = cr._residual_math(y, residual, gate, tokens)
            if act:
                y = cr.gelu_reference(y)
            return y

        def tma(
            a,
            w,
            xs,
            ws,
            b,
            cfg,
            native = False,
            residual = None,
            gate = None,
            tokens = 1,
            act = 0,
        ):
            self.tma_calls.append((cfg, native, residual is not None, act))
            y = ptr(a, w, xs, ws, b, cfg, native, residual, gate, tokens, act)
            return y if tma_equal else y + 1

        monkeypatch.setattr(g8, "_launch", ptr)
        monkeypatch.setattr(g8, "_launch_tma", tma)


def test_sm120_probe_arms_the_tma_tile_bit_exact(cr, monkeypatch):
    from core.inference import diffusion_int8_gemm as g8

    fake = _Probe(cr, monkeypatch, (12, 0))
    assert cr._gemm_probe(0) is None
    assert cr._STATE["tma"][0] == g8._TMA_CONFIG[(12, 0)]
    assert fake.tma_calls and all(c[:2] == (g8._TMA_CONFIG[(12, 0)], True) for c in fake.tma_calls)
    assert any(m >= g8._SHAPE_MIN_M for m, _n, _k, _b in cr._GEMM_PROBE_SHAPES)


def test_tma_mismatch_keeps_the_pointer_kernel(cr, monkeypatch):
    _Probe(cr, monkeypatch, (12, 0), tma_equal = False)
    assert cr._gemm_probe(0) is None  # the pointer kernel still arms
    assert cr._STATE["tma"].get(0) is None


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 1)])
def test_other_archs_never_probe_tma(cr, monkeypatch, cap):
    fake = _Probe(cr, monkeypatch, cap)
    assert cr._gemm_probe(0) is None
    assert cr._STATE["tma"].get(0) is None
    assert fake.tma_calls == []


@pytest.mark.parametrize("value", ["0", "off"])
def test_tma_kill_switch_never_probes(cr, monkeypatch, value):
    from core.inference import diffusion_int8_gemm as g8

    monkeypatch.setenv(g8.INT8_GEMM_TMA_ENV, value)
    fake = _Probe(cr, monkeypatch, (12, 0))
    assert cr._gemm_probe(0) is None
    assert cr._STATE["tma"].get(0) is None
    assert fake.tma_calls == []


def test_no_descriptor_api_never_probes(cr, monkeypatch):
    fake = _Probe(cr, monkeypatch, (12, 0), descriptor = False)
    assert cr._gemm_probe(0) is None
    assert cr._STATE["tma"].get(0) is None
    assert fake.tma_calls == []


@pytest.mark.parametrize(
    "cap, gate_arms",
    [
        ((10, 0), False),  # B200: _UNLISTED_SKIP
        ((10, 3), False),  # B300: _UNLISTED_SKIP
        ((9, 0), False),  # H100, cuBLAS won the unlisted race
        ((9, 0), True),  # H100, the fused tile won it
        ((12, 0), True),  # RTX 5090 / RTX PRO 6000
    ],
)
def test_gpu_probe_test_holds_on_every_card(cr, monkeypatch, cap, gate_arms):
    """The GPU test ``test_native_tma_probes_pass_on_this_card`` (enabled on any sm90+ card) run on CPU per card."""
    from core.inference import diffusion_int8_gemm as g8

    _Probe(cr, monkeypatch, cap)
    if not gate_arms:
        monkeypatch.setattr(g8, "arch_config", lambda cap, mode = None: None)
    test_native_tma_probes_pass_on_this_card(cr)


def _oom(*a, **kw):
    import torch
    raise torch.cuda.OutOfMemoryError("CUDA out of memory")


def test_tma_probe_oom_is_no_verdict_and_retried(cr, monkeypatch):
    from core.inference import diffusion_int8_gemm as g8

    _Probe(cr, monkeypatch, (12, 0))
    tma = g8._launch_tma
    monkeypatch.setattr(g8, "_launch_tma", _oom)
    assert cr._gemm_probe(0) is None  # the pointer kernel still arms
    assert 0 not in cr._STATE["tma"]  # unset, not a cached None
    assert cr._tma_tile(0, 4096, False, 0, 4096) is None  # pointer loads meanwhile
    monkeypatch.setattr(g8, "_launch_tma", tma)
    cr._tma_retry(0)
    assert cr._STATE["tma"][0] == g8._TMA_CONFIG[(12, 0)]
    assert 0 not in cr._STATE["tma_retry"]


def test_tma_fold_probe_oom_is_no_verdict_and_retried(cr, monkeypatch):
    import torch

    from core.inference import diffusion_int8_gemm as g8

    _Probe(cr, monkeypatch, (12, 0))
    cr._STATE["gemm"][0] = True
    cr._STATE["gemm_cfg"][0] = _PTR
    cr._STATE["tma"][0] = g8._TMA_CONFIG[(12, 0)]
    cr._STATE["res"][0] = cr._STATE["act"][0] = True
    tma = g8._launch_tma
    monkeypatch.setattr(g8, "_launch_tma", _oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        cr._tma_fold_probe(0, "res")
    cr._tma_folds(0)
    assert 0 not in cr._STATE["tma_res"] and 0 not in cr._STATE["tma_act"]
    monkeypatch.setattr(g8, "_launch_tma", tma)
    cr._tma_retry(0)
    assert cr._STATE["tma_res"][0] is True and cr._STATE["tma_act"][0] is True


def test_oom_retry_runs_once_per_load_not_per_linear(cr, monkeypatch):
    """Every Linear's constructor calls ``prepare``: a pending retry must wait for the load hook, not re-probe per layer
    on a card still short of memory; the GEMM kill switch keeps it pending."""
    import torch

    from core.inference import diffusion_int8_gemm as g8

    _Probe(cr, monkeypatch, (12, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []
    monkeypatch.setattr(g8, "_launch_tma", lambda *a, **kw: calls.append(1) or _oom())
    assert cr._gemm_probe(0) is None
    assert 0 in cr._STATE["tma_retry"] and len(calls) == 1
    cr._STATE["devices"][0] = None
    for _ in range(5):
        cr.prepare()
    assert len(calls) == 1
    monkeypatch.setenv(cr.NATIVE_GEMM_ENV, "0")
    cr._tma_load_retry(0)
    assert len(calls) == 1 and 0 in cr._STATE["tma_retry"]
    monkeypatch.delenv(cr.NATIVE_GEMM_ENV)
    cr._tma_load_retry(0)  # still out of memory: pending for the next load, probed once here
    assert len(calls) == 2 and 0 in cr._STATE["tma_retry"]


def test_tma_probe_non_oom_failure_stays_a_verdict(cr, monkeypatch):
    from core.inference import diffusion_int8_gemm as g8

    _Probe(cr, monkeypatch, (12, 0))

    def boom(*a, **kw):
        raise RuntimeError("descriptor rejected")

    monkeypatch.setattr(g8, "_launch_tma", boom)
    assert cr._gemm_probe(0) is None
    assert 0 in cr._STATE["tma"] and cr._STATE["tma"][0] is None
    assert 0 not in cr._STATE.get("tma_retry", set())


@pytest.mark.parametrize("cap", [(8, 9), (9, 0), (12, 0)])
def test_gemm_probe_holds_one_case_at_a_time(cr, monkeypatch, cap):
    """No probe case stays resident past its check (it did on every card, TMA or not); on sm_120 the TMA probe still
    sees exactly the pointer probe's operands."""
    import weakref

    from core.inference import diffusion_int8_gemm as g8

    fake = _Probe(cr, monkeypatch, cap)
    ptr, tma = g8._launch, g8._launch_tma
    live, seen = [], {"ptr": [], "tma": []}

    def track(kind, fn):
        def run(a, w, xs, ws, b, cfg, **kw):
            live.append(weakref.ref(a))
            live.append(weakref.ref(w))
            seen[kind].append(
                (tuple(a.shape), tuple(w.shape), int(a.sum()), int(w.sum()), float(xs.sum()))
            )
            alive = sum(r() is not None for r in live)
            assert alive <= 2, f"{alive // 2} probe cases resident"
            return fn(a, w, xs, ws, b, cfg, **kw)

        return run

    monkeypatch.setattr(g8, "_launch", track("ptr", ptr))
    monkeypatch.setattr(g8, "_launch_tma", track("tma", tma))
    assert cr._gemm_probe(0) is None
    assert len(seen["ptr"]) == len(cr._GEMM_PROBE_SHAPES) + 1
    if cap == (12, 0):
        assert seen["tma"] == seen["ptr"]
        assert cr._STATE["tma"][0] == g8._TMA_CONFIG[(12, 0)]
    else:
        assert seen["tma"] == [] and fake.tma_calls == []


@pytest.mark.parametrize("tma_equal", [True, False])
def test_fold_probes_on_tma_need_bit_equality_with_the_pointer_kernel(cr, monkeypatch, tma_equal):
    from core.inference import diffusion_int8_gemm as g8

    fake = _Probe(cr, monkeypatch, (12, 0), tma_equal = tma_equal)
    cr._STATE["gemm"][0] = True
    cr._STATE["gemm_cfg"][0] = _PTR
    cr._STATE["tma"][0] = g8._TMA_CONFIG[(12, 0)]
    assert cr._tma_fold_probe(0, "res") is tma_equal
    assert cr._tma_fold_probe(0, "act") is tma_equal
    kinds = {(c[2], c[3]) for c in fake.tma_calls}
    assert (True, 0) in kinds and (False, 1) in kinds


def test_launch_tma_passes_the_native_epilogue_flags(monkeypatch):
    import torch

    from core.inference import diffusion_int8_gemm as g8

    seen = []

    class _K:
        def __getitem__(self, grid):
            return lambda *a, **kw: seen.append((a, kw))

    monkeypatch.setattr(g8, "_kernels", lambda: types.SimpleNamespace(i8mm_dq_tma = _K()))
    monkeypatch.setattr(
        g8, "_tensor_descriptor", lambda: types.SimpleNamespace(from_tensor = lambda t, b: t)
    )
    fake_triton = types.SimpleNamespace(cdiv = lambda x, y: -(-x // y))
    monkeypatch.setattr(g8, "triton", fake_triton, raising = False)
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    a = torch.zeros(64, 256, dtype = torch.int8)
    w = torch.zeros(128, 256, dtype = torch.int8)
    g8._launch_tma(a, w, torch.ones(64), torch.ones(128), None, _TILE)
    assert (
        seen[-1][1]["NATIVE"] is False and seen[-1][1]["RES"] is False and seen[-1][1]["ACT"] == 0
    )
    r = torch.zeros(64, 128, dtype = torch.bfloat16)
    gate = torch.zeros(2, 1, 128, dtype = torch.bfloat16)
    g8._launch_tma(
        a,
        w,
        torch.ones(64),
        torch.ones(128),
        None,
        _TILE,
        native = True,
        residual = r,
        gate = gate,
        tokens = 32,
    )
    kw = seen[-1][1]
    assert kw["NATIVE"] is True and kw["RES"] is True and kw["ACT"] == 0
    assert seen[-1][0][6] is r  # residual pointer right after the output
    g8._launch_tma(a, w, torch.ones(64), torch.ones(128), None, _TILE, native = True, act = 1)
    assert seen[-1][1]["ACT"] == 1


def test_tma_kernel_source_mirrors_the_native_epilogue():
    from core.inference import diffusion_int8_gemm as g8

    src = inspect.getsource(g8._kernels)
    tma = src[src.index("def i8mm_dq_tma(") :]
    assert "NATIVE: tl.constexpr = False" in tma and "RES: tl.constexpr = False" in tma
    assert "ACT: tl.constexpr = 0" in tma
    assert "fma_rn(_rbf16(y), g, r)" in tma


# ---- GPU: sm90+ with Triton host descriptors ----


def _tma_ready() -> bool:
    try:
        import torch

        from core.inference import diffusion_int8_gemm as g8

        if not torch.cuda.is_available() or g8.is_rocm_torch(torch):
            return False
        if torch.cuda.get_device_capability(0) < (9, 0):
            return False
        return g8._kernels() is not None and g8._tensor_descriptor() is not None
    except Exception:  # noqa: BLE001
        return False


needs_tma = pytest.mark.skipif(
    not _tma_ready(), reason = "needs an sm90+ NVIDIA GPU and Triton host descriptors"
)


def _gpu_ops(m, n, k, bias, seed):
    import torch

    g = torch.Generator().manual_seed(seed)
    a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).cuda()
    w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).cuda()
    xs = (torch.rand(m, 1, generator = g) * 0.02 + 1e-4).cuda()
    ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).cuda()
    b = (torch.randn(n, generator = g) * 0.1).to(torch.bfloat16).cuda() if bias else None
    return a, w, xs, ws, b


@needs_tma
@pytest.mark.parametrize(
    "m, n, k, bias", [(4096, 3072, 3072, True), (1037, 1400, 528, False), (2053, 5376, 5376, True)]
)
def test_native_tma_kernel_is_bit_exact(cr, m, n, k, bias):
    import torch

    from core.inference import diffusion_int8_gemm as g8

    a, w, xs, ws, b = _gpu_ops(m, n, k, bias, m + n + k)
    ref = cr.reference_gemm(a, w, xs, ws, b)
    out = g8._launch_tma(a, w, xs.reshape(-1), ws, b, _TILE, native = True)
    assert torch.equal(out, ref)
    assert torch.equal(out, g8._launch(a, w, xs.reshape(-1), ws, b, _PTR, native = True))


@needs_tma
@pytest.mark.parametrize("per_token", [False, True])
def test_native_tma_folds_equal_the_pointer_kernel(cr, per_token):
    import torch

    from core.inference import diffusion_int8_gemm as g8

    bsz, t, n, k = 2, 1031, 1536, 1024
    a, w, xs, ws, b = _gpu_ops(bsz * t, n, k, True, 5)
    r = torch.randn(bsz * t, n, device = "cuda").to(torch.bfloat16) * 4
    gate = torch.randn(bsz, t if per_token else 1, n, device = "cuda").to(torch.bfloat16)
    kw = dict(native = True, residual = r, gate = gate, tokens = t)
    assert torch.equal(
        g8._launch_tma(a, w, xs.reshape(-1), ws, b, _TILE, **kw),
        g8._launch(a, w, xs.reshape(-1), ws, b, _PTR, **kw),
    )
    assert torch.equal(
        g8._launch_tma(a, w, xs.reshape(-1), ws, b, _TILE, native = True, act = 1),
        g8._launch(a, w, xs.reshape(-1), ws, b, _PTR, native = True, act = 1),
    )


@needs_tma
def test_native_tma_probes_pass_on_this_card(cr):
    import torch

    cap = tuple(torch.cuda.get_device_capability(0))
    cr._STATE["gemm"].pop(0, None)
    why = cr._gemm_probe(0)
    if cap != (12, 0):
        # Off sm_120 the int8 GEMM gate may decline the card (sm_100 / sm_103 skipped, an unlisted arch where cuBLAS
        # wins the race): fine, as long as it is that gate and not a bit-exact miss. TMA is never armed there.
        assert why is None or why.startswith("no fused-dequant GEMM tile"), why
        assert cr._STATE["tma"].get(0) is None
        return
    assert why is None
    assert cr._STATE["tma"][0] is not None
    assert cr._tma_fold_probe(0, "res") and cr._tma_fold_probe(0, "act")
