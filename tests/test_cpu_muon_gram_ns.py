# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU float32 Muon runs Newton-Schulz of rectangular matrices in Gram space; same iterate as the direct form."""

import pytest
import torch

import unsloth.optimizers.muon as muon

COEFFS = muon.DEFAULT_NS_COEFFICIENTS
STEPS = muon.DEFAULT_NS_STEPS
EPS = muon.DEFAULT_EPS


@pytest.fixture(autouse = True)
def _small_gram(monkeypatch, request):
    # Equivalence tests use matrices below _GRAM_MIN_ROWS.
    if not request.node.name.startswith("test_small_matrices_stay_direct"):
        monkeypatch.setattr(muon, "_GRAM_MIN_ROWS", 1, raising = False)
    # Opt-in numerics tests run as on a native-bf16 CPU.
    if not request.node.name.startswith("test_cpu_bf16_opt_in_declines"):
        monkeypatch.setattr(muon, "_cpu_native_bf16", lambda: True, raising = False)


def _reference(G):
    a, b, c = COEFFS
    X = G.double()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / torch.linalg.vector_norm(X, dim = (-2, -1), keepdim = True).clamp(min = EPS)
    for _ in range(STEPS):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X


def _rel(x, ref):
    return float((x.double() - ref).norm() / ref.norm())


def _count_gram(monkeypatch):
    calls = []
    real = muon._gram_newton_schulz

    def spy(*args, **kwargs):
        calls.append(args[0].shape)
        return real(*args, **kwargs)

    monkeypatch.setattr(muon, "_gram_newton_schulz", spy)
    return calls


@pytest.mark.parametrize("shape", [(96, 32), (32, 96), (64, 128), (48, 72)])
def test_gram_2d_matches_direct(shape, monkeypatch):
    G = torch.randn(*shape, generator = torch.Generator().manual_seed(0))
    calls = _count_gram(monkeypatch)
    out = muon.zeropower_via_newtonschulz(G, COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1 and tuple(calls[0]) == (min(shape), max(shape))
    assert out.shape == G.shape and out.dtype == torch.float32
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    direct = muon.zeropower_via_newtonschulz(G, COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1
    ref = _reference(G)
    assert _rel(out, ref) < 1e-4
    assert _rel(direct, ref) < 1e-5
    # Unchanged input (the direct path clones before normalizing).
    assert torch.equal(G, torch.randn(*shape, generator = torch.Generator().manual_seed(0)))


def test_gram_stack_matches_direct(monkeypatch):
    G = torch.randn(3, 40, 100, generator = torch.Generator().manual_seed(1))
    calls = _count_gram(monkeypatch)
    out = muon.zeropower_via_newtonschulz(G, COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1 and tuple(calls[0]) == (3, 40, 100)
    assert _rel(out, _reference(G)) < 1e-4


def test_gram_skipped_for_square_bf16_and_kill_switch(monkeypatch):
    calls = _count_gram(monkeypatch)
    muon.zeropower_via_newtonschulz(torch.randn(64, 64), COEFFS, STEPS, EPS, torch.float32)
    muon.zeropower_via_newtonschulz(
        torch.randn(64, 80), COEFFS, STEPS, EPS, torch.float32
    )  # aspect < 1.5
    muon.zeropower_via_newtonschulz(torch.randn(64, 192), COEFFS, STEPS, EPS, torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    muon.zeropower_via_newtonschulz(torch.randn(64, 192), COEFFS, STEPS, EPS, torch.float32)
    assert calls == []


def test_optimizer_step_uses_gram_on_cpu(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "0")
    torch.manual_seed(0)
    shapes = [(96, 32), (96, 32), (32, 32), (24, 80)]
    grads = [torch.randn(*s) for s in shapes]

    def run():
        params = [torch.nn.Parameter(torch.zeros(*s)) for s in shapes]
        opt = muon.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02, weight_decay = 0.0)
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
        return [p.detach().clone() for p in params]

    calls = _count_gram(monkeypatch)
    gram = run()
    assert len(calls) == 2  # the (96, 32) stack and (24, 80); the square one stays direct
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    direct = run()
    for x, y in zip(gram, direct):
        assert torch.allclose(x, y, rtol = 1e-4, atol = 1e-6)


def test_cpu_ns_dtype_is_float32_unless_opted_in(monkeypatch):
    cpu = torch.device("cpu")
    monkeypatch.delenv("UNSLOTH_CPU_MUON_BF16_NS", raising = False)
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: True, raising = False)
    assert muon._ns_dtype(cpu, None) == torch.float32
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "0")
    assert muon._ns_dtype(cpu, None) == torch.float32
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    # The opt-in keeps float32 tensors and only lowers matmul internals (see test_cpu_bf16_opt_in_*).
    assert muon._ns_dtype(cpu, None) == torch.float32
    # An explicit ns_dtype always wins.
    assert muon._ns_dtype(cpu, torch.float32) == torch.float32


def _rank_one_step(shape, amp_dtype, batched):
    g = torch.Generator().manual_seed(32)
    grad = torch.randn(shape[0], 1, generator = g) @ torch.randn(1, shape[1], generator = g)
    param = torch.nn.Parameter(torch.ones_like(grad))
    opt = muon.UnslothMuon(
        [param], ns_dtype = torch.float32, lr = 0.01, batched = batched, weight_decay = 0.0
    )
    param.grad = grad.clone()
    if amp_dtype is None:
        opt.step()
    else:
        with torch.autocast("cpu", dtype = amp_dtype):
            opt.step()
    return (param.detach() - 1).norm().item()


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batched", [False, True])
def test_cpu_autocast_keeps_float32_newton_schulz(amp_dtype, batched, monkeypatch):
    calls = _count_gram(monkeypatch)
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    direct = _rank_one_step((64, 96), None, batched)
    monkeypatch.delenv("UNSLOTH_CPU_MUON_GRAM_NS")
    amp = _rank_one_step((64, 96), amp_dtype, batched)
    assert len(calls) == 1
    assert 0.01 < direct < 0.05
    assert abs(amp - direct) < 1e-3 * direct


def test_small_matrices_stay_direct(monkeypatch):
    calls = _count_gram(monkeypatch)
    muon.zeropower_via_newtonschulz(torch.randn(48, 72), COEFFS, STEPS, EPS, torch.float32)
    muon.zeropower_via_newtonschulz(torch.randn(255, 1024), COEFFS, STEPS, EPS, torch.float32)
    assert calls == []
    muon.zeropower_via_newtonschulz(torch.randn(256, 512), COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1


def test_compiled_callers_take_the_direct_form(monkeypatch):
    calls = _count_gram(monkeypatch)
    monkeypatch.setattr(muon, "_compiling", lambda: True)
    muon.zeropower_via_newtonschulz(torch.randn(64, 192), COEFFS, STEPS, EPS, torch.float32)
    assert calls == []


@pytest.mark.parametrize("steps", [10, 15, 30])
def test_gram_stays_bounded_on_low_rank_with_many_steps(steps, monkeypatch):
    # Without restarts the Gram recurrence went inf / nan by step 10 on rank-deficient gradients.
    g = torch.Generator().manual_seed(0)
    G = torch.randn(64, 4, generator = g) @ torch.randn(4, 160, generator = g)
    calls = _count_gram(monkeypatch)
    out = muon.zeropower_via_newtonschulz(G, COEFFS, steps, EPS, torch.float32)
    assert len(calls) == 1
    assert torch.isfinite(out).all()
    assert float(torch.linalg.svdvals(out.double()).max()) < 1.5


def _set_precision(how):
    if how == "legacy_medium":
        torch.set_float32_matmul_precision("medium")
    elif how == "legacy_high":
        torch.set_float32_matmul_precision("high")
    else:
        torch.backends.mkldnn.matmul.fp32_precision = "bf16"


@pytest.mark.parametrize("how", ["legacy_medium", "legacy_high", "mkldnn_bf16"])
def test_reduced_fp32_matmul_precision_keeps_the_direct_form(how, monkeypatch):
    """Reduced internal float32 matmul precision keeps tensors float32; the Gram recurrence would amplify it."""
    mkldnn = torch.backends.mkldnn
    if how == "mkldnn_bf16" and not hasattr(getattr(mkldnn, "matmul", None), "fp32_precision"):
        pytest.skip(reason = "torch < 2.9 has no per-backend fp32_precision")
    monkeypatch.setattr(muon, "_GRAM_MIN_ROWS", 256, raising = False)
    saved = [
        (o, n, getattr(o, n))
        for o, n in (
            (torch.backends, "fp32_precision"),
            (mkldnn, "fp32_precision"),
            (getattr(mkldnn, "matmul", None), "fp32_precision"),
            (getattr(mkldnn, "conv", None), "fp32_precision"),
            (getattr(mkldnn, "rnn", None), "fp32_precision"),
            (torch.backends.cuda.matmul, "fp32_precision"),
            (torch.backends.cudnn, "fp32_precision"),
            (getattr(torch.backends.cudnn, "conv", None), "fp32_precision"),
            (getattr(torch.backends.cudnn, "rnn", None), "fp32_precision"),
        )
        if o is not None and hasattr(o, n)
    ]
    legacy = None if saved else torch.get_float32_matmul_precision()
    calls = _count_gram(monkeypatch)
    try:
        assert muon._cpu_fp32_matmul_full()
        _set_precision(how)
        assert not muon._cpu_fp32_matmul_full()
        muon.zeropower_via_newtonschulz(torch.randn(256, 1024), COEFFS, STEPS, EPS, torch.float32)
        assert calls == []
        update = _rank_one_step((256, 1024), None, True)
        assert 0.01 < update < 0.2, update
    finally:
        for o, n, v in saved:
            setattr(o, n, v)
        if legacy is not None:
            torch.set_float32_matmul_precision(legacy)
    assert muon._cpu_fp32_matmul_full()
    muon.zeropower_via_newtonschulz(torch.randn(256, 1024), COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1


_MIXED = pytest.mark.skipif(
    muon._mixed_ns_flags() is None, reason = "needs oneDNN fp32_precision (torch >= 2.9)"
)


@pytest.fixture
def _restore_fp32_precision():
    mkldnn = torch.backends.mkldnn
    before = (torch.backends.fp32_precision, mkldnn.fp32_precision, mkldnn.matmul.fp32_precision)
    yield
    mkldnn.matmul.fp32_precision = "none"
    mkldnn.fp32_precision = "none"
    torch.backends.fp32_precision = before[0]
    assert (
        torch.backends.fp32_precision,
        mkldnn.fp32_precision,
        mkldnn.matmul.fp32_precision,
    ) == before


def _muon_step(G, ns_dtype = None):
    p = torch.nn.Parameter(torch.zeros_like(G))
    p.grad = G.clone()
    muon.UnslothMuon(
        [{"params": [p], "use_muon": True}],
        lr = 1.0,
        weight_decay = 0.0,
        ns_dtype = ns_dtype,
        adjust_lr_fn = "spectral_unclamped",
    ).step()
    return -p.detach() / (G.size(-2) / G.size(-1)) ** 0.5


@pytest.mark.parametrize("stacked", [False, True])
def test_cpu_bf16_opt_in_keeps_rank_one_update_norm(stacked, monkeypatch):
    # Pure bf16 Newton-Schulz lost 84% of the update norm on a rank-1 gradient; the opt-in must stay near float64.
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    g = torch.Generator().manual_seed(0)
    G = (torch.randn(256, 1, generator = g) @ torch.randn(1, 1024, generator = g)) * 1e-3
    if stacked:
        G = torch.stack([G, G.flip(0)])
    ref = _reference(G)
    out = _muon_step(G)
    norm_err = abs(float(out.double().norm() / ref.norm()) - 1)
    assert norm_err < 1e-2, norm_err
    assert _rel(out, ref) < 5e-2


@pytest.mark.parametrize("stacked", [False, True])
def test_cpu_bf16_opt_in_never_overrides_explicit_float32(stacked, monkeypatch):
    # The env only changes the auto choice (ns_dtype=None); an explicit float32 stays full float32 (and Gram).
    X = torch.randn(2, 256, 1024) if stacked else torch.randn(256, 1024)
    monkeypatch.delenv("UNSLOTH_CPU_MUON_BF16_NS", raising = False)
    plain = muon.zeropower_via_newtonschulz(X, COEFFS, STEPS, EPS, torch.float32)
    step = _muon_step(X, torch.float32)
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    assert torch.equal(muon.zeropower_via_newtonschulz(X, COEFFS, STEPS, EPS, torch.float32), plain)
    assert torch.equal(_muon_step(X, torch.float32), step)
    with muon._auto_ns_dtype(True), muon._auto_ns_dtype(False):
        assert torch.equal(
            muon.zeropower_via_newtonschulz(X, COEFFS, STEPS, EPS, torch.float32), plain
        )


@_MIXED
@pytest.mark.parametrize("shape", [(64, 192), (192, 64), (2, 64, 192)])
def test_cpu_bf16_opt_in_runs_direct_form_under_bf16_matmuls(shape, monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    flags = torch.backends.mkldnn.matmul
    before = flags.fp32_precision
    seen = []
    for name in ("mm", "bmm", "addmm", "baddbmm"):
        real = getattr(torch, name)

        def spy(
            *args,
            _real = real,
            **kwargs,
        ):
            seen.append(flags.fp32_precision)
            return _real(*args, **kwargs)

        monkeypatch.setattr(torch, name, spy)
    gram = _count_gram(monkeypatch)
    X = torch.randn(*shape)
    with muon._auto_ns_dtype(True):
        muon.zeropower_via_newtonschulz(X, COEFFS, STEPS, EPS, torch.float32)
    assert gram == []  # Gram amplifies reduced-precision roundoff
    assert seen and set(seen) == {"bf16"}
    assert flags.fp32_precision == before
    # Default (flag unset) is unchanged: float32 matmuls, Gram where it applies.
    monkeypatch.delenv("UNSLOTH_CPU_MUON_BF16_NS")
    seen.clear()
    with muon._auto_ns_dtype(True):
        muon.zeropower_via_newtonschulz(X, COEFFS, STEPS, EPS, torch.float32)
    assert "bf16" not in seen


@_MIXED
@pytest.mark.parametrize("stacked", [False, True])
def test_cpu_bf16_opt_in_restores_matmul_precision_on_error(stacked, monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    flags = torch.backends.mkldnn.matmul
    before = flags.fp32_precision

    def boom(*args, **kwargs):
        assert flags.fp32_precision == "bf16"
        raise RuntimeError("boom")

    monkeypatch.setattr(torch, "baddbmm", boom)
    X = torch.randn(2, 64, 96) if stacked else torch.randn(64, 96)
    with pytest.raises(RuntimeError, match = "boom"), muon._auto_ns_dtype(True):
        muon.zeropower_via_newtonschulz(X, COEFFS, STEPS, EPS, torch.float32)
    assert flags.fp32_precision == before


@_MIXED
def test_cpu_bf16_matmuls_overlapping_threads_restore_original(_restore_fp32_precision):
    # A enters, B enters, A exits, B exits: the last exit must restore the value from before A, not A's "bf16".
    import threading

    flags = torch.backends.mkldnn.matmul
    flags.fp32_precision = "ieee"
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def run(first):
        try:
            with muon._cpu_bf16_matmuls(True):
                if first:
                    a_in.set()
                    b_in.wait(10)
                else:
                    a_in.wait(10)
                    b_in.set()
                    a_out.wait(10)
            assert flags.fp32_precision == ("ieee" if not first else "bf16")
        except BaseException as e:
            errors.append(e)
        finally:
            if first:
                a_out.set()

    threads = [threading.Thread(target = run, args = (f,)) for f in (True, False)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors, errors
    assert flags.fp32_precision == "ieee"


@_MIXED
def test_cpu_bf16_matmuls_keeps_backend_inheritance(_restore_fp32_precision):
    # mkldnn.matmul unset ("none") inherits the global value; the opt-in must not pin the resolved value onto it.
    torch.backends.fp32_precision = "ieee"
    with muon._cpu_bf16_matmuls(True):
        assert torch.backends.mkldnn.matmul.fp32_precision == "bf16"
    torch.backends.fp32_precision = "tf32"
    assert torch.backends.mkldnn.matmul.fp32_precision == "tf32"


def test_cpu_bf16_opt_in_needs_enabled_onednn(monkeypatch):
    # oneDNN off: the precision flag does nothing, so the opt-in keeps float32 with the Gram form.
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    with torch.backends.mkldnn.flags(enabled = False):
        assert muon._mixed_ns_flags() is None
        calls = _count_gram(monkeypatch)
        with muon._auto_ns_dtype(True):
            muon.zeropower_via_newtonschulz(torch.randn(64, 192), COEFFS, STEPS, EPS, torch.float32)
        assert len(calls) == 1


def test_cpu_bf16_opt_in_without_precision_api_is_float32(monkeypatch):
    # Older torch: no scoped oneDNN precision, so the opt-in falls back to the float32 default, not bf16 tensors.
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    monkeypatch.setattr(muon, "_mixed_ns_flags", lambda: None)
    X = torch.randn(64, 192)
    out = _muon_step(X)
    monkeypatch.delenv("UNSLOTH_CPU_MUON_BF16_NS")
    assert torch.equal(out, _muon_step(X))


def _stacked_and_single(X):
    stacked = muon.zeropower_via_newtonschulz(X, COEFFS, STEPS, EPS, torch.float32)
    single = torch.stack(
        [muon.zeropower_via_newtonschulz(x, COEFFS, STEPS, EPS, torch.float32) for x in X]
    )
    return stacked, single


@pytest.mark.parametrize("shape", [(3, 9, 17), (3, 16, 40), (3, 40, 16), (3, 24, 48), (3, 64, 192)])
def test_cpu_bf16_opt_in_stack_matches_per_matrix(shape, monkeypatch):
    # State offload splits stacks into single matrices; the opt-in must give the same bits either way.
    X = torch.randn(*shape)
    plain_stacked, plain_single = _stacked_and_single(X)
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    with muon._auto_ns_dtype(True):
        stacked, single = _stacked_and_single(X)
    if torch.equal(plain_stacked, plain_single):
        assert torch.equal(stacked, single)
    else:
        # This CPU's float32 bmm and mm kernels already round differently (AVX2-only runners, where oneDNN also
        # ignores the bf16 request), so bits cannot match; stacked and single still agree to float32 rounding.
        torch.testing.assert_close(stacked, single, rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize(
    "amx, avx512_bf16, native", [(False, False, False), (True, False, True), (False, True, True)]
)
def test_cpu_bf16_opt_in_declines_without_native_bf16(
    amx, avx512_bf16, native, monkeypatch, capsys
):
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: amx, raising = False)
    monkeypatch.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: avx512_bf16, raising = False)
    monkeypatch.setattr(muon, "_CPU_NATIVE_BF16", {})
    monkeypatch.setattr(muon, "_cpu_bf16_declined", False)
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    assert muon._cpu_native_bf16() is native
    assert muon._cpu_bf16_matmul() is native
    muon._cpu_bf16_matmul()
    warned = capsys.readouterr().out.count("UNSLOTH_CPU_MUON_BF16_NS=1 ignored")
    assert warned == (0 if native else 1)
    X = torch.randn(64, 192)
    with muon._auto_ns_dtype(True):
        assert muon._use_mixed_ns(X, torch.float32) is (
            native and muon._mixed_ns_flags() is not None
        )


@pytest.mark.parametrize(
    "features, native", [("fp asimd bf16 i8mm", True), ("fp asimd sve", False)]
)
def test_cpu_bf16_opt_in_declines_on_arm_without_bf16(features, native, monkeypatch):
    import builtins
    import io
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(muon.sys, "platform", "linux")
    real_open = builtins.open
    cpuinfo = f"processor\t: 0\nFeatures\t: {features}\n"
    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, *a, **k: io.StringIO(cpuinfo)
        if path == "/proc/cpuinfo"
        else real_open(path, *a, **k),
    )
    assert muon._probe_cpu_native_bf16() is native


def test_cpu_bf16_opt_in_declines_on_windows_arm(monkeypatch):
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(muon.sys, "platform", "win32")
    real_open = open

    def no_cpuinfo(path, *a, **k):
        if path == "/proc/cpuinfo":
            raise FileNotFoundError(path)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", no_cpuinfo)
    assert muon._probe_cpu_native_bf16() is False


def test_gram_recurrence_frees_grams_before_the_projection():
    # Only Q may survive into Q @ Y: the recurrence used to hold A, P and P @ A beside it.
    Y = torch.randn(3, 64, 160, generator = torch.Generator().manual_seed(0))
    Y = Y / Y.norm(dim = (-2, -1), keepdim = True)
    W, G = Y.numel() * 4, 3 * 64 * 64 * 4
    with torch.profiler.profile(
        activities = [torch.profiler.ProfilerActivity.CPU], profile_memory = True
    ) as prof:
        muon._gram_newton_schulz(Y, COEFFS, STEPS)
    events = sorted(
        (
            e
            for e in prof.profiler.kineto_results.events()
            if e.name() == "[memory]" and e.device_type() == torch.autograd.DeviceType.CPU
        ),
        key = lambda e: e.start_ns(),
    )
    live = peak = 0
    for e in events:
        live += e.nbytes()
        peak = max(peak, live)
    assert peak <= W + 2 * G, (peak, W, G)
