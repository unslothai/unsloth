# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Packed GGUF on CPU: block decoders switch to an Inductor-compiled copy once their eager decodes cost more than a
compile, with bitwise equal weights, and stay eager when switched off or when compiling fails."""

import time

import numpy as np
import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

_F16_FIELDS = {
    "Q4_K": (0, 2),
    "Q5_K": (0, 2),
    "Q6_K": (208,),
    "Q8_0": (0,),
    "Q4_0": (0,),
    "IQ4_XS": (0,),
    "IQ3_XXS": (0,),
}


def _blocks(
    name,
    rows,
    cols,
    seed = 0,
):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    scale = np.array([0.01], dtype = np.float16).view(np.uint8)
    for offset in _F16_FIELDS[name]:
        raw[:, offset : offset + 2] = scale
    return torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(ref, "_CPU_DECODERS", {})
    monkeypatch.setattr(ref, "_CPU_RACES", {})
    # 64 / 16 K-quant blocks per compiled slice: full, quarter and padded slices and the small eager decode all run.
    monkeypatch.setattr(ref, "_CPU_COMPILE_ELEMS", 16384)
    monkeypatch.delenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE", raising = False)
    return monkeypatch


def _compiled(t):
    state = ref._CPU_DECODERS[t][1]
    return isinstance(state, dict) and bool(state) and all(callable(f) for f in state.values())


def _compiles():
    try:
        torch.compile(lambda t: t * 2, dynamic = True)(torch.ones(4))
        return True
    except Exception:
        return False


@pytest.mark.parametrize("name", sorted(_F16_FIELDS))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_compiled_decode_is_bitwise_equal(fresh, name, dtype):
    if not _compiles():
        pytest.skip("torch.compile cannot build CPU kernels here (no C++ compiler)")
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")  # compile on the first call
    t = ref.GGML_TYPE_IDS[name]
    for rows, cols in ((64, 512), (33, 256), (1, 256)):
        packed = _blocks(name, rows, cols, seed = rows)
        eager = ref.dequantize_gguf(packed, t, (rows, cols), dtype)
        fast = ref.dequantize_gguf(packed, t, (rows, cols), dtype, fast_cpu = True)
        assert torch.equal(eager, fast), (name, rows, cols)
    assert _compiled(t)


def test_single_block_stays_eager_and_keeps_the_compiled_decoder(fresh):
    # A one-block decode (tiny weight, chunk tail) reads fields at odd byte offsets; compiled, IQ3_XXS raised there
    # and the type lost its compiled decoder for the rest of the process.
    if not _compiles():
        pytest.skip("torch.compile cannot build CPU kernels here")
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["IQ3_XXS"]
    for rows in (8, 1, 8):
        packed = _blocks("IQ3_XXS", rows, 256, seed = rows)
        eager = ref.dequantize_gguf(packed, t, (rows, 256), torch.float32)
        fast = ref.dequantize_gguf(packed, t, (rows, 256), torch.float32, fast_cpu = True)
        assert torch.equal(eager, fast), rows
    assert _compiled(t)


def test_default_slices_match_eager(monkeypatch):
    if not _compiles():
        pytest.skip("torch.compile cannot build CPU kernels here (no C++ compiler)")
    monkeypatch.setattr(ref, "_CPU_DECODERS", {})
    monkeypatch.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q4_K"]
    # 3072 x 1024 is three full slices; 3072 x 1280 adds a zero padded tail.
    for rows, cols in ((3072, 1024), (3072, 1280)):
        packed = _blocks("Q4_K", rows, cols)
        eager = ref.dequantize_gguf(packed, t, (rows, cols), torch.bfloat16)
        fast = ref.dequantize_gguf(packed, t, (rows, cols), torch.bfloat16, fast_cpu = True)
        assert torch.equal(eager, fast), (rows, cols)
    assert _compiled(t)


def test_compiles_only_after_eager_cost(fresh):
    calls = []
    fresh.setattr(ref.torch, "compile", lambda fn, **kw: calls.append(kw) or fn)
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "1000")
    t = ref.GGML_TYPE_IDS["Q8_0"]
    packed = _blocks("Q8_0", 8, 256)
    for _ in range(3):
        ref.dequantize_gguf(packed, t, (8, 256), torch.float32, fast_cpu = True)
    assert calls == [] and ref._CPU_DECODERS[t][1] is None and ref._CPU_DECODERS[t][0] > 0
    ref._CPU_DECODERS[t][0] = 1000.0
    ref.dequantize_gguf(packed, t, (8, 256), torch.float32, fast_cpu = True)
    assert calls == [{"dynamic": False}]


@pytest.mark.parametrize("winner", ("eager", "compiled"))
def test_the_faster_decoder_stays(fresh, winner):
    ran = []

    def slow(
        fn,
        blocks,
        dtype,
        out,
        _eager = ref._eager,
    ):
        ran.append("eager")
        time.sleep(0.02 if winner == "compiled" else 0)
        return _eager(fn, blocks, dtype, out)

    def compiled(fn, **kwargs):
        def run(blocks, out):
            ran.append("compiled")
            time.sleep(0.02 if winner == "eager" else 0)
            return fn(blocks, out)

        return run

    fresh.setattr(ref, "_eager", slow)
    fresh.setattr(ref.torch, "compile", compiled)
    fresh.setattr(ref, "_cpu_compile_after", lambda: 0.0)
    fresh.setattr(ref, "_cpu_compile_possible", lambda: True)
    t = ref.GGML_TYPE_IDS["Q8_0"]
    packed = _blocks("Q8_0", 64, 256)
    want = ref.dequantize_gguf(packed, t, (64, 256), torch.float32)
    for _ in range(1 + ref._CPU_RACE_DECODES):
        assert torch.equal(
            ref.dequantize_gguf(packed, t, (64, 256), torch.float32, fast_cpu = True), want
        )
    ran.clear()
    for _ in range(3):
        assert torch.equal(
            ref.dequantize_gguf(packed, t, (64, 256), torch.float32, fast_cpu = True), want
        )
    assert ran == [winner] * 3


def test_small_layers_do_not_drop_the_compiled_decoder(fresh):
    """A chain of layers whose small weights decode faster eagerly keeps the compiled decoder for every layer."""
    clock, ran = [0.0], []

    def eager(
        fn,
        blocks,
        dtype,
        out,
        _eager = ref._eager,
    ):
        ran.append("eager")
        clock[0] += 0.1 if blocks.shape[0] < 512 else 10.0
        return _eager(fn, blocks, dtype, out)

    def compiled(fn, **kwargs):
        def run(blocks, out):
            ran.append("compiled")
            clock[0] += 1.0
            return fn(blocks, out)

        return run

    fresh.setattr(ref, "_eager", eager)
    fresh.setattr(ref.time, "perf_counter", lambda: clock[0])
    fresh.setattr(ref.torch, "compile", compiled)
    fresh.setattr(ref, "_cpu_compile_after", lambda: 0.0)
    fresh.setattr(ref, "_cpu_compile_possible", lambda: True)
    t = ref.GGML_TYPE_IDS["Q8_0"]
    layer = [(16, 256)] * 4 + [(64, 256)] * 3
    weights = {shape: _blocks("Q8_0", *shape) for shape in set(layer)}
    want = {
        shape: ref.dequantize_gguf(packed, t, shape, torch.float32)
        for shape, packed in weights.items()
    }
    for step in range(3):
        ran.clear()
        for shape in layer * 4:
            got = ref.dequantize_gguf(weights[shape], t, shape, torch.float32, fast_cpu = True)
            assert torch.equal(got, want[shape])
        assert ran.count("eager") == (ref._CPU_RACE_DECODES if step == 0 else 0)
        assert ran.count("compiled") == len(layer) * 4


def test_out_of_memory_in_the_comparison_keeps_the_output(fresh):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    packed = _blocks("Q8_0", 64, 256)
    want = ref.dequantize_gguf(packed, t, (64, 256), torch.float32)

    def no_memory(*args):
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory")

    fresh.setattr(ref, "_eager", no_memory)
    fresh.setattr(ref.torch, "compile", lambda fn, **kwargs: fn)
    fresh.setattr(ref, "_cpu_compile_after", lambda: 0.0)
    fresh.setattr(ref, "_cpu_compile_possible", lambda: True)
    for _ in range(2 + ref._CPU_RACE_DECODES):
        got = ref.dequantize_gguf(packed, t, (64, 256), torch.float32, fast_cpu = True)
        assert torch.equal(got, want)
    assert _compiled(t)


def test_windows_never_compiles_unless_asked(fresh):
    fresh.setattr(ref.sys, "platform", "win32")
    assert ref._cpu_compile_after() is None
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "3")
    assert ref._cpu_compile_after() == 3.0


@pytest.mark.parametrize("switch", ("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "UNSLOTH_CPU_COMPILE"))
def test_switched_off_stays_eager(fresh, switch):
    fresh.setattr(ref.torch, "compile", lambda *a, **k: pytest.fail("compiled"))
    fresh.setenv(switch, "0")
    if switch == "UNSLOTH_CPU_COMPILE":
        fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q4_K"]
    packed = _blocks("Q4_K", 4, 256)
    for _ in range(2):
        out = ref.dequantize_gguf(packed, t, (4, 256), torch.float32, fast_cpu = True)
    assert torch.equal(out, ref.dequantize_gguf(packed, t, (4, 256), torch.float32))


def test_compile_failure_falls_back_to_eager(fresh):
    def broken(*args, **kwargs):
        raise RuntimeError("no C++ compiler")

    fresh.setattr(ref.torch, "compile", lambda fn, **kw: broken)
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q6_K"]
    packed = _blocks("Q6_K", 4, 256)
    out = ref.dequantize_gguf(packed, t, (4, 256), torch.bfloat16, fast_cpu = True)
    assert torch.equal(out, ref.dequantize_gguf(packed, t, (4, 256), torch.bfloat16))
    assert ref._CPU_DECODERS[t][1] == {"_bfloat16": False}


def test_compile_construction_failure_falls_back_to_eager_once(fresh):
    calls = []

    def refuse(fn, **kwargs):
        calls.append(fn.__code__.co_name)
        raise RuntimeError("invalid backend")

    fresh.setattr(ref.torch, "compile", refuse)
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q8_0"]
    packed = _blocks("Q8_0", 8, 256)
    eager = ref.dequantize_gguf(packed, t, (8, 256), torch.float32)
    for _ in range(3):
        out = ref.dequantize_gguf(packed, t, (8, 256), torch.float32, fast_cpu = True)
        assert torch.equal(out, eager)
    assert calls == [f"write_gguf_{t}_float32"]
    assert ref._CPU_DECODERS[t][1] == {"_float32": False}


def test_failing_key_keeps_healthy_compiled_keys(fresh):
    built = {}

    def fake_compile(fn, **kwargs):
        name = fn.__code__.co_name
        if name.endswith("_float32_inference"):

            def broken(*args):
                raise RuntimeError("backend failed on first call")

            built[name] = broken
        else:

            def run(*args):
                run.calls += 1
                return fn(*args)

            run.calls = 0
            built[name] = run
        return built[name]

    fresh.setattr(ref.torch, "compile", fake_compile)
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q8_0"]
    packed = _blocks("Q8_0", 8, 256)
    bf16 = ref.dequantize_gguf(packed, t, (8, 256), torch.bfloat16, fast_cpu = True)
    healthy = ref._CPU_DECODERS[t][1]["_bfloat16"]
    with torch.inference_mode():
        fp32 = ref.dequantize_gguf(packed, t, (8, 256), torch.float32, fast_cpu = True)
    assert torch.equal(fp32, ref.dequantize_gguf(packed, t, (8, 256), torch.float32))
    calls = healthy.calls
    again = ref.dequantize_gguf(packed, t, (8, 256), torch.bfloat16, fast_cpu = True)
    assert torch.equal(again, bf16)
    decoders = ref._CPU_DECODERS[t][1]
    assert decoders["_bfloat16"] is healthy and healthy.calls > calls
    assert decoders["_float32_inference"] is False


@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 1 bytes."),
    ],
)
def test_out_of_memory_stays_retryable(fresh, error):
    state = {"fail": True}

    def fake_compile(fn, **kwargs):
        def run(*args):
            if state["fail"]:
                state["fail"] = False
                raise error
            run.calls += 1
            return fn(*args)

        run.calls = 0
        return run

    fresh.setattr(ref.torch, "compile", fake_compile)
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q8_0"]
    packed = _blocks("Q8_0", 8, 256)
    eager = ref.dequantize_gguf(packed, t, (8, 256), torch.float32)
    assert torch.equal(
        ref.dequantize_gguf(packed, t, (8, 256), torch.float32, fast_cpu = True), eager
    )
    compiled = ref._CPU_DECODERS[t][1]["_float32"]
    assert callable(compiled)
    assert torch.equal(
        ref.dequantize_gguf(packed, t, (8, 256), torch.float32, fast_cpu = True), eager
    )
    assert compiled.calls > 0


def test_default_reference_dequantize_never_compiles(fresh):
    fresh.setattr(ref.torch, "compile", lambda *a, **k: pytest.fail("compiled"))
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q8_0"]
    ref.dequantize_gguf(_blocks("Q8_0", 4, 256), t, (4, 256))
    assert ref._CPU_DECODERS == {}


def test_packed_linear_forward_and_dx_take_the_fast_decode(fresh):
    seen = []
    original = ref.dequantize_gguf
    fresh.setattr(
        ref, "dequantize_gguf", lambda *a, **k: seen.append(k.get("fast_cpu")) or original(*a, **k)
    )
    t = ref.GGML_TYPE_IDS["Q4_K"]
    packed = _blocks("Q4_K", 8, 256)
    x = torch.randn(3, 256)
    y = gp._reference_linear(x, packed, t, (8, 256))
    dx = gp._reference_linear_backward_input(torch.randn(3, 8), packed, t, (8, 256))
    assert y.shape == (3, 8) and dx.shape == (3, 256) and seen == [True, True]


def test_compiled_output_stays_on_cpu_under_an_ambient_default_device(fresh):
    # A `with torch.device(...)` / set_default_device elsewhere must not move the decoded CPU weight.
    fresh.setattr(ref.torch, "compile", lambda fn, **kw: fn)
    fresh.setattr(ref, "_TABLES", {})
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    t = ref.GGML_TYPE_IDS["Q4_K"]
    packed = _blocks("Q4_K", 64, 256)
    with torch.device("meta"):
        fast = ref.dequantize_gguf(packed, t, (64, 256), torch.bfloat16, fast_cpu = True)
    assert fast.device.type == "cpu"
    assert torch.equal(fast, ref.dequantize_gguf(packed, t, (64, 256), torch.bfloat16))


def test_compiled_decoder_writes_into_the_output_slice(fresh):
    # The compiled graph takes the destination slice: decode, cast and store fuse, no float32 tile per slice.
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    calls = []

    def fake_compile(fn, **kwargs):
        def run(*args):
            calls.append(tuple(a.dtype for a in args))
            return fn(*args)

        return run

    fresh.setattr(torch, "compile", fake_compile)
    name = "Q4_K"
    t = ref.GGML_TYPE_IDS[name]
    rows, cols = 64, 512
    packed = _blocks(name, rows, cols)
    for dtype in (torch.bfloat16, torch.float32):
        calls.clear()
        fast = ref.dequantize_gguf(packed, t, (rows, cols), dtype, fast_cpu = True)
        assert torch.equal(fast, ref.dequantize_gguf(packed, t, (rows, cols), dtype))
        assert calls and all(c == (torch.uint8, dtype) for c in calls), calls


def test_each_type_compiles_its_own_code_object():
    # Dynamo keeps graphs per code object: one shared writer for every type hit the recompile limit (8) and sent
    # later types back to eager decode.
    fn = ref._DEQUANT[ref.GGML_TYPE_IDS["Q4_K"]]
    keys = ("", "_bfloat16", "_float32", "_float16_inference")
    codes = {ref._writer(fn, t, k).__code__ for t in ref._DEQUANT for k in keys}
    assert len(codes) == len(ref._DEQUANT) * len(keys)


def _cache_entries(fn):
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    return len(_debug_get_cache_entry_list(fn._torchdynamo_orig_callable.__code__))


def test_many_types_dtypes_and_modes_stay_compiled(fresh):
    if not _compiles():
        pytest.skip("torch.compile cannot build CPU kernels here (no C++ compiler)")
    from torch._dynamo.utils import counters

    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    limit = (
        getattr(torch._dynamo.config, "recompile_limit", None)
        or torch._dynamo.config.cache_size_limit
    )
    matrix = [
        (name, dtype, mode, rows)
        for name in sorted(_F16_FIELDS)
        for mode in (torch.no_grad, torch.inference_mode)
        for dtype in (torch.bfloat16, torch.float32, torch.float16)
        for rows in (64, 33)
    ]
    for second in (False, True):
        frames = counters["frames"]["total"]
        for name, dtype, mode, rows in matrix:
            t = ref.GGML_TYPE_IDS[name]
            packed = _blocks(name, rows, 512, seed = rows)
            with mode():
                fast = ref.dequantize_gguf(packed, t, (rows, 512), dtype, fast_cpu = True)
                assert torch.equal(fast, ref.dequantize_gguf(packed, t, (rows, 512), dtype)), (
                    name,
                    dtype,
                    mode,
                )
        for name in _F16_FIELDS:
            t = ref.GGML_TYPE_IDS[name]
            assert _compiled(t), name
            for key, fn in ref._CPU_DECODERS[t][1].items():
                assert 0 < _cache_entries(fn) < limit, (name, key, _cache_entries(fn))
        if second:
            assert counters["frames"]["total"] == frames


def test_table_types_return_the_tile_and_store_eagerly(fresh):
    # IQ4_NL / IQ4_XS decode slower fused with the store: their graph takes only the blocks.
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    calls = []

    def fake_compile(fn, **kwargs):
        def run(*args):
            calls.append(len(args))
            return fn(*args)

        return run

    fresh.setattr(torch, "compile", fake_compile)
    for name, n_args in (("IQ4_XS", 1), ("Q4_K", 2)):
        t = ref.GGML_TYPE_IDS[name]
        packed = _blocks(name, 64, 512)
        calls.clear()
        fast = ref.dequantize_gguf(packed, t, (64, 512), torch.bfloat16, fast_cpu = True)
        assert torch.equal(fast, ref.dequantize_gguf(packed, t, (64, 512), torch.bfloat16))
        assert calls and set(calls) == {n_args}, (name, calls)


def test_tables_are_built_before_the_first_compile(fresh):
    # A table built while tracing breaks the graph (torch 2.6 then recompiles the store on every call).
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    fresh.setattr(ref, "_TABLES", {})
    seen = []

    def fake_compile(fn, **kwargs):
        seen.append(set(ref._TABLES))
        return fn

    fresh.setattr(torch, "compile", fake_compile)
    t = ref.GGML_TYPE_IDS["IQ3_XXS"]
    packed = _blocks("IQ3_XXS", 64, 512)
    ref.dequantize_gguf(packed, t, (64, 512), torch.bfloat16, fast_cpu = True)
    cpu = torch.device("cpu")
    assert seen and {(name, cpu) for name in ref._TABLE_BUILDERS} <= seen[0]


def test_fake_trace_neither_caches_fake_tables_nor_drops_the_compiled_decoder(fresh):
    if not _compiles():
        pytest.skip("torch.compile cannot build CPU kernels here (no C++ compiler)")
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental.proxy_tensor import make_fx

    fresh.setattr(ref, "_TABLES", {})
    fresh.setenv("UNSLOTH_CPU_GGUF_COMPILE_DEQUANT", "0.0")
    q4k, iq4 = ref.GGML_TYPE_IDS["Q4_K"], ref.GGML_TYPE_IDS["IQ4_XS"]
    a, b = _blocks("Q4_K", 64, 512), _blocks("IQ4_XS", 64, 512)
    for warm in (False, True):
        for packed, t in ((a, q4k), (b, iq4)):
            graph = make_fx(
                lambda x: ref.dequantize_gguf(x, t, (64, 512), fast_cpu = True), tracing_mode = "fake"
            )(packed)
            assert not any(isinstance(v, FakeTensor) for v in ref._TABLES.values())
            want = ref.dequantize_gguf(packed, t, (64, 512))
            assert torch.equal(graph(packed), want)
            assert torch.equal(ref.dequantize_gguf(packed, t, (64, 512), fast_cpu = True), want)
            assert _compiled(t), (warm, t)
