# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import sys
import contextlib
import threading
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_convrot_quant as cq
from core.inference import diffusion_int8_gemm as gemm

_BACKEND = Path(__file__).resolve().parents[1]
_VERDICT_FILE_PRESENT = cq.verdict_file_present


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(cq.PROBE_PREWARM_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_GEMM", raising = False)
    monkeypatch.setattr(gemm, "_EARLY_PREWARM", {})
    monkeypatch.setattr(gemm, "_EARLY_DONE", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gemm, "is_rocm_torch", lambda t: False)
    monkeypatch.setattr(cq, "rotq_probes_pending", lambda index: True)
    monkeypatch.setattr(cq, "producer_probe_pending", lambda index: True)
    monkeypatch.setattr(gemm, "_gemm_probe_jobs", lambda index: [object(), object()])
    monkeypatch.setattr(cq, "verdict_file_present", lambda: False)


def _record(monkeypatch, gate = None):
    calls = []

    def prewarm(
        index,
        *,
        rotq,
        producer,
        extra,
        logger = None,
    ):
        if gate is not None:
            assert gate.wait(10)
        calls.append((index, rotq, producer, len(extra), threading.current_thread().name))
        return 7

    monkeypatch.setattr(cq, "prewarm_probe_kernels", prewarm)
    return calls


def test_the_early_warm_up_runs_on_its_own_thread_and_the_swap_reuses_it(monkeypatch):
    gate = threading.Event()
    calls = _record(monkeypatch, gate)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    assert not gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    gate.set()
    gemm.join_early_probe_prewarm()
    assert calls == [(0, True, True, 2, "unsloth-probe-prewarm-early")]
    monkeypatch.setattr(
        "core.inference.diffusion_flux_convrot_fused.producer_probe_expected", lambda t: True
    )
    assert gemm._prewarm_probes(0, object(), True, None) == 7
    assert len(calls) == 1


def test_the_attention_kernels_build_beside_the_probe_kernels(monkeypatch):
    from core.inference import diffusion_int8_attention as attn

    gate, built = threading.Event(), []
    _record(monkeypatch, gate)

    def prebuild(*args):
        built.append((*args, threading.current_thread().name))
        gate.set()  # the probe kernels wait for this: both run at the same time

    monkeypatch.setattr(attn, "prebuild_check_kernels", prebuild)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = True, attention = (24, 128))
    gemm.join_early_probe_prewarm()
    assert built == [(0, 24, 128, "unsloth-int8-attention-early")]


@pytest.mark.parametrize(
    "config, loads",
    [({"bn": 128}, 2), ({"bn": 128, "long_keys": 4608, "long": {"wpc": 8}}, 4)],
)
def test_a_cuda_card_builds_every_attention_kernel_a_picture_asks_for(monkeypatch, config, loads):
    from core.inference import diffusion_int8_attention as attn

    asked = []
    monkeypatch.setattr(torch.cuda, "device", lambda i: contextlib.nullcontext())
    monkeypatch.setattr(attn, "implementation", lambda i, d: "cuda")
    monkeypatch.setattr(attn, "device_config", lambda i, d, impl = None: dict(config))
    monkeypatch.setattr(
        attn, "_functions", lambda i, d, c, sinks = False, fold = None: asked.append((dict(c), sinks))
    )
    attn.prebuild_check_kernels(0, 24, 128)
    assert len(asked) == loads
    assert all("long_keys" not in c and "long" not in c for c, _ in asked)
    assert sorted(s for _, s in asked) == [False] * (loads // 2) + [True] * (loads // 2)


def test_nvidia_asks_for_the_attention_kernels_of_its_model(monkeypatch):
    from core.inference import diffusion as D
    from core.inference import rocm_bf16
    from core.inference.diffusion_families import detect_family

    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL", raising = False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: False)
    zimage = detect_family("Tongyi-MAI/Z-Image-Turbo")
    assert D._first_start_attention(zimage, 0) == (30, 128)
    klein = detect_family("black-forest-labs/flux-3-image-klein")
    assert D._first_start_attention(klein, 0) == (24, 128)
    assert D._first_start_attention(detect_family("stabilityai/sdxl-turbo"), 0) is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL", "0")
    assert D._first_start_attention(zimage, 0) is None


def test_a_swap_needing_more_than_the_early_warm_up_compiles_the_rest(monkeypatch):
    calls = _record(monkeypatch)
    gemm.start_early_probe_prewarm(0, rotated = False, producer = False)
    gemm.join_early_probe_prewarm(0)
    monkeypatch.setattr(
        "core.inference.diffusion_flux_convrot_fused.producer_probe_expected", lambda t: False
    )
    assert (
        gemm._prewarm_probes(0, object(), True, None) == 7
    )  # rotated Linears: rotq kernels uncompiled
    assert [c[1] for c in calls] == [False, True]


def test_switches_and_non_cuda_cards_start_nothing(monkeypatch):
    calls = _record(monkeypatch)
    monkeypatch.setenv(cq.PROBE_PREWARM_ENV, "0")
    assert not gemm.start_early_probe_prewarm(0, rotated = True, producer = False)
    monkeypatch.delenv(cq.PROBE_PREWARM_ENV)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_GEMM", "0")
    assert not gemm.start_early_probe_prewarm(0, rotated = True, producer = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_GEMM")
    gemm.join_early_probe_prewarm()
    assert calls == []


def _rdna(monkeypatch, gate = None):
    import core.inference.diffusion_native_w8a8_rdna as rdna

    seen = []

    def prepare(device = None, stop = None):
        if gate is not None:
            assert gate.wait(10)
        seen.append((str(device), threading.current_thread().name))
        return True

    monkeypatch.setattr(gemm, "is_rocm_torch", lambda t: True)
    monkeypatch.setattr(rdna, "prepare", prepare)
    monkeypatch.setattr(rdna, "rdna_triton_disabled", lambda: False)
    return seen


def test_rocm_runs_the_rdna_parity_probe_early_on_its_own_thread(monkeypatch):
    # RDNA parity probe (cold Triton compiles) runs beside reads, joined before timing.
    calls = _record(monkeypatch)
    gate = threading.Event()
    seen = _rdna(monkeypatch, gate)
    assert gemm.start_early_probe_prewarm(1, rotated = True, producer = True)
    assert not gemm.start_early_probe_prewarm(1, rotated = True, producer = True)
    gate.set()
    gemm.join_early_probe_prewarm(1)
    assert seen == [("cuda:1", "unsloth-rdna-parity-early")]
    assert calls == []
    assert not gemm.start_early_probe_prewarm(1, rotated = True, producer = True)


def test_rocm_early_parity_switches(monkeypatch):
    import core.inference.diffusion_native_w8a8_rdna as rdna

    seen = _rdna(monkeypatch)
    monkeypatch.setenv(cq.PROBE_PREWARM_ENV, "0")
    assert not gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    monkeypatch.delenv(cq.PROBE_PREWARM_ENV)
    monkeypatch.setattr(rdna, "rdna_triton_disabled", lambda: True)
    assert not gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    gemm.join_early_probe_prewarm()
    assert seen == []


def test_rocm_first_start_builds_the_attention_check_beside_the_parity_probe(monkeypatch):
    import core.inference.diffusion_int8_attention as attention
    import core.inference.diffusion_native_w8a8_rdna as rdna

    built, gate = [], threading.Event()

    def prebuild(index, heads, head_dim, stop):
        built.append((index, heads, head_dim, threading.current_thread().name))
        gate.set()

    seen = _rdna(monkeypatch, gate)  # parity probe waits for the build: both must run at once
    monkeypatch.setattr(attention, "prebuild_check_kernels", prebuild)
    monkeypatch.setattr(rdna, "first_start", lambda device: True)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = False, attention = (32, 128))
    gemm.join_early_probe_prewarm(0)
    assert built == [(0, 32, 128, "unsloth-int8-attention-early")]
    assert seen == [("cuda:0", "unsloth-rdna-parity-early")]
    # A returning start has the results on disk.
    monkeypatch.setattr(rdna, "first_start", lambda device: False)
    monkeypatch.setattr(gemm, "_EARLY_DONE", {})
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = False, attention = (32, 128))
    gemm.join_early_probe_prewarm(0)
    assert len(built) == 1 and len(seen) == 2


def test_no_thread_uses_the_card_before_the_bitsandbytes_library_is_loaded(monkeypatch, tmp_path):
    """bitsandbytes' library, loaded beside the first launches, deadlocked with them."""
    import core.inference.diffusion_int8_attention as attention
    import core.inference.diffusion_native_w8a8_rdna as rdna

    order = []
    monkeypatch.setattr(gemm, "_test_order", order, raising = False)
    (tmp_path / "bitsandbytes.py").write_text(
        "import time\n"
        "from core.inference import diffusion_int8_gemm as gemm\n"
        "time.sleep(0.2)\n"
        "gemm._test_order.append('library')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [n for n in sys.modules if n.split(".")[0] == "bitsandbytes"]:
        monkeypatch.delitem(sys.modules, name)
    # Windows: Unsloth's bitsandbytes stand-in answers before any folder search.
    finders = [f for f in sys.meta_path if not getattr(f, "_unsloth_bnb_shim", False)]
    monkeypatch.setattr(sys, "meta_path", finders)
    _rdna(monkeypatch)
    monkeypatch.setattr(rdna, "first_start", lambda device: True)
    monkeypatch.setattr(rdna, "prepare", lambda *a: order.append("probe"))
    monkeypatch.setattr(attention, "prebuild_check_kernels", lambda *a: order.append("builds"))
    try:
        assert gemm.start_early_probe_prewarm(0, rotated = True, producer = False, attention = (32, 128))
        gemm.join_early_probe_prewarm(0)
    finally:
        sys.modules.pop("bitsandbytes", None)
    assert order[0] == "library" and sorted(order[1:]) == ["builds", "probe"]


def test_the_join_waits_for_the_attention_builds(monkeypatch):
    import core.inference.diffusion_int8_attention as attention
    import core.inference.diffusion_native_w8a8_rdna as rdna

    done = []
    _rdna(monkeypatch)
    monkeypatch.setattr(rdna, "first_start", lambda device: True)
    monkeypatch.setattr(
        attention, "prebuild_check_kernels", lambda *a: (time.sleep(0.3), done.append(a))
    )
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = False, attention = (24, 128))
    gemm.join_early_probe_prewarm(0)
    assert [d[:3] for d in done] == [(0, 24, 128)]  # no timed check may run beside a build


def test_a_stop_skips_the_builds_that_have_not_started(monkeypatch):
    import core.inference.diffusion_native_w8a8_rdna as rdna

    stops, started = [], threading.Event()

    def prepare(device = None, stop = None):
        stops.append(stop)
        started.set()
        assert stop.wait(10)  # a join alone would wait here
        return False

    _rdna(monkeypatch)
    monkeypatch.setattr(rdna, "prepare", prepare)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = False)
    assert started.wait(10)
    gemm.stop_early_probe_prewarm()
    assert not gemm._EARLY_PREWARM and not gemm._EARLY_STOP and 0 not in gemm._EARLY_DONE
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = False)
    gemm.stop_early_probe_prewarm()
    assert len(stops) == 2 and stops[0] is not stops[1]


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
def test_a_first_start_is_asked_for_before_the_plan(monkeypatch, arch):
    """On RDNA, Qwen-Image-2.1 int8 starts the builds before the plan's compile probe."""
    from core.inference import diffusion as D
    from core.inference import diffusion_int8_attention_dispatch as dispatch
    from core.inference import diffusion_transformer_quant as tq
    from core.inference import rocm_bf16
    from core.inference.diffusion_families import detect_family

    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda t, i = None: arch)
    monkeypatch.setattr(tq, "_rocm_cuda", lambda target: True)
    monkeypatch.setattr(tq, "native_quant_host", lambda target: True)
    monkeypatch.setattr(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
    monkeypatch.setattr(tq, "native_quant_scheme", lambda *a, **k: tq.TQ_INT8)

    def probe(target):
        raise AssertionError("the compile probe belongs to the plan")

    monkeypatch.setattr(tq, "_rdna_compile_tier_proven", probe)
    qwen, target = (
        detect_family("Qwen/Qwen-Image-2.1"),
        types.SimpleNamespace(device = "cuda", ordinal = 0),
    )
    assert D._rdna_int8_planned(qwen, {}, target)
    assert D._rdna_int8_planned(qwen, {"transformer_quant": "int8"}, target)
    for off in (
        {"transformer_quant": "none"},
        {"speed_mode": "off"},
        {"cpu_offload": True},
        {"loras": [{"path": "x", "scale": 1.0}]},
    ):
        assert not D._rdna_int8_planned(qwen, off, target), off
    assert not D._rdna_int8_planned(detect_family("stabilityai/sdxl-turbo"), {}, target)
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D._first_start_attention(qwen, 0) == (32, 128)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL", "0")
    assert D._first_start_attention(qwen, 0) is None
    assert set(dispatch.FIRST_START_ATTENTION) <= {
        c for v in dispatch.ROCM_AUTO_DITS.values() for c in v
    }


def test_the_attention_shapes_match_the_models(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # diffusers asks at import
    from core.inference import diffusion_int8_attention_dispatch as dispatch

    diffusers = pytest.importorskip("diffusers")
    import inspect

    for name, (heads, head_dim) in dispatch.CUDA_FIRST_START_ATTENTION.items():
        cls = getattr(diffusers, name, None)
        if cls is None or isinstance(cls, types.ModuleType):
            continue
        args = {k: v.default for k, v in inspect.signature(cls.__init__).parameters.items()}
        own = args.get("num_attention_heads", args.get("n_heads"))
        assert (own, args.get("attention_head_dim") or args["dim"] // own) == (heads, head_dim)


def test_a_card_with_saved_verdicts_compiles_nothing_early(monkeypatch):
    # On a returning card a saved verdict file decides, not (too early) pending checks.
    calls = _record(monkeypatch)
    monkeypatch.setattr(cq, "verdict_file_present", lambda: True)
    assert not gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    gemm.join_early_probe_prewarm()
    assert calls == []


def test_the_load_kicks_it_for_hosted_int8_cuda_loads_only(monkeypatch):
    import core.inference.diffusion as D

    seen = []
    monkeypatch.setattr(
        gemm,
        "start_early_probe_prewarm",
        lambda index, rotated, producer, logger = None, attention = None: seen.append(
            (index, rotated, producer)
        )
        or True,
    )
    from core.inference.diffusion_families import detect_family

    cuda = types.SimpleNamespace(device = "cuda", ordinal = 1)
    assert D._kick_early_probe_prewarm(detect_family("black-forest-labs/flux-3-image-klein"), cuda)
    assert D._kick_early_probe_prewarm(detect_family("Qwen/Qwen-Image-2.1"), cuda)
    assert seen == [(1, True, True), (1, True, False)]  # the producer probe is FLUX.2 / FLUX.3 only
    assert not D._kick_early_probe_prewarm(
        detect_family("Qwen/Qwen-Image-2.1"), types.SimpleNamespace(device = "mps", ordinal = None)
    )


def test_every_prefetch_stop_joins_the_early_warm_up(monkeypatch):
    import core.inference.diffusion as D

    joined = []
    monkeypatch.setattr(gemm, "join_early_probe_prewarm", lambda index = None: joined.append(index))
    me = types.SimpleNamespace(_load_prefetch = None)
    D.DiffusionBackend._stop_load_prefetch(me)
    assert joined == [None]


def test_the_pipeline_load_kicks_it_only_for_an_int8_seed_after_the_previous_stop():
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    kicks = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "pipeline_seed_scheme == 'int8'"
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "_kick_early_probe_prewarm"
            for c in ast.walk(n)
        )
    ]
    assert len(kicks) == 1


def test_the_verdict_file_check_reads_the_convrot_file_next_to_the_probe_cache(
    tmp_path, monkeypatch
):
    import core.inference.diffusion_probe_cache as pc

    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    (tmp_path / "diffusion_quant_probe.json").write_text("{}")
    assert not _VERDICT_FILE_PRESENT()
    (tmp_path / cq._VERDICT_FILE).write_text("{}")
    assert _VERDICT_FILE_PRESENT()
    monkeypatch.setenv(pc._ENV, "0")
    assert not _VERDICT_FILE_PRESENT()


def test_joining_never_blocks_inside_tracing_or_capture(monkeypatch):
    gate = threading.Event()
    calls = _record(monkeypatch, gate)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    gemm.join_early_probe_prewarm()
    assert 0 in gemm._EARLY_PREWARM and calls == []
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    gemm.join_early_probe_prewarm()
    assert 0 in gemm._EARLY_PREWARM
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    gate.set()
    gemm.join_early_probe_prewarm()
    assert gemm._EARLY_PREWARM == {} and len(calls) == 1


def test_a_joiner_racing_the_start_waits_for_the_warm_up(monkeypatch):
    # A joiner between publishing the entry and start() must still wait for the worker.
    calls = _record(monkeypatch)
    base = threading.Thread
    seen = {}

    def joiner():
        gemm.join_early_probe_prewarm(0)
        seen["calls_at_return"] = len(calls)

    class RacingThread(base):
        def start(self):
            other = base(target = joiner)
            other.start()
            other.join(0.5)  # on the racy order the joiner finishes here, before the worker starts
            super().start()
            seen["joiner"] = other

    monkeypatch.setattr(gemm.threading, "Thread", RacingThread)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    seen["joiner"].join(10)
    assert not seen["joiner"].is_alive()
    assert seen["calls_at_return"] == 1
    assert 0 not in gemm._EARLY_PREWARM


def test_a_failed_thread_start_leaves_no_entry_and_allows_a_retry(monkeypatch):
    calls = _record(monkeypatch)
    base = threading.Thread

    class FailingThread(base):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(gemm.threading, "Thread", FailingThread)
    assert not gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    assert 0 not in gemm._EARLY_PREWARM
    monkeypatch.setattr(gemm.threading, "Thread", base)
    assert gemm.start_early_probe_prewarm(0, rotated = True, producer = True)
    gemm.join_early_probe_prewarm(0)
    assert len(calls) == 1
