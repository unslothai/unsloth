# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-card VAE upsample fold race on CPU: load-time lookup, idle race, kill switches, and the floor check."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
from core.inference import diffusion_vae_fused as fused  # noqa: E402
from core.inference import diffusion_vae_strips as st  # noqa: E402

from core.inference import diffusion_vae_fold_race as race  # noqa: E402

_INF = _BACKEND / "core" / "inference"


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(st.UPSAMPLE_FOLD_ENV, raising = False)
    monkeypatch.delenv(race.RACE_ENV, raising = False)
    race.reset()
    st._FOLD_CACHE.clear()  # noqa: SLF001
    yield
    race.reset()
    st._FOLD_CACHE.clear()  # noqa: SLF001


class _Dev:
    def __init__(self, index = 0):
        self.index = index
        self.type = "cuda"


def _fake_cuda_x(dtype = torch.bfloat16, index = 0):
    return types.SimpleNamespace(is_cuda = True, device = _Dev(index), dtype = dtype)


# float32, not bf16/fp16: CPU rounding of those varies by instruction set, making the accuracy gate runner-dependent.
_CPU_DTYPE = torch.float32


def _conv(
    cin = 8,
    cout = 4,
    dtype = torch.float32,
    seed = 0,
):
    torch.manual_seed(seed)
    return torch.nn.Conv2d(cin, cout, 3, padding = 1).to(dtype)


def _cap(monkeypatch, cap):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None, c = cap: c)


def test_listed_cards_fold_and_other_cards_follow_a_stored_verdict(monkeypatch):
    conv = _conv()
    x = _fake_cuda_x()
    _cap(monkeypatch, (10, 0))
    assert st._fold_on(x, conv) is False  # noqa: SLF001
    race.bind(conv, x.device, x.dtype, True)
    assert st._fold_on(x, conv) is True  # noqa: SLF001
    assert st._fold_on(x) is False  # noqa: SLF001
    assert st._fold_on(_fake_cuda_x(index = 1), conv) is False  # noqa: SLF001
    assert st._fold_on(_fake_cuda_x(dtype = torch.float16), conv) is False  # noqa: SLF001
    assert st._fold_on(x, _conv(8, 8)) is False  # noqa: SLF001
    _cap(monkeypatch, (8, 9))
    race.bind(conv, x.device, x.dtype, False)
    assert st._fold_on(x, conv) is True  # noqa: SLF001


def test_kill_switches_win_over_a_verdict(monkeypatch):
    conv = _conv()
    x = _fake_cuda_x()
    _cap(monkeypatch, (10, 0))
    race.bind(conv, x.device, x.dtype, True)
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "0")
    assert st._fold_on(x, conv) is False  # noqa: SLF001
    monkeypatch.delenv(st.UPSAMPLE_FOLD_ENV)
    monkeypatch.setenv(race.RACE_ENV, "0")
    assert st._fold_on(x, conv) is False  # noqa: SLF001
    _cap(monkeypatch, (8, 0))
    assert st._fold_on(x, conv) is True  # noqa: SLF001
    out = race.prepare_at_load(types.SimpleNamespace(vae = object()))
    assert out["skip"] == "race disabled"
    monkeypatch.delenv(race.RACE_ENV)
    for forced in ("0", "1"):
        monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, forced)
        assert race.prepare_at_load(types.SimpleNamespace(vae = object()))["skip"].startswith(
            "fold forced"
        )


@pytest.mark.parametrize(
    "today, ms, floor, want",
    [
        (
            True,
            {"2x": 10.0, "fold": 10.2},
            True,
            True,
        ),
        (True, {"2x": 10.0, "fold": 10.5}, True, False),
        (True, {"2x": 10.0, "fold": 8.0}, False, False),
        (False, {"2x": 10.0, "fold": 9.8}, True, False),  # new card: 2% is not enough
        (False, {"2x": 10.0, "fold": 9.0}, True, True),
        (False, {"2x": 10.0, "fold": 9.0}, False, False),
    ],
)
def test_decision_keeps_today_unless_the_race_says_otherwise(today, ms, floor, want):
    assert race.decide(today, {"within_floor": floor}, ms) is want


class _Store:
    def __init__(self):
        self.table: dict = {}
        self.puts = 0
        self.gets = 0

    def get(self, card, key):
        self.gets += 1
        return self.table.get((card, key))

    def put(self, card, key, value):
        self.puts += 1
        self.table[(card, key)] = value
        return True


def _unlisted_load(
    monkeypatch,
    cap = (10, 0),
    store = None,
):
    vae = type("AutoencoderKLWan", (), {"_unsloth_vae_fused_installed": 3, "decoder": object()})()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _cap(monkeypatch, cap)
    monkeypatch.setattr(
        race, "_race_device", lambda v, p: (torch.device("cuda", 0), torch.bfloat16)
    )
    convs = [(_conv(8, 4), 128), (_conv(8, 4), 128)]
    monkeypatch.setattr(race, "upsample_convs", lambda v: convs)
    vae.convs = [c for c, _ in convs]
    store = store if store is not None else _Store()
    monkeypatch.setattr(race, "_store", lambda: store)
    raced = []
    monkeypatch.setattr(race, "_race_one", lambda *a, **k: raced.append(a) or {"fold": True})
    return vae, store, raced


def test_a_listed_card_never_races_and_never_looks_up(monkeypatch):
    vae, store, raced = _unlisted_load(monkeypatch, cap = (8, 9))
    out = race.prepare_at_load(vae, start = False)
    assert out["skip"] == "card on the capability list: folds, no race"
    assert store.gets == 0 and raced == [] and race._JOB[0] is None  # noqa: SLF001
    assert st._fold_on(_fake_cuda_x(), _conv()) is True  # noqa: SLF001


def test_the_load_path_never_runs_the_race(monkeypatch):
    vae, store, raced = _unlisted_load(monkeypatch)
    out = race.prepare_at_load(vae, start = False)
    assert raced == [] and out["queued"] is True
    job = race._JOB[0]  # noqa: SLF001
    assert [s[0] for s in job.left] == ["wan|bfloat16|8x4|128"]  # two identical convs, one key
    assert race._VERDICTS == {}  # noqa: SLF001
    assert st._fold_on(_fake_cuda_x(), _conv()) is False  # noqa: SLF001


def test_a_stored_verdict_applies_from_the_next_load(monkeypatch):
    store = _Store()
    store.table[("cuda:0", "wan|bfloat16|8x4|128")] = {"fold": True, "ms": {"2x": 2.0, "fold": 1.0}}
    vae, store, raced = _unlisted_load(monkeypatch, store = store)
    out = race.prepare_at_load(vae, start = False)
    assert raced == [] and "queued" not in out and race._JOB[0] is None  # noqa: SLF001
    assert out["shapes"]["wan|bfloat16|8x4|128"]["source"] == "stored"
    assert all(st._fold_on(_fake_cuda_x(), c) is True for c in vae.convs)  # noqa: SLF001
    # another VAE's conv with the same channels does not inherit it
    assert st._fold_on(_fake_cuda_x(), _conv()) is False  # noqa: SLF001
    # a reload whose lookup misses drops the binding
    store.table.clear()
    race.prepare_at_load(vae, start = False)
    assert not any(st._fold_on(_fake_cuda_x(), c) for c in vae.convs)  # noqa: SLF001


def _idle_harness(monkeypatch, spells):
    """Idle spells come at once; ``spells`` = whether a request lands as each spell's race starts."""
    import contextlib

    state = {"request": False, "spell": 0}

    def wait_idle(job):
        if job.cancelled:
            return False
        state["request"] = spells[min(state["spell"], len(spells) - 1)]
        state["spell"] += 1
        return True

    monkeypatch.setattr(race, "_wait_idle", wait_idle)
    monkeypatch.setattr(race, "studio_busy", lambda: state["request"])
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d = None: (1 << 40, 1 << 40))
    monkeypatch.setattr(st, "strip_elems", lambda d: 1 << 24)
    monkeypatch.setattr(race, "_index", lambda d: 0)  # the card the capture hold is taken on
    # CPU has no CUDA events: one real abort-checked call per arm
    monkeypatch.setattr(
        race,
        "_time_ms",
        lambda t, fns, x: {k: (fn(x), 2.0 if k == "2x" else 1.0)[1] for k, fn in fns.items()},
    )
    store = _Store()
    monkeypatch.setattr(race, "_store", lambda: store)
    job = race._IdleJob(
        "strips", torch.device("cpu"), _CPU_DTYPE, "cuda:0", [("k", 16, 8, 16, True)], None
    )
    return job, store, state


def test_a_request_aborts_the_idle_race_which_resumes_in_the_next_idle_spell(monkeypatch):
    job, store, state = _idle_harness(monkeypatch, spells = [True, False])
    race.run_idle_job(job)
    assert job.aborts == 1 and state["spell"] == 2
    assert store.puts == 1 and store.table[("cuda:0", "k")]["fold"] is True
    # stored for the next load, not applied here
    assert race._VERDICTS == {}  # noqa: SLF001


def test_an_idle_race_that_keeps_being_interrupted_stores_nothing_until_it_finishes(monkeypatch):
    job, store, state = _idle_harness(monkeypatch, spells = [True, True, True])
    calls = []
    real_wait = race._wait_idle

    def wait_three(j):
        calls.append(1)
        if len(calls) > 3:
            j.cancelled = True
        return real_wait(j)

    monkeypatch.setattr(race, "_wait_idle", wait_three)
    race.run_idle_job(job)
    assert job.aborts == 3 and store.puts == 0 and job.left


def test_a_failed_or_skipped_idle_race_stores_nothing(monkeypatch):
    job, store, state = _idle_harness(monkeypatch, spells = [False])
    monkeypatch.setattr(race, "_race_one", lambda *a, **k: {"skip": "free 1 MiB < 2 MiB"})
    race.run_idle_job(job)
    assert store.puts == 0 and not job.left

    def boom(*a, **k):
        raise RuntimeError("cuDNN error")

    job2, store2, _ = _idle_harness(monkeypatch, spells = [False])
    monkeypatch.setattr(race, "_race_one", boom)
    race.run_idle_job(job2)
    assert store2.puts == 0 and "error" in job2.done["k"]


def test_studio_busy_sees_a_request_in_flight_and_a_running_generation():
    from core.inference import diffusion_gc_settle as settle

    assert race.studio_busy() is False
    settle._work_begin()  # noqa: SLF001 - as HeapSettleMiddleware counts it
    try:
        assert race.studio_busy() is True
    finally:
        settle._work_end()  # noqa: SLF001
    gen = {"on": True}
    check = lambda: gen["on"]  # noqa: E731
    settle.register_busy(check)
    try:
        assert race.studio_busy() is True
        gen["on"] = False
        assert race.studio_busy() is False
    finally:
        settle._BUSY[:] = [r for r in settle._BUSY if r() is not check]  # noqa: SLF001


def test_store_keys_on_the_probe_fingerprint_sources_and_cudnn():
    ns = race._store()  # noqa: SLF001
    assert ns.name == "vae_upsample_fold"
    assert set(ns.sources) >= {
        "diffusion_vae_fold_race.py",
        "diffusion_vae_strips.py",
        "diffusion_vae_fused.py",
    }
    assert "cudnn" in ns.extra()
    from core.inference import diffusion_probe_cache as pc

    assert isinstance(ns, pc.Namespace)


def test_floor_check_passes_the_fold_and_rejects_a_wrong_one(monkeypatch):
    conv = _conv(16, 8, _CPU_DTYPE)
    two_x, fold = race._arms("strips", conv)  # noqa: SLF001
    acc = race._accuracy(conv, two_x, fold, torch.device("cpu"), _CPU_DTYPE, 24)  # noqa: SLF001
    assert acc["within_floor"] and not acc["exact"]
    assert acc["rms"]["fold"] > 0 and acc["rms"]["2x"] > 0
    calls = st._FOLD_CALLS[0]  # noqa: SLF001
    two_x(torch.randn(1, 16, 4, 4, dtype = _CPU_DTYPE))
    assert st._FOLD_CALLS[0] == calls  # noqa: SLF001
    fold(torch.randn(1, 16, 4, 4, dtype = _CPU_DTYPE))
    assert st._FOLD_CALLS[0] == calls + 1  # noqa: SLF001
    # taps off by 2%: outside the floor
    good = st.folded_upsample_weight

    def bad(c):
        w = good(c)
        return (w.float() * 1.02).to(w.dtype)

    monkeypatch.setattr(st, "folded_upsample_weight", bad)
    acc = race._accuracy(conv, two_x, fold, torch.device("cpu"), _CPU_DTYPE, 24)  # noqa: SLF001
    assert not acc["within_floor"]
    assert race.decide(True, acc, {"2x": 10.0, "fold": 5.0}) is False


def test_the_thread_override_only_lives_inside_an_arm():
    conv = _conv(16, 8, torch.bfloat16)
    _, fold = race._arms("strips", conv)  # noqa: SLF001
    fold(torch.randn(1, 16, 4, 4, dtype = torch.bfloat16))
    assert getattr(st._LOCAL, "fold_race", None) is None  # noqa: SLF001


def test_upsample_convs_and_their_1024px_input_sides():
    diffusers = pytest.importorskip("diffusers")
    kl = diffusers.AutoencoderKL(
        block_out_channels = (8, 8, 16, 16),
        down_block_types = ("DownEncoderBlock2D",) * 4,
        up_block_types = ("UpDecoderBlock2D",) * 4,
        layers_per_block = 1,
        norm_num_groups = 4,
        latent_channels = 4,
    )
    got = race.upsample_convs(kl)
    assert [s for _, s in got] == [128, 256, 512]
    assert all(isinstance(c, torch.nn.Conv2d) and c.kernel_size == (3, 3) for c, _ in got)
    wan = diffusers.AutoencoderKLWan(base_dim = 8, z_dim = 4, dim_mult = [1, 2, 2, 2], num_res_blocks = 1)
    got = race.upsample_convs(wan)
    assert [s for _, s in got] == [128, 256, 512]
    assert race.upsample_convs(object()) == []


def test_kl_family_is_not_raced_on_a_card_that_decodes_it_fused(monkeypatch):
    vae = type("AutoencoderKL", (), {"_unsloth_vae_fused_installed": 3, "decoder": object()})()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        race, "_race_device", lambda v, p: (torch.device("cuda", 0), torch.bfloat16)
    )
    monkeypatch.setattr(race, "_today", lambda d: False)
    monkeypatch.setattr(st, "kl_always_on", lambda d: False)
    out = race.prepare_at_load(vae, start = False)
    assert out.get("skip") == "no strip decode by default on this card" and race._JOB[0] is None  # noqa: SLF001


def test_offloaded_conv_is_copied_to_the_race_card():
    conv = _conv(8, 4, torch.float32)
    same = race._device_conv(conv, torch.device("cpu"), torch.float32)  # noqa: SLF001
    assert same is conv
    other = race._device_conv(conv, torch.device("cpu"), torch.bfloat16)  # noqa: SLF001
    assert other is not conv and other.weight.dtype == torch.bfloat16
    assert torch.equal(other.weight.float(), conv.weight.bfloat16().float())


def _calls_in_order(path: Path, func_names: tuple) -> list:
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in func_names:
                found.append((node.lineno, node.func.attr))
    return [n for _, n in sorted(found)]


@pytest.mark.parametrize(
    "module, kick", [("diffusion.py", "maybe_kick"), ("video.py", "maybe_kick_video")]
)
def test_the_load_hook_is_lookup_only_and_nothing_else_calls_the_race(module, kick):
    order = _calls_in_order(_INF / module, ("prepare_at_load", kick))
    assert order[:2] == ["prepare_at_load", kick], order
    callers = [
        p.name
        for p in _INF.glob("*.py")
        if p.name != "diffusion_vae_fold_race.py"
        and "prepare_at_load(" in p.read_text(encoding = "utf-8")
    ]
    assert sorted(callers) == ["diffusion.py", "video.py"]
    src = (_INF / "diffusion_vae_fold_race.py").read_text(encoding = "utf-8")
    body = src[src.index("def prepare_at_load(") : src.index("def _plan(")]
    assert "_race_one(" not in body and "run_idle_job(" not in body
    assert all(
        "_race_one(" not in p.read_text(encoding = "utf-8")
        for p in _INF.glob("*.py")
        if p.name != "diffusion_vae_fold_race.py"
    )


def test_the_race_leaves_the_global_rng_alone():
    torch.manual_seed(1234)
    want = torch.get_rng_state()
    c = race._synthetic_conv(16, 8, True, torch.device("cpu"), torch.bfloat16)  # noqa: SLF001
    assert torch.equal(torch.get_rng_state(), want)
    bound = 1.0 / (16 * 9) ** 0.5
    assert float(c.weight.float().abs().max()) <= bound + 1e-2 and c.bias is not None
    assert c.weight.is_contiguous(memory_format = torch.channels_last)


def test_the_accuracy_check_keeps_a_render_scope_that_starts_inside_it(monkeypatch):
    from core.inference import diffusion_speed as ds

    conv = _conv(16, 8, torch.bfloat16)
    two_x, fold = race._arms("strips", conv)  # noqa: SLF001
    prev = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = True
    render = ds.cudnn_benchmark_scope(True)

    def arm(x):
        render.__enter__()
        return two_x(x)

    try:
        race._accuracy(conv, arm, fold, torch.device("cpu"), torch.bfloat16, 24)  # noqa: SLF001
        assert torch.backends.cudnn.benchmark is True
        render.__exit__(None, None, None)
        assert torch.backends.cudnn.benchmark is True
    finally:
        torch.backends.cudnn.benchmark = prev


def test_studio_busy_sees_a_background_video_job_and_load(monkeypatch):
    from core.inference import diffusion_gc_settle as settle

    monkeypatch.setattr(settle, "_busy", lambda: False)
    loading = types.SimpleNamespace(error = None)
    backend = types.SimpleNamespace(_loading = None)
    state = {"gen": False}
    video = types.SimpleNamespace(generation_in_flight = lambda: state["gen"], _backend = backend)
    monkeypatch.setitem(sys.modules, "core.inference.video", video)
    assert race.studio_busy() is False
    state["gen"] = True
    assert race.studio_busy() is True
    state["gen"] = False
    backend._loading = loading
    assert race.studio_busy() is True
    loading.error = "failed"  # a failed load stays published for its error, but is not work
    assert race.studio_busy() is False


def test_the_strip_arms_defer_the_bias_as_the_decode_does(monkeypatch):
    conv = _conv(16, 8, torch.bfloat16)
    x = torch.randn(1, 16, 6, 6, dtype = torch.bfloat16)
    for arm in race._arms("strips", conv):  # noqa: SLF001
        out, pending = arm(x)
        assert pending is conv.bias
    monkeypatch.setattr(st, "strip_upsample_disabled", lambda: True)
    for arm in race._arms("strips", conv):  # noqa: SLF001
        assert arm(x)[1] is None


def _capture_thread(cg, card, entered, release):
    """A render recording a CUDA graph on ``card`` from another thread; open until ``release`` is set."""
    import threading

    def run():
        try:
            with cg._capturing(card):  # noqa: SLF001
                entered.set()
                release.wait(5.0)
        except cg.CaptureRefused:
            pass

    t = threading.Thread(target = run, daemon = True)
    t.start()
    return t


def test_idle_race_holds_off_a_capture_that_starts_mid_race(monkeypatch):
    """A render that starts capturing while the idle race runs on its card waits for the race: no race device op and
    no empty_cache runs inside the open capture."""
    import threading

    from core.inference import diffusion_cuda_graph as cg

    job, store, state = _idle_harness(monkeypatch, spells = [False])
    entered, release = threading.Event(), threading.Event()
    ops, threads = [], []

    def op(name):
        ops.append((name, cg._CAPTURE_DEPTH))  # noqa: SLF001

    def fake_race(fam, conv, side, device, dtype, sync, abort):
        threads.append(_capture_thread(cg, 0, entered, release))
        entered.wait(0.5)  # a capture can enter at once unless the race holds it off
        op("race")
        return {"fold": True, "ms": {}}

    real_conv = race._synthetic_conv
    monkeypatch.setattr(race, "_synthetic_conv", lambda *a: op("alloc") or real_conv(*a))
    monkeypatch.setattr(race, "_race_one", fake_race)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: op("empty_cache"))
    try:
        race.run_idle_job(job)
        entered.wait(5.0)  # the hold is gone: the capture records now
    finally:
        release.set()
        for t in threads:
            t.join(5.0)
    assert entered.is_set() and [n for n, _ in ops][:2] == ["alloc", "race"]
    assert [o for o in ops if o[1]] == []  # no device op inside the capture window
    assert store.puts == 1


def test_idle_race_launches_nothing_while_a_capture_records_on_its_card(monkeypatch):
    """A capture already recording on the card: the shape is aborted (re-runs later), nothing allocates, races or
    empties the cache; once the capture ends it races and hands memory back with the other cards synced first."""
    from core.inference import diffusion_cuda_graph as cg

    job, store, state = _idle_harness(monkeypatch, spells = [False])
    events = []
    monkeypatch.setattr(race, "_race_one", lambda *a, **k: events.append("race") or {"fold": True})
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: events.append(("empty", cg._CAPTURE_DEPTH))
    )  # noqa: SLF001
    # two initialized cards with memory: the release syncs card 1 first
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda i = None: 1 << 20)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda i = None: events.append(("sync", i)))
    monkeypatch.setattr(cg, "_DEVICE_DEPTH", {0: 1})
    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 1)
    calls = [0]
    real_wait = race._wait_idle

    def three(j):
        calls[0] += 1
        if calls[0] > 3:
            j.cancelled = True
        return real_wait(j)

    monkeypatch.setattr(race, "_wait_idle", three)
    race.run_idle_job(job)
    assert events == [] and job.aborts == 3 and job.left and store.puts == 0
    monkeypatch.setattr(cg, "_DEVICE_DEPTH", {})
    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 0)
    job, store, state = _idle_harness(monkeypatch, spells = [False])
    monkeypatch.setattr(race, "_race_one", lambda *a, **k: events.append("race") or {"fold": True})
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: events.append(("empty", cg._CAPTURE_DEPTH))
    )  # noqa: SLF001
    race.run_idle_job(job)
    assert events == ["race", ("sync", 1), ("empty", 0)] and store.puts == 1
