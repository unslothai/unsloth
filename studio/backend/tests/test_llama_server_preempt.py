# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Server-side KV parking: every slot may use the whole context once llama-server confirms it parks."""

from __future__ import annotations

import ast
import asyncio
import itertools
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import llama_server_preempt as preempt  # noqa: E402
from core.inference.llama_admission import (  # noqa: E402
    LlamaAdmissionQueue,
    llama_admission_config_from_env,
)
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
import routes.inference as inference_mod  # noqa: E402

GIB = 1024**3
_URLS = itertools.count()
_BACKEND = Path(__file__).resolve().parent.parent

PARKING_PROPS = {
    "default_generation_settings": {"n_ctx": 65536},
    "preempt": {"enabled": True, "ram_mib": 12288, "async": False, "notices": 2, "policy": "fcfs"},
}


@pytest.fixture(autouse = True)
def _switch_on(monkeypatch):
    """Unset is auto (the build's markers decide); tests below turn it off explicitly."""
    monkeypatch.delenv(preempt.PREEMPT_ENV, raising = False)
    monkeypatch.delenv(preempt.DSV4_POOL_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_ADMISSION_KV_BUDGET", raising = False)


# The kill switch: each spelling must restore today's behaviour.
_OFF = ["0", "false", "off", "NO", " no "]


def _switch_off(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(preempt.PREEMPT_ENV, raising = False)
    else:
        monkeypatch.setenv(preempt.PREEMPT_ENV, value)


class _Proc:
    def __init__(self, pid = 4242):
        self.pid = pid


def _backend(
    *,
    slots = 4,
    arch = "qwen35",
    props = PARKING_PROPS,
    budget = 65536,
    url = None,
):
    b = types.SimpleNamespace()
    b._process = _Proc()
    b._port = 50000
    b._architecture = arch
    b.effective_parallel_slots = slots
    b._kv_cache_context_total = budget
    b.context_length = budget
    # A fresh queue per backend: id() is reused after GC and queues are process-global.
    b.base_url = url or f"http://preempt-test-{next(_URLS)}"
    b.idle_slot_clearing_active = True
    if props is not None:
        preempt.record_server_preempt(b, props)
    return b


# ---------------------------------------------------------------- gating


class TestGating:
    def test_props_contract(self):
        info = preempt.parse_props_preempt(PARKING_PROPS)
        assert info == preempt.ServerPreempt(enabled = True, ram_mib = 12288, notices = 2, policy = "fcfs")
        assert info.parks

    @pytest.mark.parametrize(
        "raw",
        [
            {"enabled": False, "ram_mib": 4096, "notices": 2},
            {"enabled": True, "ram_mib": 0, "notices": 2},
            # A build that parks without the notices: readers could not see the park.
            {"enabled": True, "ram_mib": 4096},
            {"enabled": True, "ram_mib": 4096, "notices": 1},
            {"enabled": "yes", "ram_mib": 4096, "notices": 2},
        ],
    )
    def test_anything_short_of_a_noticed_park_is_off(self, raw):
        assert not preempt.parse_props_preempt({"preempt": raw}).parks

    def test_an_old_server_without_props_preempt(self):
        assert preempt.parse_props_preempt({"default_generation_settings": {"n_ctx": 4096}}) is None
        assert not preempt.server_confirms_parking(
            _backend(props = {"default_generation_settings": {}})
        )
        assert not preempt.server_confirms_parking(_backend(props = None))

    def test_on_when_this_server_confirms(self):
        assert preempt.server_confirms_parking(_backend())

    @pytest.mark.parametrize("value", _OFF)
    def test_kill_switch_turns_it_off(self, monkeypatch, value):
        b = _backend()
        _switch_off(monkeypatch, value)
        assert not preempt.preempt_switch_on()
        assert not preempt.server_confirms_parking(b)
        # Unset is auto; 1 and other values are auto too.
        for on in (None, "", "1", "true", "ON", " yes ", "2"):
            _switch_off(monkeypatch, on)
            assert preempt.preempt_switch_on()
            assert preempt.server_confirms_parking(b)

    @pytest.mark.parametrize("arch", ["mamba", "mamba2", "rwkv6", "rwkv7", "arwkv7"])
    def test_pure_recurrent_is_gated_off(self, arch):
        # llama-server reports enabled=false for these; the pre-launch plan must agree.
        assert not preempt.server_confirms_parking(_backend(arch = arch))
        caps = {"supports_kv_unified": True}
        assert not preempt.parking_planned(
            caps = caps,
            architecture = arch,
            has_preempt_marker = True,
            has_dsv4_pool_marker = True,
            env = {},
        )

    @pytest.mark.parametrize("arch", ["deepseek4", "deepseek41", "DeepSeek4"])
    def test_deepseek_v4_needs_its_launch_to_have_found_the_row_pool(self, monkeypatch, arch):
        assert not preempt.architecture_gated_off(arch) and preempt.is_dsv4_architecture(arch)
        b = _backend(arch = arch)
        # Props say on, but the launch did not plan DeepSeek parking (no pool marker).
        assert not preempt.server_confirms_parking(b)
        b._preempt_dsv4_pool = True
        assert preempt.server_confirms_parking(b)
        monkeypatch.setenv(preempt.DSV4_POOL_ENV, "0")
        assert not preempt.server_confirms_parking(b)

    def test_one_slot_never_parks(self):
        assert not preempt.server_confirms_parking(_backend(slots = 1))

    def test_keyed_to_the_server_process_not_global(self):
        b = _backend()
        other = _backend(props = {"preempt": {"enabled": False, "ram_mib": 0, "notices": 2}})
        assert preempt.server_confirms_parking(b) and not preempt.server_confirms_parking(other)
        # A relaunch (new process) has not confirmed anything yet.
        b._process = _Proc(pid = 4243)
        assert not preempt.server_confirms_parking(b)
        preempt.record_server_preempt(b, PARKING_PROPS)
        assert preempt.server_confirms_parking(b)

    def test_planned_before_launch(self):
        caps = {"supports_kv_unified": True}
        auto = {}

        def planned(
            arch = "qwen35",
            env = auto,
            has = True,
            pool = False,
            caps = caps,
            resident = True,
            **kw,
        ):
            return preempt.parking_planned(
                caps = caps,
                architecture = arch,
                has_preempt_marker = has,
                has_dsv4_pool_marker = pool,
                has_resident_marker = resident,
                env = env,
                **kw,
            )

        assert planned()
        assert planned(env = {preempt.PREEMPT_ENV: "1"})
        # Parking without the resident-window pins frees no VRAM: dormant unless forced on.
        assert not planned(resident = False)
        assert planned(resident = False, env = {preempt.PREEMPT_ENV: "1"})
        assert not planned(resident = False, env = {preempt.PREEMPT_ENV: "0"})
        assert not planned(env = {preempt.PREEMPT_ENV: "off"})
        assert not planned(has = False)
        assert not planned(has = False, env = {preempt.PREEMPT_ENV: "1"})
        assert not planned(env = {preempt.PREEMPT_ENV: "0"})
        assert not planned(caps = {"supports_kv_unified": False})
        assert not planned(extra_args = ["--preempt-ram", "0"])
        assert not planned(extra_args = ["--no-kv-unified"])
        for arch in ("deepseek4", "deepseek41"):
            assert not planned(arch)
            assert planned(arch, pool = True)
            assert not planned(arch, has = False, pool = True)
            assert not planned(arch, pool = True, env = {preempt.DSV4_POOL_ENV: "0"})
            assert planned(arch, pool = True, env = {preempt.DSV4_POOL_ENV: "1"})
            assert not planned(arch, pool = True, env = {preempt.PREEMPT_ENV: "0"})
        assert preempt.extra_args_preempt_ram(["--preempt-ram=-1"]) == -1

    def test_props_readback_records_preempt_per_process(self, monkeypatch):
        inst = LlamaCppBackend.__new__(LlamaCppBackend)
        inst._port = 51234
        inst._process = _Proc()
        inst._api_key = None
        inst._stdout_lines = []
        inst._effective_context_length = 65536
        inst._context_length = 262144
        inst._effective_parallel_slots = 4
        inst._kv_cache_unified = True
        inst._kv_cache_context_total = None
        inst._architecture = "qwen35"
        monkeypatch.setattr(inst, "_query_server_props", lambda: dict(PARKING_PROPS))
        inst._reconcile_effective_ctx_with_server()
        assert preempt.server_confirms_parking(inst)
        # The window each slot is served is the whole pool, never C/N.
        assert inst.context_length == 65536 and inst._kv_cache_context_total == 65536


# ------------------------------------------------------- admission by slots


def _reserve_n(backend, n, tokens):
    """Which of n reservations were granted at once, and the KV committed; then releases them all,
    since admission queues are process-global and held leases would leak into other tests."""

    async def scenario():
        held = []
        for _ in range(n):
            reservation, _config = inference_mod._openai_llama_admission_reserve(
                request = None, llama_backend = backend, tokens = tokens
            )
            held.append((reservation, reservation.lease_nowait()))
        committed = inference_mod.get_llama_admission_queue(backend.base_url).snapshot().committed
        for reservation, lease in held:
            if lease is not None:
                lease.release()
            else:
                reservation.cancel()
        return [lease is not None for _, lease in held], committed

    return asyncio.run(scenario())


class TestAdmissionBySlots:
    @pytest.mark.parametrize("value", _OFF)
    def test_config_drops_the_kv_budget_only_for_a_parking_server(self, monkeypatch, value):
        assert inference_mod._llama_admission_config_for(_backend()).kv_budget is False
        assert inference_mod._llama_admission_config_for(_backend(props = None)).kv_budget is True
        _switch_off(monkeypatch, value)
        assert (
            inference_mod._llama_admission_config_for(_backend())
            == llama_admission_config_from_env()
        )

    def test_every_slot_admits_a_full_context_request(self):
        granted, committed = _reserve_n(_backend(), 4, tokens = 60000)
        assert granted == [True] * 4 and committed == 0

    def test_fair_share_kept_without_parking(self):
        granted, committed = _reserve_n(_backend(props = None), 2, tokens = 60000)
        assert granted == [True, False] and committed == 60000

    @pytest.mark.parametrize("value", _OFF)
    def test_switch_off_restores_the_fair_share(self, monkeypatch, value):
        _switch_off(monkeypatch, value)
        granted, _ = _reserve_n(_backend(), 2, tokens = 60000)
        assert granted == [True, False]

    @pytest.mark.parametrize("value", ["0", "off"])
    @pytest.mark.parametrize(
        "props",
        [
            PARKING_PROPS,
            {"preempt": {"enabled": False, "ram_mib": 0, "notices": 2, "policy": "fcfs"}},
            {"preempt": {"enabled": True, "ram_mib": -1, "notices": 2, "policy": "fcfs"}},
        ],
        ids = ["parks", "disabled", "unlimited"],
    )
    def test_switch_off_admission_is_identical_to_a_server_without_preempt(
        self, monkeypatch, value, props
    ):
        """Every admission decision with the switch off equals main's (a server with no /props.preempt)."""
        _switch_off(monkeypatch, value)
        payload = types.SimpleNamespace(
            messages = [{"role": "user", "content": "hi " * 3000}],
            max_tokens = None,
            max_completion_tokens = None,
        )

        def decisions(b):
            return (
                inference_mod._llama_admission_config_for(b),
                inference_mod._openai_llama_admission_can_yield(b),
                inference_mod._openai_llama_admission_estimate(
                    request = None, llama_backend = b, payload = payload
                ),
                inference_mod._openai_llama_admission_estimate(
                    request = None, llama_backend = b, payload = payload, tool_loop = True
                ),
                _reserve_n(b, 4, tokens = 30000),
                _reserve_n(b, 4, tokens = 10),
            )

        assert decisions(_backend(props = props)) == decisions(_backend(props = None))
        if props is PARKING_PROPS:
            # Sensitivity: the same comparison with the switch on does see the parking server.
            monkeypatch.setenv(preempt.PREEMPT_ENV, "1")
            assert decisions(_backend(props = props)) != decisions(_backend(props = None))

    def test_server_reporting_disabled_keeps_the_fair_share(self):
        """Switch on, but /props.preempt.enabled is false (old build, DeepSeek-V4, recurrent, 1 slot)."""
        off = {"preempt": {"enabled": False, "ram_mib": 0, "notices": 2, "policy": "fcfs"}}
        assert _reserve_n(_backend(props = off), 2, tokens = 60000) == _reserve_n(
            _backend(props = None), 2, tokens = 60000
        )
        assert inference_mod._llama_admission_config_for(_backend(props = off)).kv_budget is True

    def test_slots_still_bound_admission(self):
        granted, _ = _reserve_n(_backend(slots = 2), 3, tokens = 10)
        assert granted == [True, True, False]

    def test_no_share_clamp_in_the_charge(self):
        payload = types.SimpleNamespace(
            messages = [{"role": "user", "content": "hi " * 2000}],
            max_tokens = None,
            max_completion_tokens = None,
        )
        kw = dict(budget = 65536, capacity = 4, context_window = 65536)
        assert (
            inference_mod._openai_llama_admission_tokens(payload, server_parks = True, **kw) is None
        )
        assert (
            inference_mod._openai_llama_admission_tokens(
                payload, server_parks = True, tool_loop = True, **kw
            )
            is None
        )
        # Without parking the tool loop is charged at least the C/N share, as today.
        assert (
            inference_mod._openai_llama_admission_tokens(payload, tool_loop = True, **kw)
            >= 65536 // 4
        )

    def test_studio_does_not_repark_beside_a_parking_server(self):
        assert inference_mod._openai_llama_admission_can_yield(_backend()) is False
        assert inference_mod._openai_llama_admission_can_yield(_backend(props = None)) is True

    def test_tool_rounds_two_plus_are_not_recosted(self):
        calls = []

        class _Lease:
            def recost_waiting(self, *a, **k):
                calls.append((a, k))

        reservation = types.SimpleNamespace(lease_nowait = lambda: _Lease())
        payload = types.SimpleNamespace()
        conversation = [{"role": "user", "content": "x " * 30000}]
        for backend, expected in ((_backend(), 0), (_backend(props = None), 1)):
            backend.is_vision = False
            inference_mod._openai_llama_admission_recost(
                reservation,
                conversation,
                request = None,
                llama_backend = backend,
                payload = payload,
                output_tokens = 30000,
            )
            assert len(calls) == expected


# ---------------------------------------------- forwarded max_tokens per route

_FORWARD_FILES = (
    "routes/inference.py",
    "core/inference/llama_cpp.py",
    "core/inference/studio_tool_loop.py",
    "core/inference/chat_generation_runs.py",
)
_SLOT_NAMES = {
    "share",
    "capacity",
    "effective_parallel_slots",
    "n_parallel",
    "_kv_cache_context_total",
}


def _max_tokens_values(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value in ("max_tokens", "n_predict")
                ):
                    yield node.lineno, node.value
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value in ("max_tokens", "n_predict"):
                    yield node.lineno, value
        elif isinstance(node, ast.keyword) and node.arg in ("max_tokens", "n_predict"):
            yield getattr(node.value, "lineno", 0), node.value


def test_no_forwarded_max_tokens_is_a_slot_share():
    """Every route (chat, completions, passthrough, tool rounds 2+): the cap sent to llama-server never
    reads the slot count or divides the pool, so a parked server can serve each user all of C."""
    bad = []
    for rel in _FORWARD_FILES:
        path = _BACKEND / rel
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding = "utf-8"))
        for lineno, value in _max_tokens_values(tree):
            for sub in ast.walk(value):
                name = (
                    sub.id
                    if isinstance(sub, ast.Name)
                    else sub.attr
                    if isinstance(sub, ast.Attribute)
                    else None
                )
                if name in _SLOT_NAMES:
                    bad.append(f"{rel}:{lineno} reads {name}")
    assert not bad, bad


@pytest.mark.parametrize("parks", [True, False])
def test_forwarded_default_is_the_whole_window(monkeypatch, parks):
    """The default a route forwards (completions, passthrough chat, tool rounds) is context_length:
    under --kv-unified that is C at any slot count, parking or not."""
    inst = LlamaCppBackend.__new__(LlamaCppBackend)
    inst._port, inst._process, inst._api_key, inst._stdout_lines = 1, _Proc(), None, []
    inst._effective_context_length, inst._context_length = 65536, 262144
    inst._effective_parallel_slots, inst._kv_cache_unified = 4, True
    inst._kv_cache_context_total, inst._architecture = None, "qwen35"
    props = dict(PARKING_PROPS) if parks else {"default_generation_settings": {"n_ctx": 65536}}
    monkeypatch.setattr(inst, "_query_server_props", lambda: props)
    inst._reconcile_effective_ctx_with_server()
    assert inst.context_length == 65536
    assert preempt.server_confirms_parking(inst) is parks


# ------------------------------------------------------------ notice parsing


class TestNotices:
    @pytest.mark.parametrize(
        "line, expected",
        [
            (": preempted", ("preempted", None)),
            (": resumed 1", ("resumed", 1)),
            (":recomputed\r\n", ("recomputed", None)),
            (b": preempt-keepalive\n", ("preempt-keepalive", None)),
            (": resumed 0", ("resumed", 0)),
            (": admission-wait", None),
            ('data: {"content": ": preempted"}', None),
            (": preempted by me", None),
            ("", None),
        ],
    )
    def test_parse(self, line, expected):
        assert preempt.parse_notice(line) == expected

    def test_notices_never_reach_text_json_or_tool_arguments(self):
        deltas = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"q": '}}]}}
                ]
            },
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"x"}'}}]}}
                ]
            },
        ]
        wire = (
            f"data: {json.dumps(deltas[0])}\n\n: preempted\n\n: preempt-keepalive\n\n"
            f"data: {json.dumps(deltas[1])}\n\n: resumed\n\n: recomputed\n\n"
            f"data: {json.dumps(deltas[2])}\n\ndata: [DONE]\n\n"
        )
        # Split everywhere a socket might.
        pieces = [wire[i : i + 7] for i in range(0, len(wire), 7)]
        events = [e for e in "".join(pieces).split("\n\n") if e]
        payloads = [LlamaCppBackend._sse_event_payload(e) for e in events]
        text = "".join(
            p["choices"][0]["delta"].get("content", "") for p in payloads if p is not None
        )
        args = "".join(
            p["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
            for p in payloads
            if p is not None and "tool_calls" in p["choices"][0]["delta"]
        )
        assert text == "Hello" and json.loads(args) == {"q": "x"}

    def test_observe_handles_split_chunks(self):
        clock = [0.0]
        park = preempt.ParkGrace(enabled = True, clock = lambda: clock[0])
        # A notice still arriving is not output either.
        assert park.observe(": pree") is True and not park.parked
        assert park.observe("mpted\n\n") is True and park.parked and park.parks == 1
        assert park.observe('data: {"x": 1}\n\n: preempt-keepalive\n\n') is False
        assert park.observe(": resumed\n\n: recomputed\n\n") is True
        assert not park.parked and park.recomputes == 1


# -------------------------------------------------------------- park grace


class TestParkGraceClock:
    def test_pauses_and_caps_each_park(self):
        clock = [0.0]
        park = preempt.ParkGrace(enabled = True, clock = lambda: clock[0])
        park.observe(": preempted\n\n")
        clock[0] = 100.0
        assert park.paused_s() == 100.0
        park.observe(": resumed\n\n")
        clock[0] = 5000.0
        assert park.paused_s() == 100.0
        park.observe(": preempted\n\n")
        clock[0] = 9000.0
        assert park.paused_s() == 100.0 + preempt.PARK_GRACE_CAP_S

    def test_keepalive_alone_counts_as_parked(self):
        clock = [10.0]
        park = preempt.ParkGrace(enabled = True, clock = lambda: clock[0])
        assert park.observe(": preempt-keepalive\n\n") is True
        clock[0] = 40.0
        assert park.paused_s() == 30.0

    @pytest.mark.parametrize("value", _OFF)
    def test_switch_off_disables(self, monkeypatch, value):
        _switch_off(monkeypatch, value)
        park = preempt.ParkGrace()
        assert park.observe(": preempted\n\n") is False and park.paused_s() == 0.0


class _FakeResponse:
    def __init__(self, clock, chunks):
        self._clock = clock
        self._chunks = chunks
        self.request = types.SimpleNamespace(extensions = {"timeout": {}})
        self.closed = False

    def iter_text(self):
        for at, text in self._chunks:
            self._clock[0] = at
            yield text

    def close(self):
        self.closed = True


def _data(content):
    return f'data: {json.dumps({"choices": [{"delta": {"content": content}}]})}\n\n'


@pytest.fixture
def fake_clock(monkeypatch):
    clock = [0.0]
    fake = types.SimpleNamespace(monotonic = lambda: clock[0], time = lambda: clock[0])
    monkeypatch.setattr(lc, "time", fake)
    monkeypatch.setattr(inference_mod, "time", fake)
    monkeypatch.setattr(preempt, "time", fake)
    return clock


def _drain_sync(clock, chunks, deadline):
    resp = _FakeResponse(clock, chunks)
    return "".join(LlamaCppBackend._iter_text_cancellable(resp, first_token_deadline = deadline))


def _drain_async(clock, chunks, deadline):
    async def gen():
        for at, text in chunks:
            clock[0] = at
            yield text

    async def run():
        out = []
        async for item in inference_mod._aiter_llama_stream_items(
            gen(), first_token_deadline = deadline, post_first_item_read_timeout_s = 120.0
        ):
            out.append(item)
        return "".join(out)

    return asyncio.run(run())


_PREFILL_PARK = [
    (5.0, ": preempted\n\n"),
    (20.0, ": preempt-keepalive\n\n"),
    (40.0, ": preempt-keepalive\n\n"),
    (50.0, ": resumed\n\n"),
    (52.0, _data("hi")),
]


def _sse_lines(chunks):
    """What aiter_sse_lines yields: one item per line, terminators stripped."""
    return [(at, line) for at, text in chunks for line in text.split("\n")[:-1]]


@pytest.mark.parametrize("track", [True, False])
def test_line_mode_reader_stops_the_first_token_timer(fake_clock, track):
    chunks = [(5.0, ": preempted\n\n")]
    chunks += [(float(t), ": preempt-keepalive\n\n") for t in range(7, 50, 2)]
    chunks += [(50.0, ": resumed\n\n"), (52.0, _data("hi"))]

    async def gen():
        for at, line in _sse_lines(chunks):
            fake_clock[0] = at
            yield line

    async def run():
        out = []
        async for item in inference_mod._aiter_llama_stream_items(
            gen(),
            first_token_deadline = 10.0,
            track_prefill_progress = track,
            post_first_item_read_timeout_s = 120.0,
        ):
            out.append(item)
        return out

    assert any("hi" in item for item in asyncio.run(run()))


def test_observe_line_tracks_whole_lines():
    park = preempt.ParkGrace(enabled = True)
    assert park.observe_line('data: {"x": 1}') is False
    assert park.observe_line("") is False
    assert park.observe_line(": preempted") is True and park.parked
    assert park.observe_line("") is True
    assert park.observe_line(": resumed") is True and not park.parked


@pytest.mark.parametrize("drain", [_drain_sync, _drain_async], ids = ["sync", "async"])
class TestParkGraceReaders:
    def test_first_token_timer_stops_while_parked(self, fake_clock, drain):
        out = drain(fake_clock, _PREFILL_PARK, deadline = 10.0)
        assert "hi" in out

    @pytest.mark.parametrize("value", ["0", "off"])
    def test_switch_off_keeps_todays_first_token_timeout(
        self, fake_clock, monkeypatch, drain, value
    ):
        _switch_off(monkeypatch, value)
        if drain is _drain_async:
            # Today the relay counts any first line as its first item, notices included.
            assert "hi" in drain(fake_clock, _PREFILL_PARK, deadline = 10.0)
            return
        with pytest.raises(httpx.ReadTimeout):
            drain(fake_clock, _PREFILL_PARK, deadline = 10.0)

    def test_first_token_park_is_capped(self, fake_clock, drain):
        chunks = [(5.0, ": preempted\n\n")] + [
            (float(t), ": preempt-keepalive\n\n") for t in range(100, 2400, 100)
        ]
        with pytest.raises(httpx.ReadTimeout, match = "first token"):
            drain(fake_clock, chunks, deadline = 10.0)
        assert 1810.0 <= fake_clock[0] <= 1900.0

    def test_stall_timer_stops_while_parked_and_is_capped(self, fake_clock, drain):
        ok = [(1.0, _data("a")), (2.0, ": preempted\n\n")]
        ok += [(float(t), ": preempt-keepalive\n\n") for t in range(100, 1700, 100)]
        ok += [(1700.0, ": resumed\n\n"), (1701.0, _data("b"))]
        assert "b" in drain(fake_clock, ok, deadline = 1000.0)
        fake_clock[0] = 0.0
        stuck = [(1.0, _data("a")), (2.0, ": preempted\n\n")]
        stuck += [(float(t), ": preempt-keepalive\n\n") for t in range(100, 2600, 100)]
        with pytest.raises(httpx.ReadTimeout, match = "mid-response"):
            drain(fake_clock, stuck, deadline = 1000.0)
        assert 1922.0 <= fake_clock[0] <= 2000.0


_PROGRESS = 'data: {"choices": [], "prompt_progress": {"processed": 512}}\n\n'
_PARK_THEN_PROGRESS = [(1.0, ": preempted\n\n")]
_PARK_THEN_PROGRESS += [(float(t), ": preempt-keepalive\n\n") for t in range(20, 101, 20)]
_PARK_THEN_PROGRESS += [(101.0, ": resumed\n\n"), (102.0, _PROGRESS)]


@pytest.fixture
def renewing_clock(fake_clock, monkeypatch):
    renew = lambda *a, **k: fake_clock[0] + 10.0  # noqa: E731
    monkeypatch.setattr(lc, "start_first_token_wait", renew)
    monkeypatch.setattr(inference_mod, "start_first_token_wait", renew)
    return fake_clock


def test_a_renewed_first_token_deadline_drops_earlier_park_credit_sync(renewing_clock):
    class _Stalls(_FakeResponse):
        def iter_text(self):
            yield from super().iter_text()
            self._clock[0] = 150.0
            raise httpx.ReadTimeout("idle")

    resp = _Stalls(renewing_clock, _PARK_THEN_PROGRESS)
    # Past the renewed deadline the reader re-raises the read timeout; within it, it would read on.
    with pytest.raises(httpx.ReadTimeout):
        "".join(LlamaCppBackend._iter_text_cancellable(resp, first_token_deadline = 11.0))


def test_a_renewed_first_token_deadline_drops_earlier_park_credit_async(renewing_clock):
    chunks = _PARK_THEN_PROGRESS + [(150.0, 'data: {"choices": []}\n\n')]

    async def gen():
        for at, text in chunks:
            renewing_clock[0] = at
            yield text

    async def run():
        async for _ in inference_mod._aiter_llama_stream_items(
            gen(), first_token_deadline = 11.0, track_prefill_progress = True
        ):
            pass

    with pytest.raises(httpx.ReadTimeout, match = "first token"):
        asyncio.run(run())


def _split_keepalives(end):
    chunks = [(1.0, _data("a")), (2.0, ": preempted\n\n")]
    for t in range(100, end, 100):
        chunks += [(float(t), ": preempt-"), (t + 0.5, "keepalive\n\n")]
    return chunks


def test_split_keepalives_never_reset_the_stall_clock_sync(fake_clock):
    with pytest.raises(httpx.ReadTimeout, match = "mid-response"):
        _drain_sync(fake_clock, _split_keepalives(2600), deadline = 1000.0)
    assert fake_clock[0] <= 2000.0


def test_split_keepalives_never_reset_the_stall_clock_async_bytes(fake_clock):
    chunks = [(at, text.encode()) for at, text in _split_keepalives(2600)]
    with pytest.raises(httpx.ReadTimeout, match = "mid-response"):
        _drain_async(fake_clock, chunks, deadline = 1000.0)
    assert fake_clock[0] <= 2000.0


def test_a_notice_fragment_is_not_output():
    park = preempt.ParkGrace(enabled = True)
    assert park.observe(": preempt-") is True
    assert park.observe("keepalive\n\n") is True and park.parked
    assert park.observe('data: {"x": 1}\n\n: pre') is False


# ---------------------------------------------------------- --preempt-ram sizing


class TestPreemptRamSizing:
    def test_need_is_pool_plus_draft_plus_margin_per_slot(self):
        mib = preempt.preempt_ram_mib(
            target_pool_bytes = 2 * GIB,
            draft_pool_bytes = GIB // 2,
            slots = 4,
            available_mib = 64 * 1024,
            total_mib = 128 * 1024,
        )
        assert mib == (2048 + 512 + 64) * 4

    def test_host_bound_after_offloaded_experts(self):
        mib = preempt.preempt_ram_mib(
            target_pool_bytes = 2 * GIB,
            draft_pool_bytes = GIB // 2,
            slots = 4,
            available_mib = 64 * 1024,
            total_mib = 128 * 1024,
            expert_host_bytes = 40 * GIB,
        )
        avail = 24 * 1024
        assert mib == min(int(avail * 0.25), avail - int(128 * 1024 * 0.15))

    def test_small_hosts(self):
        kw = dict(target_pool_bytes = GIB, draft_pool_bytes = 0, slots = 4)
        assert preempt.preempt_ram_mib(available_mib = 6144, total_mib = 8192, **kw) == 1536
        assert preempt.preempt_ram_mib(available_mib = 4096, total_mib = 8192, **kw) == 0
        kw["target_pool_bytes"] = 4 * GIB
        assert preempt.preempt_ram_mib(available_mib = None, total_mib = None, **kw) == 8192

    @pytest.mark.parametrize("draft", [0, GIB])
    def test_a_budget_below_one_full_cache_turns_parking_off(self, draft):
        kw = dict(target_pool_bytes = 4 * GIB - draft, draft_pool_bytes = draft, slots = 4)
        one = 4096 + preempt.PREEMPT_RAM_SLOT_MARGIN_MIB

        def budget(bound):
            return preempt.preempt_ram_mib(available_mib = 4 * bound, total_mib = 32 * 1024, **kw)

        assert budget(one) == one
        assert budget(one - 1) == 0
        assert budget(1536) == 0

    @pytest.mark.parametrize("readable", [True, False])
    def test_a_budget_for_fewer_chats_than_slots_turns_parking_off(self, readable):
        """Four slots need three full caches in host RAM, or a short chat waits until another one ends."""
        one = 2048 + preempt.PREEMPT_RAM_SLOT_MARGIN_MIB

        def budget(bound, **kw):
            ram = dict(available_mib = 4 * bound, total_mib = 32 * 1024)
            return preempt.preempt_ram_mib(
                target_pool_bytes = 2 * GIB,
                draft_pool_bytes = 0,
                slots = 4,
                **(
                    ram if readable else dict(available_mib = None, total_mib = None, unsized_mib = bound)
                ),
                **kw,
            )

        assert budget(3 * one, every_slot = True) == 3 * one
        assert budget(3 * one - 1, every_slot = True) == 0
        assert budget(3 * one - 1) == 3 * one - 1

    def test_a_drafters_weights_are_no_part_of_a_full_cache(self):
        kw = dict(target_pool_bytes = 3 * GIB, draft_pool_bytes = 2 * GIB, slots = 2)
        host = dict(available_mib = 4 * 4096, total_mib = 32 * 1024)
        assert preempt.preempt_ram_mib(**kw, **host) == 0
        assert preempt.preempt_ram_mib(**kw, **host, draft_kv_bytes = 0) == 4096
        assert preempt.preempt_ram_mib(**kw, **host, draft_kv_bytes = GIB) == 0

    def test_unreadable_ram_needs_one_full_cache_too(self):
        def budget(gib):
            return preempt.preempt_ram_mib(
                target_pool_bytes = gib * GIB,
                draft_pool_bytes = 0,
                slots = 4,
                available_mib = None,
                total_mib = None,
            )

        assert budget(7) == 8192
        assert budget(8) == 0

    def test_an_unpriced_cache_keeps_the_host_bound(self):
        kw = dict(target_pool_bytes = 0, draft_pool_bytes = 0, slots = 2)
        assert preempt.preempt_ram_mib(available_mib = 16384, total_mib = 16384, **kw) == 4096

    def test_launch_budget_subtracts_the_prompt_cache(self, monkeypatch):
        inst = LlamaCppBackend.__new__(LlamaCppBackend)
        inst._speculative_type = None
        inst._host_peak_estimate_bytes = None
        inst._last_fit_spill_bytes = 10 * GIB
        inst._estimate_kv_cache_bytes = lambda n, ct, n_parallel = 1, kv_unified = True, **k: 8 * GIB
        inst._available_system_memory_mib = lambda: 64 * 1024
        inst._host_memory_capacity_mib = lambda: 128 * 1024

        def budget(prompt_cache_bytes):
            return inst._preempt_ram_for_launch(
                65536, cache_type_kv = None, n_parallel = 4, prompt_cache_bytes = prompt_cache_bytes
            )

        # Host bound = 25% of what the spilled experts and the prompt cache leave.
        assert budget(0) == int((64 - 10) * 1024 * 0.25)
        assert budget(8 * GIB) == int((64 - 18) * 1024 * 0.25)
        # Unbounded --cache-ram -1: one full-context state.
        assert budget(None) == budget(8 * GIB)
        # The MoE-cache peak already carries the prompt cache growth: not paid twice.
        inst._host_peak_estimate_bytes = 10 * GIB
        assert budget(8 * GIB) == budget(0) == int((64 - 10) * 1024 * 0.25)

    def test_launch_argv_prices_the_emitted_cache_ram(self):
        src = (_BACKEND / "core/inference/llama_cpp.py").read_text(encoding = "utf-8")
        at = src.index("return self._preempt_ram_for_launch(")
        assert "prompt_cache_bytes = _prompt_cache_host_bytes(" in src[at : at + 800]

    def test_one_slot_books_nothing(self):
        assert (
            preempt.preempt_ram_mib(
                target_pool_bytes = GIB,
                draft_pool_bytes = 0,
                slots = 1,
                available_mib = 64 * 1024,
                total_mib = 64 * 1024,
            )
            == 0
        )


# ------------------------------------------- slot count kept (launch planner)

import test_embedded_mtp_ctx_and_reasoning_slots as slots_mod  # noqa: E402
import test_llama_cpp_placement as placement  # noqa: E402
from test_llama_cpp_placement import (  # noqa: E402, F401 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)


def _spilled_with_caps(
    tmp_path,
    monkeypatch,
    preempt_caps: bool,
    extra_args = None,
    priced = None,
    dsv4_pool: bool = False,
):
    """``preempt_caps`` / ``dsv4_pool``: the bundled build carries each marker (probe faked, the
    fixture's server is not a real file)."""
    monkeypatch.setattr(
        lc,
        "_server_preempt_markers",
        lambda _binary: (preempt_caps, preempt_caps and dsv4_pool, preempt_caps),
    )
    monkeypatch.setattr(lc.LlamaCppBackend, "_parking_measured", lambda *_: True)

    orig_launch = placement._launch

    def launch(backend, gguf, **kw):
        if extra_args is not None:
            kw["extra_args"] = list(extra_args)
        if priced is not None:
            kv = backend._estimate_kv_cache_bytes

            def recording(
                n,
                *a,
                n_parallel = 1,
                **k,
            ):
                priced.append(n_parallel)
                return kv(n, *a, n_parallel = n_parallel, **k)

            backend._estimate_kv_cache_bytes = recording
        return orig_launch(backend, gguf, **kw)

    monkeypatch.setattr(placement, "_launch", launch)
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: 128 * 1024)
    )
    return slots_mod._spilled(tmp_path)


@pytest.fixture
def _floor_case(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "off")
    monkeypatch.setenv(lc._MOE_SPILL_SLOTS_ENV, "off")
    monkeypatch.setattr(lc, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    placement._ubatch_sized_compute_buffer(monkeypatch, 1.5)


def test_a_parking_build_keeps_todays_slot_floor(
    tmp_path, monkeypatch, _moe_cache_host, _floor_case
):
    """Parking never changes today's slot choice (a single user's context and settings ride on it): the
    floor still cuts 4 slots to 2, and the 2 slots park."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, today = _spilled_with_caps(tmp_path / "a", monkeypatch, preempt_caps = False)
    _, result = _spilled_with_caps(tmp_path / "b", monkeypatch, preempt_caps = True)
    assert placement._launched(result, "--parallel") == "2", result["cmd"]
    assert int(placement._launched(result, "--preempt-ram")) > 0
    assert "--kv-unified" in result["cmd"]
    assert placement._launched(result, "-c") == placement._launched(today, "-c")


def test_parking_is_on_only_where_it_was_measured(monkeypatch):
    backend = object.__new__(lc.LlamaCppBackend)

    exists = lc.os.path.exists

    def measured(
        linux,
        backends,
        rocm = False,
        wsl = False,
        arch = "gemma4",
    ):
        backend._architecture = arch
        monkeypatch.setattr(lc.os.path, "exists", lambda p: wsl if p == "/dev/dxg" else exists(p))
        monkeypatch.setattr(lc, "_x86_64_linux", lambda: linux)
        monkeypatch.setattr(lc.LlamaCppBackend, "_installed_ggml_backends", lambda *_: backends)
        monkeypatch.setattr(lc.LlamaCppBackend, "_llama_server_runs_on_rocm", lambda *_: rocm)
        return backend._parking_measured("llama-server")

    assert measured(True, {"cuda", "base"})
    assert not measured(False, {"cuda"})
    assert not measured(True, {"hip"})
    assert not measured(True, {"cuda"}, rocm = True)
    assert not measured(True, {"cuda"}, wsl = True)
    assert not measured(True, {"vulkan"}) and not measured(True, {"base"})
    for arch in ("qwen35", "qwen35moe", "qwen4exp", "inkling2", "deepseek41", "gemma3", None):
        assert not measured(True, {"cuda"}, arch = arch)


def test_without_parking_the_floor_still_cuts(tmp_path, monkeypatch, _moe_cache_host, _floor_case):
    _, result = _spilled_with_caps(tmp_path, monkeypatch, preempt_caps = False)
    assert placement._launched(result, "--parallel") == "2", result["cmd"]
    assert "--preempt-ram" not in result["cmd"]


@pytest.mark.parametrize("value", ["0", "off"])
def test_switch_off_launch_is_todays(tmp_path, monkeypatch, _moe_cache_host, _floor_case, value):
    """Kill switch: a build carrying the markers gets main's argv, slot floor included."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _switch_off(monkeypatch, value)
    # A build without the markers is what main launches against.
    _, today = _spilled_with_caps(tmp_path / "a", monkeypatch, preempt_caps = False)
    _, off = _spilled_with_caps(tmp_path / "b", monkeypatch, preempt_caps = True)
    assert placement._launched(off, "--parallel") == "2", off["cmd"]
    assert "--preempt-ram" not in off["cmd"]

    def norm(cmd):
        out = [
            str(a).replace(str(tmp_path / "b"), "T").replace(str(tmp_path / "a"), "T") for a in cmd
        ]
        for flag in ("--port", "--api-key-file"):
            if flag in out:
                out[out.index(flag) + 1] = flag.upper()
        return out

    assert norm(off["cmd"]) == norm(today["cmd"])


def test_gated_architecture_keeps_the_floor(tmp_path, monkeypatch, _moe_cache_host, _floor_case):
    # The planner's architecture gate (DeepSeek-V4 in production) applied to this fixture's model.
    monkeypatch.setattr(preempt, "architecture_gated_off", lambda arch: True)
    _, result = _spilled_with_caps(tmp_path, monkeypatch, preempt_caps = True)
    assert placement._launched(result, "--parallel") == "2", result["cmd"]
    assert "--preempt-ram" not in result["cmd"]


def test_no_host_ram_to_park_keeps_the_floor(tmp_path, monkeypatch, _moe_cache_host, _floor_case):
    monkeypatch.setattr(preempt, "host_can_park", lambda available_mib, total_mib: False)
    _, result = _spilled_with_caps(tmp_path, monkeypatch, preempt_caps = True)
    assert placement._launched(result, "--parallel") == "2", result["cmd"]
    assert "--preempt-ram" not in result["cmd"]


def test_a_user_preempt_ram_zero_opts_out(tmp_path, monkeypatch, _moe_cache_host, _floor_case):
    _, result = _spilled_with_caps(
        tmp_path, monkeypatch, preempt_caps = True, extra_args = ["--preempt-ram", "0"]
    )
    assert placement._launched(result, "--parallel") == "2", result["cmd"]


def test_a_parking_launch_never_asks_for_recompute(
    tmp_path, monkeypatch, _moe_cache_host, _floor_case
):
    """Swap parks only: neither the argv nor the child env carries --preempt-recompute, even when the user's
    extras or environment do."""
    monkeypatch.setenv("LLAMA_ARG_PREEMPT_RECOMPUTE", "1")
    _, result = _spilled_with_caps(
        tmp_path, monkeypatch, preempt_caps = True, extra_args = ["--preempt-recompute"]
    )
    assert int(placement._launched(result, "--preempt-ram")) > 0
    assert "--preempt-recompute" not in result["cmd"]
    assert "LLAMA_ARG_PREEMPT_RECOMPUTE" not in (result.get("env") or {})
