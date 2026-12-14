# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Denoiser CUDA-graph tests run on a fake torch; only the last test uses real torch and needs CUDA."""

from __future__ import annotations

import contextlib
import inspect
import json
import sys
import threading
import types
import weakref

import pytest

from core.inference import diffusion_cuda_graph as cg


def _contiguous_stride(shape) -> tuple:
    stride: list = []
    acc = 1
    for dim in reversed(shape):
        stride.append(acc)
        acc *= dim
    return tuple(reversed(stride))


class _FakeTensor:
    """Everything the layer touches on a tensor: shape, stride(), dtype, device, copy_, clone."""

    def __init__(
        self,
        shape = (1, 4),
        *,
        dtype = "bfloat16",
        device_type = "cuda",
        device_index = 0,
        stride = None,
        value = None,
        tag = "in",
    ):
        self.shape = tuple(shape)
        self._stride = tuple(stride) if stride is not None else _contiguous_stride(self.shape)
        self.dtype = dtype
        self.device = types.SimpleNamespace(type = device_type, index = device_index)
        self.value = value
        self.tag = tag
        self.copied_from: list = []
        self.clone_of = None

    def stride(self):
        return self._stride

    def copy_(self, src):
        self.copied_from.append(src)
        self.value = src.value
        return self

    def clone(self):
        out = _FakeTensor(
            self.shape,
            dtype = self.dtype,
            device_type = self.device.type,
            device_index = self.device.index,
            stride = self._stride,
            value = self.value,
            tag = self.tag,
        )
        out.clone_of = self
        return out

    def __repr__(self):  # pragma: no cover - debugging aid only
        return f"_FakeTensor({self.shape}, {self.tag}, value = {self.value})"


class _FakeGraph:
    def __init__(self):
        self.replays = 0
        self._pool = ("pool", id(self))

    def replay(self):
        self.replays += 1

    def pool(self):
        return self._pool


class _FakeStream:
    def __init__(self, device = None):
        self.device = device
        self.waited: list = []

    def wait_stream(self, other):
        self.waited.append(other)


def _build_stub_torch():
    """Just enough torch for the capture path, plus a record of what the layer did to it."""
    torch = types.ModuleType("torch")
    records = {
        "graphs": [],
        "streams": [],
        "synchronize": 0,
        "empty_cache": 0,
        "inference_mode": [],
        "graph_error": None,
        "capture_streams": [],
    }
    torch._records = records

    torch.is_tensor = lambda obj: isinstance(obj, _FakeTensor)

    def _empty_like(tensor):
        return _FakeTensor(
            tensor.shape,
            dtype = tensor.dtype,
            device_type = tensor.device.type,
            device_index = tensor.device.index,
            stride = tensor.stride(),
            tag = "static",
        )

    torch.empty_like = _empty_like

    @contextlib.contextmanager
    def _inference_mode(mode = True):
        records["inference_mode"].append(mode)
        yield

    torch.inference_mode = _inference_mode

    def _cuda_graph():
        if records["graph_error"] is not None:
            raise records["graph_error"]
        return _FakeGraph()

    @contextlib.contextmanager
    def _graph(
        graph,
        pool = None,
        stream = None,
        capture_error_mode = "global",
    ):
        records["graphs"].append((graph, pool))
        records["capture_mode"] = capture_error_mode
        records["capture_streams"].append(stream)
        yield

    @contextlib.contextmanager
    def _stream(stream):
        records["streams"].append(stream)
        yield

    def _synchronize(*args, **kwargs):
        records["synchronize"] += 1

    def _empty_cache():
        records["empty_cache"] += 1

    current = _FakeStream()
    torch.cuda = types.SimpleNamespace(
        CUDAGraph = _cuda_graph,
        graph = _graph,
        Stream = _FakeStream,
        stream = _stream,
        current_stream = lambda: current,
        synchronize = _synchronize,
        empty_cache = _empty_cache,
        is_available = lambda: True,
    )
    return torch


class _FakeDiT:
    """Stand-in for a denoiser module: a class-level ``forward`` and an instance ``__dict__``."""

    def __init__(self):
        self.calls = 0
        self.seen: list = []

    def forward(
        self,
        hidden_states,
        timestep = None,
        return_dict = True,
    ):
        self.calls += 1
        self.seen.append((hidden_states, timestep, return_dict))
        return (_FakeTensor((1, 4), value = ("out", self.calls), tag = "out"),)


class UNet2DConditionModel:  # noqa: N801 - the class NAME is what _denoiser_unet gates on
    pass


@pytest.fixture
def stub_torch(monkeypatch):
    torch = _build_stub_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


@pytest.fixture(autouse = True)
def _clean_module_globals():
    """The shared pool and the live-wrapper set are process-wide, so no test may inherit them."""
    cg._POOL_BOX[0] = None
    cg._BATCH_POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    cg._CAPTURE_STREAMS.clear()
    yield
    cg._POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    cg._CAPTURE_STREAMS.clear()


@pytest.fixture
def side_stream_warmups(monkeypatch):
    """Sets UNSLOTH_DIFFUSION_GRAPH_REAL_WARMUP=0, selecting side-stream warm-ups: a key's first
    call runs WARMUP_ITERS discarded forwards, then records; the default has its own tests."""
    monkeypatch.setenv(cg.REAL_WARMUP_ENV, "0")


side_stream = pytest.mark.usefixtures("side_stream_warmups")


def _t(shape = (1, 4), **kwargs):
    return _FakeTensor(shape, **kwargs)


def _armed(module = None, **kwargs):
    handle = cg.GraphedForward(module if module is not None else _FakeDiT(), **kwargs)
    return handle.enable()


def test_flatten_rebuild_round_trip(stub_torch):
    a, b, c = _t(), _t((2, 2)), _t((3,))
    tree = ((a, [b, c]), {"guidance": None, "shapes": (1, 2), "attn": {"scale": 0.5}})
    out: list = []
    spec = cg._flatten(tree, out)
    assert out == [a, b, c]
    rebuilt = cg._rebuild(spec, out)
    assert rebuilt == tree


def test_flatten_keeps_tuple_and_list_apart(stub_torch):
    out: list = []
    spec = cg._flatten([_t(), (_t(),)], out)
    rebuilt = cg._rebuild(spec, out)
    assert isinstance(rebuilt, list)
    assert isinstance(rebuilt[1], tuple)


def test_flatten_refuses_unknown_object_and_keys_it_as_o(stub_torch):
    class Weird:
        pass

    weird = Weird()
    with pytest.raises(TypeError):
        cg._flatten({"controlnet": weird}, [])
    key = cg.graph_key(weird)
    assert key[0] == "o" and key[1] == "Weird"
    assert cg._uncapturable(cg.graph_key({"controlnet": weird})) is True
    assert cg._uncapturable(cg.graph_key({"controlnet": _t()})) is False


def test_graph_key_distinguishes_metadata(stub_torch):
    base = cg.graph_key(_t((2, 4)))
    assert base == cg.graph_key(_t((2, 4)))
    assert base != cg.graph_key(_t((2, 8)))
    assert base != cg.graph_key(_t((2, 4), stride = (1, 2)))
    assert base != cg.graph_key(_t((2, 4), dtype = "float16"))
    assert base != cg.graph_key(_t((2, 4), device_type = "cpu"))
    assert base != cg.graph_key(_t((2, 4), device_index = 1))


def test_has_float_only_for_real_floats(stub_torch):
    assert cg._has_float(cg.graph_key({"timestep": 0.5})) is True
    assert cg._has_float(cg.graph_key([1, True, "x", None, _t()])) is False
    assert cg._has_float(cg.graph_key((1, [2, {"a": 3.0}]))) is True


def test_return_dict_true_or_absent_runs_eager(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    handle(_t(), timestep = _t((1,)))
    handle(_t(), timestep = _t((1,)), return_dict = True)
    assert handle.stats["eager_calls"] == 2
    assert handle.stats["captures"] == 0
    assert module.calls == 2


@side_stream
def test_capture_then_replay_uses_one_graph_and_copies_statics(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    first, second = _t(value = 1.0), _t(value = 2.0)
    handle(first, timestep = _t((1,), value = 10.0), return_dict = False)
    handle(second, timestep = _t((1,), value = 20.0), return_dict = False)

    assert handle.stats["captures"] == 1
    assert handle.stats["replays"] == 2
    assert len(handle.cache) == 1
    entry = next(iter(handle.cache.values()))
    assert entry.static[0].copied_from == [first, first, second]
    assert entry.static[0].value == 2.0
    assert entry.graph.replays == 2
    assert module.calls == cg.WARMUP_ITERS + 1
    assert stub_torch._records["synchronize"] == 1
    assert stub_torch._records["inference_mode"] == [False]


@side_stream
def test_each_card_records_on_its_own_capture_stream(stub_torch):
    """torch's default capture stream lives on the first card that captured; each card needs its own."""
    first = _armed()
    first(_t(device_index = 0), timestep = _t((1,), device_index = 0), return_dict = False)
    second = _armed()
    second(_t(device_index = 1), timestep = _t((1,), device_index = 1), return_dict = False)
    third = _armed()
    third(_t(device_index = 1), timestep = _t((1,), device_index = 1), return_dict = False)
    streams = stub_torch._records["capture_streams"]
    assert [s.device for s in streams] == [0, 1, 1]
    assert (
        streams[1] is streams[2]
    ), "one stream per card: pool blocks are reused only from the recording stream"


@side_stream
def test_new_shape_adds_a_second_graph(stub_torch):
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    handle(_t((2, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 2
    assert len(handle.cache) == 2
    assert handle.poisoned is False


@side_stream
def test_outputs_are_cloned_out_of_the_pool(stub_torch):
    handle = _armed()
    out = handle(_t(), timestep = _t((1,)), return_dict = False)
    entry = next(iter(handle.cache.values()))
    assert out[0] is not entry.out_tensors[0]
    assert out[0].clone_of is entry.out_tensors[0]


def test_float_leaf_refuses_without_capturing(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    handle(_t(), timestep = 0.5, return_dict = False)
    assert handle.stats["refused_float"] == 1
    assert handle.stats["captures"] == 0
    assert handle.stats["eager_calls"] == 1
    assert handle.poisoned is False
    assert module.calls == 1


def test_prefix_kv_extract_call_runs_eager_and_leaves_plain_calls_capturable(stub_torch):
    """FLUX.2 klein KV's step 0 returns (noise, cache): it must never reach a capture, which would fail on the cache
    and poison the wrapper for every later plain call."""

    class _KVDiT(_FakeDiT):
        def forward(
            self,
            hidden_states,
            timestep = None,
            return_dict = True,
            kv_cache_mode = None,
            num_ref_tokens = 0,
        ):
            self.calls += 1
            out = _FakeTensor((1, 4), value = ("out", self.calls), tag = "out")
            return (out, object()) if kv_cache_mode == "extract" else (out,)

    module = _KVDiT()
    handle = _armed(module)
    for _ in range(4):
        out = handle(
            _t(), timestep = _t((1,)), return_dict = False, kv_cache_mode = "extract", num_ref_tokens = 8
        )
        assert len(out) == 2
    assert handle.stats["refused_object"] == 4
    assert handle.stats["captures"] == 0
    assert handle.poisoned is False
    assert module.calls == 4


def test_unknown_object_in_the_tree_refuses_without_capturing(stub_torch):
    class Weird:
        pass

    handle = _armed()
    handle(_t(), timestep = Weird(), return_dict = False)
    assert handle.stats["refused_object"] == 1
    assert handle.stats["captures"] == 0
    assert handle.poisoned is False


@side_stream
def test_host_tensor_poisons_with_capture_error(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    out = handle(_t(device_type = "cpu"), timestep = _t((1,)), return_dict = False)

    assert handle.poisoned is True
    assert handle.stats["refused_host_tensor"] == 1
    assert handle.stats["fallbacks"] == 1
    assert handle.capture_error["type"] == "RuntimeError"
    assert "not on cuda" in handle.capture_error["msg"]
    assert handle.capture_error["traceback"]
    assert module.calls == 1
    assert out[0].value == ("out", 1)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 0
    assert module.calls == 2


@side_stream
def test_capture_exception_poisons_and_returns_the_eager_result(stub_torch):
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory during capture")
    module = _FakeDiT()
    logged: list = []
    logger = types.SimpleNamespace(
        warning = lambda *a: logged.append(a),
        info = lambda *a: None,
        debug = lambda *a: None,
    )
    handle = cg.GraphedForward(module, logger = logger).enable()
    out = handle(_t(), timestep = _t((1,)), return_dict = False)

    assert handle.poisoned is True
    assert handle.capture_error["type"] == "RuntimeError"
    assert handle.stats["fallbacks"] == 1
    assert module.calls == cg.WARMUP_ITERS + 1
    assert out[0].value == ("out", module.calls)
    assert len(logged) == 1
    assert "%s" in logged[0][0] and "capture failed" in logged[0][0]
    assert all("Traceback" not in str(part) for part in logged[0][1:])


@side_stream
def test_a_failed_capture_is_released_before_the_eager_fallback(stub_torch):
    """The handled exception owns _capture's frame and so its statics; the eager fallback must run
    after they are dropped, or an OOM capture turns into an OOM render."""
    statics: list = []
    plain_empty_like = stub_torch.empty_like

    def _recording_empty_like(tensor):
        out = plain_empty_like(tensor)
        statics.append(weakref.ref(out))
        return out

    stub_torch.empty_like = _recording_empty_like
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory during capture")

    seen: list = []

    class _Probe(_FakeDiT):
        def forward(
            self,
            hidden_states,
            timestep = None,
            return_dict = True,
        ):
            self.calls += 1
            seen.append(
                {
                    "live_statics": sum(1 for ref in statics if ref() is not None),
                    "empty_cache": stub_torch._records["empty_cache"],
                }
            )
            return (_FakeTensor((1, 4), value = ("out", self.calls), tag = "out"),)

    handle = _armed(_Probe())
    out = handle(_t(), timestep = _t((1,)), return_dict = False)

    assert handle.poisoned is True
    assert out[0].value == ("out", cg.WARMUP_ITERS + 1)
    assert statics
    assert seen[0]["live_statics"] == len(statics)
    assert seen[-1]["live_statics"] == 0
    assert seen[-1]["empty_cache"] == 1
    assert handle.capture_error["traceback"]
    assert handle.capture_error["type"] == "RuntimeError"


@side_stream
def test_poisoning_drops_the_graphs_it_can_no_longer_replay(stub_torch):
    """Once poisoned, ``__call__`` never reads the cache again, so its entries only pin memory."""
    module = _FakeDiT()
    handle = _armed(module)
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert len(handle.cache) == 1
    assert cg._POOL_BOX[0] is not None

    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory during capture")
    out = handle(_t((2, 4)), timestep = _t((1,)), return_dict = False)

    assert handle.poisoned is True
    assert out[0].value[0] == "out"
    assert handle.cache == {}, "graphs that can never replay again are still pinning memory"
    assert cg._POOL_BOX[0] is None, "and the pool token outlived the last graph in it"
    before = module.calls
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert module.calls == before + 1
    assert handle.stats["captures"] == 1


@side_stream
def test_graph_cap_degrades_to_eager_without_poisoning(stub_torch):
    module = _FakeDiT()
    logged: list = []
    logger = types.SimpleNamespace(
        warning = lambda *a: logged.append(a),
        info = lambda *a: None,
        debug = lambda *a: None,
    )
    handle = cg.GraphedForward(module, max_graphs = 2, logger = logger).enable()
    for width in (4, 8, 16, 32):
        handle(_t((1, width)), timestep = _t((1,)), return_dict = False)

    assert handle.stats["captures"] == 2
    assert handle.stats["cap_skips"] == 2
    assert handle.poisoned is False
    assert len(handle.cache) == 2
    assert len(logged) == 1

    before = handle.stats["replays"]
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["replays"] == before + 1
    assert handle.stats["captures"] == 2


@side_stream
def test_bypass_runs_eager_and_keeps_the_graphs(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert len(handle.cache) == 1

    cg.set_bypass([handle], True)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.bypassed is True
    assert handle.stats["eager_calls"] == 1
    assert handle.stats["replays"] == 1
    assert len(handle.cache) == 1

    cg.set_bypass([handle], False)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["replays"] == 2
    assert handle.stats["captures"] == 1


@side_stream
def test_step_cache_marker_forces_eager(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    module._unsloth_step_cache = object()
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["eager_calls"] == 1
    assert handle.stats["captures"] == 0

    module._unsloth_step_cache = None
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 1


def test_disabled_wrapper_runs_eager_and_uninstalls(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    handle.disable()
    assert "forward" not in module.__dict__
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["eager_calls"] == 1


@side_stream
def test_reset_drops_the_graphs(stub_torch):
    handle = _armed()
    handle(_t(), timestep = _t((1,)), return_dict = False)
    cg.reset_all([handle])
    assert handle.cache == {}
    assert stub_torch._records["empty_cache"] == 1

    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 2


def test_install_uninstall_restores_the_class_forward(stub_torch):
    module = _FakeDiT()
    pipe = types.SimpleNamespace(transformer = module)
    handles = cg.install_cuda_graphs(pipe)

    assert len(handles) == 1
    assert pipe._unsloth_cuda_graphs == handles
    assert module.__dict__["forward"] is handles[0]
    assert module.forward is handles[0]

    handles[0](_t(), timestep = _t((1,)), return_dict = False)
    cg.uninstall_all(handles)

    assert "forward" not in module.__dict__
    assert module.forward.__func__ is _FakeDiT.forward
    assert handles[0].cache == {}
    cg.uninstall_all(handles)
    cg.uninstall_all(())
    cg.uninstall_all(None)


def test_install_covers_every_denoiser_module(stub_torch):
    pipe = types.SimpleNamespace(
        transformer = _FakeDiT(),
        transformer_2 = _FakeDiT(),
        unconditional_transformer = _FakeDiT(),
    )
    handles = cg.install_cuda_graphs(pipe)
    assert len(handles) == 3
    assert all(h.enabled for h in handles)


@side_stream
def test_second_wrapper_reuses_the_shared_pool(stub_torch):
    first, second = _armed(), _armed()
    first(_t(), timestep = _t((1,)), return_dict = False)
    pool = cg._POOL_BOX[0]
    assert pool is not None
    second(_t((2, 4)), timestep = _t((1,)), return_dict = False)

    recorded = stub_torch._records["graphs"]
    assert recorded[0][1] is None
    assert recorded[1][1] == pool

    cg.uninstall_all([first, second])
    assert cg._POOL_BOX[0] is None


def test_pool_survives_while_another_wrapper_still_holds_a_graph(stub_torch):
    first, second = _armed(), _armed()
    first(_t(), timestep = _t((1,)), return_dict = False)
    second(_t(), timestep = _t((1,)), return_dict = False)
    pool = cg._POOL_BOX[0]
    cg.uninstall_all([first])
    assert cg._POOL_BOX[0] == pool


@side_stream
def test_a_graph_in_an_earlier_pool_does_not_keep_the_current_token(stub_torch):
    """Liveness is per graph: a wrapper still holding a graph in a pool dropped earlier (a placement move re-recorded
    another wrapper into a fresh pool) must not keep the current token alive after its own last graph is gone."""
    first, second = _armed(), _armed()
    first(_t(), timestep = _t((1,)), return_dict = False)
    cg._POOL_BOX[0] = None
    second(_t(), timestep = _t((1,)), return_dict = False)
    current = cg._POOL_BOX[0]
    assert current is not None and first.cache
    cg.reset_all([second])
    assert cg._POOL_BOX[0] is None


@side_stream
def test_reset_all_forgets_the_pool_token_with_the_last_graph(stub_torch):
    """A reset that destroys the last graph in the shared pool must forget its token, or the next
    capture dies on the allocator's "use_count > 0 INTERNAL ASSERT FAILED"."""
    first, second = _armed(), _armed()
    first(_t(), timestep = _t((1,)), return_dict = False)
    second(_t((2, 4)), timestep = _t((1,)), return_dict = False)
    pool = cg._POOL_BOX[0]
    assert pool is not None

    cg.reset_all([first])
    assert cg._POOL_BOX[0] == pool

    cg.reset_all([second])
    assert cg._POOL_BOX[0] is None

    first(_t(), timestep = _t((1,)), return_dict = False)
    assert stub_torch._records["graphs"][-1][1] is None


def test_signature_is_the_original_forwards(stub_torch):
    """H3 filters kwargs by ``inspect.signature``, so a ``(*args, **kwargs)`` wrapper drops them."""
    module = _FakeDiT()
    handle = _armed(module)
    expected = inspect.signature(_FakeDiT.forward.__get__(module))
    assert handle.__signature__ == expected
    assert inspect.signature(module.forward) == expected
    assert list(inspect.signature(module.forward).parameters) == [
        "hidden_states",
        "timestep",
        "return_dict",
    ]
    assert handle.__wrapped__ == handle.orig
    assert handle.__name__ == "forward"


@pytest.mark.parametrize(
    "token, disabled",
    [
        ("1", True),
        ("true", True),
        ("YES", True),
        ("On", True),
        (" true ", True),
        ("0", False),
        ("", False),
        ("no", False),
    ],
)
def test_env_kill_switch(monkeypatch, token, disabled):
    monkeypatch.setenv(cg.CUDA_GRAPH_DISABLE_ENV, token)
    assert cg.cuda_graph_disabled() is disabled


def test_kill_switch_unset_is_enabled(monkeypatch):
    monkeypatch.delenv(cg.CUDA_GRAPH_DISABLE_ENV, raising = False)
    assert cg.cuda_graph_disabled() is False


def _target(*, device = "cuda", backend = "cuda"):
    return types.SimpleNamespace(device = device, backend = backend, dtype = "bfloat16")


def _eligible(monkeypatch, **overrides):
    monkeypatch.delenv(cg.CUDA_GRAPH_DISABLE_ENV, raising = False)
    kwargs = {
        "family": types.SimpleNamespace(),
        "pipe": types.SimpleNamespace(transformer = _FakeDiT()),
        "offload_active": False,
        "cache_active": False,
        "speed_mode": "default",
    }
    target = overrides.pop("target", _target())
    kwargs.update(overrides)
    return cg.graph_eligible(target, **kwargs)


def test_graph_eligible_happy_path(stub_torch, monkeypatch):
    ok, reason = _eligible(monkeypatch)
    assert ok is True
    assert reason == "eligible"
    assert _eligible(monkeypatch, speed_mode = "max")[0] is True


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"target": _target(device = "mps", backend = "mps")}, "device is mps"),
        ({"target": _target(device = "cpu", backend = "cpu")}, "device is cpu"),
        ({"target": _target(backend = "rocm")}, "backend is rocm"),
        ({"offload_active": True}, "offload active"),
        ({"cache_active": True}, "step cache active"),
        ({"speed_mode": "eager"}, "speed tier eager"),
        ({"speed_mode": "off"}, "speed tier off"),
        ({"speed_mode": None}, "speed tier off"),
        ({"pipe": types.SimpleNamespace()}, "no denoiser transformer"),
        (
            {"family": types.SimpleNamespace(supports_cuda_graph = False)},
            "family opts out",
        ),
        ({"family_default": False}, "family opts out"),
    ],
)
def test_graph_eligible_refusals(stub_torch, monkeypatch, overrides, reason):
    ok, got = _eligible(monkeypatch, **overrides)
    assert ok is False
    assert got == reason


def test_graph_eligible_accepts_a_unet_denoiser(stub_torch, monkeypatch):
    """A whole-compiled SDXL U-Net is captured at ``_compiled_call_impl`` (GraphedCompiledCall)."""
    assert (
        _eligible(monkeypatch, pipe = types.SimpleNamespace(unet = UNet2DConditionModel()))[0] is True
    )
    other = type("SomeOtherUNet", (), {})()
    assert (
        _eligible(monkeypatch, pipe = types.SimpleNamespace(unet = other))[1]
        == "no denoiser transformer"
    )


class _CompiledUNet:
    """``Module.compile``d stand-in: ``module(...)`` is served by ``_compiled_call_impl``."""

    def __init__(self):
        self.calls = 0

        def compiled(
            sample,
            timestep = None,
            return_dict = True,
        ):
            self.calls += 1
            return (_FakeTensor((1, 4), value = ("out", self.calls), tag = "out"),)

        self._compiled_call_impl = compiled

    def forward(self, *args, **kwargs):  # pragma: no cover - a compiled module never reads the slot
        raise AssertionError("the forward slot must not be used")


_CompiledUNet.__name__ = "UNet2DConditionModel"  # the class NAME is what _denoiser_unet gates on


@side_stream
def test_compiled_unet_is_graphed_at_the_compiled_call(stub_torch):
    unet = _CompiledUNet()
    compiled = unet._compiled_call_impl
    pipe = types.SimpleNamespace(unet = unet)
    handles = cg.install_cuda_graphs(pipe)
    assert len(handles) == 1 and isinstance(handles[0], cg.GraphedCompiledCall)
    assert unet._compiled_call_impl is handles[0]
    assert "forward" not in unet.__dict__

    for _ in range(2):
        unet._compiled_call_impl(_t(), timestep = _t((1,)), return_dict = False)
    assert handles[0].stats["captures"] == 1 and handles[0].stats["replays"] == 2
    assert unet.calls == cg.WARMUP_ITERS + 1

    unet._compiled_call_impl(_t(), timestep = _t((1,)))
    assert unet.calls == cg.WARMUP_ITERS + 2

    cg.uninstall_all(handles)
    assert unet._compiled_call_impl is compiled


@side_stream
def test_static_skip_fronts_the_graphed_compiled_call(stub_torch):
    """A static skip in a compiled U-Net's forward slot would run inside the captured call (a replay bypasses it):
    the graph install puts it in front, computing through the graphed call; both uninstall orders restore."""
    from core.inference import diffusion_step_skip as ss
    for skip_first in (True, False):
        unet = _CompiledUNet()
        unet.forward = types.MethodType(lambda self, *a, **k: None, unet)
        unet.__dict__.pop("forward")
        compiled = unet._compiled_call_impl
        pipe = types.SimpleNamespace(unet = unet)
        assert ss.install_static_step_skip(pipe, settings = {"mode": "taylor1", "every": 2})
        skip = ss._find(pipe)
        handles = cg.install_cuda_graphs(pipe)
        assert unet._compiled_call_impl is skip and skip.compiled_call is handles[0]
        for _ in range(2):
            unet._compiled_call_impl(_t(), timestep = _t((1,)), return_dict = False)
        assert handles[0].stats["captures"] == 1 and handles[0].stats["replays"] == 2
        assert unet.calls == cg.WARMUP_ITERS + 1
        if skip_first:
            ss.uninstall_static_step_skip(pipe)
            assert unet._compiled_call_impl is handles[0]
            cg.uninstall_all(handles)
        else:
            cg.uninstall_all(handles)
            assert unet._compiled_call_impl is skip and skip.compiled_call is compiled
            ss.uninstall_static_step_skip(pipe)
        assert unet._compiled_call_impl is compiled
        assert "forward" not in unet.__dict__


def test_uncompiled_unet_is_graphed_at_the_forward_slot(stub_torch):
    class UNet2DConditionModel(_FakeDiT):  # noqa: N801
        pass

    unet = UNet2DConditionModel()
    handles = cg.install_cuda_graphs(types.SimpleNamespace(unet = unet))
    assert len(handles) == 1 and type(handles[0]) is cg.GraphedForward
    assert unet.__dict__["forward"] is handles[0]
    cg.uninstall_all(handles)


def test_graphed_compiled_call_needs_a_compiled_module(stub_torch):
    with pytest.raises(RuntimeError):
        cg.GraphedCompiledCall(_FakeDiT())


def test_graph_eligible_refuses_under_the_kill_switch(stub_torch, monkeypatch):
    monkeypatch.setenv(cg.CUDA_GRAPH_DISABLE_ENV, "1")
    ok, reason = cg.graph_eligible(
        _target(),
        family = types.SimpleNamespace(),
        pipe = types.SimpleNamespace(transformer = _FakeDiT()),
        offload_active = False,
        cache_active = False,
        speed_mode = "default",
    )
    assert ok is False
    assert reason == f"disabled by {cg.CUDA_GRAPH_DISABLE_ENV}"


class _Scale:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n


# Named like torchao's classes: the check matches by class name.
Float8Tensor = type("Float8Tensor", (), {})
Int8Tensor = type("Int8Tensor", (), {})
LinearActivationQuantizedTensor = type("LinearActivationQuantizedTensor", (), {})
AffineQuantizedTensor = type("AffineQuantizedTensor", (), {})
Float8AQTTensorImpl = type("Float8AQTTensorImpl", (), {})


def _fp8_weight(*, rows = 3072, dynamic = True):
    w = Float8Tensor()
    w.scale = _Scale(rows)
    w.act_quant_kwargs = types.SimpleNamespace(hp_value_lb = 1e-12) if dynamic else None
    return w


def _legacy_fp8_weight(rows = 3072):
    impl = Float8AQTTensorImpl()
    impl.scale = _Scale(rows)
    inner = AffineQuantizedTensor()
    inner.tensor_impl = impl
    w = LinearActivationQuantizedTensor()
    w.original_weight_tensor = inner
    return w


class _QuantDiT(_FakeDiT):
    def __init__(self, *weights):
        super().__init__()
        self.weights = list(weights)

    def parameters(self):
        return iter(self.weights)


def _hazard_torch(
    stub_torch,
    monkeypatch,
    *,
    version = "2.10.0+cu130",
    cap = (8, 9),
    hip = None,
):
    stub_torch.__version__ = version
    stub_torch.version = types.SimpleNamespace(hip = hip, cuda = "13.0")
    stub_torch.cuda.get_device_capability = lambda device = None: cap
    monkeypatch.setattr(cg.sys, "platform", "linux")


def test_graph_eligible_refuses_row_wise_fp8_on_sm89_under_torch_without_the_streamk_fix(
    stub_torch, monkeypatch
):
    _hazard_torch(stub_torch, monkeypatch)
    ok, reason = _eligible(
        monkeypatch, pipe = types.SimpleNamespace(transformer = _QuantDiT(_fp8_weight()))
    )
    assert ok is False
    assert "sm_89" in reason and "torch 2.10" in reason and "pytorch/pytorch#177573" in reason
    legacy = types.SimpleNamespace(transformer = _QuantDiT(_legacy_fp8_weight()))
    assert _eligible(monkeypatch, pipe = legacy)[0] is False


@pytest.mark.parametrize(
    "torch_kw, weights",
    [
        ({"version": "2.12.0+cu130"}, [_fp8_weight()]),
        ({"version": "2.13.1"}, [_fp8_weight()]),
        ({"cap": (9, 0)}, [_fp8_weight()]),
        ({"cap": (12, 0)}, [_fp8_weight()]),
        ({"cap": (8, 6)}, [_fp8_weight()]),
        ({"hip": "7.1"}, [_fp8_weight()]),
        ({}, [_fp8_weight(rows = 1)]),  # per-tensor scale: cuBLASLt, no stream-K
        ({}, [_fp8_weight(dynamic = False)]),  # weight-only fp8: dequantised, no _scaled_mm
        ({}, [Int8Tensor()]),
        ({}, []),
    ],
)
def test_graph_eligible_keeps_graphs_outside_the_streamk_fp8_hazard(
    stub_torch, monkeypatch, torch_kw, weights
):
    _hazard_torch(stub_torch, monkeypatch, **torch_kw)
    ok, reason = _eligible(monkeypatch, pipe = types.SimpleNamespace(transformer = _QuantDiT(*weights)))
    assert (ok, reason) == (True, "eligible")


def test_fp8_streamk_check_skips_windows_and_unreadable_torch(stub_torch, monkeypatch):
    _hazard_torch(stub_torch, monkeypatch)
    dit = _QuantDiT(_fp8_weight())
    assert cg.fp8_rowwise_capture_refusal([dit]) is not None
    monkeypatch.setattr(cg.sys, "platform", "win32")
    assert cg.fp8_rowwise_capture_refusal([dit]) is None
    monkeypatch.setattr(cg.sys, "platform", "linux")

    def boom(device = None):
        raise RuntimeError("no device")

    stub_torch.cuda.get_device_capability = boom
    assert cg.fp8_rowwise_capture_refusal([dit]) is None
    stub_torch.cuda.get_device_capability = lambda device = None: (8, 9)
    stub_torch.__version__ = "weird"
    assert cg.fp8_rowwise_capture_refusal([dit]) is None


def test_fp8_streamk_check_reads_the_onload_card(stub_torch, monkeypatch):
    _hazard_torch(stub_torch, monkeypatch)
    seen = []
    stub_torch.cuda.get_device_capability = lambda device = None: seen.append(device) or (8, 9)
    target = types.SimpleNamespace(
        device = "cuda", backend = "cuda", dtype = "bfloat16", torch_device = "cuda:1"
    )
    pipe = types.SimpleNamespace(transformer = _QuantDiT(_fp8_weight()))
    assert _eligible(monkeypatch, target = target, pipe = pipe)[0] is False
    assert seen == ["cuda:1"]


def test_fp8_streamk_check_reads_each_split_card(stub_torch, monkeypatch):
    """An sm_89 split card under an sm_90 primary is refused too."""
    _hazard_torch(stub_torch, monkeypatch)
    caps = {"cuda:0": (9, 0), "cuda:1": (8, 9), "cuda:2": (8, 6)}
    stub_torch.cuda.get_device_capability = lambda device = None: caps[str(device)]
    target = types.SimpleNamespace(
        device = "cuda", backend = "cuda", dtype = "bfloat16", torch_device = "cuda:0"
    )

    def on(card, w):
        w.device = _Dev(f"cuda:{card}")
        return w

    ada = types.SimpleNamespace(transformer = _QuantDiT(on(0, _fp8_weight()), on(1, _fp8_weight())))
    ok, reason = _eligible(monkeypatch, target = target, pipe = ada)
    assert ok is False and "sm_89" in reason
    ampere = types.SimpleNamespace(
        transformer = _QuantDiT(on(0, _fp8_weight()), on(2, _fp8_weight()))
    )
    assert _eligible(monkeypatch, target = target, pipe = ampere) == (True, "eligible")
    plain = Int8Tensor()
    plain.device = _Dev("cuda:1")
    mixed = types.SimpleNamespace(transformer = _QuantDiT(on(0, _fp8_weight()), plain))
    assert _eligible(monkeypatch, target = target, pipe = mixed) == (True, "eligible")


class _Dev:
    type = "cuda"

    def __init__(self, name):
        self.name = name

    def __str__(self):
        return self.name


def test_graph_eligible_needs_torch_cuda(stub_torch, monkeypatch):
    stub_torch.cuda.is_available = lambda: False
    assert _eligible(monkeypatch)[1] == "torch.cuda unavailable"

    del stub_torch.cuda
    assert _eligible(monkeypatch)[1] == "torch.cuda unavailable"


def test_graph_eligible_family_opt_in_on_the_video_backend(stub_torch, monkeypatch):
    opted_in = types.SimpleNamespace(supports_cuda_graph = True)
    assert _eligible(monkeypatch, family = opted_in, family_default = False)[0] is True
    bare = types.SimpleNamespace()
    assert _eligible(monkeypatch, family = bare, family_default = False)[0] is False
    offload_only = types.SimpleNamespace(offload_cuda_graph = True)
    assert _eligible(monkeypatch, family = offload_only, family_default = False)[0] is False
    assert (
        _eligible(monkeypatch, family = offload_only, family_default = False, offloaded = True)[0] is True
    )


@side_stream
def test_stats_and_describe_are_json_safe(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    handle(_t((2, 4)), timestep = _t((1,)), return_dict = False)
    handle(_t(), timestep = _t((1,)), return_dict = True)

    aggregate = cg.stats([handle])
    assert aggregate == {
        "graphs": 2,
        "captures": 2,
        "replays": 2,
        "eager_calls": 1,
        "fallbacks": 0,
        "cap_skips": 0,
        "invalidations": 0,
        "pool_bytes": aggregate["pool_bytes"],
        "planned_eager": 0,
        "shape_warmups": 0,
        "evictions": 0,
        "speed_eager": 0,
        "refused_float": 0,
        "refused_host_tensor": 0,
        "refused_object": 0,
        "refused_branch": 0,
        "placements": ["resident"],
        "poisoned": False,
        "capture_error": None,
        "eager_ms": None,
        "replay_ms": None,
        "compile_eager": 0,
        "compile_verdicts": [],
    }
    assert json.loads(json.dumps(aggregate)) == aggregate

    described = handle.describe()
    assert described["module"] == "_FakeDiT"
    assert described["graphs"] == 2
    assert described["enabled"] is True
    assert json.loads(json.dumps(described)) == described


@side_stream
def test_stats_reports_the_capture_error_without_the_traceback(stub_torch):
    handle = _armed()
    handle(_t(device_type = "cpu"), timestep = _t((1,)), return_dict = False)
    aggregate = cg.stats([handle])

    assert aggregate["poisoned"] is True
    assert aggregate["capture_error"]["type"] == "RuntimeError"
    assert "traceback" not in aggregate["capture_error"]
    assert json.loads(json.dumps(aggregate)) == aggregate
    assert cg.stats(())["graphs"] == 0


def test_real_cuda_capture_replays_bit_identically():
    torch = pytest.importorskip("torch")
    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    import torch.nn as nn

    class TinyDiT(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.proj_in = nn.Linear(dim, dim)
            self.act = nn.SiLU()
            self.proj_out = nn.Linear(dim, dim)

        def forward(
            self,
            hidden_states,
            timestep,
            return_dict = True,
        ):
            out = self.proj_out(self.act(self.proj_in(hidden_states))) + timestep
            if return_dict:
                return types.SimpleNamespace(sample = out)
            return (out,)

    torch.manual_seed(0)
    dim = 64
    module = TinyDiT(dim).to("cuda", torch.bfloat16).eval()
    handle = cg.GraphedForward(module).enable()
    try:
        for _ in range(3):
            hidden = torch.randn(2, 8, dim, device = "cuda", dtype = torch.bfloat16)
            timestep = torch.randn(1, 1, device = "cuda", dtype = torch.bfloat16)
            with torch.inference_mode():
                want = handle.orig(hidden_states = hidden, timestep = timestep, return_dict = False)[0]
                got = module(hidden_states = hidden, timestep = timestep, return_dict = False)[0]
            assert torch.equal(got, want)

        assert handle.stats["captures"] == 1
        assert handle.stats["replays"] == 3
        assert len(handle.cache) == 1

        hidden = torch.randn(2, 16, dim, device = "cuda", dtype = torch.bfloat16)
        timestep = torch.randn(1, 1, device = "cuda", dtype = torch.bfloat16)
        with torch.inference_mode():
            want = handle.orig(hidden_states = hidden, timestep = timestep, return_dict = False)[0]
            got = module(hidden_states = hidden, timestep = timestep, return_dict = False)[0]
        assert torch.equal(got, want)
        assert handle.stats["captures"] == 2
        assert cg.stats([handle])["graphs"] == 2

        with torch.inference_mode():
            assert hasattr(module(hidden_states = hidden, timestep = timestep), "sample")
        assert handle.stats["eager_calls"] == 1

        cg.uninstall_all([handle])
        assert "forward" not in module.__dict__
        with torch.inference_mode():
            after = module(hidden_states = hidden, timestep = timestep, return_dict = False)[0]
        assert torch.equal(after, want)
    finally:
        cg.uninstall_all([handle])


class _FakeNVFP4Linear:
    """Named exactly as the real class, since ``is_nvfp4_flashinfer_linear`` gates on the NAME."""

    def __init__(
        self,
        *,
        baked = True,
        in_features = 4,
        out_features = 8,
    ):
        self.a_gsf = 1.0
        self.in_features = in_features
        self.out_features = out_features
        if baked is not None:
            self.activation_scales_baked = bool(baked)


_FakeNVFP4Linear.__name__ = "NVFP4FlashInferLinear"


class _NVFP4DiT(_FakeDiT):
    """A denoiser whose module tree holds the given NVFP4 linears."""

    def __init__(self, layers):
        super().__init__()
        self._layers = list(layers)

    def named_modules(self):
        yield "", self
        for name, layer in self._layers:
            yield name, layer


@pytest.fixture
def record_prewarm(monkeypatch):
    from core.inference import diffusion_nvfp4_linear as nl

    calls: list = []
    monkeypatch.setattr(
        nl,
        "nvfp4_prewarm",
        lambda transformer, shapes, **kwargs: calls.append((transformer, tuple(shapes))) or 0,
    )
    return calls


@side_stream
def test_capture_prewarms_the_nvfp4_layers_before_the_warmup(stub_torch, record_prewarm):
    module = _NVFP4DiT([("blocks.0.attention.to_q", _FakeNVFP4Linear())])
    handle = _armed(module)
    handle(_t((2, 8, 4)), timestep = _t((1,)), return_dict = False)

    assert len(record_prewarm) == 1
    tuned_module, shapes = record_prewarm[0]
    assert tuned_module is module
    assert 1 in shapes and 16 in shapes
    assert handle.stats["captures"] == 1
    assert handle.poisoned is False


@side_stream
def test_capture_does_not_prewarm_a_model_without_nvfp4_layers(stub_torch, record_prewarm):
    handle = _armed()
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert record_prewarm == []
    assert handle.stats["captures"] == 1


def test_unbaked_activation_scales_poison_the_capture(stub_torch, record_prewarm):
    module = _NVFP4DiT(
        [
            ("blocks.0.attention.to_q", _FakeNVFP4Linear()),
            ("blocks.1.attention.to_q", _FakeNVFP4Linear(baked = False)),
        ]
    )
    handle = _armed(module)
    out = handle(_t(), timestep = _t((1,)), return_dict = False)

    assert handle.poisoned is True
    assert handle.stats["captures"] == 0
    assert "unbaked activation scales" in handle.capture_error["msg"]
    assert "blocks.1.attention.to_q" in handle.capture_error["msg"]
    assert record_prewarm == []
    assert module.calls == 1
    assert out[0].value == ("out", 1)


def test_a_layer_that_cannot_answer_counts_as_unbaked(stub_torch, record_prewarm):
    """Fail closed: a layer from some other build with no flag is not assumed to be baked."""
    module = _NVFP4DiT([("blocks.0.attention.to_q", _FakeNVFP4Linear(baked = None))])
    handle = _armed(module)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned is True
    assert record_prewarm == []


def test_prewarm_token_counts_are_bounded_and_sorted(stub_torch):
    counts = cg._prewarm_token_counts([_t((2, 8, 4)), _t((1,)), _t((4, 4))])
    assert counts[0] == 1
    assert counts == tuple(sorted(set(counts)))
    assert set(counts) >= {1, 4, 16}
    assert len(cg._prewarm_token_counts([_t((n, 4)) for n in range(2, 40)])) <= 8


_RESOLVED_ON = {
    "cuda_graph": {
        "value": "on",
        "requested": None,
        "source": "auto",
        "status": "applied",
        "reason": "denoiser step captured per input shape, replayed bit-identically",
    },
    "speed_mode": {"value": "max"},
}


def test_live_status_is_unchanged_before_the_first_call(stub_torch):
    handle = _armed()
    resolved, optims = cg.live_status(_RESOLVED_ON, ("compiled", "cuda_graph"), (handle,))
    assert resolved is _RESOLVED_ON
    assert optims == ["compiled", "cuda_graph"]
    assert cg.never_engaged((handle,)) is None
    assert cg.never_engaged(()) is None


def test_live_status_turns_off_when_every_call_was_refused(stub_torch):
    class KVCache:
        pass

    handle = _armed()
    for _ in range(3):
        handle(_t(), timestep = KVCache(), return_dict = False)
    assert handle.stats["refused_object"] == 3

    resolved, optims = cg.live_status(_RESOLVED_ON, ("compiled", "cuda_graph"), (handle,))
    assert resolved["cuda_graph"]["value"] == "off"
    assert resolved["cuda_graph"]["reason"] == (
        "armed, but all 3 denoiser call(s) so far ran eager (3 with a non-tensor argument)"
    )
    assert resolved["cuda_graph"]["status"] == "applied"
    assert resolved["speed_mode"] is _RESOLVED_ON["speed_mode"]
    assert optims == ["compiled"]
    assert _RESOLVED_ON["cuda_graph"]["value"] == "on"
    assert json.loads(json.dumps(resolved)) == resolved


@side_stream
def test_live_status_names_float_refusals_and_a_poisoned_capture(stub_torch):
    handle = _armed()
    handle(_t(), timestep = 0.5, return_dict = False)
    assert "1 with a float argument" in cg.never_engaged((handle,))

    poisoned = _armed()
    poisoned(_t(device_type = "cpu"), timestep = _t((1,)), return_dict = False)
    assert cg.never_engaged((poisoned,)) == (
        "capture failed (RuntimeError); every denoiser step runs eager"
    )


def test_live_status_names_a_branch_key_decline_not_a_non_tensor_argument(stub_torch):
    """Krea 2's prefix K/V hook declines every planned call: the status says so, not "a non-tensor argument"."""

    class Declined(RuntimeError):
        graph_decline = "declined by Krea 2 prefix K/V attention (test)"

    def hook():
        raise Declined("plan (1, 98)")

    module = _FakeDiT()
    setattr(module, cg.GRAPH_KEY_EXTRA_ATTR, hook)
    handle = _armed(module)
    for _ in range(3):
        handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["eager_calls"] == 3 and handle.stats["captures"] == 0
    assert handle.stats["refused_branch"] == 3 and handle.stats["refused_object"] == 0
    assert cg.never_engaged((handle,)) == (
        "armed, but all 3 denoiser call(s) so far ran eager "
        "(3 declined by Krea 2 prefix K/V attention (test))"
    )
    assert cg.stats((handle,))["refused_branch"] == 3

    def unreadable():
        raise KeyError("flag")

    setattr(module, cg.GRAPH_KEY_EXTRA_ATTR, unreadable)
    other = _armed(module)
    other(_t(), timestep = _t((1,)), return_dict = False)
    assert "1 declined: branch key unreadable (KeyError)" in cg.never_engaged((other,))


def test_live_status_counts_mixed_branch_declines_under_their_own_reasons(stub_torch):
    class Declined(RuntimeError):
        graph_decline = "declined by Krea 2 prefix K/V attention (test)"

    def unreadable():
        raise KeyError("flag")

    def declined():
        raise Declined("plan (1, 98)")

    module = _FakeDiT()
    handle = _armed(module)
    setattr(module, cg.GRAPH_KEY_EXTRA_ATTR, unreadable)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    setattr(module, cg.GRAPH_KEY_EXTRA_ATTR, declined)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["refused_branch"] == 3
    assert cg.never_engaged((handle,)) == (
        "armed, but all 3 denoiser call(s) so far ran eager "
        "(1 declined: branch key unreadable (KeyError), "
        "2 declined by Krea 2 prefix K/V attention (test))"
    )


def test_a_declined_call_that_fails_eager_raises_once_and_is_not_retried(stub_torch):
    """An error in the eager forward of a declined call propagates; the key handler never runs the denoiser again."""

    class Declined(RuntimeError):
        graph_decline = "declined (test)"

    class Boom(_FakeDiT):
        def forward(
            self,
            hidden_states,
            timestep = None,
            return_dict = True,
        ):
            self.calls += 1
            raise MemoryError("out of memory (test)")

    def hook():
        raise Declined("plan")

    module = Boom()
    setattr(module, cg.GRAPH_KEY_EXTRA_ATTR, hook)
    handle = _armed(module)
    with pytest.raises(MemoryError):
        handle(_t(), timestep = _t((1,)), return_dict = False)
    assert module.calls == 1
    assert handle.stats["refused_branch"] == 1 and handle.stats["refused_object"] == 0


@side_stream
def test_live_status_turns_off_when_a_graph_that_replayed_is_poisoned(stub_torch):
    handle = _armed()
    handle(_t(), timestep = _t((1,)), return_dict = False)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.stats["replays"] == 2 and cg.never_engaged((handle,)) is None
    handle(_t(device_type = "cpu"), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned
    resolved, optims = cg.live_status(_RESOLVED_ON, ("compiled", "cuda_graph"), (handle,))
    assert resolved["cuda_graph"]["value"] == "off"
    assert resolved["cuda_graph"]["reason"] == (
        "capture failed (RuntimeError); every denoiser step runs eager"
    )
    assert optims == ["compiled"]
    other = _armed()
    other(_t(), timestep = _t((1,)), return_dict = False)
    assert cg.never_engaged((handle, other)) is None


@side_stream
def test_live_status_keeps_on_once_a_graph_replayed(stub_torch):
    handle = _armed()
    handle(_t(), timestep = _t((1,)), return_dict = False)
    handle(_t(), timestep = _t((1,)), return_dict = False)
    handle(_t(), timestep = 0.25, return_dict = False)
    assert handle.stats["replays"] == 2
    resolved, optims = cg.live_status(_RESOLVED_ON, ("cuda_graph",), (handle,))
    assert resolved is _RESOLVED_ON
    assert optims == ["cuda_graph"]


def test_live_status_tolerates_a_record_without_the_control(stub_torch):
    handle = _armed()
    handle(_t(), timestep = 0.5, return_dict = False)
    assert cg.live_status(None, ("cuda_graph",), (handle,)) == (None, [])
    assert cg.live_status({}, (), (handle,)) == ({}, [])


def test_real_cuda_compiled_module_capture_matches_the_compiled_call():
    torch = pytest.importorskip("torch")
    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    try:
        import triton  # noqa: F401
    except Exception:
        pytest.skip("needs triton for inductor")

    import torch.nn as nn

    class UNet2DConditionModel(nn.Module):  # noqa: N801
        def __init__(self, dim):
            super().__init__()
            self.a = nn.Linear(dim, dim)
            self.b = nn.Linear(dim, dim)

        def forward(
            self,
            sample,
            timestep,
            return_dict = True,
        ):
            out = self.b(torch.nn.functional.silu(self.a(sample))) * timestep
            return types.SimpleNamespace(sample = out) if return_dict else (out,)

    torch.manual_seed(0)
    unet = UNet2DConditionModel(64).to("cuda", torch.bfloat16).eval()
    unet.compile(fullgraph = True, dynamic = False)
    compiled = unet._compiled_call_impl
    handles = cg.install_cuda_graphs(types.SimpleNamespace(unet = unet))
    try:
        assert isinstance(handles[0], cg.GraphedCompiledCall)
        for _ in range(3):
            x = torch.randn(2, 8, 64, device = "cuda", dtype = torch.bfloat16)
            t = torch.randn((), device = "cuda", dtype = torch.bfloat16)
            with torch.inference_mode():
                want = compiled(x, t, return_dict = False)[0]
                got = unet(x, t, return_dict = False)[0]
            assert torch.equal(got, want)
        assert handles[0].stats["captures"] == 1 and handles[0].stats["replays"] == 3
    finally:
        cg.uninstall_all(handles)
    assert unet._compiled_call_impl is compiled


@pytest.mark.parametrize("backend", ["sage", "sage_hub"])
def test_graph_eligible_declines_a_sage_denoiser(stub_torch, monkeypatch, backend):
    """SageAttention under a replayed graph renders noise (FLUX.1-schnell, A100), so a Sage load stays ungraphed; the
    kernels-hub build (sage_hub) is the same kernel."""
    dit = _FakeDiT()
    dit._unsloth_attention_backend = backend
    ok, reason = _eligible(monkeypatch, pipe = types.SimpleNamespace(transformer = dit))
    assert (ok, reason) == (False, "SageAttention is not CUDA-graph safe")


@pytest.mark.parametrize("backend", [None, "_native_cudnn", "flash", "native"])
def test_graph_eligible_keeps_other_backends(stub_torch, monkeypatch, backend):
    dit = _FakeDiT()
    dit._unsloth_attention_backend = backend
    assert _eligible(monkeypatch, pipe = types.SimpleNamespace(transformer = dit)) == (True, "eligible")


def _named_dit(name):
    return type(name, (_FakeDiT,), {})()


def _policy():
    from core.inference.diffusion_dynamic_text import PROMPT_LENGTH_POLICY
    return PROMPT_LENGTH_POLICY


def _step(
    handle,
    text_len,
    value = 0.0,
):
    """One denoiser call whose text stream is ``text_len`` tokens (the graph key follows it)."""
    return handle(
        _t((1, 64), value = value), encoder_hidden_states = _t((1, text_len)), return_dict = False
    )


def _render(
    handle,
    text_len,
    steps = 3,
    negative_len = 7,
):
    """A true-CFG render: per step the prompt's call, then the negative prompt's."""
    for i in range(steps):
        _step(handle, text_len, value = float(i))
        _step(handle, negative_len, value = float(i))


class _LenDiT:
    """``_FakeDiT`` that also takes the text stream."""

    def __init__(self):
        self.calls = 0

    def forward(
        self,
        hidden_states,
        encoder_hidden_states = None,
        return_dict = True,
    ):
        self.calls += 1
        return (_FakeTensor((1, 64), value = ("out", hidden_states.value), tag = "out"),)


def _len_dit(name):
    return type(name, (_LenDiT,), {})()


@pytest.mark.parametrize("name", sorted(_policy()))
def test_the_wrapper_reads_the_prompt_length_policy(stub_torch, monkeypatch, name):
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit(name))
    assert handle.length_varies is isinstance(_policy()[name], tuple)
    assert handle.length_sealed is False
    # whole-step graphs stay eligible for every family: only what they record changes
    ok, reason = _eligible(monkeypatch, pipe = types.SimpleNamespace(transformer = _named_dit(name)))
    assert (ok, reason) == (True, "eligible")


@side_stream
def test_a_new_prompt_length_after_the_first_render_records_nothing(stub_torch, monkeypatch):
    """Qwen-Image's text length follows the prompt: generation 2 with a new length recorded a graph on that render
    (seconds of capture). The first render's lengths replay; a new one runs the step ungraphed."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    module = _len_dit("QwenImageTransformer2DModel")
    handle = _armed(module)
    _render(handle, 3)
    assert handle.stats["captures"] == 2 and handle.length_sealed is True
    calls, replays, graphs = module.calls, handle.stats["replays"], stub_torch._records["graphs"][:]

    _render(handle, 15)
    assert handle.stats["captures"] == 2
    assert stub_torch._records["graphs"] == graphs
    assert handle.stats["length_eager"] == 3
    assert module.calls == calls + 3
    assert handle.stats["replays"] == replays + 3
    assert len(handle.cache) == 2 and handle.stats["evictions"] == 0

    _render(handle, 3)
    assert handle.stats["captures"] == 2 and handle.stats["replays"] == replays + 9
    assert handle.stats["length_eager"] == 3


@side_stream
def test_a_packed_denoiser_seals_new_prompt_lengths_at_its_canvas(stub_torch, monkeypatch):
    """Ideogram 4.6 packs [conditioning][image] into hidden_states: its length follows the prompt, so the scope is the
    canvas its pipeline labelled that length with (track_packed_scopes), else no new prompt length ever sealed."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    module = _len_dit("Ideogram46Transformer2DModel")
    table: dict = {}
    setattr(module, cg.PACKED_SCOPE_ATTR, table)
    handle = _armed(module)
    assert handle.length_varies is True

    def render(
        cond_len,
        canvas = 64,
        negative = 7,
    ):
        table[cond_len + canvas] = ("canvas", canvas)
        table[negative + canvas] = ("canvas", canvas)
        for i in range(3):
            for n in (cond_len, negative):
                handle(_t((1, n + canvas), value = float(i)), return_dict = False)

    render(3)
    cg.seal_lengths((handle,))
    assert handle.stats["captures"] == 2 and handle.length_sealed is True
    render(15)
    assert handle.stats["captures"] == 2 and handle.stats["length_eager"] == 3
    # A new canvas is a new scope: it records.
    render(15, canvas = 96)
    assert handle.stats["captures"] == 4


def _planned_len_handle(stub_torch, monkeypatch):
    import contextlib

    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit("QwenImage21Transformer2DModel"))
    orig = handle.orig
    handle.plan = lambda mod, args, kwargs: (orig, {"hidden_states": args[0], **kwargs})
    monkeypatch.setattr(_FakeTensor, "is_inference", lambda self: False, raising = False)
    monkeypatch.setattr(
        stub_torch, "inference_mode", lambda *a, **k: contextlib.nullcontext(), raising = False
    )
    monkeypatch.setattr(cg, "_graph_without_flush", stub_torch.cuda.graph)
    return handle


@side_stream
def test_a_planned_negative_of_another_length_records_on_the_first_render(stub_torch, monkeypatch):
    """The negative is still warming when the positive's replay seals the scope; it must still record."""
    handle = _planned_len_handle(stub_torch, monkeypatch)
    for _ in range(2):
        _render(handle, 3, steps = 4)
        cg.seal_lengths((handle,))
    assert handle.length_sealed is True
    assert handle.stats["captures"] == 2 and handle.stats["shape_warmups"] == 1
    assert handle.stats["length_eager"] == 0
    assert handle.stats["replays"] == 2 * 4 * 2 - 1
    _render(handle, 15, steps = 2, negative_len = 3)
    assert handle.stats["captures"] == 2 and handle.stats["length_eager"] == 2


@side_stream
def test_a_warmup_from_before_a_reset_does_not_reopen_the_sealed_scope(stub_torch, monkeypatch):
    handle = _planned_len_handle(stub_torch, monkeypatch)
    _step(handle, 3)
    _step(handle, 7)
    assert handle.stats["captures"] == 1 and handle.stats["shape_warmups"] == 1
    handle.reset()
    for i in range(3):
        _step(handle, 3, value = float(i))
    cg.seal_lengths((handle,))
    assert handle.length_sealed is True
    captures = handle.stats["captures"]
    for i in range(3):
        _step(handle, 7, value = float(i))
    assert handle.stats["captures"] == captures
    assert handle.stats["length_eager"] == 3


@side_stream
def test_a_warmup_from_an_earlier_render_does_not_reopen_the_sealed_scope(stub_torch, monkeypatch):
    handle = _planned_len_handle(stub_torch, monkeypatch)
    _step(handle, 3)
    _step(handle, 7)
    cg.seal_lengths((handle,))
    assert handle.length_sealed is True
    _render(handle, 3, steps = 2)
    assert handle.stats["captures"] == 1 and handle.stats["length_eager"] == 2


def test_the_ungraphed_step_returns_what_the_step_itself_returns(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit("ZImageTransformer2DModel"))
    _render(handle, 32, negative_len = 32)
    out = _step(handle, 64, value = 5.0)
    assert out[0].value == ("out", 5.0) and out[0].clone_of is None


def test_a_fixed_length_family_records_as_before(stub_torch):
    handle = _armed(_len_dit("Flux2Transformer2DModel"))
    _render(handle, 512, negative_len = 512)
    _render(handle, 300, negative_len = 300)  # (cannot happen for FLUX.2: its text is padded to 512)
    # what it did before this policy: every new shape records (behaviour only, so it holds on either side)
    assert handle.stats["captures"] == 2 and handle.stats.get("length_eager", 0) == 0
    assert not getattr(handle, "length_sealed", False)


@side_stream
def test_reset_reopens_the_first_render(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit("QwenImageTransformer2DModel"))
    _render(handle, 3)
    handle.reset()  # a LoRA changed the weights: nothing recorded is left to replay
    assert handle.length_sealed is False
    _render(handle, 15)
    assert handle.stats["captures"] == 4 and handle.stats["length_eager"] == 0
    assert handle.length_sealed is True


@side_stream
def test_the_every_length_switch_records_each_new_length(stub_torch, monkeypatch):
    monkeypatch.setenv(cg.EVERY_LENGTH_ENV, "1")
    handle = _armed(_len_dit("QwenImageTransformer2DModel"))
    _render(handle, 3)
    _render(handle, 15)
    assert handle.length_varies is False and handle.stats["captures"] == 3


@side_stream
def test_seal_lengths_closes_a_first_render_that_never_replayed(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    varying = _armed(_len_dit("QwenImageTransformer2DModel"))
    fixed = _armed(_len_dit("Flux2Transformer2DModel"))
    idle = _armed(_len_dit("Flux3Transformer2DModel"))
    _step(varying, 3)
    _step(fixed, 512)
    assert varying.length_sealed is False
    cg.seal_lengths((varying, fixed, idle, object()))
    assert varying.length_sealed is True
    assert fixed.length_sealed is False
    assert idle.length_sealed is False
    _step(varying, 15)
    assert varying.stats["captures"] == 1 and varying.stats["length_eager"] == 1


@side_stream
def test_describe_reports_the_seal(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit("QwenImageTransformer2DModel"))
    _render(handle, 3)
    _render(handle, 15)
    info = handle.describe()
    assert info["length_sealed"] is True and info["stats"]["length_eager"] == 3
    json.dumps(info)


def test_block_graphs_decline_a_variable_length_denoiser(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.FORCE_FAMILIES_ENV, raising = False)
    pipe = types.SimpleNamespace(transformer = _named_dit("QwenImageTransformer2DModel"))
    assert cg.prompt_length_reason(pipe).startswith(cg.PROMPT_LENGTH_REASON)
    assert (
        cg.prompt_length_reason(
            types.SimpleNamespace(transformer = _named_dit("Flux2Transformer2DModel"))
        )
        is None
    )
    family = types.SimpleNamespace(name = "qwen-image")
    monkeypatch.setenv(cg.FORCE_FAMILIES_ENV, "qwen-image")
    assert cg.prompt_length_reason(pipe, family) is None


def _render_at(
    handle,
    width,
    text_len,
    steps = 2,
    negative_len = 7,
):
    """A true-CFG render at latent width ``width`` (the image scope) with a ``text_len``-token prompt."""
    for i in range(steps):
        handle(
            _t((1, width), value = float(i)),
            encoder_hidden_states = _t((1, text_len)),
            return_dict = False,
        )
        handle(
            _t((1, width), value = float(i)),
            encoder_hidden_states = _t((1, negative_len)),
            return_dict = False,
        )


@side_stream
def test_a_new_resolution_still_records_after_the_seal(stub_torch, monkeypatch):
    """The seal stops new TEXT lengths only: a later render at a new resolution (or batch) is a new image scope and
    records its first render, as before; a further new prompt length at that resolution then runs ungraphed."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit("QwenImageTransformer2DModel"), max_graphs = 8)
    _render_at(handle, 64, 3)
    assert handle.stats["captures"] == 2 and handle.length_sealed
    _render_at(handle, 128, 15)
    assert handle.stats["captures"] == 4 and handle.stats["length_eager"] == 0
    replays = handle.stats["replays"]
    _render_at(handle, 128, 40)
    assert handle.stats["captures"] == 4 and handle.stats["length_eager"] == 2
    assert handle.stats["replays"] == replays + 2
    _render_at(handle, 64, 40)
    assert handle.stats["captures"] == 4 and handle.stats["length_eager"] == 4


@side_stream
def test_a_render_with_no_capture_after_reset_does_not_seal(stub_torch, monkeypatch):
    """seal_lengths counts captures since the last reset: a first render after reset that recorded nothing (bypassed
    here, or a planned step that only warmed up) must not seal an empty cache, or its key runs ungraphed forever."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit("QwenImageTransformer2DModel"))
    _render(handle, 3)
    handle.reset()
    handle.set_bypass(True)
    _render(handle, 15)
    handle.set_bypass(False)
    cg.seal_lengths((handle,))
    assert handle.length_sealed is False
    _render(handle, 15)
    assert handle.stats["captures"] == 4 and handle.stats["length_eager"] == 0


@side_stream
def test_a_step_dependent_key_seals_only_when_the_render_ends(stub_torch, monkeypatch):
    """A key that also follows the step (NVFP4's protect branch, a pre-hook's branch flag) gets a new variant on a
    later step of the first render: a replay on step 2 must not seal the scope before that variant records."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    module = _len_dit("QwenImageTransformer2DModel")
    branch = {"v": "a"}
    setattr(module, cg.GRAPH_KEY_EXTRA_ATTR, lambda: branch["v"])
    handle = _armed(module, max_graphs = 8)
    for i, flag in enumerate(("a", "a", "b", "b")):
        branch["v"] = flag
        _step(handle, 3, value = float(i))
    assert handle.stats["captures"] == 2 and handle.stats["length_eager"] == 0
    assert handle.length_sealed is False
    cg.seal_lengths((handle,))
    assert handle.length_sealed is True
    _step(handle, 15)
    assert handle.stats["captures"] == 2 and handle.stats["length_eager"] == 1


@pytest.mark.parametrize("runs", [1, 2, 3, 5])
def test_a_branch_key_records_on_its_first_call_as_before(stub_torch, monkeypatch, runs):
    """A step-keyed branch (NVFP4 protect, a pre-hook's flag) may run on only 1-3 steps of a render, which real
    warm-ups could not finish: every branch key records on its first call with side-stream warm-ups, as before, so
    the first render already replays it and later renders record nothing new."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    module = _len_dit("QwenImageTransformer2DModel")
    branch = {"v": "a"}
    setattr(module, cg.GRAPH_KEY_EXTRA_ATTR, lambda: branch["v"])
    handle = _armed(module, max_graphs = 8)
    flags = ("a",) * 5 + ("b",) * runs
    replays = []
    for _ in range(2):
        cg.note_render_steps((handle,), len(flags))
        before = handle.stats["replays"]
        for i, flag in enumerate(flags):
            branch["v"] = flag
            _step(handle, 3, value = float(i))
        cg.seal_lengths((handle,))
        replays.append(handle.stats["replays"] - before)
    assert handle.stats["real_warmups"] == 0 and handle.stats["captures"] == 2
    assert replays == [len(flags), len(flags)] and handle.stats["length_eager"] == 0
    branch["v"] = "a"
    _step(handle, 15)
    assert handle.stats["length_eager"] == 1, "a new prompt length after the seal still runs eager"


class _RefDiT(_LenDiT):
    def forward(
        self,
        hidden_states,
        encoder_hidden_states = None,
        image_cond_hidden_states = None,
        image_cond_ids = None,
        return_dict = True,
    ):
        return super().forward(hidden_states, encoder_hidden_states, return_dict)


@side_stream
def test_separate_reference_images_are_part_of_the_image_scope(stub_torch, monkeypatch):
    """FLUX.3 passes its reference images apart from the latents: a new reference layout at the same output size is a
    new scope that records its first render, not a sealed one that runs ungraphed."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    module = type("Flux3Transformer2DModel", (_RefDiT,), {})()
    handle = _armed(module, max_graphs = 8)
    assert handle.length_varies is True

    def call(
        text_len,
        refs,
        value = 0.0,
    ):
        kw = {}
        if refs:
            kw = {"image_cond_hidden_states": _t((1, refs)), "image_cond_ids": _t((refs, 3))}
        return handle(
            _t((1, 64), value = value),
            encoder_hidden_states = _t((1, text_len)),
            return_dict = False,
            **kw,
        )

    for i in range(2):
        call(3, 0, float(i))  # text-only render: records, then replays and seals its scope
    assert handle.stats["captures"] == 1 and handle.length_sealed
    for i in range(2):
        call(3, 16, float(i))
    assert handle.stats["captures"] == 2 and handle.stats["length_eager"] == 0
    call(9, 16)
    assert handle.stats["captures"] == 2 and handle.stats["length_eager"] == 1


def test_the_every_length_switch_keeps_block_graphs(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.FORCE_FAMILIES_ENV, raising = False)
    pipe = types.SimpleNamespace(transformer = _named_dit("QwenImageTransformer2DModel"))
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    assert cg.prompt_length_reason(pipe) is not None
    monkeypatch.setenv(cg.EVERY_LENGTH_ENV, "1")
    assert cg.prompt_length_reason(pipe) is None


def test_real_cuda_new_length_eager_step_hands_blocks_the_recorded_tensor_kind():
    """A new-length eager step must not recompile compiled blocks by passing them inference tensors."""
    torch = pytest.importorskip("torch")
    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import torch.nn as nn
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    counter = CompileCounter()

    class Block(nn.Module):
        def forward(self, x, mod):
            return x * (1 + mod) + mod

    class LenDiT(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.proj = nn.Linear(dim, dim)
            self.block = torch.compile(Block(), backend = counter, dynamic = False)

        def forward(
            self,
            hidden_states,
            encoder_hidden_states,
            mod,
            return_dict = True,
        ):
            x = self.proj(hidden_states) + encoder_hidden_states.mean()
            out = self.block(x, mod)
            return types.SimpleNamespace(sample = out) if return_dict else (out,)

    dim = 32
    torch.manual_seed(0)
    module = type("Flux3Transformer2DModel", (LenDiT,), {})(dim).to("cuda").eval()
    handle = cg.GraphedForward(module).enable()
    assert handle.length_varies
    hidden = torch.randn(1, 16, dim, device = "cuda")

    def render(text_len):
        outs = []
        with torch.inference_mode():
            txt = torch.randn(1, text_len, dim, device = "cuda")
            mod = torch.randn(1, 16, dim, device = "cuda")
            x = module.proj(hidden) + txt.mean()
            want = x * (1 + mod) + mod
            for _ in range(3):
                outs.append((module(hidden, txt, mod, return_dict = False)[0], want))
        cg.seal_lengths([handle])
        return outs

    try:
        render(5)
        assert handle.stats["captures"] == 1 and handle.stats["replays"] == 3
        frames = counter.frame_count
        for got, want in render(9):
            assert torch.allclose(got, want)
        assert handle.stats["length_eager"] == 3 and handle.stats["captures"] == 1
        # Before: the block recompiled for an inference ``mod``.
        assert counter.frame_count == frames
    finally:
        cg.uninstall_all([handle])


def test_new_length_eager_step_hands_blocks_normal_tensors_on_cpu(monkeypatch):
    """CPU twin of the CUDA test above, through the real ``__call__``."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "_dynamo"):
        pytest.skip("needs torch._dynamo")
    import torch.nn as nn
    from torch._dynamo.testing import CompileCounter

    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    torch._dynamo.reset()
    counter = CompileCounter()
    seen: list = []

    class Block(nn.Module):
        def forward(self, x, mod):
            return x * (1 + mod) + mod

    block = torch.compile(Block(), backend = counter, dynamic = False)

    class LenDiT(nn.Module):
        def forward(
            self,
            hidden_states,
            encoder_hidden_states,
            mod,
            return_dict = True,
        ):
            seen.append(mod.is_inference())
            return (block(hidden_states + encoder_hidden_states.mean(), mod),)

    module = type("Flux3Transformer2DModel", (LenDiT,), {})()
    handle = _armed(module)
    assert handle.length_varies and handle.plan is None
    hidden = torch.randn(1, 16, 8)
    try:
        with torch.inference_mode():
            txt, mod = torch.randn(1, 9, 8), torch.randn(1, 16, 8)
            statics = handle._statics([hidden, txt, mod])
            handle.orig(*statics, return_dict = False)
            frames = counter.frame_count
            handle._sealed_scopes.add(cg._image_scope((hidden,), {}))
            got = module(hidden, txt, mod, return_dict = False)[0]
        assert handle.stats["length_eager"] == 1 and handle.stats["captures"] == 0
        # Before: the block recompiled for an inference ``mod``.
        assert counter.frame_count == frames
        assert seen == [False, False]
        assert torch.equal(got, (hidden + txt.mean()) * (1 + mod) + mod)
    finally:
        cg.uninstall_all([handle])


def test_eager_as_recorded_runs_the_original_call_when_the_copies_do_not_fit(monkeypatch):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    seen: list = []

    class LenDiT(nn.Module):
        def forward(
            self,
            hidden_states,
            encoder_hidden_states,
            return_dict = True,
        ):
            seen.append(encoder_hidden_states.is_inference())
            return (hidden_states + encoder_hidden_states.mean(),)

    module = type("Flux3Transformer2DModel", (LenDiT,), {})()
    handle = _armed(module)

    def no_room(tensors):
        raise torch.cuda.OutOfMemoryError("no room")

    monkeypatch.setattr(handle, "_statics", no_room)
    try:
        with torch.inference_mode():
            hidden, txt = torch.randn(1, 4, 8), torch.randn(1, 3, 8)
            got = handle._eager_as_recorded((hidden, txt), {"return_dict": False})[0]
        assert seen == [True]
        assert torch.equal(got, hidden + txt.mean())
    finally:
        cg.uninstall_all([handle])


@side_stream
def test_a_refused_capture_runs_eager_and_records_on_a_later_call(stub_torch, monkeypatch):
    monkeypatch.setattr(cg, "OUTSIDE_WAIT_S", 0.05)
    retired = []
    real_retire = cg.retire_failed_capture
    monkeypatch.setattr(
        cg, "retire_failed_capture", lambda *a, **k: retired.append(a) or real_retire(*a, **k)
    )
    module = _FakeDiT()
    handle = _armed(module)
    cg.capture_hold()  # replica-side work that does not drain
    try:
        handle(_t(), timestep = _t((1,)), return_dict = False)
        assert handle.poisoned is False and handle.stats["captures"] == 0
        assert handle.stats["capture_refusals"] == 1 and handle.stats["eager_calls"] == 1
        assert retired == [] and not handle.cache and cg._CAPTURE_DEPTH == 0
        calls = module.calls
        # while the count stands a capture is refused up front, warm-ups included
        handle(_t(), timestep = _t((1,)), return_dict = False)
        assert handle.stats["capture_refusals"] == 2 and module.calls == calls + 1
    finally:
        cg.capture_release()
    calls = module.calls
    handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned is False and handle.stats["captures"] == 1
    assert module.calls == calls + cg.WARMUP_ITERS + 1
    assert retired == []


@side_stream
def test_capture_warmups_wait_for_held_replica_work(stub_torch):
    seen = []

    class Dit(_FakeDiT):
        def forward(self, *args, **kwargs):
            seen.append(cg._OUTSIDE_JOBS)
            return super().forward(*args, **kwargs)

    handle = _armed(Dit())
    held, release = threading.Event(), threading.Event()

    def replica_job():
        with cg.outside_capture():
            held.set()
            release.wait(5)

    worker = threading.Thread(target = replica_job)
    worker.start()
    assert held.wait(5)
    timer = threading.Timer(0.3, release.set)
    timer.start()
    handle(_t(), timestep = _t((1,)), return_dict = False)
    worker.join(5)
    timer.join(5)
    assert handle.stats["captures"] == 1
    assert seen == [0] * (cg.WARMUP_ITERS + 1)
    assert cg._OUTSIDE_JOBS == 0 and cg._CAPTURE_DEPTH == 0


def test_engagement_reports_captures_replays_and_per_card_segments():
    """Status shows whether the graph layers are ENGAGED, not only that nothing recompiled."""
    import types as _types

    seg = _types.SimpleNamespace(stats = {"segment_captures": 2, "segment_replays": 30})
    whole = _types.SimpleNamespace(
        cache = {1: None},
        stats = {"captures": 1, "replays": 7, "eager_calls": 2, "invalidations": 0},
        placement = None,
        poisoned = False,
        capture_error = None,
    )
    blocks = _types.SimpleNamespace(
        cache = {},
        stats = {"captures": 3, "replays": 9},
        placement = None,
        poisoned = False,
        capture_error = None,
        segments = [seg],
    )
    out = cg.engagement((whole, blocks))
    assert out["graphs"] == 1 and out["captures"] == 4 and out["replays"] == 16
    assert out["eager_calls"] == 2 and out["segment_captures"] == 2 and out["segment_replays"] == 30
    assert set(out) >= {"dynamo_frames", "graph_breaks"}
    assert cg.engagement(())["captures"] == 0


def test_engagement_counts_the_per_block_graphs_a_whole_step_graph_fell_back_to():
    import types as _types

    seg = _types.SimpleNamespace(stats = {"segment_captures": 1, "segment_replays": 12})
    blocks = _types.SimpleNamespace(
        cache = {1: None, 2: None},
        stats = {"captures": 5, "replays": 40},
        placement = None,
        poisoned = False,
        capture_error = None,
        segments = [seg],
    )
    step = _types.SimpleNamespace(
        cache = {},
        stats = {"captures": 1, "replays": 2, "eager_calls": 3, "fallbacks": 1},
        placement = None,
        poisoned = True,
        capture_error = None,
        fallback_handle = blocks,
    )
    out = cg.engagement((step,))
    assert out["graphs"] == 2 and out["captures"] == 6 and out["replays"] == 42
    assert out["fallbacks"] == 1 and out["segment_captures"] == 1 and out["segment_replays"] == 12


def test_status_response_models_keep_graph_engagement():
    from models.inference import DiffusionStatusResponse, VideoStatusResponse
    counters = {"graphs": 1, "captures": 1, "replays": 7, "eager_calls": 0}
    for model in (DiffusionStatusResponse, VideoStatusResponse):
        dumped = model.model_validate({"graph_engagement": counters}).model_dump()
        assert dumped["graph_engagement"] == counters
        assert model.model_validate({}).model_dump()["graph_engagement"] is None


# --- Real-step warm-up (the default; UNSLOTH_DIFFUSION_GRAPH_REAL_WARMUP=0 keeps the side-stream warm-ups) ---


@pytest.mark.parametrize(
    "value, real", [(None, True), ("1", True), ("0", False), ("off", False), ("false", False)]
)
def test_real_warmup_is_on_unless_switched_off(stub_torch, monkeypatch, value, real):
    if value is None:
        monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    else:
        monkeypatch.setenv(cg.REAL_WARMUP_ENV, value)
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    handle(_t(value = 1.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.stats["real_warmups"] == (1 if real else 0)
    assert handle.stats["captures"] == (0 if real else 1)
    assert module.calls == (1 if real else cg.WARMUP_ITERS + 1)


def test_real_warmup_runs_no_discarded_forward(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    for i in range(cg.WARMUP_ITERS):
        out = handle(_t(value = float(i)), timestep = _t((1,), value = 10.0), return_dict = False)
        # a real step: the module ran once and its output is what the caller gets
        assert module.calls == i + 1
        assert out[0].value == ("out", i + 1)
    assert handle.stats["real_warmups"] == cg.WARMUP_ITERS
    assert handle.stats["captures"] == 0 and handle.stats["replays"] == 0
    # the warm-ups ran on copies laid out like the capture statics, never on the caller's tensors
    assert all(seen[0].tag != "live" or seen[0].copied_from for seen in module.seen)

    handle(_t(value = 9.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.stats["captures"] == 1 and handle.stats["replays"] == 1
    # only the recording pass ran the module: no side-stream warm-up before it
    assert module.calls == cg.WARMUP_ITERS + 1

    handle(_t(value = 11.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.stats["replays"] == 2
    assert module.calls == cg.WARMUP_ITERS + 1


def test_real_warmup_starts_over_after_reset(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    for i in range(cg.WARMUP_ITERS + 1):
        handle(_t(value = float(i)), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.stats["captures"] == 1
    handle.reset()
    before = module.calls
    handle(_t(value = 5.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert (
        handle.stats["captures"] == 1
    )  # nothing recorded yet: the new weights warm on a real step first
    assert handle.stats["real_warmups"] == cg.WARMUP_ITERS + 1
    assert module.calls == before + 1


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_a_render_of_up_to_warmup_steps_records_on_its_first_call_as_before(
    stub_torch, monkeypatch, steps
):
    """A 1-3 step render (SDXL-Turbo's 1-step default, low-strength img2img) cannot finish real warm-ups: the key
    records on its first call with side-stream warm-ups, as before, so every step of every render replays."""
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    module = _FakeDiT()
    handle = _armed(module)
    replays = []
    for r in range(5):
        cg.note_render_steps((handle,), steps)
        before = handle.stats["replays"]
        for i in range(steps):
            handle(_t(value = float(r * 10 + i)), timestep = _t((1,), value = 10.0), return_dict = False)
        cg.seal_lengths((handle,))
        replays.append(handle.stats["replays"] - before)
    assert replays == [steps] * 5
    assert handle.stats["real_warmups"] == 0 and handle.stats["captures"] == 1
    assert module.calls == cg.WARMUP_ITERS + 1


@pytest.mark.parametrize("steps, real", [(None, 0), (4, cg.WARMUP_ITERS), (8, cg.WARMUP_ITERS)])
def test_real_warmups_need_a_render_of_more_steps_than_the_warmups(
    stub_torch, monkeypatch, steps, real
):
    """Real warm-ups run only where the render said it has more steps than the warm-ups; a call with no step count
    (any caller outside a render) records on its first call as before."""
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), steps)
    for i in range(4):
        handle(_t(value = float(i)), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.stats["real_warmups"] == real and handle.stats["captures"] == 1
    assert handle.stats["replays"] == 4 - real
    cg.seal_lengths((handle,))
    assert handle._render_steps is None, "the next render says its own step count"


def test_a_one_step_render_with_no_step_count_replays_from_the_first_render(stub_torch):
    """SDXL-Turbo's 1-step default through a caller that names no step count: the key records on its first call,
    so every render replays, as on main (renders 2-3 never run eager waiting for real warm-ups)."""
    module = _FakeDiT()
    handle = _armed(module)
    replays = []
    for r in range(5):
        before = handle.stats["replays"]
        handle(_t(value = float(r)), timestep = _t((1,), value = 10.0), return_dict = False)
        cg.seal_lengths((handle,))
        replays.append(handle.stats["replays"] - before)
    assert replays == [1, 1, 1, 1, 1]
    assert handle.stats["captures"] == 1 and module.calls == cg.WARMUP_ITERS + 1


def test_several_denoisers_keep_the_side_stream_warmups(stub_torch, monkeypatch):
    """Experts that split a render's steps (Wan 2.2's two transformers) may each run fewer than the warm-ups need:
    a pipeline of more than one denoiser keeps the side-stream warm-ups."""
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    first, second = _armed(), _armed()
    cg.note_render_steps((first, second), 8)
    assert first._render_steps is None and second._render_steps is None
    first(_t(), timestep = _t((1,)), return_dict = False)
    assert first.stats["real_warmups"] == 0 and first.stats["captures"] == 1


def _warm(handle, *args, **kwargs):
    """A key's WARMUP_ITERS real warm-up steps (the default): eager, nothing recorded."""
    for _ in range(cg.WARMUP_ITERS):
        handle(*args, **kwargs)
    assert handle.stats["captures"] == 0


def test_real_warmup_records_on_the_step_after_its_warmups_and_copies_statics(stub_torch):
    """test_capture_then_replay_uses_one_graph_and_copies_statics on the default: the step after the warm-ups
    records once (one device sync, no side-stream forward) and replays from statics refreshed per call."""
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    warm, first, second = _t(value = 0.5), _t(value = 1.0), _t(value = 2.0)
    _warm(handle, warm, timestep = _t((1,), value = 5.0), return_dict = False)
    handle(first, timestep = _t((1,), value = 10.0), return_dict = False)
    handle(second, timestep = _t((1,), value = 20.0), return_dict = False)

    assert handle.stats["captures"] == 1 and handle.stats["replays"] == 2 and len(handle.cache) == 1
    entry = next(iter(handle.cache.values()))
    assert entry.static[0].copied_from == [first, first, second]
    assert entry.static[0].value == 2.0 and entry.graph.replays == 2
    assert module.calls == cg.WARMUP_ITERS + 1
    assert stub_torch._records["synchronize"] == 1


def test_real_warmup_warms_a_new_shape_before_its_second_graph(stub_torch):
    """test_new_shape_adds_a_second_graph on the default: each key warms on its own real steps, then records."""
    handle = _armed()
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    _warm(handle, _t((1, 4)), timestep = _t((1,)), return_dict = False)
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 1
    for _ in range(cg.WARMUP_ITERS):
        handle(_t((2, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 1 and handle.stats["real_warmups"] == 2 * cg.WARMUP_ITERS
    handle(_t((2, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 2 and len(handle.cache) == 2 and handle.poisoned is False


def test_real_warmup_capture_exception_poisons_and_returns_the_eager_result(stub_torch):
    """A capture error after real warm-ups poisons the wrapper; the step returns eager output."""
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory during capture")
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    _warm(handle, _t(), timestep = _t((1,)), return_dict = False)
    out = handle(_t(), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned is True and handle.stats["fallbacks"] == 1
    assert handle.capture_error["type"] == "RuntimeError"
    assert (
        module.calls == cg.WARMUP_ITERS + 1
    )  # the warm-ups, then the eager retry (the recording never began)
    assert out[0].value == ("out", module.calls)


def test_real_warmup_copy_failure_runs_the_step_eager(stub_torch, monkeypatch):
    """Copies for a real warm-up that do not fit (OOM) poison the wrapper and the step returns its eager output,
    as a failed capture does on the side-stream path, instead of failing the render."""
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups

    def boom(_live):
        raise RuntimeError("CUDA out of memory copying the warm-up inputs")

    monkeypatch.setattr(handle, "_statics", boom)
    out = handle(_t(value = 3.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.poisoned is True and handle.stats["fallbacks"] == 1
    assert module.calls == 1 and out[0].value == ("out", 1)
    handle(_t(value = 4.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert module.calls == 2 and handle.stats["captures"] == 0


def test_real_warmup_host_tensor_poisons_at_the_recording(stub_torch):
    """A host tensor in the step is refused when the step would record, after its warm-ups; every step still runs."""
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    _warm(handle, _t(device_type = "cpu"), timestep = _t((1,)), return_dict = False)
    out = handle(_t(device_type = "cpu"), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned is True and handle.stats["refused_host_tensor"] == 1
    assert "not on cuda" in handle.capture_error["msg"]
    assert module.calls == cg.WARMUP_ITERS + 1 and out[0].value == ("out", module.calls)


def test_real_warmup_prewarms_the_nvfp4_layers_before_its_first_step(stub_torch, record_prewarm):
    """NVFP4 GEMMs are tuned before the first real warm-up step, as before the side-stream ones: an untuned eager
    step would run another tactic than the replays of the same seed's next render."""
    module = _NVFP4DiT([("blocks.0.attention.to_q", _FakeNVFP4Linear())])
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    handle(_t((2, 8, 4)), timestep = _t((1,)), return_dict = False)
    assert len(record_prewarm) == 1 and module.calls == 1
    tuned_module, shapes = record_prewarm[0]
    assert tuned_module is module and 1 in shapes and 16 in shapes
    for _ in range(cg.WARMUP_ITERS):
        handle(_t((2, 8, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 1 and handle.poisoned is False


def test_a_failed_nvfp4_prewarm_before_the_real_warmup_runs_the_step_eager(stub_torch, monkeypatch):
    """The prewarm failing before the first real warm-up step is a failed capture, as on the side-stream path: the
    step returns the eager output and the load runs eager, never the exception."""
    from core.inference import diffusion_nvfp4_linear as nl

    def boom(*_a, **_k):
        raise RuntimeError("tactic tuning failed")

    monkeypatch.setattr(nl, "nvfp4_prewarm", boom)
    module = _NVFP4DiT([("blocks.0.attention.to_q", _FakeNVFP4Linear())])
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    out = handle(_t((2, 8, 4)), timestep = _t((1,)), return_dict = False)
    assert out is not None and module.calls == 1
    assert handle.poisoned is True and handle.stats["fallbacks"] == 1
    for _ in range(cg.WARMUP_ITERS + 1):
        handle(_t((2, 8, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == 0 and module.calls == cg.WARMUP_ITERS + 2


def test_real_warmup_leaves_unbaked_nvfp4_scales_to_the_capture_refusal(stub_torch, record_prewarm):
    """Uncalibrated NVFP4 scales skip real warm-up; the capture refuses the load (eager)."""
    module = _NVFP4DiT([("blocks.0.attention.to_q", _FakeNVFP4Linear(baked = False))])
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    handle(_t((2, 8, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["real_warmups"] == 0 and handle.poisoned is True
    assert "unbaked" in handle.capture_error["msg"]


def test_a_first_render_of_real_warmups_only_keeps_its_length_window_open(stub_torch, monkeypatch):
    """A true-CFG render shorter than the warm-ups records nothing, so seal_lengths leaves its scope open and the
    next render's first steps record its lengths (no step of a later render runs ungraphed for want of a seal)."""
    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    handle = _armed(_len_dit("QwenImageTransformer2DModel"))
    cg.note_render_steps((handle,), 8)  # a render with the steps to finish its warm-ups
    _render(handle, 3, steps = cg.WARMUP_ITERS)
    cg.seal_lengths((handle,))
    assert handle.stats["captures"] == 0 and handle.length_sealed is False
    _render(handle, 3, steps = 2)
    assert handle.stats["captures"] == 2 and handle.stats["length_eager"] == 0
    assert handle.stats["replays"] == 4


def test_real_cuda_real_warmup_matches_eager_bit_for_bit(monkeypatch):
    torch = pytest.importorskip("torch")
    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import torch.nn as nn

    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)

    class TinyDiT(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.proj_in = nn.Linear(dim, dim)
            self.act = nn.SiLU()
            self.proj_out = nn.Linear(dim, dim)
            self.runs = 0

        def forward(
            self,
            hidden_states,
            timestep,
            return_dict = True,
        ):
            self.runs += 1
            out = self.proj_out(self.act(self.proj_in(hidden_states))) + timestep
            if return_dict:
                return types.SimpleNamespace(sample = out)
            return (out,)

    torch.manual_seed(0)
    dim = 64
    module = TinyDiT(dim).to("cuda", torch.bfloat16).eval()
    handle = cg.GraphedForward(module).enable()
    cg.note_render_steps((handle,), 8)
    try:
        steps = cg.WARMUP_ITERS + 3
        for _ in range(steps):
            hidden = torch.randn(2, 8, dim, device = "cuda", dtype = torch.bfloat16)
            timestep = torch.randn(1, 1, device = "cuda", dtype = torch.bfloat16)
            with torch.inference_mode():
                want = handle.orig(hidden_states = hidden, timestep = timestep, return_dict = False)[0]
                got = module(hidden_states = hidden, timestep = timestep, return_dict = False)[0]
            assert torch.equal(got, want)
        assert handle.stats["real_warmups"] == cg.WARMUP_ITERS
        assert handle.stats["captures"] == 1
        assert handle.stats["replays"] == 3
        # steps reference calls + WARMUP_ITERS real warm-ups + one recording pass; the default path adds WARMUP_ITERS
        assert module.runs == steps + cg.WARMUP_ITERS + 1
    finally:
        handle.disable()


# ---------------------------------------------------------------- batched (coalesced) graph keys


@side_stream
def test_a_users_coalesced_call_never_records_a_batched_graph(stub_torch):
    handle = _armed()
    with cg.batch_rows(2):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["captures"] == 0
    assert handle.stats["batch_eager"] == 1
    assert handle.cache == {}


@side_stream
def test_a_race_records_batch_sizes_two_and_four_next_to_size_one(stub_torch):
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    with cg.batch_rows(3, capture = True):
        handle(_t((3, 4)), timestep = _t((3,)), return_dict = False)
    with cg.batch_rows(4, capture = True):
        handle(_t((4, 4)), timestep = _t((4,)), return_dict = False)
    assert handle.stats["captures"] == 3
    assert handle.stats["batch_captures"] == 2
    assert sorted(handle._batched.values()) == [2, 4]
    assert handle.describe()["batched_graphs"] == [2, 4]
    # A recorded batch size replays inside a user's call (no recording needed).
    before = handle.stats["replays"]
    with cg.batch_rows(2):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["replays"] == before + 1


@side_stream
def test_batched_graphs_have_their_own_budget_beside_the_size_one_graphs(stub_torch):
    """A full size-1 cache neither blocks a batch-size graph nor loses a slot to one, and the other way round: batch
    graphs never take a size-1 prompt-length variant's slot."""
    handle = cg.GraphedForward(_FakeDiT(), max_graphs = 2).enable()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    handle(_t((1, 8)), timestep = _t((1,)), return_dict = False)
    keys = set(handle.cache)
    for rows in (4, 2):
        with cg.batch_rows(rows, capture = True):
            handle(_t((rows, 4)), timestep = _t((rows,)), return_dict = False)
    assert keys <= set(handle.cache) and len(handle.cache) == 4
    assert handle.stats["batch_captures"] == 2 and handle.stats["evictions"] == 0
    # A third size-1 shape: the size-1 budget is full (cap skip), the batched graphs are not taken.
    handle(_t((1, 16)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["cap_skips"] == 1 and len(handle.cache) == 4
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 8)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["batch_eager"] == 1, "the batched budget is full"


@side_stream
def test_batched_graphs_record_into_their_own_pool_unless_shared(stub_torch, monkeypatch):
    """torch frees a pool's blocks only once no graph uses it: in the size-1 graphs' pool, dropping the batched graphs
    would give nothing back."""
    cg._BATCH_POOL_BOX[0] = None
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    with cg.batch_rows(4, capture = True):
        handle(_t((4, 4)), timestep = _t((4,)), return_dict = False)
    single = [e.pool_token for k, e in handle.cache.items() if k not in handle._batched]
    batched = {e.pool_token for k, e in handle.cache.items() if k in handle._batched}
    assert (
        len(batched) == 1 and single[0] not in batched
    ), "one pool for every batched graph, apart from size 1"
    handle.drop_batched()
    assert cg._BATCH_POOL_BOX[0] is None and cg._POOL_BOX[0] is not None
    cg._BATCH_POOL_BOX[0] = None
    monkeypatch.setenv(cg.BATCH_POOL_ENV, "shared")
    other = _armed()
    other(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        other(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert len({e.pool_token for e in other.cache.values()}) == 1
    cg._BATCH_POOL_BOX[0] = None


@side_stream
def test_out_of_memory_recording_a_batch_drops_only_the_batched_graphs(stub_torch):
    module = _FakeDiT()
    handle = _armed(module)
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["batch_captures"] == 1
    stub_torch._records["graph_error"] = RuntimeError(
        "CUDA out of memory. Tried to allocate 2.00 GiB"
    )
    with cg.batch_rows(4, capture = True):
        out = handle(_t((4, 4)), timestep = _t((4,)), return_dict = False)
    assert out[0].value[0] == "out"
    assert handle.poisoned is False
    assert handle.stats["batch_capture_failures"] == 1
    assert len(handle.cache) == 1 and not handle._batched, "only the size-1 graph is left"
    assert handle._batched_off
    replays = handle.stats["replays"]
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["replays"] == replays + 1, "the size-1 graph still replays"
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["batch_eager"] == 1, "no more batched recordings on this load"


@side_stream
def test_a_size_one_capture_failure_still_poisons(stub_torch):
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory")
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned is True


@side_stream
def test_the_batched_pool_budget_refuses_a_recording(stub_torch, monkeypatch):
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    handle.stats["size1_graph_bytes"] = 512 * 2**20
    monkeypatch.setenv(cg.BATCH_GRAPH_POOL_ENV, "600")
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["batch_captures"] == 0 and handle.stats["batch_eager"] == 1
    monkeypatch.setenv(cg.BATCH_GRAPH_POOL_ENV, "2048")
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["batch_captures"] == 1


@side_stream
def test_a_plain_multi_image_request_keeps_todays_graph_rules(stub_torch):
    """No batch_rows context (one user's batch_size=2): records as before."""
    handle = _armed()
    handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["captures"] == 1 and handle.stats["batch_captures"] == 0


@side_stream
def test_dropping_one_batch_size_keeps_the_others_and_size_one(stub_torch):
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    for rows in (2, 4):
        with cg.batch_rows(rows, capture = True):
            handle(_t((rows, 4)), timestep = _t((rows,)), return_dict = False)
    assert handle.drop_batched(2) == 1
    assert sorted(handle._batched.values()) == [4] and len(handle.cache) == 2
    assert handle.drop_batched() == 1 and len(handle.cache) == 1


class _EditRefDiT(_LenDiT):
    """A planned (Qwen-Image-2.1-style) step that also takes edit reference states."""

    def forward(
        self,
        hidden_states,
        encoder_hidden_states = None,
        image_cond_hidden_states = None,
        return_dict = True,
    ):
        self.calls += 1
        return (_FakeTensor((1, 64), value = ("out", hidden_states.value), tag = "out"),)


def _t2i_step(
    handle,
    rows = 1,
    value = 0.0,
):
    return handle(
        _t((rows, 64), value = value), encoder_hidden_states = _t((rows, 3)), return_dict = False
    )


def _edit_step(
    handle,
    ref_len,
    value = 0.0,
):
    return handle(
        _t((1, 64), value = value),
        encoder_hidden_states = _t((1, 3)),
        image_cond_hidden_states = _t((1, ref_len)),
        return_dict = False,
    )


@side_stream
def test_edits_at_new_reference_sizes_never_evict_the_text_to_image_graphs(stub_torch, monkeypatch):
    """Warm text-to-image at sizes 1, 2 and 4 (2 and 4 recorded by the race), then edits at three new reference sizes,
    then text-to-image again: the edits take the batched graphs' slots and then run ungraphed, never the size-1
    text-to-image graph, so the next plain render replays instead of warming and recording again."""
    import contextlib

    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    module = type("QwenImage21Transformer2DModel", (_EditRefDiT,), {})()
    handle = _armed(module)
    orig = handle.orig
    handle.plan = lambda mod, args, kwargs: (orig, {"hidden_states": args[0], **kwargs})
    monkeypatch.setattr(_FakeTensor, "is_inference", lambda self: False, raising = False)
    monkeypatch.setattr(
        stub_torch, "inference_mode", lambda *a, **k: contextlib.nullcontext(), raising = False
    )
    monkeypatch.setattr(cg, "_graph_without_flush", stub_torch.cuda.graph)

    for i in range(3):
        _t2i_step(handle, 1, value = float(i))
    for rows in (2, 4):
        with cg.batch_rows(rows, capture = True):
            for i in range(3):
                _t2i_step(handle, rows, value = float(i))
    assert len(handle.cache) == 3 and sorted(handle._batched.values()) == [2, 4]
    plain = next(k for k in handle.cache if k not in handle._batched)
    for ref_len in (16, 24, 32):
        for i in range(3):
            _edit_step(handle, ref_len, value = float(i))
    print("captures", handle.stats["captures"], "evictions", handle.stats["evictions"])
    assert plain in handle.cache, "an edit evicted the size-1 text-to-image graph"
    replays = handle.stats["replays"]
    captures = handle.stats["captures"]
    _t2i_step(handle, 1, value = 9.0)
    assert handle.stats["replays"] == replays + 1 and handle.stats["captures"] == captures


@side_stream
def test_true_cfg_edits_at_new_reference_sizes_never_evict_the_text_to_image_graphs(
    stub_torch, monkeypatch
):
    """The same with true CFG (a prompt and a negative key per render): three edit reference sizes are six new keys."""
    import contextlib

    monkeypatch.delenv(cg.EVERY_LENGTH_ENV, raising = False)
    module = type("QwenImage21Transformer2DModel", (_EditRefDiT,), {})()
    handle = _armed(module)
    orig = handle.orig
    handle.plan = lambda mod, args, kwargs: (orig, {"hidden_states": args[0], **kwargs})
    monkeypatch.setattr(_FakeTensor, "is_inference", lambda self: False, raising = False)
    monkeypatch.setattr(
        stub_torch, "inference_mode", lambda *a, **k: contextlib.nullcontext(), raising = False
    )
    monkeypatch.setattr(cg, "_graph_without_flush", stub_torch.cuda.graph)

    def t2i(value):
        handle(_t((1, 64), value = value), encoder_hidden_states = _t((1, 3)), return_dict = False)
        handle(_t((1, 64), value = value), encoder_hidden_states = _t((1, 7)), return_dict = False)

    def edit(ref_len, value):
        for text in (3, 7):
            handle(
                _t((1, 64), value = value),
                encoder_hidden_states = _t((1, text)),
                image_cond_hidden_states = _t((1, ref_len)),
                return_dict = False,
            )

    for i in range(3):
        t2i(float(i))
    plain = set(handle.cache)
    assert len(plain) == 2
    for ref_len in (16, 24, 32):
        for i in range(3):
            edit(ref_len, float(i))
    print(
        "captures",
        handle.stats["captures"],
        "evictions",
        handle.stats["evictions"],
        "cap_skips",
        handle.stats["cap_skips"],
    )
    assert plain <= set(handle.cache), "an edit evicted a text-to-image graph"
    replays, captures = handle.stats["replays"], handle.stats["captures"]
    t2i(9.0)
    assert handle.stats["replays"] == replays + 2 and handle.stats["captures"] == captures


# ---------------------------------------------------------------- kernel / graph rule review (#19837)


@side_stream
def test_a_placement_change_forgets_the_batched_labels(stub_torch):
    """A placement token change clears every graph: the batched labels go with them (no stale size-k bookkeeping)."""
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle._batched
    handle.placement = types.SimpleNamespace(
        token = lambda: "moved", refusal = lambda stats: None, mode = "model"
    )
    handle.valid_token = "before"
    handle._invalidate_for_placement("moved")
    assert handle.cache == {} and handle._batched == {}


@side_stream
def test_a_graph_a_size_one_call_also_replays_is_not_a_batched_graph(stub_torch):
    """Two requests without CFG and one request with true CFG can share a graph key (two rows either way): once a
    size-1 call replays it, dropping the batched graphs (a lost race) must not take it away."""
    handle = _armed()
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert sorted(handle._batched.values()) == [2]
    handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)  # a size-1 true-CFG step, same shapes
    assert handle.drop_batched(2) == 0 and len(handle.cache) == 1


@side_stream
def test_batched_admission_prices_the_size_one_graph_not_the_whole_pool(stub_torch, monkeypatch):
    """need = the size-1 graph's own pool growth x k: a pool already holding other graphs does not make batch 4
    look unaffordable."""
    # The shared pool holds 5 GiB before the size-1 capture and 5 GiB + 256 MiB after it.
    monkeypatch.setattr(cg, "_pool_bytes", lambda graph: 5 * 2**30 + 256 * 2**20)
    monkeypatch.setattr(cg, "_pool_id_bytes", lambda pool: 5 * 2**30)
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["size1_graph_bytes"] == 256 * 2**20
    seen = []
    monkeypatch.setattr(
        cg, "_free_device_bytes", lambda index = None: seen.append(index) or 4 * 2**30
    )
    monkeypatch.setenv(cg.BATCH_GRAPH_POOL_ENV, "2048")
    with cg.batch_rows(4, capture = True):
        handle(_t((4, 4), device_index = 1), timestep = _t((4,), device_index = 1), return_dict = False)
    assert (
        handle.stats["batch_captures"] == 1
    ), "1 GiB for batch 4 fits a 2 GiB budget and 4 GiB free"
    assert seen == [1], "free memory is read on the card the call runs on"


@side_stream
def test_a_placed_load_records_no_batched_graph(stub_torch):
    """Under an offload placement a failed batched recording would poison the whole load: no batched graphs there."""
    handle = _armed()
    handle.placement = types.SimpleNamespace(mode = "group")
    assert handle._batched_refusal((2, True)) is not None


@side_stream
def test_out_of_memory_recording_a_batch_falls_back_like_the_other_recorded_shapes(
    stub_torch, monkeypatch
):
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    used = []
    real = handle._eager_as_recorded
    monkeypatch.setattr(handle, "_eager_as_recorded", lambda a, k: used.append(1) or real(a, k))
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory")
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert used == [1] and handle.poisoned is False


@side_stream
def test_a_batched_graph_carries_the_race_canvas_it_recorded_and_replayed_at(stub_torch):
    """The batch race labels its batched graphs with its canvas token; a same-shape replay under another race canvas
    adds that label, a size-1 replay clears it with the batched mark, and a user's call never labels."""
    handle = _armed()
    with cg.batch_rows(2, capture = True, canvas = "c512"):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    [key] = list(handle._batched)
    assert handle._batched_canvas[key] == {"c512"}
    with cg.batch_rows(2):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle._batched_canvas[key] == {"c512"}
    with cg.batch_rows(2, capture = True, canvas = "c512-steps8"):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle._batched_canvas[key] == {"c512", "c512-steps8"}
    handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert key not in handle._batched and key not in handle._batched_canvas


def test_out_of_memory_in_a_batched_real_warmup_keeps_the_size_one_graphs(stub_torch, monkeypatch):
    """With real warm-ups (the default) a new batch shape warms on copies first; an OOM there must not poison the
    load: only the batched graphs go, the size-1 graph keeps replaying (an optional batching race never slows solo
    requests for the rest of the load)."""
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    module = _FakeDiT()
    handle = _armed(module)
    cg.note_render_steps((handle,), 8)
    for i in range(cg.WARMUP_ITERS + 1):
        handle(_t(value = float(i)), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.stats["captures"] == 1 and len(handle.cache) == 1
    statics = handle._statics

    def oom_for_a_batch(live):
        if any(getattr(t, "shape", (1,))[0] == 4 for t in live):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return statics(live)

    monkeypatch.setattr(handle, "_statics", oom_for_a_batch)
    with cg.batch_rows(4, capture = True):
        out = handle(_t((4, 4), value = 3.0), timestep = _t((4,), value = 10.0), return_dict = False)
    assert out[0].value[0] == "out", "the batched step still renders (eager)"
    assert handle.poisoned is False
    assert len(handle.cache) == 1 and not handle._batched, "the size-1 graph is kept"
    assert handle.stats["batch_capture_failures"] == 1 and handle._batched_off
    replays = handle.stats["replays"]
    handle(_t(value = 7.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.stats["replays"] == replays + 1, "the size-1 graph still replays"


def test_out_of_memory_in_a_size_one_real_warmup_still_poisons(stub_torch, monkeypatch):
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    handle = _armed()
    cg.note_render_steps((handle,), 8)
    monkeypatch.setattr(
        handle, "_statics", lambda live: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    )
    handle(_t(value = 1.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.poisoned is True


def _solo_and_batched(monkeypatch, stub_torch):
    """A size-1 graph plus a batch-2 graph in the batched graphs' own pool (side-stream warm-ups)."""
    monkeypatch.setenv(cg.REAL_WARMUP_ENV, "0")
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["batch_captures"] == 1 and cg._BATCH_POOL_BOX[0] is not None
    return handle


def _oom_statics_for(monkeypatch, handle, width, times):
    """The real warm-up's static copies of a (1, width) input run out of memory ``times`` times."""
    statics = handle._statics
    left = [times]

    def statics_oom(live):
        if left[0] > 0 and any(getattr(t, "shape", ())[-1:] == (width,) for t in live):
            left[0] -= 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return statics(live)

    monkeypatch.setattr(handle, "_statics", statics_oom)
    return left


def test_a_size_one_warmup_oom_reclaims_the_batched_pool_and_retries(stub_torch, monkeypatch):
    """(a) A single-user OOM warming a new size-1 shape while batched graphs hold their own pool: the batched graphs
    go (pool back to the card), the warm-up retries once and succeeds, the load is not poisoned."""
    handle = _solo_and_batched(monkeypatch, stub_torch)
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    cg.note_render_steps((handle,), 8)
    left = _oom_statics_for(monkeypatch, handle, 8, 1)
    out = handle(_t((1, 8), value = 1.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert left == [0] and out[0].value[0] == "out"
    assert handle.poisoned is False
    assert handle.stats["solo_oom_reclaims"] == 1 and handle.stats["real_warmups"] == 1
    assert not handle._batched and len(handle.cache) == 1, "only the size-1 graph is left"
    assert cg._BATCH_POOL_BOX[0] is None and cg._POOL_BOX[0] is not None
    assert handle._batched_off, "no batched graph takes the memory back on this load"
    replays = handle.stats["replays"]
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["replays"] == replays + 1, "the size-1 graph still replays"


def test_a_size_one_warmup_oom_without_batched_graphs_still_poisons(stub_torch, monkeypatch):
    """(b) Nothing batched to give back: poisoned as before, no retry."""
    monkeypatch.setenv(cg.REAL_WARMUP_ENV, "0")
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    cg.note_render_steps((handle,), 8)
    left = _oom_statics_for(monkeypatch, handle, 8, 2)
    handle(_t((1, 8), value = 1.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert left == [1], "one attempt, no retry"
    assert handle.poisoned is True and handle.stats.get("solo_oom_reclaims", 0) == 0


def test_a_size_one_warmup_oom_with_the_batch_pool_shared_still_poisons(stub_torch, monkeypatch):
    """BATCH_POOL_ENV=shared: dropping the batched graphs frees nothing, so no retry."""
    monkeypatch.setenv(cg.BATCH_POOL_ENV, "shared")
    monkeypatch.setenv(cg.REAL_WARMUP_ENV, "0")
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert cg._BATCH_POOL_BOX[0] is None and handle._batched
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    cg.note_render_steps((handle,), 8)
    _oom_statics_for(monkeypatch, handle, 8, 2)
    handle(_t((1, 8), value = 1.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.poisoned is True and handle.stats.get("solo_oom_reclaims", 0) == 0


def test_a_size_one_warmup_retry_that_still_ooms_poisons_once(stub_torch, monkeypatch):
    """The retry is the only one: a second OOM poisons, and the render step still runs (eager)."""
    handle = _solo_and_batched(monkeypatch, stub_torch)
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    cg.note_render_steps((handle,), 8)
    left = _oom_statics_for(monkeypatch, handle, 8, 5)
    out = handle(_t((1, 8), value = 1.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert left == [3], "the first attempt and one retry"
    assert out[0].value[0] == "out" and handle.poisoned is True
    assert handle.stats["solo_oom_reclaims"] == 1


@side_stream
def test_a_size_one_capture_oom_reclaims_the_batched_pool_then_records(stub_torch):
    """A single-user OOM recording a new size-1 graph: the batched graphs go, this step runs eager, the next call
    records; not poisoned."""
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    stub_torch._records["graph_error"] = RuntimeError(
        "CUDA out of memory. Tried to allocate 2.00 GiB"
    )
    out = handle(_t((1, 8)), timestep = _t((1,)), return_dict = False)
    assert out[0].value[0] == "out" and handle.poisoned is False
    assert handle.stats["solo_oom_reclaims"] == 1 and not handle._batched
    assert cg._BATCH_POOL_BOX[0] is None
    stub_torch._records["graph_error"] = None
    captures = handle.stats["captures"]
    handle(_t((1, 8)), timestep = _t((1,)), return_dict = False)
    assert handle.stats["captures"] == captures + 1 and handle.poisoned is False


@side_stream
def test_a_size_one_capture_oom_twice_poisons(stub_torch):
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory")
    handle(_t((1, 8)), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned is False
    handle(_t((1, 8)), timestep = _t((1,)), return_dict = False)
    assert handle.poisoned is True and handle.stats["solo_oom_reclaims"] == 1


@side_stream
def test_a_batched_graph_a_size_one_call_promoted_is_reclaimed_with_its_pool(stub_torch):
    """A size-1 call replaying a batch-2 graph unmarks it as batched, yet it still holds the batched pool: the
    reclaim drops it too, or the pool could never go back."""
    handle = _armed()
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)  # true CFG: two rows, one user
    assert (
        not handle._batched and cg._BATCH_POOL_BOX[0] is not None
    ), "the promoted graph pins the pool"
    assert cg.reclaim_batch_pool() == 1
    assert cg._BATCH_POOL_BOX[0] is None and not handle.cache


@side_stream
def test_the_reclaim_drops_every_wrappers_batched_graphs(stub_torch):
    """A dual-DiT family shares the batched pool: one wrapper's OOM must drop both wrappers' batched graphs."""
    a, b = _armed(), _armed()
    for h in (a, b):
        h(_t((1, 4)), timestep = _t((1,)), return_dict = False)
        with cg.batch_rows(2, capture = True):
            h(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory")
    a(_t((1, 8)), timestep = _t((1,)), return_dict = False)
    assert not a._batched and not b._batched and len(b.cache) == 1
    assert cg._BATCH_POOL_BOX[0] is None and a.poisoned is False and b._batched_off


@side_stream
def test_a_reclaim_for_a_siblings_batched_graph_turns_batching_off_here_too(stub_torch):
    """Only the sibling held a batched graph: the wrapper that ran out of memory records none afterwards either."""
    a, b = _armed(), _armed()
    for h in (a, b):
        h(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        b(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert b._batched and not a._batched
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory")
    a(_t((1, 8)), timestep = _t((1,)), return_dict = False)
    assert a.stats["solo_oom_reclaims"] == 1 and a._batched_off and b._batched_off


@side_stream
def test_a_batched_oom_keeps_todays_handling_and_never_reclaims_as_size_one(stub_torch):
    """(d) Batched calls: unchanged (only that wrapper's batched graphs, the step eager, no size-1 reclaim)."""
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    stub_torch._records["graph_error"] = RuntimeError("CUDA out of memory")
    with cg.batch_rows(4, capture = True):
        handle(_t((4, 4)), timestep = _t((4,)), return_dict = False)
    assert (
        handle.stats["batch_capture_failures"] == 1
        and handle.stats.get("solo_oom_reclaims", 0) == 0
    )
    assert handle.poisoned is False and len(handle.cache) == 1


def test_a_one_image_render_oom_retries_once_then_raises():
    """(c) The render loop's decision: a one-image chunk retries once after the OOM reset freed graph pools; the
    second OOM raises; no retry without graphs, for a split-blocked cohort, or for a non-OOM error. Chunks of 2+
    keep the split path."""
    from core.inference import diffusion as diff

    decide = diff._retry_single_after_graph_oom
    retried = False
    attempts = 0
    raised = False
    while True:
        attempts += 1
        if decide(True, 1, graphs_held = True, retried = retried, split_blocked = False):
            retried = True
            continue
        raised = True
        break
    assert attempts == 2 and raised, "one retry, then the user-visible OOM"
    assert not decide(True, 1, graphs_held = False, retried = False, split_blocked = False)
    assert not decide(True, 1, graphs_held = True, retried = False, split_blocked = True)
    assert not decide(False, 1, graphs_held = True, retried = False, split_blocked = False)
    assert not decide(True, 2, graphs_held = True, retried = False, split_blocked = False)
    src = inspect.getsource(diff)
    block = src[src.index("graphs_held = oom and cuda_graph.holds_any_graph(") :]
    block = block[: block.index("if len(chunk) < 2 or not oom:")]
    assert block.index("graphs_held") < block.index("cuda_graph.reset_all(state.cuda_graphs)")
    assert "pending[:0] = [chunk]" in block and "solo_oom_retried = True" in block


def test_a_size_one_warmup_oom_that_poisons_keeps_its_traceback(stub_torch, monkeypatch):
    """No batched pool to give back: the poison records the failed warm-up's frames, as before."""
    monkeypatch.setenv(cg.REAL_WARMUP_ENV, "0")
    handle = _armed()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    monkeypatch.delenv(cg.REAL_WARMUP_ENV, raising = False)
    cg.note_render_steps((handle,), 8)
    _oom_statics_for(monkeypatch, handle, 8, 2)
    handle(_t((1, 8), value = 1.0), timestep = _t((1,), value = 10.0), return_dict = False)
    assert handle.poisoned is True
    assert "statics_oom" in handle.capture_error["traceback"]


def test_a_size_one_oom_never_reclaims_another_cards_batched_graphs(stub_torch):
    """Graph pools are per card: a wrapper on another card keeps its batched graphs, nothing is reclaimed here."""
    a, b = _armed(), _armed()
    for h in (a, b):
        h(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        b(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    a._unsloth_capture_device, b._unsloth_capture_device = 0, 1
    assert cg.reclaim_batch_pool("test", device = 0) == 0
    assert b._batched and not getattr(b, "_batched_off", None)
    assert cg.reclaim_batch_pool("test", device = 1) == 1 and not b._batched
