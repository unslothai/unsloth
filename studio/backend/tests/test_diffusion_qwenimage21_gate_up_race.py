# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-card packed vs split choice for Qwen-Image-2.1's dense SwiGLU gate + value GEMM (CPU stand-ins)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from core.inference import diffusion_qwenimage21_dense_fused as dfu  # noqa: E402
from core.inference import diffusion_qwenimage21_gate_up_race as race  # noqa: E402


class QwenImage21SwiGLUFeedForward(nn.Module):
    """diffusers' module, same attributes and forward."""

    def __init__(self, hidden_size: int, mlp_hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias = False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias = False)
        self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias = False)
        self.activation_fn = nn.SiLU()

    def forward(self, hidden_states):
        return self.out(
            self.activation_fn(self.gate_layer(hidden_states)) * self.proj(hidden_states)
        )


class QwenImage21Transformer2DModel(nn.Module):
    def __init__(
        self,
        n: int = 2,
        dim: int = 32,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(QwenImage21SwiGLUFeedForward(dim, 3 * dim) for _ in range(n))

    def forward(self, x):
        for b in self.blocks:
            x = x + b(x)
        return x


def _model(dtype = torch.float32):
    return QwenImage21Transformer2DModel().to(dtype).eval()


@pytest.fixture(autouse = True)
def _cpu(monkeypatch):
    monkeypatch.setattr(dfu, "_DEVICE_TYPES", ("cpu",))
    monkeypatch.delenv(dfu.Q21_DENSE_FUSED_ENV, raising = False)
    monkeypatch.delenv(race.GATE_UP_ENV, raising = False)
    race.reset()
    torch.manual_seed(0)
    yield
    race.reset()


def _ms(split_4096: float, split_16384: float) -> dict:
    return {
        4096: {"packed": 1.0, "split": split_4096},
        16384: {"packed": 4.0, "split": 4.0 * split_16384},
    }


@pytest.mark.parametrize(
    "s4, s16, want",
    [
        (0.97, 1.00, race.SPLIT),  # wins at one image, ties batched
        (1.00, 0.97, race.SPLIT),
        (0.97, 1.02, race.PACKED),  # a winner at one image that loses on batched rows stays packed
        (0.99, 0.99, race.PACKED),  # inside the margin
        (1.03, 1.03, race.PACKED),
    ],
)
def test_verdict_needs_a_win_and_no_loss_at_either_row_count(s4, s16, want):
    assert race._verdict(_ms(s4, s16)) == want


@pytest.mark.parametrize(
    "raw, want", [("0", race.SPLIT), ("split", race.SPLIT), ("1", race.PACKED), ("", "auto")]
)
def test_env_forces_a_choice(monkeypatch, raw, want):
    monkeypatch.setenv(race.GATE_UP_ENV, raw)
    assert race.mode() == want


def test_cpu_weights_keep_the_packed_gemm_without_racing(monkeypatch):
    monkeypatch.setattr(race, "_race", lambda *a, **k: pytest.fail("raced off the GPU"))
    w = torch.zeros(4, 2)
    assert race.decide(w, w, allow_race = True) == race.PACKED


def _stub_cuda(monkeypatch, stored = None):
    """``decide`` on a pretend card: a stub store and a counting race."""
    calls = []

    class _Store:
        def __init__(self):
            self.data = dict(stored or {})

        def get(self, card, key):
            return self.data.get((card, key))

        def put(self, card, key, value):
            self.data[(card, key)] = value
            return True

    store = _Store()
    monkeypatch.setattr(race, "_store", lambda: store)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _Dev:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "device", _Dev)
    monkeypatch.setattr(race, "_capturing", lambda torch_: False)

    def _race(torch_, g, p):
        calls.append(tuple(g.shape))
        return {"pick": race.SPLIT, "ms": _ms(0.9, 0.95)}

    monkeypatch.setattr(race, "_race", _race)

    class _W:
        def __init__(self, shape = (96, 32)):
            self.device = torch.device("cuda", 0)
            self.dtype = torch.bfloat16
            self.shape = shape

    return calls, store, _W


def test_race_runs_once_per_card_and_shape_and_is_stored(monkeypatch):
    calls, store, W = _stub_cuda(monkeypatch)
    w = W()
    assert race.decide(w, w, allow_race = True) == race.SPLIT
    assert race.decide(w, w, allow_race = True) == race.SPLIT
    assert calls == [(96, 32)]
    assert [v["pick"] for v in store.data.values()] == [race.SPLIT]
    race.reset()  # a fresh process reads the stored verdict instead of racing again
    monkeypatch.setattr(race, "_store", lambda: store)
    assert race.decide(w, w, allow_race = True) == race.SPLIT
    assert calls == [(96, 32)]


def test_no_race_inside_a_request(monkeypatch):
    calls, _store, W = _stub_cuda(monkeypatch)
    w = W()
    assert race.decide(w, w, allow_race = False) == race.PACKED  # nothing stored: today's GEMM
    assert calls == []


def test_no_race_inside_a_capture(monkeypatch):
    calls, _store, W = _stub_cuda(monkeypatch)
    monkeypatch.setattr(race, "_capturing", lambda torch_: True)
    w = W()
    assert race.decide(w, w, allow_race = True) == race.PACKED
    assert calls == []


def test_a_failed_race_keeps_packed_and_stores_nothing(monkeypatch):
    calls, store, W = _stub_cuda(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("cublas")

    monkeypatch.setattr(race, "_race", boom)
    w = W()
    assert race.decide(w, w, allow_race = True) == race.PACKED
    assert store.data == {}


def _split_everywhere(monkeypatch):
    seen = []

    def decide(g, p, *, allow_race):
        seen.append(allow_race)
        return race.SPLIT

    monkeypatch.setattr(race, "decide", decide)
    return seen


def test_split_verdict_keeps_the_stock_mlp_bit_identical(monkeypatch):
    m = _model(torch.bfloat16)
    x = torch.randn(2, 5, 32, dtype = torch.bfloat16)
    with torch.no_grad():
        ref = m(x)
    seen = _split_everywhere(monkeypatch)
    assert dfu.install(m) == {"gate_up": 0, "qkv": 0}
    assert seen and all(seen)  # resident at load: the race may run
    for b in m.blocks:
        assert not dfu.is_installed(b)
        assert "forward" not in b.__dict__
        assert b.__dict__[dfu._SPLIT_ATTR] is True
    with torch.no_grad():
        assert torch.equal(m(x), ref)


def test_split_verdict_still_fuses_qkv(monkeypatch):
    from core.inference import diffusion_qwenimage21_fused as q21f

    class QwenImage21Attention(nn.Module):
        def __init__(self, dim = 32):
            super().__init__()
            self.to_q = nn.Linear(dim, dim, bias = False)
            self.to_k = nn.Linear(dim, dim, bias = False)
            self.to_v = nn.Linear(dim, dim, bias = False)

    monkeypatch.setattr(q21f, "_patch_prepare", lambda logger = None: True)
    _split_everywhere(monkeypatch)
    m = _model()
    m.attn = QwenImage21Attention()
    assert dfu.install(m) == {"gate_up": 0, "qkv": 1}
    assert q21f._qkv_intact(m.attn) is not None


def test_deferred_first_call_install_never_races(monkeypatch):
    seen = _split_everywhere(monkeypatch)
    m = _model()
    monkeypatch.setattr(dfu, "_DEVICE_TYPES", ("cuda",))
    assert dfu.install(m) is None
    monkeypatch.setattr(dfu, "_DEVICE_TYPES", ("cpu",))
    with torch.no_grad():
        m(torch.randn(1, 2, 32))
    assert seen and not any(seen)


def test_packed_env_is_todays_fusion(monkeypatch):
    monkeypatch.setenv(race.GATE_UP_ENV, "1")
    monkeypatch.setattr(race, "_race", lambda *a, **k: pytest.fail("raced under the kill switch"))
    m = _model()
    assert dfu.install(m)["gate_up"] == 2


def test_cfg_replica_mirrors_the_source_split(monkeypatch):
    from core.inference import diffusion_multigpu as mg
    from core.inference import diffusion_qwenimage21_fused as q21f

    class QwenImage21Attention(nn.Module):
        def __init__(self, dim = 32):
            super().__init__()
            self.to_q = nn.Linear(dim, dim, bias = False)
            self.to_k = nn.Linear(dim, dim, bias = False)
            self.to_v = nn.Linear(dim, dim, bias = False)

    monkeypatch.setattr(q21f, "_patch_prepare", lambda logger = None: True)
    seen = _split_everywhere(monkeypatch)
    m = _model()
    m.attn = QwenImage21Attention()
    assert dfu.install(m) == {"gate_up": 0, "qkv": 1}
    n_source = len(seen)
    replica = mg._copy_module(m, torch.device("cpu"))
    assert len(seen) == n_source  # the replica takes the source's choice, it never asks again
    assert not any(dfu.is_installed(b) for b in replica.blocks)
    assert q21f._qkv_intact(replica.attn) is not None


def test_no_race_inside_the_deferred_profile_request(monkeypatch):
    calls, _store, W = _stub_cuda(monkeypatch)
    w = W()
    with race.request_scope():
        assert race.decide(w, w, allow_race = True) == race.PACKED
    assert calls == []
    assert race.decide(w, w, allow_race = True) == race.SPLIT  # at load, outside the request
    with race.request_scope():  # the deferred install then reads the load's verdict
        assert race.decide(w, w, allow_race = True) == race.SPLIT
    assert calls == [(96, 32)]


def test_prime_at_load_races_the_first_dense_pair(monkeypatch):
    seen = []

    def decide(g, p, *, allow_race):
        seen.append((tuple(g.shape), allow_race))
        return race.SPLIT

    monkeypatch.setattr(race, "decide", decide)
    m = _model()
    monkeypatch.setattr(dfu, "_DEVICE_TYPES", ("cpu",))
    assert race.prime_at_load(m) is None  # off the GPU: nothing raced
    monkeypatch.setattr(dfu, "_DEVICE_TYPES", ("cpu", "cuda"))
    w = m.blocks[0].gate_layer.weight
    monkeypatch.setattr(type(w), "device", property(lambda self: torch.device("cuda", 0)))
    assert race.prime_at_load(m) == race.SPLIT
    assert seen == [((96, 32), True)]
    assert race.prime_at_load(nn.Linear(2, 2)) is None  # other models: nothing
