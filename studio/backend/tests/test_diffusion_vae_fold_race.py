# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-card VAE upsample fold race (diffusion_vae_fold_race), CPU: the gate reads a raced verdict before the
capability list, kill switches win, the decision rule keeps today's cards unless the race says otherwise, verdicts
persist and are reused, the floor check rejects a fold outside the 2x path's own error, the race runs at load (never
in a render), and the 2D shortcut bias rides the residual add like the 3D one."""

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


def test_gate_reads_the_raced_verdict_before_the_capability_list(monkeypatch):
    conv = _conv()
    x = _fake_cuda_x()
    _cap(monkeypatch, (10, 0))  # B200: off the list
    assert st._fold_on(x, conv) is False  # noqa: SLF001 - no verdict: today's list
    race._VERDICTS[race._vkey(x.device, x.dtype, 8, 4)] = True  # noqa: SLF001
    assert st._fold_on(x, conv) is True  # noqa: SLF001 - the race says fold
    assert st._fold_on(x) is False  # noqa: SLF001 - no conv, no verdict lookup: the list
    _cap(monkeypatch, (8, 9))  # L4: on the list
    race._VERDICTS[race._vkey(x.device, x.dtype, 8, 4)] = False  # noqa: SLF001
    assert st._fold_on(x, conv) is False  # noqa: SLF001 - the race says otherwise
    # another card / dtype / shape has no verdict: the list
    assert st._fold_on(_fake_cuda_x(index = 1), conv) is True  # noqa: SLF001
    assert st._fold_on(_fake_cuda_x(dtype = torch.float16), conv) is True  # noqa: SLF001
    assert st._fold_on(x, _conv(8, 8)) is True  # noqa: SLF001


def test_kill_switches_win_over_a_verdict(monkeypatch):
    conv = _conv()
    x = _fake_cuda_x()
    _cap(monkeypatch, (10, 0))
    race._VERDICTS[race._vkey(x.device, x.dtype, 8, 4)] = True  # noqa: SLF001
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "0")
    assert st._fold_on(x, conv) is False  # noqa: SLF001
    monkeypatch.delenv(st.UPSAMPLE_FOLD_ENV)
    monkeypatch.setenv(race.RACE_ENV, "0")
    assert st._fold_on(x, conv) is False  # noqa: SLF001 - race off: the capability list only
    _cap(monkeypatch, (8, 0))
    race._VERDICTS[race._vkey(x.device, x.dtype, 8, 4)] = False  # noqa: SLF001
    assert st._fold_on(x, conv) is True  # noqa: SLF001
    out = race.decide_at_load(types.SimpleNamespace(vae = object()))
    assert out["skip"] == "race disabled"
    monkeypatch.delenv(race.RACE_ENV)
    for forced in ("0", "1"):
        monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, forced)
        assert race.decide_at_load(types.SimpleNamespace(vae = object()))["skip"].startswith(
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
        ),  # today's card, inside the margin: keeps the fold
        (True, {"2x": 10.0, "fold": 10.5}, True, False),  # today's card, fold measurably slower
        (True, {"2x": 10.0, "fold": 8.0}, False, False),  # outside the floor: never folds
        (False, {"2x": 10.0, "fold": 9.8}, True, False),  # new card: 2% is not enough
        (False, {"2x": 10.0, "fold": 9.0}, True, True),  # new card, 10% faster: folds
        (False, {"2x": 10.0, "fold": 9.0}, False, False),
    ],
)
def test_decision_keeps_today_unless_the_race_says_otherwise(today, ms, floor, want):
    assert race.decide(today, {"within_floor": floor}, ms) is want


class _Store:
    def __init__(self):
        self.table: dict = {}
        self.puts = 0

    def get(self, card, key):
        return self.table.get((card, key))

    def put(self, card, key, value):
        self.puts += 1
        self.table[(card, key)] = value
        return True


def test_a_raced_verdict_is_stored_and_the_next_load_reads_it(monkeypatch):
    store = _Store()
    monkeypatch.setattr(race, "_store", lambda: store)
    calls = []

    def fake_race(fam, conv, side, device, dtype, today):
        calls.append(side)
        return {"fold": True, "today": today, "within_floor": True, "ms": {"2x": 2.0, "fold": 1.0}}

    monkeypatch.setattr(race, "_race_one", fake_race)
    args = ("wan", _conv(), 512, torch.device("cpu"), torch.bfloat16, False, "cuda:0", "k")
    first = race._decide_shape(*args)  # noqa: SLF001
    assert first["fold"] is True and first["source"] == "raced" and store.puts == 1
    second = race._decide_shape(*args)  # noqa: SLF001
    assert second["fold"] is True and second["source"] == "stored" and calls == [512]
    assert race.report()["races"] == 1 and race.report()["stored_hits"] == 1


def test_a_failed_or_skipped_race_stores_nothing(monkeypatch):
    store = _Store()
    monkeypatch.setattr(race, "_store", lambda: store)
    monkeypatch.setattr(race, "_race_one", lambda *a: {"skip": "free 1 MiB < 2 MiB"})
    args = ("wan", _conv(), 512, torch.device("cpu"), torch.bfloat16, False, "cuda:0", "k")
    assert "fold" not in race._decide_shape(*args) and store.puts == 0  # noqa: SLF001

    def boom(*a):
        raise RuntimeError("cuDNN error")

    monkeypatch.setattr(race, "_race_one", boom)
    assert "error" in race._decide_shape(*args) and store.puts == 0  # noqa: SLF001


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
    """The production strip arms on CPU (fold forced per arm), against the fp32 reference of the same conv."""
    conv = _conv(16, 8, torch.bfloat16)
    two_x, fold = race._arms("strips", conv)  # noqa: SLF001
    acc = race._accuracy(conv, two_x, fold, torch.device("cpu"), torch.bfloat16, 24)  # noqa: SLF001
    assert acc["within_floor"] and not acc["exact"]
    assert acc["rms"]["fold"] > 0 and acc["rms"]["2x"] > 0
    # each arm took its own path
    calls = st._FOLD_CALLS[0]  # noqa: SLF001
    two_x(torch.randn(1, 16, 4, 4, dtype = torch.bfloat16))
    assert st._FOLD_CALLS[0] == calls  # noqa: SLF001
    fold(torch.randn(1, 16, 4, 4, dtype = torch.bfloat16))
    assert st._FOLD_CALLS[0] == calls + 1  # noqa: SLF001
    # a fold whose taps are off by one rounding step of bf16 per weight lands outside the floor
    good = st.folded_upsample_weight

    def bad(c):
        w = good(c)
        return (w.float() * 1.02).to(w.dtype)

    monkeypatch.setattr(st, "folded_upsample_weight", bad)
    acc = race._accuracy(conv, two_x, fold, torch.device("cpu"), torch.bfloat16, 24)  # noqa: SLF001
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
    """B200 / H100 decode the AutoencoderKL family fused (no strips, so no fold): no race, no load time spent."""
    vae = type("AutoencoderKL", (), {"_unsloth_vae_fused_installed": 3, "decoder": object()})()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        race, "_race_device", lambda v, p: (torch.device("cuda", 0), torch.bfloat16)
    )
    monkeypatch.setattr(st, "kl_always_on", lambda d: False)
    raced = []
    monkeypatch.setattr(race, "_decide_shape", lambda *a: raced.append(a) or {"fold": True})
    out = race.decide_at_load(vae)
    assert out.get("skip") == "no strip decode by default on this card" and raced == []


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
def test_the_race_runs_at_load_before_the_prebuild_child_and_never_in_a_render(module, kick):
    order = _calls_in_order(_INF / module, ("decide_at_load", kick))
    assert order[:2] == ["decide_at_load", kick], order
    # no render-side caller: only the two load paths call it
    callers = [
        p.name
        for p in _INF.glob("*.py")
        if p.name != "diffusion_vae_fold_race.py"
        and "decide_at_load(" in p.read_text(encoding = "utf-8")
    ]
    assert sorted(callers) == ["diffusion.py", "video.py"]
