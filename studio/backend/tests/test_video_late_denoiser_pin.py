# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Video loads short of host RAM: the denoiser, read every step, takes the pinnable RAM before the text encoder, read
once per prompt (LTX-2.3 GGUF on a T4 with 31 GB of RAM)."""

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm

from .test_video_encoder_exact_pin import _encoder, _plan_only

_SWITCH = "UNSLOTH_VIDEO_LATE_DENOISER_PIN"
_MIB = 1 << 20


class _Dit(torch.nn.Module):
    def __init__(self, blocks = 4):
        super().__init__()
        self.proj_in = torch.nn.Linear(8, 8)
        # 4,500,000 bytes of bf16 weight each: 5 MiB with the page-rounded bias
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(1500, 1500) for _ in range(blocks))


def _pipe():
    pipe = types.SimpleNamespace()
    pipe.transformer = _Dit().to(torch.bfloat16)
    pipe.text_encoder = _encoder()
    # the encoder is registered first, as in LTX2Pipeline
    pipe.components = {"text_encoder": pipe.text_encoder, "transformer": pipe.transformer}
    dm.request_background_pins(pipe)
    dm.request_fast_pins(pipe)
    return pipe


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.delenv(_SWITCH, raising = False)
    monkeypatch.delenv(dm.LATE_DENOISER_PIN_ENV, raising = False)

    def run(mib):
        _plan_only(monkeypatch, mib)
        deferred = []
        monkeypatch.setattr(
            dm, "_defer_pinning", lambda _p, m, *_a, **kw: deferred.append((m, kw)) or True
        )
        pipe = _pipe()
        dm._apply_streaming_offload(pipe, "cuda", None)
        names = {id(pipe.transformer): "dit", id(pipe.text_encoder): "te"}
        return [(names[id(m)], kw) for m, kw in deferred]

    return run


def test_a_denoiser_too_big_to_pin_whole_pins_its_last_blocks_before_the_encoder(plan):
    deferred = plan(10)  # neither the 18 MiB denoiser nor the 18 MiB encoder fits
    assert [name for name, _ in deferred] == ["dit", "te"]
    kwargs = deferred[0][1]
    assert callable(kwargs["byte_cap"]) and kwargs["from_last"] is True


def test_the_locked_share_leaves_2_gb_for_a_clip(plan, monkeypatch):
    """LTX-2.5 Q4 on a PC with 16 GB of RAM: 9,830 MiB were free when the pin started, and the encode and the clip took
    2,496 MiB more. A share up to the reserve left 1,804 MiB."""
    free, clip = 9830, 2496
    (dit, dit_kw), (te, te_kw) = plan(10)
    assert (dit, te) == ("dit", "te")
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: free - 4096)
    locked = dit_kw["byte_cap"]() / _MIB
    assert free - locked - clip >= 2048 + 512
    assert locked >= 4096  # still most of what the steps stream
    # The encoder's prefix does not take what the denoiser left.
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: int(free - 4096 - locked))
    assert te_kw["byte_cap"]() == 0


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "bfloat16", "float16"])
def test_fp8_and_16_bit_files_follow_the_same_rule(monkeypatch, dtype):
    """Plain tensors, priced by their real size: 1 or 2 bytes per weight."""
    monkeypatch.delenv(_SWITCH, raising = False)
    pipe = _pipe()
    for block in pipe.transformer.blocks:
        block.weight.data = block.weight.data.to(getattr(torch, dtype))
    size = dm._module_offload_registered_mib(pipe.transformer)
    assert (size < 12) == (dtype == "float8_e4m3fn")

    def locked(budget):
        _plan_only(monkeypatch, budget)
        out = []
        monkeypatch.setattr(
            dm,
            "_defer_pinning",
            lambda _p, m, *_a, **kw: (
                out.append(("dit" if m is pipe.transformer else "te", bool(kw.get("byte_cap"))))
                or True
            ),
        )
        dm._apply_streaming_offload(pipe, "cuda", None)
        return out

    assert locked(size - 1) == [("dit", True), ("te", True)]
    assert locked(size) == [("dit", False), ("te", True)]
    monkeypatch.setenv(_SWITCH, "0")
    assert locked(size - 1) == [("te", True)]


def test_the_switch_restores_the_encoder_only_prefix(plan, monkeypatch):
    monkeypatch.setenv(_SWITCH, "0")
    assert [name for name, _ in plan(10)] == ["te"]


def test_a_denoiser_that_fits_still_pins_whole(plan):
    (dit, dit_kw), (te, _) = plan(20)
    assert (dit, te) == ("dit", "te")
    assert dit_kw.get("byte_cap") is None and not dit_kw.get("from_last")


# MiB as Studio prices them, and MiB it can page-lock with 3 GB used by other programs
_ENCODER = 12595
_FILES = {"Q2_K": 7221, "Q4_K_M": 12351, "Q8_0": 22900}
_PCS = {16: 4857, 24: 12845, 32: 20239}
_FITS = {(24, "Q2_K"), (24, "Q4_K_M"), (32, "Q2_K"), (32, "Q4_K_M")}


def _who_locks(
    monkeypatch,
    pc,
    file,
    *,
    own_process = False,
    torchao = False,
    fast = True,
):
    """Which part asks for page-locked RAM, in order; "share" is the part that fits."""
    _plan_only(monkeypatch, _PCS[pc])
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda *a, **k: fast)
    pipe = _pipe()
    if own_process:  # LTX-2.5's encoder
        del pipe.text_encoder, pipe.components["text_encoder"]
    if torchao:
        classes = dm._torchao_weight_classes
        monkeypatch.setattr(
            dm,
            "_torchao_weight_classes",
            lambda m: {"Int8Tensor"} if m is pipe.transformer else classes(m),
        )
        monkeypatch.setattr(
            dm, "_torchao_group_offload_kwargs", lambda _m, kwargs, *_a, **_k: kwargs
        )
    for price in ("_module_offload_registered_mib", "_deferred_pin_mib", "_module_pin_mib"):
        monkeypatch.setattr(
            dm, price, lambda m, *_a: _FILES[file] if m is pipe.transformer else _ENCODER
        )
    out = []
    monkeypatch.setattr(
        dm,
        "_defer_pinning",
        lambda _p, m, *_a, **kw: (
            out.append(
                ("dit" if m is pipe.transformer else "te")
                + (" share" if kw.get("byte_cap") else "")
            )
            or True
        ),
    )
    dm._apply_streaming_offload(pipe, "cuda", None)
    return out


@pytest.mark.parametrize("file", _FILES)
@pytest.mark.parametrize("pc", _PCS)
def test_a_denoiser_that_does_not_fit_locks_its_share_first(monkeypatch, pc, file):
    monkeypatch.delenv(_SWITCH, raising = False)
    whole = (pc, file) in _FITS
    encoder = "te" if (pc, file) == (32, "Q2_K") else "te share"
    expected = ["dit" if whole else "dit share", encoder]
    assert _who_locks(monkeypatch, pc, file) == expected


@pytest.mark.parametrize("file", _FILES)
@pytest.mark.parametrize("pc", _PCS)
def test_the_same_holds_for_an_encoder_in_its_own_process(monkeypatch, pc, file):
    monkeypatch.delenv(_SWITCH, raising = False)
    whole = (pc, file) in _FITS
    locked = _who_locks(monkeypatch, pc, file, own_process = True)
    assert locked == ["dit" if whole else "dit share"]


@pytest.mark.parametrize("file", _FILES)
@pytest.mark.parametrize("pc", _PCS)
@pytest.mark.parametrize("kind", [{"fast": False}, {"torchao": True}], ids = ["windows", "torchao"])
def test_windows_and_torchao_int8_lock_what_they_did(monkeypatch, pc, file, kind):
    monkeypatch.delenv(_SWITCH, raising = False)
    now = _who_locks(monkeypatch, pc, file, **kind)
    monkeypatch.setenv(_SWITCH, "0")
    assert now == _who_locks(monkeypatch, pc, file, **kind)
    assert "dit share" not in now


def _groups(count, mib = 4):
    out = []
    for _ in range(count):
        w = torch.nn.Parameter(torch.zeros(mib * _MIB, dtype = torch.uint8), requires_grad = False)
        out.append(types.SimpleNamespace(cpu_param_dict = {w: w.data}))
    return out


def _pinned(groups):
    return [all(t.is_pinned() for t in g.cpu_param_dict.values()) for g in groups]


def test_the_free_ram_goes_to_the_blocks_later_clips_stream(monkeypatch):
    """Real pinners: 10 MiB free hold two of four 4 MiB blocks. ``_keep_groups_resident`` fills the card from the first
    block, so the last two are pinned; the encoder gets nothing, whichever pinner reads the budget first."""
    for env in (dm.GROUP_OFFLOAD_PIN_ENV, dm.PARTIAL_ENCODER_PIN_ENV):
        monkeypatch.delenv(env, raising = False)
    held = []

    def pin_memory(self):
        out = self.clone()
        out._fake_pin = True
        held.append(out.nbytes)
        return out

    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: getattr(self, "_fake_pin", False))
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda *a, **k: False)
    monkeypatch.setattr(dm, "_background_slab_pins", lambda: False)
    monkeypatch.setattr(dm, "_PARTIAL_PIN_MIN_MIB", 1)
    monkeypatch.setattr(dm, "trim_host_heap_after_load", lambda *a, **k: None)
    budget = 10 + dm._VIDEO_SHARE_SPARE_MIB
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: budget - sum(held) // _MIB)
    dit, te = torch.nn.Module(), torch.nn.Module()
    groups = {id(dit): _groups(4), id(te): _groups(4)}
    monkeypatch.setattr(dm, "_offload_groups", lambda module: list(groups[id(module)]))
    pipe, cpu = types.SimpleNamespace(), torch.device("cpu")
    assert dm._defer_late_denoiser_pin(pipe, dit, cpu, None, from_last = True)
    cap = dm._late_image_encoder_pin_cap(pipe, te, cpu, dm._VIDEO_SHARE_SPARE_MIB)
    dm._defer_pinning(pipe, te, cpu, None, byte_cap = cap)
    denoiser, encoder = getattr(pipe, dm._PENDING_PINS_ATTR)
    encoder.start()
    assert encoder.join(30)
    denoiser.start()
    assert denoiser.join(30)
    assert _pinned(groups[id(dit)]) == [False, False, True, True]
    assert _pinned(groups[id(te)]) == [False] * 4
