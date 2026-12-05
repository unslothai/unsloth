# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Default load of the released Inkling 2 checkpoints: with no precision flag, bf16 experts when they fit with training
headroom, else the packed NVFP4 experts where supported, else the NF4 copy as before. Explicit flags never change.
CPU only: device free memory is faked."""

import pytest

import unsloth  # noqa: F401
from unsloth.models import inkling2_default_load as idl
from unsloth.models import inkling2_packed, loader

GiB = 1024**3
MINI = "thinkingmachines/Inkling-2-Mini"
BF16, PACKED = idl._INKLING2_RELEASED[MINI.lower()]
HEAD = idl.INKLING2_DEFAULT_LOAD_HEADROOM_BYTES


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        idl.INKLING2_DEFAULT_LOAD_ENV,
        inkling2_packed.INKLING2_PACKED_EXPERTS_ENV,
        "UNSLOTH_ENABLE_FULL_FINETUNING",
    ):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize(
    "free_gib, packed_ok, expected",
    [
        (95.0, True, "16bit"),  # RTX PRO 6000 96 GB
        (79.0, True, "16bit"),  # H100 / A100 80 GB
        (73.0, True, "packed"),  # 53.6 GB of bf16 weights + 24 GiB does not fit
        (47.0, True, "packed"),  # L40S / A6000 48 GB
        (47.0, False, "4bit"),  # no packed loader (transformers 4.x / older zoo)
        (39.5, True, "4bit"),  # A100 40 GB keeps NF4 (measured 34.9 GB peak there)
        (14.5, True, "4bit"),  # T4
        (None, True, "4bit"),  # no CUDA device / below sm80
    ],
)
def test_pick_by_free_memory(free_gib, packed_ok, expected):
    free = None if free_gib is None else int(free_gib * GiB)
    assert idl.pick_inkling2_default_load(BF16, PACKED, free, packed_ok) == expected


def test_pick_thresholds_are_inclusive():
    assert idl.pick_inkling2_default_load(BF16, PACKED, BF16 + HEAD, True) == "16bit"
    assert idl.pick_inkling2_default_load(BF16, PACKED, BF16 + HEAD - 1, True) == "packed"
    assert idl.pick_inkling2_default_load(BF16, PACKED, PACKED + HEAD - 1, True) == "4bit"


@pytest.mark.parametrize(
    "override, packed_ok, expected",
    [
        ("4bit", True, "4bit"),
        ("16bit", False, "16bit"),
        ("packed", True, "packed"),
        ("packed", False, "4bit"),
    ],
)
def test_override_wins(override, packed_ok, expected):
    for free in (None, 10 * GiB, 200 * GiB):
        assert (
            idl.pick_inkling2_default_load(BF16, PACKED, free, packed_ok, override = override)
            == expected
        )


def test_packed_env_request_picks_packed_even_when_bf16_fits():
    assert (
        idl.pick_inkling2_default_load(BF16, PACKED, 200 * GiB, True, packed_requested = True)
        == "packed"
    )
    assert (
        idl.pick_inkling2_default_load(BF16, PACKED, 200 * GiB, False, packed_requested = True)
        == "4bit"
    )


def _resolve(
    name = MINI,
    free = 95 * GiB,
    packed_ok = True,
    **flags,
):
    """One from_pretrained scope; returns (flags, packed experts enabled inside the load)."""
    seen = {}

    @idl.inkling2_default_load_scope
    def _load():
        args = dict(load_in_4bit = True)
        args.update(flags)
        load_in_4bit = args.pop("load_in_4bit")
        seen["flags"] = idl.resolve_inkling2_default_load(
            name, load_in_4bit, free_bytes = free, packed_supported = packed_ok, **args
        )
        seen["packed"] = inkling2_packed.inkling2_packed_experts_enabled()
        # A nested FastModel delegation does not decide again.
        seen["nested"] = idl.inkling2_default_load_scope(
            lambda: idl.resolve_inkling2_default_load(
                name, True, free_bytes = free, packed_supported = packed_ok
            )
        )()

    _load()
    return seen


@pytest.mark.parametrize(
    "free_gib, flags, packed",
    [(95, (False, True), False), (60, (False, False), True), (30, (True, False), False)],
)
def test_resolve_default(free_gib, flags, packed, capsys):
    seen = _resolve(free = free_gib * GiB)
    assert seen["flags"] == flags
    assert seen["packed"] is packed
    assert seen["nested"] == (True, False)
    out = capsys.readouterr().out
    assert ("bf16 experts" in out) == (flags == (False, True))
    assert ("packed as released NVFP4" in out) == packed
    # The packed opt-in ends with the load.
    assert inkling2_packed.inkling2_packed_experts_enabled() is False


@pytest.mark.parametrize("name", ["unsloth/Inkling-2-Mini", "THINKINGMACHINES/inkling-2-mini/"])
def test_released_aliases(name):
    assert _resolve(name = name)["flags"] == (False, True)


@pytest.mark.parametrize(
    "name, flags",
    [
        ("unsloth/Inkling-2-Mini-unsloth-bnb-4bit", {}),  # the 4bit copy named directly
        ("unsloth/Llama-3.2-1B-Instruct", {}),
        (MINI, {"load_in_4bit": False}),
        (MINI, {"load_in_8bit": True}),
        (MINI, {"load_in_16bit": True}),
        (MINI, {"load_in_fp8": True}),
        (MINI, {"full_finetuning": True}),
        (MINI, {"fast_inference": True}),
        (MINI, {"quantization_config": {"load_in_4bit": True}}),
    ],
)
def test_explicit_flags_unchanged(name, flags):
    seen = _resolve(name = name, **flags)
    expected = (flags.get("load_in_4bit", True), flags.get("load_in_16bit", False))
    assert seen["flags"] == expected
    assert seen["packed"] is False


def test_explicit_load_in_4bit_true_keeps_nf4():
    from unsloth.models import fp8_to_nf4
    token = fp8_to_nf4._EXPLICIT_4BIT.set(True)
    try:
        assert _resolve()["flags"] == (True, False)
    finally:
        fp8_to_nf4._EXPLICIT_4BIT.reset(token)


def test_env_override(monkeypatch):
    monkeypatch.setenv(idl.INKLING2_DEFAULT_LOAD_ENV, "nf4")
    assert _resolve()["flags"] == (True, False)
    monkeypatch.setenv(idl.INKLING2_DEFAULT_LOAD_ENV, "packed")
    assert _resolve()["flags"] == (False, False)
    monkeypatch.setenv(idl.INKLING2_DEFAULT_LOAD_ENV, "bf16")
    assert _resolve(free = 1 * GiB)["flags"] == (False, True)


def test_outside_a_load_is_a_no_op():
    assert idl.resolve_inkling2_default_load(
        MINI, True, free_bytes = 200 * GiB, packed_supported = True
    ) == (
        True,
        False,
    )


class _Resolved(Exception):
    pass


@pytest.mark.parametrize("cls_name", ["FastModel", "FastLanguageModel"])
@pytest.mark.parametrize(
    "kwargs, free_gib, expected",
    [
        ({}, 95, (False, True, False)),
        ({}, 60, (False, False, True)),
        ({}, 30, (True, False, False)),
        ({"load_in_4bit": True}, 95, (True, False, False)),  # explicit request
        ({"load_in_16bit": True, "load_in_4bit": False}, 30, (False, True, False)),
    ],
)
def test_from_pretrained_wiring(monkeypatch, cls_name, kwargs, free_gib, expected):
    """The real from_pretrained up to the name mapping: get_model_name sees the picked flags."""
    monkeypatch.setattr(idl, "_device_free_bytes", lambda: free_gib * GiB)
    monkeypatch.setattr(idl, "_packed_supported", lambda: True)
    monkeypatch.setattr(loader, "ALLOW_BITSANDBYTES", True)  # a CPU host has no usable bitsandbytes

    def _stop(
        model_name,
        load_in_4bit = True,
        **_,
    ):
        raise _Resolved((load_in_4bit, inkling2_packed.inkling2_packed_experts_enabled()))

    monkeypatch.setattr(loader, "get_model_name", _stop)
    captured = {}
    original = idl.resolve_inkling2_default_load

    def _spy(*args, **kw):
        out = original(*args, **kw)
        captured.setdefault("flags", out)
        return out

    monkeypatch.setattr(loader, "resolve_inkling2_default_load", _spy)
    with pytest.raises(_Resolved) as info:
        getattr(loader, cls_name).from_pretrained(MINI, **kwargs)
    load_in_4bit, packed = info.value.args[0]
    assert (load_in_4bit, captured["flags"][1], packed) == expected


def _probe(free, index = 0):
    def _fake():
        idl._FIT_DEVICE.set(index)
        return free

    return _fake


@pytest.mark.parametrize(
    "free_gib, device_map, env, expected",
    [
        (
            47,
            "unsloth",
            None,
            {"": 1},
        ),  # transformers would size the experts as bf16 and spill to CPU
        (47, "auto", None, {"": 1}),
        (47, {"": 0}, None, {"": 0}),  # a placement the caller chose
        (47, "cuda:0", None, "cuda:0"),
        (95, "unsloth", None, "unsloth"),  # bf16: the meta sizes are the real ones
        (30, "unsloth", None, "unsloth"),  # NF4
        (30, "unsloth", "1", "unsloth"),  # packed requested, fit not proven
    ],
)
def test_packed_pick_pins_automatic_placement(monkeypatch, free_gib, device_map, env, expected):
    monkeypatch.setattr(idl, "_device_free_bytes", _probe(free_gib * GiB, index = 1))
    if env:
        monkeypatch.setenv(inkling2_packed.INKLING2_PACKED_EXPERTS_ENV, env)
    seen = {}

    @idl.inkling2_default_load_scope
    def _load():
        idl.resolve_inkling2_default_load(MINI, True, packed_supported = True)
        seen["map"] = idl.inkling2_default_load_device_map(device_map)

    _load()
    assert seen["map"] == expected
    assert idl._FIT_DEVICE.get() is None
    # Outside a load nothing changes.
    assert idl.inkling2_default_load_device_map("unsloth") == "unsloth"


def test_distributed_without_process_group_keeps_nf4(monkeypatch):
    import torch
    from unsloth.models import loader_utils

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (95 * GiB, 96 * GiB))
    monkeypatch.setattr(loader_utils, "is_distributed", lambda: False)
    assert idl._device_free_bytes() == 95 * GiB
    # Ranks could see different free memory: without a group to agree on it, every rank keeps the old default.
    monkeypatch.setattr(loader_utils, "is_distributed", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert idl._device_free_bytes() is None


def test_distributed_takes_minimum_free(monkeypatch):
    import torch
    import unsloth_zoo.vllm_utils as zoo_vllm
    from unsloth.models import loader_utils

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (95 * GiB, 96 * GiB))
    monkeypatch.setattr(loader_utils, "is_distributed", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(zoo_vllm, "_all_reduce_int", lambda value, op: min(value, 47 * GiB))
    assert idl._device_free_bytes() == 47 * GiB
