# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import pytest
import torch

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
        "HF_HUB_OFFLINE",
    ):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize(
    "free_gib, packed_ok, expected",
    [
        (95.0, True, "16bit"),
        (79.0, True, "16bit"),
        (73.0, True, "packed"),
        (47.0, True, "packed"),
        (47.0, False, "4bit"),
        (39.5, True, "4bit"),
        (14.5, True, "4bit"),
        (None, True, "4bit"),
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
    """Run one from_pretrained scope; returns what the load saw: flags, packed, nested."""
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
    assert inkling2_packed.inkling2_packed_experts_enabled() is False


@pytest.mark.parametrize("name", ["unsloth/Inkling-2-Mini", "THINKINGMACHINES/inkling-2-mini/"])
def test_released_aliases(name):
    assert _resolve(name = name)["flags"] == (False, True)


@pytest.mark.parametrize(
    "name, flags",
    [
        ("unsloth/Inkling-2-Mini-unsloth-bnb-4bit", {}),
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
        ({"load_in_4bit": True}, 95, (True, False, False)),
        ({"load_in_16bit": True, "load_in_4bit": False}, 30, (False, True, False)),
    ],
)
def test_from_pretrained_wiring(monkeypatch, cls_name, kwargs, free_gib, expected):
    monkeypatch.setattr(idl, "_device_free_bytes", lambda *_: free_gib * GiB)
    monkeypatch.setattr(idl, "_packed_supported", lambda: True)
    monkeypatch.setattr(
        idl, "_released_weights_reachable", lambda *_a, **_k: True
    )  # an offline CI host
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
    def _fake(*_):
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
        ),
        (47, "auto", None, {"": 1}),
        (47, {"": 0}, None, {"": 0}),
        (47, "cuda:0", None, "cuda:0"),
        (95, "unsloth", None, "unsloth"),
        (30, "unsloth", None, "unsloth"),
        (30, "unsloth", "1", {"": 1}),  # a packed load spilled to CPU crashes: pin it, fit or not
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


@pytest.mark.parametrize(
    "device_map, expected",
    [
        ("unsloth", None),
        ("auto", None),
        ("cuda", None),
        ({"": 1}, 1),
        ({"": "cuda:1"}, 1),
        ("cuda:2", 2),
        ({"": "cpu"}, idl._UNKNOWN_DEVICE),
        ({"model.a": 0, "model.b": 1}, idl._UNKNOWN_DEVICE),
        ("cpu", idl._UNKNOWN_DEVICE),
    ],
)
def test_target_device(device_map, expected):
    assert idl._target_device(device_map) == expected


def test_probes_the_card_the_caller_named(monkeypatch):
    seen = []
    monkeypatch.setattr(
        idl,
        "_device_free_bytes",
        lambda index = None: seen.append(index)
        or (None if index == idl._UNKNOWN_DEVICE else 30 * GiB),
    )

    @idl.inkling2_default_load_scope
    def _load(device_map):
        return idl.resolve_inkling2_default_load(
            MINI, True, device_map = device_map, packed_supported = True
        )

    assert _load({"": 1}) == (True, False)
    assert seen == [1]
    # A split or CPU map cannot prove a fit: NF4 as before.
    assert _load({"model.a": 0, "model.b": 1}) == (True, False)
    assert seen == [1, idl._UNKNOWN_DEVICE]


@pytest.mark.parametrize("dtype", ["float32", "torch.float32"])
def test_float32_request_keeps_nf4(dtype):
    import torch

    value = torch.float32 if dtype.startswith("torch") else dtype

    @idl.inkling2_default_load_scope
    def _load():
        return idl.resolve_inkling2_default_load(
            MINI, True, dtype = value, free_bytes = 200 * GiB, packed_supported = True
        )

    assert _load() == (True, False)


def test_failed_local_probe_still_joins_the_reduce(monkeypatch):
    import torch
    import unsloth_zoo.vllm_utils as zoo_vllm
    from unsloth.models import loader_utils

    reduced = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))

    def _boom(*_):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(torch.cuda, "mem_get_info", _boom)
    monkeypatch.setattr(loader_utils, "is_distributed", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        zoo_vllm, "_all_reduce_int", lambda value, op: reduced.append(value) or value
    )
    assert idl._device_free_bytes() is None
    assert reduced == [-1]  # peers are not left waiting
    assert idl._device_free_bytes(idl._UNKNOWN_DEVICE) is None
    assert reduced == [-1, -1]


def test_16bit_pick_outranks_the_legacy_packed_flag(monkeypatch):
    monkeypatch.setenv(inkling2_packed.INKLING2_PACKED_EXPERTS_ENV, "1")
    monkeypatch.setenv(idl.INKLING2_DEFAULT_LOAD_ENV, "16bit")
    seen = {}

    @idl.inkling2_default_load_scope
    def _load():
        seen["flags"] = idl.resolve_inkling2_default_load(MINI, True, packed_supported = True)
        seen["packed"] = inkling2_packed.inkling2_packed_experts_enabled()

    _load()
    assert seen == {"flags": (False, True), "packed": False}
    assert inkling2_packed.inkling2_packed_experts_enabled() is True


@pytest.mark.parametrize("cached, expected", [(False, (True, False)), (True, (False, True))])
def test_offline_needs_the_released_weights_cached(monkeypatch, cached, expected):
    from unsloth.models import loader_utils

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        loader_utils,
        "_complete_in_cache",
        lambda repo, *_a, **_k: cached
        and repo == "unsloth/Inkling-2-Mini",  # what the 16bit load opens
    )

    @idl.inkling2_default_load_scope
    def _load():
        return idl.resolve_inkling2_default_load(
            MINI, True, free_bytes = 95 * GiB, packed_supported = True
        )

    assert _load() == expected


def test_offline_partial_snapshot_keeps_nf4(monkeypatch, tmp_path):
    import json
    import huggingface_hub

    index = tmp_path / "index.json"
    index.write_text(
        json.dumps({"weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"}})
    )
    present = {
        "config.json": str(tmp_path / "config.json"),
        "model.safetensors.index.json": str(index),
    }
    present["model-00001.safetensors"] = str(tmp_path / "s1")  # shard 2 never arrived
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo, name, **_: present.get(name) if repo == MINI else None,
    )
    assert idl._released_weights_reachable(MINI, use_exact_model_name = True) is False
    present["model-00002.safetensors"] = str(tmp_path / "s2")
    assert idl._released_weights_reachable(MINI, use_exact_model_name = True) is True
    # Mapped, the load opens the unsloth mirror, which is not cached.
    assert idl._released_weights_reachable(MINI) is False


@pytest.mark.parametrize("max_memory", [{1: "46GiB"}, {0: 10 * GiB, "cpu": "100GiB"}])
def test_caller_memory_budget_keeps_nf4(max_memory):
    @idl.inkling2_default_load_scope
    def _load():
        flags = idl.resolve_inkling2_default_load(
            MINI, True, max_memory = max_memory, free_bytes = 95 * GiB, packed_supported = True
        )
        return flags, idl.inkling2_default_load_device_map("auto")

    assert _load() == ((True, False), "auto")


# Opt-in (UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1): NF4 of a released Inkling 2 repo keeps attention in 16 bit when the
# larger load fits one card; the experts load packed and become NF4 on the GPU. Unset or =0 keeps the 4bit copy.

EXPERTS_ONLY = idl._INKLING2_NF4_EXPERTS_ONLY_BYTES[MINI.lower()]
ENV = idl.NF4_EXPERTS_ONLY_ENV


def _experts_only(
    name = MINI,
    free = 40 * GiB,
    packed_ok = True,
    **flags,
):
    seen = {}

    @idl.inkling2_default_load_scope
    def _load():
        idl._PICK.set("explicit")
        seen["flags"] = idl.resolve_inkling2_nf4_experts_only(
            name,
            flags.pop("load_in_4bit", True),
            flags.pop("load_in_16bit", False),
            free_bytes = free,
            packed_supported = packed_ok,
            **flags,
        )
        seen["active"] = idl.inkling2_nf4_experts_only()
        seen["packed"] = inkling2_packed.inkling2_packed_experts_enabled()

    _load()
    seen["after"] = idl.inkling2_nf4_experts_only()
    seen["decided"] = seen["active"]
    return seen


@pytest.fixture
def _opted_in(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(idl, "_released_weights_reachable", lambda *_a, **_k: True)


@pytest.fixture
def _hint_once(monkeypatch):
    monkeypatch.setattr(idl, "_HINTED", False)


@pytest.mark.parametrize("value", [None, "", "auto", "0", "off"])
def test_experts_only_is_off_by_default(monkeypatch, _hint_once, value, capsys):
    monkeypatch.setattr(idl, "_released_weights_reachable", lambda *_a, **_k: True)
    if value is None:
        monkeypatch.delenv(ENV, raising = False)
    else:
        monkeypatch.setenv(ENV, value)
    seen = _experts_only(free = 80 * GiB)
    assert seen["flags"] == (True, False)  # the NF4 4bit copy, as before
    assert seen["active"] is False and seen["packed"] is False
    out = capsys.readouterr().out
    hinted = value not in ("0", "off")
    assert (f"{ENV}=1 keeps it in 16 bit" in out) is hinted
    # one line per process
    _experts_only(free = 80 * GiB)
    assert f"{ENV}=1 keeps it in 16 bit" not in capsys.readouterr().out


def test_default_does_not_probe_the_card(monkeypatch, _hint_once):
    monkeypatch.delenv(ENV, raising = False)

    def _boom(*_a, **_k):
        raise AssertionError("the default path must not probe")

    monkeypatch.setattr(idl, "_device_free_bytes", _boom)
    monkeypatch.setattr(idl, "_packed_supported", _boom)
    monkeypatch.setattr(idl, "_released_weights_reachable", _boom)

    @idl.inkling2_default_load_scope
    def _load():
        idl._PICK.set("explicit")
        return idl.resolve_inkling2_nf4_experts_only(MINI, True, False)

    assert _load() == (True, False)


@pytest.mark.parametrize(
    "free_gib, expected",
    [(80, True), (39.5, True), (22.0, True), (20.0, False), (15.0, False), (None, False)],
)
def test_experts_only_opt_in_by_free_memory(_opted_in, free_gib, expected, capsys):
    seen = _experts_only(free = None if free_gib is None else int(free_gib * GiB))
    assert seen["decided"] is expected and seen["active"] is expected
    assert seen["packed"] is expected  # the packed loader reads the released experts
    assert seen["flags"] == ((False, False) if expected else (True, False))
    assert seen["after"] is False  # scoped to the load
    out = capsys.readouterr().out
    assert ("attention stays in 16 bit" in out) is expected
    assert ("would not fit this card" in out) is (not expected)


def test_experts_only_fit_rule_matches_the_hybrid_resident_rule():
    # weights + max(2 GiB, 20% of free) <= free, as nf4_hybrid's one-card rule
    assert idl._experts_only_fits(EXPERTS_ONLY, int(EXPERTS_ONLY / 0.8) + GiB // 8)
    assert not idl._experts_only_fits(EXPERTS_ONLY, int(EXPERTS_ONLY / 0.8) - GiB // 8)
    assert idl._experts_only_fits(GiB, 3 * GiB) and not idl._experts_only_fits(GiB, 3 * GiB - 1)
    assert not idl._experts_only_fits(EXPERTS_ONLY, None)


@pytest.mark.parametrize(
    "name, flags",
    [
        ("unsloth/Inkling-2-Mini-unsloth-bnb-4bit", {}),
        ("unsloth/Llama-3.2-1B-Instruct", {}),
        (MINI, {"load_in_4bit": False}),
        (MINI, {"load_in_8bit": True}),
        (MINI, {"load_in_16bit": True}),
        (MINI, {"load_in_fp8": True}),
        (MINI, {"full_finetuning": True}),
        (MINI, {"fast_inference": True}),
        (MINI, {"quantization_config": {"load_in_4bit": True}}),
        (MINI, {"llm_int8_skip_modules": ["lm_head"]}),
        (MINI, {"max_memory": {0: "20GiB"}}),
        (MINI, {"device_map": "cpu"}),
        (MINI, {"device_map": {"a": 0, "b": 1}}),
        (MINI, {"packed_ok": False}),
        (MINI, {"dtype": "float32"}),
    ],
)
def test_experts_only_needs_unsloths_own_single_card_nf4(_opted_in, name, flags):
    seen = _experts_only(name = name, free = 80 * GiB, **flags)
    assert seen["decided"] is False and seen["active"] is False and seen["packed"] is False


def test_experts_only_needs_the_released_weights(monkeypatch, capsys):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(idl, "_released_weights_reachable", lambda *_a, **_k: False)
    assert _experts_only(free = 80 * GiB)["decided"] is False
    assert "not cached" in capsys.readouterr().out


def test_experts_only_outside_a_load_is_a_no_op(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert idl.resolve_inkling2_nf4_experts_only(MINI, True, free_bytes = 80 * GiB) == (True, False)
    assert idl.inkling2_nf4_experts_only() is False


@pytest.mark.parametrize("cls_name", ["FastModel", "FastLanguageModel"])
@pytest.mark.parametrize(
    "kwargs, free_gib, env, expected",
    [
        ({"load_in_4bit": True}, 39, "1", (False, True)),
        ({"load_in_4bit": True}, 39, None, (True, False)),
        ({"load_in_4bit": True}, 39, "0", (True, False)),
        ({"load_in_4bit": True}, 15, "1", (True, False)),
        ({}, 30, "1", (False, True)),  # the default NF4 pick
        ({}, 30, None, (True, False)),
        ({"load_in_16bit": True, "load_in_4bit": False}, 30, "1", (False, False)),
    ],
)
def test_experts_only_from_pretrained_wiring(
    monkeypatch, _hint_once, cls_name, kwargs, free_gib, env, expected
):
    monkeypatch.delenv(ENV, raising = False)
    if env is not None:
        monkeypatch.setenv(ENV, env)
    monkeypatch.setattr(idl, "_device_free_bytes", lambda *_: free_gib * GiB)
    monkeypatch.setattr(idl, "_packed_supported", lambda: True)
    monkeypatch.setattr(idl, "_released_weights_reachable", lambda *_a, **_k: True)
    monkeypatch.setattr(loader, "ALLOW_BITSANDBYTES", True)

    def _stop(
        model_name,
        load_in_4bit = True,
        **_,
    ):
        raise _Resolved((load_in_4bit, idl.inkling2_nf4_experts_only()))

    monkeypatch.setattr(loader, "get_model_name", _stop)
    with pytest.raises(_Resolved) as info:
        getattr(loader, cls_name).from_pretrained(MINI, **kwargs)
    assert info.value.args[0] == expected


def test_experts_only_survives_the_nested_from_pretrained(_opted_in):
    seen = {}

    @idl.inkling2_default_load_scope
    def _load():
        idl._PICK.set("explicit")
        seen["outer"] = idl.resolve_inkling2_nf4_experts_only(
            MINI, True, False, free_bytes = 40 * GiB, packed_supported = True
        )
        # FastLanguageModel delegates to FastModel, which resolves again with the flags the outer call returned.
        seen["inner"] = idl.inkling2_default_load_scope(
            lambda: idl.resolve_inkling2_nf4_experts_only(MINI, False, False, free_bytes = 40 * GiB)
        )()
        seen["active"] = idl.inkling2_nf4_experts_only()

    _load()
    assert seen == {"outer": (False, False), "inner": (False, False), "active": True}


def test_experts_only_conversion_keeps_expert_parallel_cut_stacks_packed(monkeypatch):
    # A stack cut to this rank's experts carries expert parallel's mark and is sharded from the packed stack later;
    # converting it would drop the mark and its whole-model logical shape.
    from unsloth.models.packed_expert_loader import _EXPERT_PRELOAD

    pe = inkling2_packed._zoo()
    if pe is None:
        pytest.skip("unsloth_zoo without packed expert params")

    class _Stack(pe.Mxfp8ExpertParam):
        pass

    module = torch.nn.Module()
    calls = []
    for name in ("gate_up_proj", "down_proj"):
        codes = torch.zeros(2, 4, 32, dtype = torch.uint8)
        scales = torch.full((2, 4, 1), 127, dtype = torch.uint8)
        module._parameters[name] = _Stack(codes, packed_scales = scales, packed_dtype = torch.bfloat16)
    monkeypatch.setattr(_Stack, "is_cuda", property(lambda self: True), raising = False)
    setattr(module._parameters["gate_up_proj"], _EXPERT_PRELOAD, (8, 0, 4))
    nf4 = (lambda m: True, lambda *a, **k: calls.append(1))
    assert inkling2_packed._module_packed_to_nf4(module, nf4) == (0, 0)
    assert calls == [] and isinstance(module._parameters["down_proj"], _Stack)
