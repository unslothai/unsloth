# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import os

import pytest
import torch

from unsloth.models import _utils as utils_mod
from unsloth.models import _uma_safetensors as uma_mod
from unsloth.models import gguf_packed as gp

GIB = 2**30
_real_block_swap_load_device = utils_mod.block_swap_load_device
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sparse(path, size):
    with open(path, "wb") as f:
        f.truncate(size)
    return path


@pytest.fixture
def card(monkeypatch):
    state = {"free": 10, "device": 0, "integrated": False, "hip": None}
    monkeypatch.setattr(utils_mod, "block_swap_load_device", lambda device_map: state["device"])
    monkeypatch.setattr(uma_mod, "is_integrated_unified_memory_gpu", lambda: state["integrated"])
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device = None: (int(state["free"] * GIB), 16 * GIB)
    )
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.delenv("UNSLOTH_GGUF_AUTO_OFFLOAD", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    return state


def _kwargs(path, **extra):
    return {"gguf_file": os.path.basename(path), "gguf_packed": True, **extra}


def _call(folder, kwargs, **extra):
    return gp.gguf_packed_offload_default(str(folder), kwargs, **extra)


def test_a_gguf_larger_than_the_card_loads_with_auto(tmp_path, card, capsys):
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is True
    assert kwargs["offload_layers"] == "auto"
    assert "UNSLOTH_GGUF_AUTO_OFFLOAD=0" in capsys.readouterr().out


@pytest.mark.parametrize(
    "device_map", ["default", "sequential", "auto", None, 0, "cuda:0", {"": 0}]
)
def test_the_default_device_map_on_one_card_counts(tmp_path, card, monkeypatch, device_map):
    # The real device check, not the fixture's: FastLanguageModel's default map must resolve to the one card.
    from unsloth.models.loader_utils import DEFAULT_DEVICE_MAP

    if device_map == "default":
        device_map = DEFAULT_DEVICE_MAP
    monkeypatch.setattr(utils_mod, "block_swap_load_device", _real_block_swap_load_device)
    monkeypatch.setattr(utils_mod, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs, device_map = device_map) is True
    assert kwargs["offload_layers"] == "auto"


def test_a_map_over_two_cards_is_left_alone(tmp_path, card, monkeypatch):
    monkeypatch.setattr(utils_mod, "block_swap_load_device", _real_block_swap_load_device)
    monkeypatch.setattr(utils_mod, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs, device_map = "sequential") is False
    assert "offload_layers" not in kwargs


def test_a_gguf_that_fits_loads_as_before(tmp_path, card):
    path = _sparse(tmp_path / "small.gguf", 2 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is False
    assert "offload_layers" not in kwargs


def test_every_split_shard_counts(tmp_path, card):
    first = _sparse(tmp_path / "m-00001-of-00002.gguf", 4 * GIB)
    _sparse(tmp_path / "m-00002-of-00002.gguf", 4 * GIB)
    kwargs = _kwargs(first)
    assert _call(tmp_path, kwargs) is True
    assert kwargs["offload_layers"] == "auto"


@pytest.mark.parametrize(
    "given", [{"offload_layers": 0}, {"offload_layers": 4}, {"block_swap_layers": 2}]
)
def test_an_explicit_offload_choice_is_kept(tmp_path, card, given):
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path, **given)
    assert _call(tmp_path, kwargs) is False
    assert {k: kwargs[k] for k in given} == given
    assert "offload_layers" not in kwargs or "offload_layers" in given


def test_the_kill_switch(tmp_path, card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_AUTO_OFFLOAD", "0")
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is False
    assert "offload_layers" not in kwargs


def test_a_dense_gguf_load_is_left_alone(tmp_path, card):
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = {"gguf_file": os.path.basename(path)}
    assert _call(tmp_path, kwargs) is False
    assert "offload_layers" not in kwargs


@pytest.mark.parametrize(
    "extra",
    [
        {"full_finetuning": True},
        {"fast_inference": True},
        {"use_gradient_checkpointing": False},
        {"use_gradient_checkpointing": "false"},
    ],
)
def test_loads_block_swap_refuses_are_left_alone(tmp_path, card, extra):
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs, **extra) is False
    assert "offload_layers" not in kwargs


@pytest.mark.parametrize("what", ["no_single_card", "integrated", "hip_apu", "distributed"])
def test_cards_the_default_does_not_cover(tmp_path, card, monkeypatch, what):
    if what == "no_single_card":
        card["device"] = None
    elif what == "integrated":
        card["integrated"] = True
    elif what == "hip_apu":
        _hip_card(monkeypatch, "gfx1151")
    else:
        monkeypatch.setenv("WORLD_SIZE", "2")
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is False
    assert "offload_layers" not in kwargs


class _Props:
    def __init__(
        self,
        arch,
        integrated = 0,
        name = "AMD Radeon",
    ):
        self.gcnArchName = arch
        self.is_integrated = integrated
        self.name = name


def _hip_card(
    monkeypatch,
    arch,
    integrated = 0,
    name = "AMD Radeon",
):
    monkeypatch.setattr(torch.version, "hip", "7.13", raising = False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device = None: _Props(arch, integrated, name)
    )


# Device classes a packed GGUF larger than the card can load on: (class, gets the auto default).
_DEVICE_MATRIX = [
    ("cuda", True),
    ("rocm_rdna4_gfx1200", True),
    ("rocm_rdna4_gfx1201", True),
    ("rocm_rdna3_gfx1100", True),
    ("rocm_cdna3_gfx942", True),
    ("rocm_cdna4_gfx950", True),
    ("rocm_apu_gfx1151", False),
    ("rocm_apu_gfx1150", False),
    ("rocm_apu_gfx1103", False),
    ("rocm_apu_reports_integrated", False),
    ("rocm_mi300a", False),
    ("rocm_unreadable", False),
    ("cpu", False),
    ("mps", False),
]


@pytest.mark.parametrize("cls,engages", _DEVICE_MATRIX)
def test_device_class_matrix(tmp_path, card, monkeypatch, cls, engages):
    if cls.startswith("rocm_"):
        if cls == "rocm_apu_reports_integrated":
            _hip_card(monkeypatch, "gfx1201", integrated = 1)
        elif cls == "rocm_mi300a":
            _hip_card(monkeypatch, "gfx942:sramecc+:xnack-", name = "AMD Instinct MI300A")
        elif cls == "rocm_unreadable":
            monkeypatch.setattr(torch.version, "hip", "7.13", raising = False)

            def _boom(device = None):
                raise RuntimeError("no props")

            monkeypatch.setattr(torch.cuda, "get_device_properties", _boom)
        else:
            _hip_card(monkeypatch, cls.rsplit("_", 1)[1] + ":sramecc-:xnack-")
    elif cls in ("cpu", "mps"):
        # The real device check: neither has a CUDA / HIP card to load onto.
        monkeypatch.setattr(utils_mod, "block_swap_load_device", _real_block_swap_load_device)
        monkeypatch.setattr(utils_mod, "DEVICE_TYPE_TORCH", cls)
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is engages
    assert kwargs.get("offload_layers") == ("auto" if engages else None)


def test_discrete_rocm_still_leaves_a_fitting_file_alone(tmp_path, card, monkeypatch):
    _hip_card(monkeypatch, "gfx1201")
    card["free"] = 30
    path = _sparse(tmp_path / "small.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is False
    assert "offload_layers" not in kwargs


@pytest.mark.parametrize("hip,engages", [(None, False), ("7.13", True)])
def test_a_16gb_card_share(tmp_path, card, monkeypatch, hip, engages):
    # gemma-4-26B-A4B UD-IQ2_XXS (9.24 GiB) with 15.65 GiB free: OOMs on a discrete ROCm card without "auto",
    # so ROCm engages at a 50% share; CUDA keeps its 60% share.
    if hip:
        _hip_card(monkeypatch, "gfx1200")
    card["free"] = 15.65
    path = _sparse(tmp_path / "iq2.gguf", 9922480608)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is engages
    assert kwargs.get("offload_layers") == ("auto" if engages else None)


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_discrete_rocm_kill_switch(tmp_path, card, monkeypatch, value):
    _hip_card(monkeypatch, "gfx1200")
    monkeypatch.setenv("UNSLOTH_GGUF_AUTO_OFFLOAD", value)
    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    kwargs = _kwargs(path)
    assert _call(tmp_path, kwargs) is False
    assert "offload_layers" not in kwargs


def _from_pretrained(cls_name):
    mod = ast.parse(
        open(os.path.join(HERE, "unsloth", "models", "loader.py"), encoding = "utf-8").read()
    )
    for cls in (n for n in mod.body if isinstance(n, ast.ClassDef) and n.name == cls_name):
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "from_pretrained":
                return fn
    raise AssertionError(f"{cls_name}.from_pretrained not found")


def _first_call_line(fn, name):
    lines = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name
    ]
    assert lines, f"{fn.name} never calls {name}"
    return min(lines)


@pytest.mark.parametrize("cls_name", ["FastLanguageModel", "FastModel"])
def test_both_entry_points_apply_the_default_after_the_packed_check(cls_name):
    fn = _from_pretrained(cls_name)
    packed = _first_call_line(fn, "check_gguf_packed_request")
    default = _first_call_line(fn, "gguf_packed_offload_default")
    assert packed < default


def test_fast_language_model_decides_the_delegation_after_the_default():
    # The FastModel delegation reads offload_layers from kwargs, so the default must be in place first.
    fn = _from_pretrained("FastLanguageModel")
    default = _first_call_line(fn, "gguf_packed_offload_default")
    assign = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "_gguf_packed_offload" for t in n.targets)
    ]
    assert assign and default < min(assign)


def _adapter(tmp_path, base):
    import json

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(base)})
    )
    return adapter


def test_an_adapter_trained_on_a_gguf_checks_its_base(tmp_path, card, capsys):
    # Studio's export reload passes the LoRA folder with the base's gguf_file; FastLanguageModel swaps in the base
    # only later. Sizing against the adapter folder found no file, so a GGUF larger than the card loaded without
    # offload_layers and accelerate's placement spilled packed expert stacks to its disk offload, which rebuilds
    # them as plain tensors ("a GGUF expert stack needs its ggml_type and column count").
    base = tmp_path / "UD-IQ4_XS"
    base.mkdir()
    first = _sparse(base / "m-00001-of-00002.gguf", 6 * GIB)
    _sparse(base / "m-00002-of-00002.gguf", 4 * GIB)
    kwargs = _kwargs(first, local_files_only = True)
    assert _call(_adapter(tmp_path, base), kwargs) is True
    assert kwargs["offload_layers"] == "auto"
    assert "m-00001-of-00002.gguf` is 10.0 GiB" in capsys.readouterr().out


def test_an_adapter_whose_base_fits_loads_as_before(tmp_path, card):
    base = tmp_path / "base"
    base.mkdir()
    path = _sparse(base / "small.gguf", 2 * GIB)
    kwargs = _kwargs(path, local_files_only = True)
    assert _call(_adapter(tmp_path, base), kwargs) is False
    assert "offload_layers" not in kwargs


def test_a_hub_adapter_looks_up_its_base_without_the_adapter_revision(card, monkeypatch, tmp_path):
    from unsloth import _gguf_load

    path = _sparse(tmp_path / "big.gguf", 9 * GIB)
    calls = []

    def lookup(model_name, gguf_file, hub_kwargs):
        calls.append((model_name, hub_kwargs.get("revision"), hub_kwargs.get("token")))
        if model_name != "org/base":
            raise OSError("not in this repo")
        return [str(path)]

    monkeypatch.setattr(gp, "_gguf_local_paths", lookup)
    monkeypatch.setattr(
        _gguf_load, "adapter_base", lambda name, *a: "org/base" if name == "org/lora" else None
    )
    kwargs = _kwargs(path)
    assert _call("org/lora", kwargs, token = "t", revision = "v1") is True
    assert kwargs["offload_layers"] == "auto"
    assert calls == [("org/lora", "v1", "t"), ("org/base", None, "t")]


def test_a_folder_without_the_gguf_that_is_no_adapter_is_left_alone(tmp_path, card):
    kwargs = _kwargs(tmp_path / "missing.gguf", local_files_only = True)
    assert _call(tmp_path, kwargs) is False
    assert "offload_layers" not in kwargs
