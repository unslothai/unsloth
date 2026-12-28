# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL DPO (0.29+) and KTO (1.2+) add a "ref" adapter; a second trainer re-adds it."""

import peft
import pytest
import torch
from packaging.version import Version
from peft import LoraConfig, get_peft_model

from unsloth.models import lora_init

PEFT = Version(peft.__version__)


@pytest.fixture(autouse = True)
def _guard():
    lora_init.guard_copied_adapter_init()


def _model(init = True, **kwargs):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 24), torch.nn.ReLU(), torch.nn.Linear(24, 8))
    config = LoraConfig(r = 4, target_modules = ["0"], init_lora_weights = init, **kwargs)
    return get_peft_model(model, config)


def _train(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.add_(0.1 * torch.randn_like(param))


def _trl_reference(model):
    model.add_adapter("ref", model.peft_config["default"])
    for name, param in model.named_parameters():
        if ".default." in name:
            model.get_parameter(name.replace(".default.", ".ref.")).data.copy_(param.data)


def _outputs(model):
    x = torch.randn(5, 16, generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        now = model(x)
        model.set_adapter("ref")
        ref = model(x)
        model.set_adapter("default")
    return now, ref


@pytest.mark.parametrize("init", [True, "pissa"])
@pytest.mark.parametrize("kwargs", [{}, {"use_dora": True}, {"modules_to_save": ["2"]}])
def test_each_trainer_gets_the_adapter_as_it_is_then(init, kwargs):
    model = _model(init, **kwargs)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    base = {n: p.clone() for n, p in model.named_parameters() if "base_layer" in n}
    for _ in range(3):
        _train(model)
        _trl_reference(model)
        now, ref = _outputs(model)
        assert torch.equal(now, ref)
        assert list(model.peft_config) == ["default", "ref"]
        assert model.active_adapter == "default"
        assert [n for n, p in model.named_parameters() if p.requires_grad] == trainable
        _train(model)
        now, ref = _outputs(model)
        assert not torch.equal(now, ref)
    after = dict(model.named_parameters())
    assert all(torch.equal(after[n], p) for n, p in base.items())


def _add_ref_again(model, config, monkeypatch):
    """Unsloth must not delete it: PEFT 0.21+ refuses the name, older PEFT overwrites."""
    before, deleted = model.peft_config["ref"], []
    monkeypatch.setattr(model, "delete_adapter", deleted.append)
    if PEFT >= Version("0.21.0"):
        with pytest.raises(ValueError, match = "already exists"):
            model.add_adapter("ref", config)
        assert model.peft_config["ref"] is before
    else:
        model.add_adapter("ref", config)
    assert not deleted


def test_a_ref_adapter_of_the_user_is_kept(monkeypatch):
    model = _model()
    model.add_adapter("ref", LoraConfig(r = 2, target_modules = ["0"]))
    _add_ref_again(model, model.peft_config["default"], monkeypatch)


def test_a_new_ref_config_still_collides_with_the_trainer_copy(monkeypatch):
    model = _model()
    _trl_reference(model)
    _add_ref_again(model, LoraConfig(r = 2, target_modules = ["0"]), monkeypatch)


def test_a_user_ref_after_the_trainer_copy_was_deleted_is_kept(monkeypatch):
    model = _model()
    _trl_reference(model)
    model.delete_adapter("ref")
    model.add_adapter("ref", LoraConfig(r = 2, target_modules = ["0"]))
    _add_ref_again(model, model.peft_config["default"], monkeypatch)


HALF = pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])


def _half(dtype, **kwargs):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 8)).to(dtype)
    return get_peft_model(model, LoraConfig(r = 4, target_modules = ["0"]), **kwargs)


def _lora(model, adapter):
    return {
        n.replace(f".{adapter}.", "."): p.detach().clone()
        for n, p in model.named_parameters()
        if ".lora_" in n and f".{adapter}." in n
    }


def _dtypes(model, adapter):
    return {p.dtype for p in _lora(model, adapter).values()}


@HALF
def test_a_second_adapter_gets_the_dtype_of_the_first(dtype):
    model = _half(dtype)
    _train(model)
    model.add_adapter("second", LoraConfig(r = 4, target_modules = ["0"]))
    _trl_reference(model)
    for adapter in ("default", "second", "ref"):
        assert _dtypes(model, adapter) == {torch.float32}
    assert {p.dtype for n, p in model.named_parameters() if ".lora_" not in n} == {dtype}
    first, ref = _lora(model, "default"), _lora(model, "ref")
    assert first.keys() == ref.keys() and all(torch.equal(first[n], ref[n]) for n in first)


@pytest.mark.skipif(PEFT >= Version("0.19.0"), reason = "PEFT 0.19+ casts it by its own argument")
@HALF
def test_a_first_adapter_kept_in_16_bits_keeps_the_next_ones_there(dtype):
    model = _half(dtype, autocast_adapter_dtype = False)
    _train(model)
    model.add_adapter("second", LoraConfig(r = 4, target_modules = ["0"]))
    _trl_reference(model)
    for adapter in ("default", "second", "ref"):
        assert _dtypes(model, adapter) == {dtype}
    first, ref = _lora(model, "default"), _lora(model, "ref")
    assert all(torch.equal(first[n], ref[n]) for n in first)


@HALF
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("autocast", [None, True, False])
def test_load_adapter_follows_its_own_autocast_setting(dtype, first, autocast, tmp_path):
    saved = _half(dtype)
    _train(saved)
    saved.save_pretrained(tmp_path)
    model = _half(dtype, autocast_adapter_dtype = first)
    # Positional on purpose: is_trainable, torch_device, autocast_adapter_dtype.
    args = () if autocast is None else (False, "cpu", autocast)
    model.load_adapter(str(tmp_path), "second", *args)
    want, got = _lora(saved, "default"), _lora(model, "second")
    kept = dtype if autocast is False else torch.float32
    assert want.keys() == got.keys()
    assert all(torch.equal(got[n], want[n].to(kept)) and got[n].dtype == kept for n in want)
    assert _dtypes(model, "default") == {torch.float32 if first else dtype}
    model.add_adapter("third", LoraConfig(r = 4, target_modules = ["0"]))
    kept = torch.float32 if first or PEFT >= Version("0.19.0") else dtype
    assert _dtypes(model, "third") == {kept}
