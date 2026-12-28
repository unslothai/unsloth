# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import inspect

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

from peft.utils import save_and_load

from unsloth.import_fixes import patch_peft_slow_adapter_filter

_INSTALLED = getattr(save_and_load, "_filter_state_dict_for_adapter_name", None)
_PEFT = inspect.unwrap(_INSTALLED)
if "model" not in inspect.signature(_PEFT or len).parameters:
    pytest.skip("before PEFT 0.22", allow_module_level = True)


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(save_and_load, "_filter_state_dict_for_adapter_name", _PEFT)
    patch_peft_slow_adapter_filter()
    patched = save_and_load._filter_state_dict_for_adapter_name
    if patched is _PEFT:
        pytest.skip("PEFT does not compare every key with every module any more")
    return patched


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Linear(4, 4)  # also the name of an adapter
        self.up = torch.nn.Linear(4, 4)
        self.lora_x = torch.nn.Linear(4, 4)


def _model():
    net = torch.nn.Module()
    net.layers = torch.nn.ModuleList([_Block() for _ in range(3)])
    net.embed_tokens = torch.nn.Embedding(8, 4)
    net.head = torch.nn.Linear(4, 8)
    model = peft.get_peft_model(net, peft.LoraConfig(r = 2, target_modules = ["mlp", "up"]))
    model.add_adapter(
        "mlp", peft.LoraConfig(r = 2, target_modules = ["up", "embed_tokens"], use_dora = True)
    )
    model.add_adapter("up", peft.LoraConfig(r = 2, target_modules = ["mlp"], modules_to_save = ["head"]))
    return model


def test_the_same_keys_are_kept(fast):
    model = _model()
    state = model.state_dict()
    names = ["default", "mlp", "up"]
    kept = set()
    for unwanted in ([], ["mlp"], ["up", "default"], ["mlp", "up"], names, ["none"]):
        want = _PEFT(state, unwanted, model)
        got = fast(state, unwanted, model)
        assert list(got) == list(want) and all(got[k] is want[k] for k in want)
        kept.add(len(got))
    assert len(kept) > 3


def test_time_does_not_grow_with_the_modules(fast, monkeypatch):
    asked = []
    from peft.tuners import tuners_utils

    class Prefixes(set):
        def __iter__(self):
            asked.append(1)
            return super().__iter__()

    prefixes = tuners_utils._get_tuner_state_dict_key_prefixes
    monkeypatch.setattr(
        tuners_utils, "_get_tuner_state_dict_key_prefixes", lambda model: Prefixes(prefixes(model))
    )
    model = _model()
    _PEFT(model.state_dict(), ["mlp"], model)
    assert asked  # PEFT goes through all of them for each key
    monkeypatch.setattr(save_and_load, "_filter_state_dict_for_adapter_name", _PEFT)
    patch_peft_slow_adapter_filter()
    asked.clear()
    save_and_load._filter_state_dict_for_adapter_name(model.state_dict(), ["mlp"], model)
    assert not asked


def test_importing_unsloth_installs_it_once(fast):
    assert _INSTALLED is not _PEFT
    patch_peft_slow_adapter_filter()
    assert save_and_load._filter_state_dict_for_adapter_name is fast


def test_a_peft_with_other_arguments_is_left_alone(monkeypatch):
    def changed(
        state_dict,
        unwanted_adapter_names,
        model,
        strict = False,
    ):
        prefixes = []
        for prefix in prefixes:
            pass

    monkeypatch.setattr(save_and_load, "_filter_state_dict_for_adapter_name", changed)
    patch_peft_slow_adapter_filter()
    assert save_and_load._filter_state_dict_for_adapter_name is changed
