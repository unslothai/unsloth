# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""What a load sets for its own model must not reach other models of the session, and must stay with its own."""

import contextlib
import os
import types

import pytest

from unsloth.models import vision
from unsloth.models._load_env import load_disables_compile, load_env
from unsloth.models.loader_utils import _restore_load_scoped_env

COMPILE, STATIC = "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_DISABLE_STATIC_GENERATION"
DTYPE, FLOAT32 = "UNSLOTH_FORCE_CUSTOM_DTYPE", "UNSLOTH_FORCE_FLOAT32"


@pytest.fixture(autouse = True)
def clean(monkeypatch):
    for name in (COMPILE, STATIC, DTYPE):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


class Model:
    checked = False

    @property
    def hf_quantizer(self):  # read right after the switches: they let the model pass
        self.checked = True
        raise RuntimeError


def _load(**switches):
    @_restore_load_scoped_env
    def from_pretrained():
        os.environ.update(switches)
        return Model(), "tokenizer"

    return from_pretrained()[0]


def _compiles(model, monkeypatch):
    monkeypatch.setenv("UNSLOTH_COMPILE_DECODE", "1")
    monkeypatch.setattr(vision, "unsloth_decode_compile", object())
    with contextlib.suppress(RuntimeError):
        vision._compiles_decode(model)
    return model.checked


@pytest.mark.parametrize("eager_first", [True, False])
def test_the_switches_stay_with_their_own_model(eager_first, monkeypatch):
    if eager_first:
        eager = _load(**{COMPILE: "partial", STATIC: "1", DTYPE: "all;None;None;;"})
        assert not {COMPILE, STATIC, DTYPE} & set(os.environ)
        plain = _load()
    else:
        plain = _load()
        eager = _load(**{COMPILE: "partial", STATIC: "1", DTYPE: "all;None;None;;"})
    assert _compiles(plain, monkeypatch) and not _compiles(eager, monkeypatch)


def test_the_user_has_the_last_word(monkeypatch):
    model = _load(**{STATIC: "1"})
    assert load_env(model, STATIC) == "1" and load_env(object(), STATIC) == "0"
    monkeypatch.setenv(STATIC, "0")
    assert load_env(model, STATIC) == "0"
    monkeypatch.setenv(COMPILE, "1")
    assert load_env(_load(**{COMPILE: "1"}), COMPILE) == "1" and os.environ[COMPILE] == "1"


@pytest.mark.parametrize("fails", [False, True])
def test_the_next_load_starts_without_the_forced_float32_of_the_last(fails, monkeypatch):
    monkeypatch.setenv(FLOAT32, "")
    monkeypatch.delenv(FLOAT32)

    @_restore_load_scoped_env
    def from_pretrained():
        seen.append(os.environ.get(FLOAT32))
        os.environ[FLOAT32] = "1"
        os.environ[COMPILE] = "partial"
        if fails:
            raise ValueError
        return Model(), None

    seen = []
    for _ in range(2):
        with contextlib.suppress(ValueError):
            from_pretrained()
    assert seen == [None, None] and COMPILE not in os.environ
    os.environ[FLOAT32] = "0"  # the user's own value
    with contextlib.suppress(ValueError):
        from_pretrained()
    assert seen[-1] == "0"


def test_a_load_inside_another_one_keeps_its_switches():
    @_restore_load_scoped_env
    def outer():
        return _load(**{COMPILE: "partial"}), None

    assert load_disables_compile(outer()[0])


def test_layers_of_an_eager_model_stay_eager_in_a_wrapped_class(monkeypatch):
    from unsloth.models import _block_compile as bc

    layer = types.SimpleNamespace()
    monkeypatch.setattr(bc, "_layers", lambda model: [(layer, False)])
    assert bc.patch_block_compile(_load(**{COMPILE: "partial"})) == []
    assert layer._unsloth_block_mode == bc._OFF


def test_a_loaded_adapter_tells_the_model_inside():
    """generate() of a PeftModel runs on the model inside, and a loaded adapter skips get_peft_model."""
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from unsloth.models import _block_compile as bc

    sizes = dict(vocab_size = 8, hidden_size = 8, intermediate_size = 8, num_attention_heads = 2)
    inner = LlamaForCausalLM(LlamaConfig(num_hidden_layers = 1, **sizes))
    assert len(bc._layers(inner)) == 1

    @_restore_load_scoped_env
    def from_pretrained():
        os.environ.update({COMPILE: "partial", STATIC: "1"})
        return get_peft_model(inner, LoraConfig(target_modules = ["q_proj"])), None

    model = from_pretrained()[0]
    assert load_disables_compile(model) and load_disables_compile(inner)
    assert load_env(inner, STATIC) == "1"
    assert inner.model.layers[0].__dict__["_unsloth_block_mode"] == bc._OFF
