# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A bitsandbytes 4-bit load that does not fit on the GPU loads again with offload_layers = "auto"; every other load
runs once, as before."""

import ast
import inspect
from pathlib import Path

import pytest
import torch

ao = pytest.importorskip("unsloth.models.bnb_auto_offload")
lu = pytest.importorskip("unsloth.models.loader_utils")

ROOT = Path(__file__).resolve().parents[1]
SPILL = lu._BNB_CPU_SPILL_PREFIX + ". Make sure you have enough GPU RAM to fit the quantized model."


@pytest.fixture
def card(monkeypatch):
    from unsloth.models import _uma_safetensors, _utils

    monkeypatch.setattr(_utils, "block_swap_load_device", lambda device_map: 0)
    monkeypatch.setattr(_uma_safetensors, "is_integrated_unified_memory_gpu", lambda *a: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for name in (ao.AUTO_OFFLOAD_4BIT_ENV, "WORLD_SIZE"):
        monkeypatch.delenv(name, raising = False)


def loader(fits = False, auto_works = True):
    """A from_pretrained whose weights fit only with offload_layers, and the list of its calls."""
    calls = []

    @ao.offload_4bit_that_does_not_fit
    def from_pretrained(
        model_name = "m",
        load_in_4bit = True,
        load_in_8bit = False,
        full_finetuning = False,
        device_map = "sequential",
        use_gradient_checkpointing = "unsloth",
        fast_inference = False,
        **kwargs,
    ):
        calls.append(kwargs.get("offload_layers"))
        if kwargs.get("offload_layers"):
            if not auto_works:
                raise RuntimeError("not enough host RAM")
            return "offloaded"
        if fits:
            return "resident"
        try:
            raise ValueError(SPILL)
        except ValueError as error:
            lu.raise_if_bnb_cpu_spill(
                error, model_name, kwargs.get("offload_layers"), device_map = device_map
            )
            raise

    return from_pretrained, calls


def test_a_model_that_does_not_fit_loads_with_offloading(card, capsys):
    load, calls = loader()
    assert load("m") == "offloaded"
    assert calls == [None, "auto"]
    assert "offload_layers = 0" in capsys.readouterr().out
    assert not ao._LOADING.get()


def test_a_model_that_fits_loads_once(card, monkeypatch, capsys):
    monkeypatch.setattr(ao, "_may_offload", lambda options: pytest.fail("asked before a failure"))
    load, calls = loader(fits = True)
    assert load("m") == "resident" and calls == [None]
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "options",
    [
        {"offload_layers": 0},
        {"block_swap_layers": 0},
        {"load_in_8bit": True},
        {"full_finetuning": True},
        {"fast_inference": True},
        {"use_gradient_checkpointing": False},
        {"max_memory": {0: "10GiB"}},
        {"load_in_4bit": "nvfp4"},
        {"config": object()},
    ],
)
def test_a_choice_of_the_caller_keeps_the_error(card, options):
    load, calls = loader()
    with pytest.raises(ValueError, match = "does not fit in GPU memory"):
        load("m", **options)
    assert len(calls) == 1


def test_switch_and_several_processes_keep_the_error(card, monkeypatch):
    for name, value in ((ao.AUTO_OFFLOAD_4BIT_ENV, "0"), ("WORLD_SIZE", "2")):
        load, calls = loader()
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match = "does not fit"):
            load("m")
        monkeypatch.delenv(name)
        assert len(calls) == 1


def test_a_failed_retry_reports_its_own_reason(card):
    load, calls = loader(auto_works = False)
    with pytest.raises(RuntimeError, match = "not enough host RAM"):
        load("m")
    assert calls == [None, "auto"]


def test_a_nested_load_leaves_the_retry_to_the_outer_one(card):
    inner, calls = loader()

    @ao.offload_4bit_that_does_not_fit
    def outer(
        model_name = "m",
        load_in_4bit = True,
        **kwargs,
    ):
        return inner(model_name, load_in_4bit, **kwargs)

    assert outer("m") == "offloaded" and calls == [None, "auto"]


def test_other_errors_and_wrong_arguments_pass_through(card):
    @ao.offload_4bit_that_does_not_fit
    def load(model_name = "m", load_in_4bit = True):
        raise ValueError("something else")

    with pytest.raises(ValueError, match = "something else"):
        load("m")
    with pytest.raises(TypeError):
        load("m", no_such_option = 1)


def test_a_load_transformers_puts_on_the_cpu_as_a_whole_is_kept(card, monkeypatch):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(lu, "_check_models_of_new_trainers", lambda: None)
    model = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size = 32,
            hidden_size = 8,
            intermediate_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
        )
    )
    model.is_loaded_in_4bit = True
    calls = []

    @ao.offload_4bit_that_does_not_fit
    def load(
        model_name = "m",
        load_in_4bit = True,
        **kwargs,
    ):
        calls.append(kwargs)
        lu.note_all_cpu_bnb_load(model, model_name, device_map = "sequential")
        return model

    assert load("m") is model and calls == [{}]
    assert "all of it is on the CPU" in model._unsloth_all_cpu_load


@pytest.mark.parametrize("name", ["FastLanguageModel", "FastModel"])
def test_both_entry_points_are_decorated_and_keep_their_signature(name):
    import unsloth

    load = getattr(unsloth, name).from_pretrained
    seen = []
    while load is not None:
        seen.append(getattr(load, "__code__", None) and load.__code__.co_filename)
        load = getattr(load, "__wrapped__", None)
    assert any(str(path).endswith("bnb_auto_offload.py") for path in seen)
    assert "load_in_4bit" in inspect.signature(getattr(unsloth, name).from_pretrained).parameters


@pytest.mark.parametrize(
    ("path", "function"),
    [("core/export/worker.py", "run_export_process"), ("core/training/trainer.py", "load_model")],
)
def test_studio_keeps_its_own_offload_choice(path, function):
    source = (ROOT / "studio/backend" / path).read_text(encoding = "utf-8")
    body = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == function
    )
    assert f'os.environ["{ao.AUTO_OFFLOAD_4BIT_ENV}"] = "0"' in ast.get_source_segment(source, body)
