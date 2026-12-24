# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A GGUF load that would dequantize more than host RAM holds goes packed (one log line) instead of being OOM-killed;
explicit requests, the kill switch and options a packed load refuses keep the dense load."""

import pytest
import torch

from unsloth.models import gguf_packed as gp
from tests.test_gguf_packed_offload_auto import (
    _write_llama_gguf,
    _needs_packed_loading,
    _LAYERS,
    _HIDDEN,
    _FFN,
    _VOCAB,
)  # noqa: E402


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    _needs_packed_loading()
    monkeypatch.delenv("UNSLOTH_GGUF_PACKED", raising = False)
    monkeypatch.delenv("UNSLOTH_GGUF_AUTO_PACKED", raising = False)
    _write_llama_gguf(tmp_path / "tiny.gguf")
    need = gp._dense_gguf_host_bytes([str(tmp_path / "tiny.gguf")])
    return tmp_path, need


def _call(
    tmp_path,
    kwargs = None,
    **options,
):
    kwargs = {"gguf_file": "tiny.gguf", **(kwargs or {})}
    return gp.gguf_dense_load_goes_packed(str(tmp_path), kwargs, **options), kwargs


def test_dense_bytes_count_every_tensor_at_16_bits(tiny):
    tmp_path, need = tiny
    per_layer = (
        4 * _HIDDEN * 512 // 2 + 2 * 512 * _HIDDEN // 2 + 3 * _HIDDEN * _FFN
    )  # q/o + k/v + mlp, roughly
    assert need > _LAYERS * per_layer * 2 * 0.5
    assert need >= 2 * _VOCAB * _HIDDEN


def test_switches_to_packed_when_host_ram_is_short(tiny, monkeypatch, capsys):
    tmp_path, need = tiny
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: need // 2)
    switched, kwargs = _call(tmp_path)
    assert switched and kwargs[gp.GGUF_PACKED_KWARG] is True
    out = capsys.readouterr().out
    assert out.count("loads with gguf_packed = True") == 1 and "gguf_packed = False" in out


def test_keeps_dense_when_it_fits(tiny, monkeypatch):
    tmp_path, need = tiny
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: need * 4)
    switched, kwargs = _call(tmp_path)
    assert not switched and gp.GGUF_PACKED_KWARG not in kwargs


@pytest.mark.parametrize(
    "case",
    [
        "explicit_false",
        "explicit_true",
        "env_packed",
        "kill_switch",
        "full_finetuning",
        "fast_inference",
        "quant",
    ],
)
def test_explicit_choices_and_refused_options_keep_the_request(tiny, monkeypatch, case):
    tmp_path, need = tiny
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: need // 2)
    kwargs, options = {}, {}
    if case == "explicit_false":
        kwargs[gp.GGUF_PACKED_KWARG] = False
    elif case == "explicit_true":
        kwargs[gp.GGUF_PACKED_KWARG] = True
    elif case == "env_packed":
        monkeypatch.setenv("UNSLOTH_GGUF_PACKED", "0")
    elif case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_GGUF_AUTO_PACKED", "0")
    elif case == "quant":
        kwargs["quantization_config"] = object()
    else:
        options[case] = True
    before = dict(kwargs)
    switched, kwargs = _call(tmp_path, kwargs, **options)
    assert not switched
    assert {k: v for k, v in kwargs.items() if k != "gguf_file"} == before


def test_loaders_ask_before_the_packed_check():
    import inspect
    from unsloth.models import loader
    for cls in (loader.FastLanguageModel, loader.FastModel):
        source = inspect.getsource(cls.from_pretrained)
        assert source.index("gguf_dense_load_goes_packed(") < source.index(
            "check_gguf_packed_request("
        )


def test_hub_options_reach_the_shard_lookup(tiny, monkeypatch):
    tmp_path, need = tiny
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: need // 2)
    seen = {}
    real = gp._gguf_local_paths

    def spy(model_name, gguf_file, hub_kwargs):
        seen.update(hub_kwargs)
        return real(model_name, gguf_file, hub_kwargs)

    monkeypatch.setattr(gp, "_gguf_local_paths", spy)
    switched, _ = _call(
        tmp_path,
        {"cache_dir": "c", "local_files_only": True},
        token = "t",
        revision = "r",
    )
    assert switched
    assert seen == {
        "token": "t",
        "revision": "r",
        "cache_dir": "c",
        "subfolder": None,
        "local_files_only": True,
    }


def test_split_shard_fetch_sees_this_loads_hub_options(tiny, monkeypatch):
    tmp_path, need = tiny
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: need // 2)
    gp._HUB_OPTIONS.set((False, "stale"))
    seen = []
    real = gp._gguf_local_paths

    def spy(*args):
        seen.append(gp._HUB_OPTIONS.get())
        return real(*args)

    monkeypatch.setattr(gp, "_gguf_local_paths", spy)
    _call(tmp_path, {"local_files_only": True}, token = "mine")
    assert seen == [(True, "mine")]


def test_delegation_to_fast_model_keeps_an_explicit_dense_choice(tiny, monkeypatch):
    import inspect
    from unsloth.models import loader

    source = inspect.getsource(loader.FastLanguageModel.from_pretrained)
    calls = source.split("FastModel.from_pretrained(")[1:]
    assert len(calls) == 2 and all("**_gguf_dense," in c.split("**kwargs")[0] for c in calls)

    tmp_path, need = tiny
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: need // 2)
    seen = {}

    class Delegated(Exception):
        pass

    def fake(*args, **kwargs):
        seen.update(kwargs)
        raise Delegated

    monkeypatch.setattr(loader.FastModel, "from_pretrained", staticmethod(fake))
    with pytest.raises(Delegated):
        # full_finetuning delegates before any device or architecture dispatch.
        loader.FastLanguageModel.from_pretrained(
            str(tmp_path), gguf_file = "tiny.gguf", gguf_packed = False, full_finetuning = True
        )
    assert seen.get("gguf_packed") is False


def test_an_adapter_trained_on_a_gguf_sizes_its_base(tiny, tmp_path_factory, monkeypatch, capsys):
    import json

    base, need = tiny
    monkeypatch.setattr(gp, "_host_available_bytes", lambda: need // 2)
    adapter = tmp_path_factory.mktemp("adapter")
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(base)})
    )
    switched, kwargs = _call(adapter, {"local_files_only": True})
    assert switched and kwargs[gp.GGUF_PACKED_KWARG] is True
    assert "loads with gguf_packed = True" in capsys.readouterr().out
