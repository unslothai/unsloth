# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A LoRA on vision layers alone lives in the mmproj file: a text GGUF without it is the base model."""

import contextlib
import os

import pytest
import torch

save_mod = pytest.importorskip("unsloth.save", reason = "needs torch + unsloth_zoo")


def _model(targets, **kwargs):
    from peft import LoraConfig, get_peft_model

    parts = ("vision_tower", "embed_vision", "audio_tower", "language_model")
    model = torch.nn.ModuleDict(
        {name: torch.nn.ModuleDict({"proj": torch.nn.Linear(4, 4)}) for name in parts}
    )
    return get_peft_model(model, LoraConfig(target_modules = targets, **kwargs))


@pytest.mark.parametrize(
    "targets, kwargs, expected",
    [
        (["vision_tower.proj"], {}, True),
        (["vision_tower.proj", "embed_vision.proj", "audio_tower.proj"], {}, True),
        (["vision_tower.proj", "language_model.proj"], {}, False),
        (["language_model.proj"], {}, False),
        (["vision_tower.proj"], {"bias": "lora_only"}, True),
        (["vision_tower.proj"], {"bias": "all"}, False),
        (["vision_tower.proj"], {"modules_to_save": ["language_model.proj"]}, False),
    ],
)
def test_which_adapters_live_in_the_projector(targets, kwargs, expected):
    model = _model(targets, **kwargs)
    assert save_mod._trains_only_projector_parts(model) is expected
    assert not save_mod._trains_only_projector_parts(model.base_model.model)


@pytest.mark.parametrize(
    "targets, expected",
    [(["encoder.proj"], True), (["encoder.proj", "language_model.proj"], False)],
)
def test_a_speech_tower_called_encoder_lives_there_too(targets, expected):
    from types import SimpleNamespace

    from peft import LoraConfig, get_peft_model

    class Speech(torch.nn.ModuleDict):
        get_decoder = get_input_embeddings = lambda self: self["language_model"]
        get_output_embeddings = lambda self: None

    parts = {
        name: torch.nn.ModuleDict({"proj": torch.nn.Linear(4, 4)})
        for name in ("encoder", "language_model")
    }
    model = get_peft_model(Speech(parts), LoraConfig(target_modules = targets))
    model.get_base_model().config = SimpleNamespace(
        get_text_config = lambda: "text", encoder_config = SimpleNamespace(model_type = "speech")
    )
    assert save_mod._trains_only_projector_parts(model) is expected


@pytest.mark.parametrize("projector_works", [False, True])
@pytest.mark.parametrize("needs_projector", [False, True])
def test_no_gguf_without_the_lora(monkeypatch, tmp_path, needs_projector, projector_works):
    def convert(**kwargs):
        names = [f"{kwargs['model_name']}.BF16.gguf"]
        if projector_works:
            names.append(f"{kwargs['model_name']}.BF16-mmproj.gguf")
        for name in names:
            with open(name, "wb") as handle:
                handle.write(b"GGUF")
        return names, projector_works

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(save_mod, "check_llama_cpp", lambda: ("llama-quantize", "convert.py"))
    monkeypatch.setattr(
        save_mod, "_download_convert_hf_to_gguf", lambda: ("convert.py", set(), set())
    )
    monkeypatch.setattr(save_mod, "use_local_gguf", contextlib.nullcontext)
    monkeypatch.setattr(save_mod, "convert_to_gguf", convert)
    monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "0")
    (tmp_path / "model").mkdir()
    folder = tmp_path / "model_gguf"
    folder.mkdir()
    export = dict(
        model_name = "MyModel",
        model_type = "gemma3n",
        model_dtype = "bfloat16",
        model_directory = str(tmp_path / "model"),
        quantization_method = ["bf16"],
        gguf_directory = str(folder),
        is_vlm = True,
        needs_projector = needs_projector,
    )
    if needs_projector and not projector_works:
        with pytest.raises(RuntimeError, match = "save_pretrained_merged"):
            save_mod.save_to_gguf(**export)
        assert not os.listdir(folder) and not list(tmp_path.rglob("*.gguf"))
        return
    save_mod.save_to_gguf(**export)
    assert len(os.listdir(folder)) == 1 + projector_works
