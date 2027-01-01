# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Saves and exports into a folder with older weights or an older LoRA: the last save is the one that loads."""

import contextlib
import os
import types

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

import pytest

torch = pytest.importorskip("torch")
import unsloth  # noqa: F401,E402
from transformers import (  # noqa: E402
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedModel,
    Trainer,
    TrainingArguments,
)
from unsloth import _saved_layouts, save  # noqa: E402

ONE, SEVERAL = {}, {"max_shard_size": "40KB"}
PICKLED = {"safe_serialization": False}
LORA = ("adapter_config.json", "adapter_model.safetensors", "frozen_tables.json", "mtp_head.json")


def _model(value):
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = LlamaForCausalLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)
    return model


def _check(
    folder,
    value,
    single,
    kind = "model.safetensors",
):
    loaded = LlamaForCausalLM.from_pretrained(folder, dtype = torch.float32)
    assert all((parameter == value).all() for parameter in loaded.parameters())
    assert (folder / kind).exists() == single
    assert (folder / f"{kind}.index.json").exists() == (not single)


@pytest.mark.parametrize("pickled", [False, True])
@pytest.mark.parametrize("first, second", [(ONE, SEVERAL), (SEVERAL, ONE), (SEVERAL, SEVERAL)])
def test_the_last_plain_save_loads(tmp_path, first, second, pickled):
    extra = PICKLED if pickled else {}
    if pickled and not save._honours_safe_serialization(PreTrainedModel.save_pretrained):
        pytest.skip("this transformers writes safetensors only")
    (tmp_path / "sub").mkdir()
    others = ("notes.txt", "adapter_model.bin", "sub/model.safetensors", "model.fp16.safetensors")
    for name in others:
        (tmp_path / name).write_text("mine")
    _model(0.25).save_pretrained(tmp_path, **first, **extra)
    _model(0.5).save_pretrained(tmp_path, **second, **extra)
    kind = "pytorch_model.bin" if pickled else "model.safetensors"
    _check(tmp_path, 0.5, second is ONE, kind)
    assert all((tmp_path / name).read_text() == "mine" for name in others)
    moved = tmp_path / "weights_before_this_save"
    old = {(0, 1): kind, (1, 0): f"{kind}.index.json"}.get((first is SEVERAL, second is SEVERAL))
    assert ([path.name for path in moved.iterdir()] if moved.exists() else []) == [old] * bool(old)


def test_trainer_and_gathered_saves(tmp_path):
    _model(0.25).save_pretrained(tmp_path, **SEVERAL)
    args = TrainingArguments(output_dir = str(tmp_path / "run"), report_to = "none")
    Trainer(model = _model(0.5), args = args).save_model(str(tmp_path))
    _check(tmp_path, 0.5, True)
    # Pipeline and tensor parallel: the class's function with the gathered weights.
    whole = {name: torch.full_like(v, 0.75) for name, v in _model(0).state_dict().items()}
    type(_model(0)).save_pretrained(_model(0), tmp_path, state_dict = whole, **SEVERAL)
    _check(tmp_path, 0.75, False)


def test_only_the_writing_process_moves_files(tmp_path):
    _model(0.25).save_pretrained(tmp_path)
    _model(0.5).save_pretrained(tmp_path, is_main_process = False, **SEVERAL)
    assert (tmp_path / "model.safetensors").exists()


@pytest.mark.parametrize("fault", ["raises", "shard is missing"])
def test_an_unfinished_save_moves_nothing(tmp_path, monkeypatch, fault):
    def write(
        self,
        save_directory,
        is_main_process = True,
        **kwargs,
    ):
        (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {"a": "b"}}')
        if fault == "raises":
            raise OSError("disk full")

    monkeypatch.setattr(PreTrainedModel, "save_pretrained", write)
    _saved_layouts.install()
    (tmp_path / "model.safetensors").write_bytes(b"old")
    with pytest.raises(OSError) if fault == "raises" else contextlib.nullcontext():
        _model(0.5).save_pretrained(tmp_path)
    assert (tmp_path / "model.safetensors").read_bytes() == b"old"


def test_uploads_leave_the_moved_files_out():
    from huggingface_hub.utils import DEFAULT_IGNORE_PATTERNS, filter_repo_objects

    sent = ["model.safetensors", "my_weights_before_this_save/a", "sub/lora_adapter/a"]
    kept = [
        "weights_before_this_save/a",
        "lora_adapter_before_merge/a",
        "lora_adapter_before_merge_2/a",
    ]
    # A sentence model keeps its encoder in a subfolder.
    names = sent + kept + [f"0_Transformer/{name}" for name in kept]
    assert list(filter_repo_objects(names, ignore_patterns = DEFAULT_IGNORE_PATTERNS)) == sent


def _old_lora(folder):
    folder.mkdir()
    for name in LORA:
        (folder / name).write_text("old")


def _lora_is(folder, aside):
    place = folder / "lora_adapter_before_merge" if aside else folder
    assert all((place / name).read_text() == "old" for name in LORA)
    assert (folder / "adapter_config.json").exists() != aside


@pytest.mark.parametrize("fails", [False, True])
def test_a_torchao_export_moves_an_older_lora_aside(tmp_path, monkeypatch, fails):
    """The model already holds quantized weights, as after quantization aware training."""
    monkeypatch.setattr(save, "_convert_torchao_model", lambda model: None)
    monkeypatch.setattr(save, "_torchao_hf_quantizer_attached", contextlib.nullcontext)
    folder, model = tmp_path / "out", _model(0.5)
    _old_lora(folder)
    if fails:
        monkeypatch.setattr(PreTrainedModel, "save_pretrained", lambda *args, **kwargs: 1 / 0)
    tokenizer = types.SimpleNamespace(save_pretrained = lambda folder: None)
    with pytest.raises(ZeroDivisionError) if fails else contextlib.nullcontext():
        save._unsloth_save_torchao_with_attached_config(model, str(folder), tokenizer)
    _lora_is(folder, aside = not fails)


@pytest.mark.parametrize("call", ["_unsloth_save_torchao", "_unsloth_save_compressed_tensors"])
def test_every_quantized_export_moves_an_older_lora_aside(call):
    """Both need a card or llm-compressor to run."""
    import inspect

    source = inspect.getsource(getattr(save, call))
    written = source.index("export failed - no quantization_config")
    assert "_move_aside_lora_adapter(out_dir)" in source[written:]
    assert "_replaces_the_other_layout(out_dir" in source[:written]


def test_unsloth_save_pretrained_merged_moves_an_older_lora_aside(tmp_path):
    folder = tmp_path / "out"
    _old_lora(folder)
    tokenizer = types.SimpleNamespace(
        save_pretrained = lambda *args, **kwargs: None, padding_side = "right"
    )
    model = _model(0.5)
    # None: with two CPUs the default writes a pickle.
    options = {"save_method": "merged_16bit", "safe_serialization": None}
    save.unsloth_save_pretrained_merged(model, str(folder), tokenizer, **options)
    _lora_is(folder, aside = True)
    assert (folder / "model.safetensors").exists()


@pytest.mark.parametrize("method", ["merged_4bit_forced", "merged_16bit"])
def test_a_lora_that_transformers_added_stays(tmp_path, method):
    """save_pretrained of such a model writes the LoRA itself."""
    from peft import LoraConfig

    model = _model(0.5)
    try:
        model.add_adapter(LoraConfig(r = 2, target_modules = ["q_proj"]))
    except ValueError as error:
        if "PEFT" not in str(error):
            raise
        pytest.skip(str(error))  # Transformers 5.27 asks for PEFT 0.22 here
    tokenizer = types.SimpleNamespace(
        save_pretrained = lambda *args, **kwargs: None, padding_side = "right"
    )
    save.unsloth_save_pretrained_merged(model, str(tmp_path), tokenizer, save_method = method)
    assert (tmp_path / "adapter_config.json").exists()
    assert not (tmp_path / "lora_adapter_before_merge").exists()


def test_a_file_another_process_moved_first_is_no_problem(tmp_path, monkeypatch, caplog):
    (tmp_path / "model.safetensors").write_bytes(b"old")

    def moved_already(source, target):
        os.remove(source)
        raise FileNotFoundError(source)

    with caplog.at_level("WARNING"), _saved_layouts._replaces_the_other_layout(tmp_path):
        (tmp_path / "model.safetensors.index.json").write_text("{}")
        monkeypatch.setattr(os, "replace", moved_already)
    assert not caplog.text


def test_a_save_reads_no_old_weights(tmp_path, monkeypatch):
    import builtins

    _model(0.25).save_pretrained(tmp_path)
    opened, real = [], builtins.open
    monkeypatch.setattr(
        builtins, "open", lambda f, *a, **k: opened.append(str(f)) or real(f, *a, **k)
    )
    with _saved_layouts._replaces_the_other_layout(tmp_path):
        (tmp_path / "model.safetensors.index.json").write_text("{}")
    assert [os.path.basename(f) for f in opened if f.endswith((".safetensors", ".bin"))] == []
    assert (tmp_path / "weights_before_this_save" / "model.safetensors").exists()
