# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A full finetune saved twice into one folder, once as one file and once as several: the folder holds the last save."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from unsloth import save

TESTS = Path(__file__).resolve().parent
ONE, SEVERAL = {}, {"max_shard_size": "40KB"}


def _model(value):
    from transformers import LlamaConfig, LlamaForCausalLM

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


@pytest.mark.parametrize("eager", ["0", "1"])
@pytest.mark.parametrize(
    "first, second", [(ONE, SEVERAL), (SEVERAL, ONE), (ONE, ONE), (SEVERAL, SEVERAL)]
)
def test_the_last_save_is_the_one_that_loads(tmp_path, monkeypatch, first, second, eager):
    monkeypatch.setenv("UNSLOTH_SAVE_EAGER_CAST", eager)
    (tmp_path / "notes.txt").write_text("mine")
    for value, options in ((0.25, first), (0.5, second)):
        save.unsloth_generic_save(
            _model(value), None, str(tmp_path), save_method = "merged_16bit", **options
        )
    names = {name for name in os.listdir(tmp_path) if name.startswith("model")}
    assert ("model.safetensors" in names) == (second is ONE)
    assert ("model.safetensors.index.json" in names) == (second is SEVERAL)
    assert (tmp_path / "notes.txt").read_text() == "mine"
    loaded = type(_model(0)).from_pretrained(tmp_path, dtype = torch.float32)
    assert all((parameter == 0.5).all() for parameter in loaded.parameters())


def test_a_file_in_the_way_is_moved_and_not_deleted(tmp_path, capsys):
    (tmp_path / "model.safetensors").write_bytes(b"the user's")
    save.unsloth_generic_save(
        _model(0.5), None, str(tmp_path), save_method = "merged_16bit", **SEVERAL
    )
    assert not (tmp_path / "model.safetensors").exists()
    moved = tmp_path / "weights_before_this_save"
    assert (moved / "model.safetensors").read_bytes() == b"the user's"
    assert f"{moved}, which can be deleted" in capsys.readouterr().out


def test_many_saves_leave_one_old_copy(tmp_path):
    from safetensors.torch import load_file

    for value, options in ((1.0, ONE), (2.0, SEVERAL), (3.0, ONE), (4.0, SEVERAL)):
        save.unsloth_generic_save(
            _model(value), None, str(tmp_path), save_method = "merged_16bit", **options
        )
        loaded = type(_model(0)).from_pretrained(tmp_path, dtype = torch.float32)
        assert all((parameter == value).all() for parameter in loaded.parameters())
    folders = [path for path in tmp_path.iterdir() if path.is_dir()]
    assert [path.name for path in folders] == ["weights_before_this_save"]
    assert len(list(folders[0].glob("*.safetensors"))) == 1
    kept = load_file(folders[0] / "model.safetensors")
    assert all((tensor == 3.0).all() for tensor in kept.values())


def test_a_file_that_cannot_be_moved_is_named(tmp_path, monkeypatch, caplog):
    def refuse(*args):
        raise PermissionError("in use")

    (tmp_path / "model.safetensors").write_bytes(b"old")
    monkeypatch.setattr(save.os, "replace", refuse)
    with caplog.at_level("WARNING"), save._replaces_the_other_layout(str(tmp_path)):
        (tmp_path / "model.safetensors.index.json").write_text("{}")
    assert (tmp_path / "model.safetensors").exists()
    assert str(tmp_path / "model.safetensors") in caplog.text


def test_a_failed_save_moves_nothing(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"old")
    with pytest.raises(OSError):
        with save._replaces_the_other_layout(str(tmp_path)):
            (tmp_path / "model.safetensors.index.json").write_text("{}")
            raise OSError("disk full")
    assert (tmp_path / "model.safetensors").read_bytes() == b"old"


def test_a_variant_leaves_the_files_without_one(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"old")
    with save._replaces_the_other_layout(str(tmp_path), "fp16"):
        (tmp_path / "model.safetensors.index.fp16.json").write_text("{}")
    assert (tmp_path / "model.safetensors").exists()


@pytest.mark.parametrize("training", ["full", "lora"])
@pytest.mark.parametrize("base", ["modules", "plain_decoder"])
def test_a_sentence_model_writes_its_encoder_once_and_stays_trainable(base, training):
    pytest.importorskip("triton")
    pytest.importorskip("sentence_transformers")
    path = [str(TESTS.parent), str(TESTS), os.environ.get("PYTHONPATH")]
    result = subprocess.run(
        [sys.executable, str(TESTS / "_st_merged_save_worker.py"), base, training],
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, path))},
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert "WORKER OK" in result.stdout, (result.stdout + result.stderr)[-4000:]
