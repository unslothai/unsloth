# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("peft")
save_module = pytest.importorskip("unsloth.save")
speculative = pytest.importorskip("unsloth.models.speculative")

from unsloth import _adapter_side_files as side, _fp8_adapter as fp8, _gguf_load  # noqa: E402
from unsloth.models import frozen_table_provenance, gguf_packed  # noqa: E402

FP8 = {"load_in_fp8": "block", "model_name": "org/tiny", "revision": "v1"}


def _tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    sizes = dict(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1)
    return LlamaForCausalLM(LlamaConfig(num_attention_heads = 2, num_key_value_heads = 2, **sizes))


def _lora(*names, model = None):
    from peft import LoraConfig, get_peft_model

    config = lambda: LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    first, *others = names or ("default",)
    model = get_peft_model(model or _tiny(), config(), adapter_name = first)
    for name in others:
        model.add_adapter(name, config())
    return model


def _old(folder):
    folder = Path(folder)
    _lora().save_pretrained(folder)
    names = (*side.SIDE_FILES, "notes.txt", "tokenizer.json")
    texts = {name: json.dumps({"old": name, "tables": {}}) for name in names}
    for name, text in texts.items():
        (folder / name).write_text(text)
    return texts


def _texts(folder, names = side.SIDE_FILES):
    return {n: (Path(folder) / n).read_text() for n in names if (Path(folder) / n).is_file()}


def test_the_names_are_those_the_savers_write():
    stitch = pytest.importorskip("unsloth_zoo.speculative.stitch")
    assert set(side.SIDE_FILES) == {
        fp8.ADAPTER_BASE_RECORD,
        _gguf_load.ADAPTER_GGUF_RECORD,
        frozen_table_provenance.FILE_NAME,
        stitch.MTP_HEAD_WEIGHTS_NAME,
        stitch.MTP_HEAD_INFO_NAME,
    }


def test_a_new_lora_replaces_all_of_the_old_one(tmp_path):
    texts = _old(tmp_path)
    _lora().save_pretrained(str(tmp_path))
    assert _texts(tmp_path, texts) == {n: texts[n] for n in ("notes.txt", "tokenizer.json")}


@pytest.mark.parametrize("fails", ["weights", "config"])
def test_a_save_that_fails_removes_nothing(tmp_path, monkeypatch, fails):
    import peft.peft_model

    texts = _old(tmp_path)
    model = _lora()

    def full(*_a, **_k):
        raise OSError("No space left on device")

    if fails == "weights":
        monkeypatch.setattr(peft.peft_model, "safe_save_file", full)
    else:
        monkeypatch.setattr(type(model.peft_config["default"]), "save_pretrained", full)
    with pytest.raises(OSError, match = "No space left"):
        model.save_pretrained(tmp_path)
    assert _texts(tmp_path, texts) == texts


def test_a_rank_that_writes_nothing_removes_nothing(tmp_path):
    texts = _old(tmp_path)
    _lora().save_pretrained(tmp_path, True, None, "auto", False)
    assert _texts(tmp_path, texts) == texts


def test_a_slower_rank_keeps_the_head_rank_0_just_wrote(tmp_path, monkeypatch):
    import torch.distributed as dist

    texts = _old(tmp_path)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda *_: 1)
    _lora().save_pretrained(tmp_path)
    assert _texts(tmp_path, texts) == texts
    monkeypatch.setattr(dist, "get_rank", lambda *_: 0)
    _lora().save_pretrained(tmp_path)
    assert _texts(tmp_path) == {}


def test_only_the_folders_of_the_saved_adapters_are_cleaned(tmp_path):
    root, task = _old(tmp_path), _old(tmp_path / "task")
    other = _old(tmp_path / "other")
    _lora("default", "task").save_pretrained(tmp_path, True, ["task"])
    assert _texts(tmp_path, root) == root and _texts(tmp_path / "other", other) == other
    assert _texts(tmp_path / "task") == {}
    _lora("default", "task").save_pretrained(tmp_path)
    assert _texts(tmp_path) == {} and _texts(tmp_path / "other", other) == other


@pytest.mark.parametrize("how", ["from_pretrained", "subfolder", "resume"])
def test_a_lora_saved_back_where_it_was_loaded_keeps_its_files(tmp_path, how):
    from peft import PeftModel

    frozen_table_provenance.install()
    folder = tmp_path / "lora"
    texts = _old(folder)
    _old(tmp_path / "other")
    if how == "from_pretrained":
        model = PeftModel.from_pretrained(
            _tiny(), str(folder), is_trainable = True, torch_device = "cpu"
        )
    elif how == "subfolder":
        model = PeftModel.from_pretrained(_tiny(), tmp_path, subfolder = "lora", torch_device = "cpu")
    else:
        model = _lora()
        model.load_adapter(str(folder), "default", is_trainable = True, torch_device = "cpu")
    for _ in range(2):
        model.save_pretrained(folder)
        assert _texts(folder, texts) == texts
    model.save_pretrained(tmp_path / "other")
    assert _texts(tmp_path / "other") == {}
    (folder / "unsloth_gguf.json").write_text("another LoRA's")
    model.save_pretrained(folder)
    assert sorted(_texts(folder)) == sorted(set(side.SIDE_FILES) - {"unsloth_gguf.json"})


@pytest.mark.parametrize(
    "then", ["another LoRA", "a reference", "checkpoint-3", "checkpoint-3/mine"]
)
def test_files_belong_to_the_adapter_loaded_with_them(tmp_path, then):
    from peft import PeftModel

    first, second = tmp_path / "first", tmp_path / then
    _lora().save_pretrained(second)
    texts = _old(first)
    if then == "a reference":
        model = _lora()
        model.load_adapter(str(first), "reference", torch_device = "cpu")
    else:
        model = PeftModel.from_pretrained(_tiny(), str(first), torch_device = "cpu")
        model.load_adapter(str(second), "default", torch_device = "cpu")
    model.save_pretrained(first, selected_adapters = ["default"])
    assert _texts(first, texts) == (
        texts
        if then.startswith("checkpoint")
        else {n: texts[n] for n in ("notes.txt", "tokenizer.json")}
    )


def test_the_lora_save_method_keeps_a_head_that_was_not_read(tmp_path):
    from peft import PeftModel

    texts = _old(tmp_path)
    model = PeftModel.from_pretrained(_tiny(), str(tmp_path), is_trainable = True, torch_device = "cpu")
    save_module.unsloth_save_model(model, None, str(tmp_path), save_method = "lora")
    assert _texts(tmp_path, side.MTP_HEAD_FILES) == {n: texts[n] for n in side.MTP_HEAD_FILES}
    save_module.unsloth_save_model(_lora(), None, str(tmp_path), save_method = "lora")
    assert _texts(tmp_path) == {}


@pytest.mark.parametrize("adapter", ["default", "mine"])
def test_a_save_keeps_the_files_it_writes_itself(tmp_path, monkeypatch, adapter):
    folder = tmp_path if adapter == "default" else tmp_path / adapter
    _old(folder)
    model = _lora(adapter)
    setattr(model, fp8._MODEL_ATTR, dict(FP8))
    fp8._install()
    gguf_packed._install_adapter_gguf_record()
    frozen_table_provenance.install()
    record = {"gguf_file": "tiny.gguf", "gguf_packed": True}
    model._unsloth_gguf_load_args = record
    monkeypatch.setattr(frozen_table_provenance, "table_provenance", lambda m: {"tables": {"a": 1}})
    for _ in range(2):
        model.save_pretrained(tmp_path)
        assert {k: json.loads(v) for k, v in _texts(folder).items()} == {
            "unsloth_base_precision.json": FP8,
            "unsloth_gguf.json": record,
            "frozen_tables.json": {"tables": {"a": 1}},
        }


def test_a_positional_selection_names_the_folders_of_the_gguf_record(tmp_path):
    _lora().save_pretrained(tmp_path)
    gguf_packed._install_adapter_gguf_record()
    model = _lora("default", "task")
    model._unsloth_gguf_load_args = {"gguf_file": "tiny.gguf", "gguf_packed": True}
    model.save_pretrained(tmp_path, True, ["task"])
    assert list(_texts(tmp_path / "task")) == ["unsloth_gguf.json"] and _texts(tmp_path) == {}


def test_trainer_checkpoints_and_the_final_save(tmp_path):
    import torch
    from transformers import Trainer, TrainingArguments

    out = tmp_path / "out"
    for folder in (out, out / "checkpoint-1", out / "checkpoint-7"):
        _old(folder)
    rows = [{"input_ids": torch.arange(8), "labels": torch.arange(8)} for _ in range(4)]

    def train(steps, resume = None):
        args = TrainingArguments(
            output_dir = str(out),
            max_steps = steps,
            save_steps = 1,
            per_device_train_batch_size = 1,
            report_to = [],
            use_cpu = True,
        )
        trainer = Trainer(model = _lora(), args = args, train_dataset = rows)
        trainer.train(resume_from_checkpoint = resume)
        return trainer

    train(1)
    assert _texts(out / "checkpoint-1") == {} and len(_texts(out / "checkpoint-7")) == 5
    (out / "checkpoint-1" / "unsloth_gguf.json").write_text("its own")
    train(2, resume = str(out / "checkpoint-1")).save_model(str(out))
    assert _texts(out / "checkpoint-2") == {} and _texts(out) == {}
    assert _texts(out / "checkpoint-1") == {"unsloth_gguf.json": "its own"}


def test_a_dropped_head_takes_its_description_along(tmp_path):
    import torch
    for drop in (
        lambda: save_module._save_mtp_head_beside_adapter(torch.nn.Module(), str(tmp_path)),
        lambda: speculative._drop_stale_head(str(tmp_path)),
    ):
        for name in side.MTP_HEAD_FILES:
            (tmp_path / name).write_text("old")
        drop()
        assert _texts(tmp_path) == {}


def test_a_file_that_cannot_be_deleted_does_not_fail_the_save(tmp_path, monkeypatch, capsys):
    _old(tmp_path)
    remove = os.remove

    def locked(path, *args, **kwargs):
        if str(path).endswith("mtp_head.safetensors"):
            raise PermissionError("in use by another program")
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(os, "remove", locked)
    _lora().save_pretrained(tmp_path)
    assert list(_texts(tmp_path)) == ["mtp_head.safetensors"]
    assert "mtp_head.safetensors is from an earlier LoRA" in capsys.readouterr().out


def test_the_cpu_route_does_the_same(tmp_path):
    root = Path(__file__).resolve().parents[1]
    _old(tmp_path / "lora")
    _tiny().save_pretrained(tmp_path / "base")
    script = (
        "import os, sys, unsloth\n"
        "from unsloth import FastLanguageModel, _adapter_side_files as side\n"
        "from transformers import AutoModelForCausalLM\n"
        "from peft import LoraConfig, get_peft_model\n"
        "assert unsloth._cpu_init.DEVICE_TYPE == 'cpu'\n"
        "model = AutoModelForCausalLM.from_pretrained(sys.argv[1] + '/base')\n"
        "model = get_peft_model(model, LoraConfig(r = 2, target_modules = ['q_proj']))\n"
        "model.save_pretrained(sys.argv[1] + '/lora')\n"
        "print('LEFT', [n for n in side.SIDE_FILES if os.path.exists(sys.argv[1] + '/lora/' + n)])\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    env.update(UNSLOTH_DISABLE_CPU_FALLBACK = "0", UNSLOTH_ALLOW_CPU = "0")
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert "LEFT []" in done.stdout, (done.stdout + done.stderr)[-3000:]
