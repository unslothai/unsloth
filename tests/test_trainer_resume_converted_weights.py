# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import pathlib
import shutil

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
core_model_loading = pytest.importorskip("transformers.core_model_loading")
if not hasattr(core_model_loading, "revert_weight_conversion"):
    pytest.skip(
        "transformers < 5 has no revert_weight_conversion: checkpoints keep the model layout",
        allow_module_level = True,
    )

from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM, Trainer, TrainingArguments

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_import_fixes():
    # By path: importing unsloth needs an accelerator.
    spec = importlib.util.spec_from_file_location(
        "unsloth_import_fixes_resume_under_test", _REPO_ROOT / "unsloth" / "import_fixes.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import_fixes = _load_import_fixes()


def _model(seed = 0):
    torch.manual_seed(seed)
    config = Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        tie_word_embeddings = False,
    )
    return Qwen3MoeForCausalLM(config)


class _Data(torch.utils.data.Dataset):
    def __init__(self):
        self.x = torch.randint(0, 128, (8, 12), generator = torch.Generator().manual_seed(9))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"input_ids": self.x[i], "labels": self.x[i]}


def _args(out):
    return TrainingArguments(
        output_dir = str(out),
        max_steps = 4,
        per_device_train_batch_size = 2,
        learning_rate = 1e-2,
        save_steps = 2,
        save_strategy = "steps",
        report_to = [],
        use_cpu = True,
        seed = 0,
        data_seed = 0,
        lr_scheduler_type = "constant",
        dataloader_num_workers = 0,
        logging_steps = 1,
        optim = "adamw_torch",
        disable_tqdm = True,
    )


@pytest.fixture(autouse = True)
def _few_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(2, threads))
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(Trainer, "_load_from_checkpoint", Trainer._load_from_checkpoint)
    monkeypatch.setattr(Trainer, "_load_best_model", Trainer._load_best_model)
    for name in ("_load_from_checkpoint", "_load_best_model"):
        fn = getattr(Trainer, name)
        if getattr(fn, "_unsloth_converted_resume", False):
            monkeypatch.setattr(Trainer, name, fn.__wrapped__)
    yield monkeypatch


def _equal(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return [k for k in sa if not torch.equal(sa[k], sb[k])]


def test_checkpoint_is_in_the_release_layout_and_restores_bitwise(tmp_path):
    src = _model(0)
    src.save_pretrained(str(tmp_path))
    names = set(import_fixes._checkpoint_tensor_index(str(tmp_path)))
    assert "model.layers.0.mlp.experts.gate_up_proj" not in names
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" in names
    dst = _model(1)
    restored = import_fixes.restore_converted_checkpoint_weights(dst, str(tmp_path))
    assert sorted(restored) == sorted(
        f"model.layers.{i}.mlp.experts.{w}" for i in range(2) for w in ("gate_up_proj", "down_proj")
    )
    from safetensors.torch import load_file

    result = dst.load_state_dict(load_file(str(tmp_path / "model.safetensors")), strict = False)
    assert set(result.missing_keys) <= set(restored)
    assert _equal(src, dst) == []


def test_restore_copies_each_block_before_building_the_next(tmp_path, monkeypatch):
    src = _model(0)
    src.save_pretrained(str(tmp_path))
    dst = _model(1)
    want = dict(src.named_parameters())
    real = import_fixes.iter_converted_checkpoint_values
    blocks, restored_before = [], []

    def tracked(*args, **kwargs):
        for values in real(*args, **kwargs):
            restored_before.append(
                [all(torch.equal(dst.get_parameter(k), want[k]) for k in keys) for keys in blocks]
            )
            blocks.append(list(values))
            yield values

    monkeypatch.setattr(import_fixes, "iter_converted_checkpoint_values", tracked)
    restored = import_fixes.restore_converted_checkpoint_weights(dst, str(tmp_path))
    assert len(blocks) == 2 and len(restored) == 4
    assert restored_before == [[], [True]]


def test_sharded_checkpoint_restores_bitwise(tmp_path):
    src = _model(0)
    src.save_pretrained(str(tmp_path), max_shard_size = "20KB")
    assert (tmp_path / "model.safetensors.index.json").is_file()
    dst = _model(1)
    restored = import_fixes.restore_converted_checkpoint_weights(dst, str(tmp_path))
    assert len(restored) == 4
    from transformers.trainer_utils import load_sharded_checkpoint

    load_sharded_checkpoint(dst, str(tmp_path), strict = False)
    assert _equal(src, dst) == []


def test_non_data_movement_conversion_is_left_alone(tmp_path, monkeypatch):
    src = _model(0)
    src.save_pretrained(str(tmp_path))
    from transformers import modeling_utils

    revert = modeling_utils.revert_weight_conversion
    monkeypatch.setattr(
        modeling_utils,
        "revert_weight_conversion",
        lambda model, sd: {k: v.float() for k, v in revert(model, sd).items()},
    )
    assert import_fixes.restore_converted_checkpoint_weights(_model(1), str(tmp_path)) == []


def _straight_and_resumed(tmp_path):
    straight = _model(0)
    Trainer(model = straight, args = _args(tmp_path / "a"), train_dataset = _Data()).train()
    checkpoint = tmp_path / "a" / "checkpoint-2"
    resumed = _model(0)
    Trainer(model = resumed, args = _args(tmp_path / "b"), train_dataset = _Data()).train(
        resume_from_checkpoint = str(checkpoint)
    )
    return straight, resumed, checkpoint


def test_trainer_resume_matches_a_straight_run(tmp_path, patched):
    straight, resumed, _ = _straight_and_resumed(tmp_path / "plain")
    assert any(".experts." in k for k in _equal(straight, resumed))

    import_fixes.patch_trainer_resume_converted_weights()
    assert getattr(Trainer._load_from_checkpoint, "_unsloth_converted_resume", False)
    straight, resumed, checkpoint = _straight_and_resumed(tmp_path / "fixed")
    assert _equal(straight, resumed) == []

    other = _model(3)
    trainer = Trainer(model = other, args = _args(tmp_path / "c"), train_dataset = _Data())
    trainer.state.best_model_checkpoint = str(checkpoint)
    trainer._load_best_model()
    saved = _model(0)
    import_fixes.restore_converted_checkpoint_weights(saved, str(checkpoint))
    from safetensors.torch import load_file

    saved.load_state_dict(load_file(str(checkpoint / "model.safetensors")), strict = False)
    assert _equal(saved, other) == []
