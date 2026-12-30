# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""save_pretrained can write other names than the model has; a resumed run must still start from the saved weights."""

import importlib.util
import json
import pathlib

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from transformers import Trainer, TrainingArguments

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_V5 = int(transformers.__version__.split(".")[0]) >= 5


def _load_import_fixes():
    # By path: importing unsloth needs an accelerator.
    spec = importlib.util.spec_from_file_location(
        "unsloth_import_fixes_renamed_resume_under_test", _REPO_ROOT / "unsloth" / "import_fixes.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import_fixes = _load_import_fixes()

_TEXT = dict(
    vocab_size = 128,
    hidden_size = 32,
    intermediate_size = 64,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    max_position_embeddings = 64,
    bos_token_id = 1,
    eos_token_id = 2,
    pad_token_id = 0,
)
_VISION = dict(
    hidden_size = 32,
    intermediate_size = 64,
    num_hidden_layers = 1,
    num_attention_heads = 4,
    image_size = 28,
    patch_size = 14,
)


def _gemma3n_text():
    """What text_only = True loads out of a Gemma 3n checkpoint."""
    config = transformers.Gemma3nTextConfig(
        **{**_TEXT, "vocab_size_per_layer_input": 128, "hidden_size_per_layer_input": 8},
        head_dim = 8,
        laurel_rank = 4,
        layer_types = ["sliding_attention", "full_attention"],
        num_kv_shared_layers = 0,
        activation_sparsity_pattern = [0.0, 0.0],
        sliding_window = 16,
    )
    return transformers.Gemma3nForCausalLM(config)


def _gemma3_vision():
    config = transformers.Gemma3Config(
        text_config = dict(_TEXT, head_dim = 8, sliding_window = 16),
        vision_config = dict(_VISION, model_type = "siglip_vision_model"),
        mm_tokens_per_image = 4,
        image_token_index = 120,
        boi_token_index = 121,
        eoi_token_index = 122,
    )
    return transformers.Gemma3ForConditionalGeneration(config)


def _qwen2_5_vl():
    config = transformers.Qwen2_5_VLConfig(
        text_config = dict(
            _TEXT,
            rope_scaling = {"type": "mrope", "mrope_section": [1, 1, 2]},
        ),
        vision_config = dict(
            depth = 1,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 4,
            out_hidden_size = 32,
            fullatt_block_indexes = [0],
        ),
        image_token_id = 120,
        video_token_id = 121,
        vision_start_token_id = 122,
        vision_end_token_id = 123,
        tie_word_embeddings = False,
    )
    return transformers.Qwen2_5_VLForConditionalGeneration(config)


def _llava():
    config = transformers.LlavaConfig(
        text_config = transformers.LlamaConfig(**_TEXT),
        vision_config = transformers.CLIPVisionConfig(**_VISION),
        image_token_index = 120,
    )
    return transformers.LlavaForConditionalGeneration(config)


def _qwen3_moe():
    config = transformers.Qwen3MoeConfig(
        **_TEXT, head_dim = 8, moe_intermediate_size = 16, num_experts = 4, num_experts_per_tok = 2
    )
    return transformers.Qwen3MoeForCausalLM(config)


_BUILDERS = [_gemma3n_text, _gemma3_vision, _qwen2_5_vl, _llava, _qwen3_moe]


def _model(build, seed = 0):
    torch.manual_seed(seed)
    return build().float()


class _Rows(torch.utils.data.Dataset):
    def __init__(self):
        self.x = torch.randint(3, 100, (8, 12), generator = torch.Generator().manual_seed(9))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {
            "input_ids": self.x[i],
            "labels": self.x[i],
            "attention_mask": torch.ones_like(self.x[i]),
            "token_type_ids": torch.zeros_like(self.x[i]),
        }


def _collate(rows):
    return {k: torch.stack([row[k] for row in rows]) for k in rows[0]}


class _Trainer(Trainer):
    def compute_loss(self, model, inputs, *args, **kwargs):
        if "Gemma3For" not in type(model).__name__:
            inputs = {k: v for k, v in inputs.items() if k != "token_type_ids"}
        return super().compute_loss(model, inputs, *args, **kwargs)


def _trainer(model, out, **kwargs):
    args = TrainingArguments(
        output_dir = str(out),
        max_steps = 4,
        per_device_train_batch_size = 2,
        learning_rate = 1e-2,
        lr_scheduler_type = "constant",
        save_steps = 2,
        save_strategy = "steps",
        report_to = [],
        use_cpu = True,
        optim = "adamw_torch",
        disable_tqdm = True,
        remove_unused_columns = False,
        **kwargs,
    )
    return _Trainer(model = model, args = args, train_dataset = _Rows(), data_collator = _collate)


def _tensors(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _different(a, b):
    assert set(a) == set(b)
    return [k for k in a if not torch.allclose(a[k].float(), b[k].float(), atol = 1e-6)]


@pytest.fixture(autouse = True)
def _patched(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(min(2, threads))
    for name in ("_load_from_checkpoint", "_load_best_model"):
        stock = getattr(Trainer, name)
        while getattr(stock, "_unsloth_converted_resume", False):
            stock = stock.__wrapped__
        monkeypatch.setattr(Trainer, name, stock)
    import_fixes.patch_trainer_resume_converted_weights()
    yield
    torch.set_num_threads(threads)


def _in_layout(checkpoint, layout):
    """Rewrites the saved weights as shards or as pytorch_model.bin."""
    from safetensors.torch import load_file, save_file

    single = checkpoint / "model.safetensors"
    state = load_file(str(single))
    if layout == "bin":
        torch.save(state, checkpoint / "pytorch_model.bin")
    else:
        names = sorted(state)
        weight_map = {}
        for i, part in enumerate((names[::2], names[1::2])):
            file = f"model-0000{i + 1}-of-00002.safetensors"
            save_file({k: state[k] for k in part}, str(checkpoint / file), {"format": "pt"})
            weight_map.update(dict.fromkeys(part, file))
        index = {"metadata": {}, "weight_map": weight_map}
        (checkpoint / "model.safetensors.index.json").write_text(json.dumps(index))
    single.unlink()


def _restore_single(checkpoint):
    from safetensors.torch import load_file, save_file

    state = {}
    for shard in checkpoint.glob("model-*.safetensors"):
        state.update(load_file(str(shard)))
        shard.unlink()
    if state:
        (checkpoint / "model.safetensors.index.json").unlink()
        save_file(state, str(checkpoint / "model.safetensors"), {"format": "pt"})


@pytest.mark.parametrize("build", _BUILDERS, ids = lambda build: build.__name__.strip("_"))
def test_resumed_run_ends_with_the_weights_of_an_uninterrupted_one(build, tmp_path, capsys):
    straight = _model(build)
    start = _tensors(straight)
    _trainer(straight, tmp_path / "a").train()
    want = _tensors(straight)
    assert len(_different(start, want)) > 10
    checkpoint = tmp_path / "a" / "checkpoint-2"

    layouts = ["single", "sharded"]
    if not _V5:
        layouts.append("bin")
    for layout in layouts:
        if layout == "bin":
            _restore_single(checkpoint)
        if layout != "single":
            _in_layout(checkpoint, layout)
        resumed = _model(build)
        capsys.readouterr()
        _trainer(resumed, tmp_path / layout).train(resume_from_checkpoint = str(checkpoint))
        assert "WARNING" not in capsys.readouterr().out, layout
        assert _different(want, _tensors(resumed)) == [], layout


@pytest.mark.parametrize("build", _BUILDERS, ids = lambda build: build.__name__.strip("_"))
def test_best_model_gets_the_best_weights(build, tmp_path):
    best = _model(build, 1)
    best.save_pretrained(str(tmp_path / "best"))
    model = _model(build, 2)
    trainer = _trainer(model, tmp_path / "run")
    trainer.state.best_model_checkpoint = str(tmp_path / "best")
    trainer._load_best_model()
    assert _different(_tensors(best), _tensors(model)) == []


def _with_unknown_names(checkpoint):
    from safetensors.torch import load_file, save_file
    file = str(checkpoint / "model.safetensors")
    save_file({f"old.name.{k}": v for k, v in load_file(file).items()}, file, {"format": "pt"})


def test_unknown_names_are_reported(tmp_path, capsys):
    _trainer(_model(_gemma3n_text), tmp_path / "a").train()
    checkpoint = tmp_path / "a" / "checkpoint-2"
    _with_unknown_names(checkpoint)
    capsys.readouterr()

    trainer = _trainer(_model(_gemma3n_text), tmp_path / "b")
    trainer.train(resume_from_checkpoint = str(checkpoint))
    out = capsys.readouterr().out
    assert "no weights for " in out and "training may go on from the base model" in out
    trainer.state.best_model_checkpoint = str(checkpoint)
    trainer._load_best_model()
    assert "do not get the weights of the best checkpoint" in capsys.readouterr().out

    # A model that was loaded from the folder has these weights already, so the advice in the message works.
    loaded = _model(_gemma3n_text)
    loaded.config._name_or_path = str(checkpoint)
    _trainer(loaded, tmp_path / "c").train(resume_from_checkpoint = str(checkpoint))
    assert "WARNING" not in capsys.readouterr().out


def test_saved_tensor_without_a_place_is_reported(tmp_path, capsys):
    """For example a part that was trained before and is frozen now: it would keep the base weights."""
    from safetensors.torch import load_file, save_file

    _trainer(_model(_gemma3n_text), tmp_path / "a").train()
    checkpoint = tmp_path / "a" / "checkpoint-2"
    file = str(checkpoint / "model.safetensors")
    state = load_file(file)
    name = next(k for k in state if k.endswith("layers.0.self_attn.q_proj.weight"))
    state["old." + name] = state.pop(name)
    save_file(state, file, {"format": "pt"})
    model = _model(_gemma3n_text)
    model.model.layers[0].self_attn.q_proj.weight.requires_grad_(False)
    _trainer(model, tmp_path / "b")._load_from_checkpoint(str(checkpoint))
    assert "1 tensors that have no place in the model" in capsys.readouterr().out


def test_frozen_and_tied_tensors_that_were_not_saved_are_not_reported(tmp_path, capsys):
    model = _model(_gemma3n_text)
    assert model.lm_head.weight is model.get_input_embeddings().weight
    model.model.layers[0].self_attn.q_proj.weight.requires_grad_(False)
    model.save_pretrained(str(tmp_path / "best"))
    from safetensors.torch import load_file, save_file

    file = str(tmp_path / "best" / "model.safetensors")
    state = load_file(file)
    assert not any("lm_head" in k for k in state)
    save_file(
        {k: v for k, v in state.items() if not k.endswith("layers.0.self_attn.q_proj.weight")},
        file,
        {"format": "pt"},
    )
    trainer = _trainer(model, tmp_path / "run")
    trainer.state.best_model_checkpoint = str(tmp_path / "best")
    trainer._load_best_model()
    assert "WARNING" not in capsys.readouterr().out


def test_compiled_model_resumes_from_the_saved_weights(tmp_path):
    saved = _model(_gemma3n_text, 1)
    saved.save_pretrained(str(tmp_path / "best"))
    model = _model(_gemma3n_text, 2)
    trainer = _trainer(model, tmp_path / "run")
    trainer.model = torch.compile(model, backend = "eager")
    trainer.state.best_model_checkpoint = str(tmp_path / "best")
    trainer._load_best_model()
    assert _different(_tensors(saved), _tensors(model)) == []


@pytest.mark.parametrize("into_compiled", [True, False])
@pytest.mark.parametrize("build", [_gemma3n_text, _llava, _qwen3_moe])
def test_checkpoint_of_a_compiled_model_resumes(build, into_compiled, tmp_path, capsys):
    """The Trainer saves a compiled model with _orig_mod. before every name."""
    straight = _model(build)
    _trainer(torch.compile(straight, backend = "eager"), tmp_path / "a").train()
    want = _tensors(straight)
    resumed = _model(build)
    model = torch.compile(resumed, backend = "eager") if into_compiled else resumed
    capsys.readouterr()
    _trainer(model, tmp_path / "b").train(
        resume_from_checkpoint = str(tmp_path / "a" / "checkpoint-2")
    )
    assert "WARNING" not in capsys.readouterr().out
    assert _different(want, _tensors(resumed)) == []


@pytest.mark.parametrize("broken_report", [False, True])
def test_the_report_never_ends_the_run(broken_report, tmp_path, monkeypatch):
    import io
    import sys

    checkpoint = tmp_path / "\u8bad\u7ec3"
    _model(_gemma3n_text, 1).save_pretrained(str(checkpoint))
    _with_unknown_names(checkpoint)
    out = io.TextIOWrapper(io.BytesIO(), encoding = "cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    trainer = _trainer(_model(_gemma3n_text), tmp_path / "b")
    if broken_report:
        monkeypatch.setattr(trainer, "is_world_process_zero", lambda: 1 / 0)
    trainer._load_from_checkpoint(str(checkpoint))
    assert (b"WARNING" in out.buffer.getvalue()) is not broken_report
