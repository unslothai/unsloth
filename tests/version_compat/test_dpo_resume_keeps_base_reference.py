# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import sys
from pathlib import Path

import pytest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
    pytest.skip("needs torch and trl", allow_module_level = True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trl_fake_train_cpu import (  # noqa: E402, F401
    _cpu_only_torch,
    _load_plain,
    _require_stack,
)
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()

MARKER = "unsloth_base_reference"


@pytest.fixture(autouse = True)
def _default_reference(monkeypatch):
    import torch

    monkeypatch.delenv("UNSLOTH_DPO_REF_ADAPTER_COPY", raising = False)
    # Checkpoints store the CUDA random state, which a CPU build does not have.
    state = torch.random.get_rng_state
    for module in (torch.cuda, torch.cuda.random):
        monkeypatch.setattr(module, "get_rng_state", lambda *a, **k: state())
        monkeypatch.setattr(module, "get_rng_state_all", lambda *a, **k: [state()])
        monkeypatch.setattr(module, "set_rng_state", lambda *a, **k: None)
        monkeypatch.setattr(module, "set_rng_state_all", lambda *a, **k: None)


def _run(
    trainer_name,
    output_dir,
    *,
    adapter = None,
    resume = None,
    precompute = False,
    save_final = False,
    load = None,
    rank = 8,
):
    import peft
    import torch
    import trl
    from datasets import Dataset

    torch.manual_seed(3407)
    model, tok = (load or _load_plain)()
    if adapter is None:
        lora = peft.LoraConfig(r = rank, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "up_proj"])
        model = peft.get_peft_model(model, lora)
    else:
        model = peft.PeftModel.from_pretrained(
            model, adapter, is_trainable = True, torch_device = "cpu"
        )
    words = ["red", "blue", "sun", "tree", "road", "fish", "lamp"]
    pairs = [
        dict(
            prompt = f"Hi {words[i % 7]}",
            chosen = f" hello {words[i % 5]}",
            rejected = f" go {words[i % 3]}",
        )
        for i in range(16)
    ]
    if trainer_name == "KTOTrainer":
        pairs = [
            dict(prompt = p["prompt"], completion = p[side], label = side == "chosen")
            for p in pairs
            for side in ("chosen", "rejected")
        ]
    config = getattr(trl, trainer_name.replace("Trainer", "Config"))(
        output_dir = str(output_dir),
        per_device_train_batch_size = 2,
        max_steps = 4,
        save_steps = 2,
        logging_steps = 1,
        learning_rate = 1e-2,
        report_to = "none",
        use_cpu = True,
        beta = 0.1,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        precompute_ref_log_probs = precompute,
    )
    data = Dataset.from_list(pairs)
    trainer = getattr(trl, trainer_name)(
        model = model, processing_class = tok, args = config, train_dataset = data
    )
    trainer.tables = _tables(model)
    trainer.train(resume_from_checkpoint = resume)
    trainer.logged = [
        {k: v for k, v in row.items() if k == "loss" or k.startswith("rewards/")}
        for row in trainer.state.log_history
        if "loss" in row
    ]
    state = peft.get_peft_model_state_dict(trainer.accelerator.unwrap_model(trainer.model))
    if save_final:
        trainer.save_model(str(Path(output_dir) / "final"))
    return trainer, {k: v.detach().clone() for k, v in state.items()}


def _tables(model):
    return [
        t.weight.detach().clone()
        for t in (model.get_input_embeddings(), model.get_output_embeddings())
    ]


def _grown():
    """Resized past the base config, so PEFT saves both token tables with each adapter."""
    model, tok = _load_plain()
    model.resize_token_embeddings(model.config.vocab_size + 8)
    return model, tok


def _largest_change(a, b):
    assert a.keys() == b.keys() and a
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def _uses_ref_copy(trainer_name):
    import inspect

    import trl

    base = getattr(trl, trainer_name).__mro__
    return any('add_adapter("ref"' in inspect.getsource(c) for c in base if c is not object)


@pytest.mark.parametrize("precompute", [False, True])
@pytest.mark.parametrize("trainer_name", ["DPOTrainer", "KTOTrainer"])
def test_resume_from_a_loaded_checkpoint_keeps_the_base_reference(
    trainer_name, precompute, tmp_path
):
    if not _uses_ref_copy(trainer_name):
        pytest.skip(f"this TRL's {trainer_name} never copies the adapter")
    first, whole = _run(trainer_name, tmp_path / "run", precompute = precompute, save_final = True)
    checkpoint = str(tmp_path / "run" / "checkpoint-2")
    assert not (Path(checkpoint) / "ref").exists()
    trainer, resumed = _run(
        trainer_name,
        tmp_path / "again",
        adapter = checkpoint,
        resume = checkpoint,
        precompute = precompute,
    )
    assert len(first.logged) == len(trainer.logged) == 4
    # Pre-1.15 TRL: precomputed and in-training scores differ by float32 rounding; a moved reference is over 1000x.
    exact = not precompute or hasattr(first, "_precompute_model_hash")
    for a, b in zip(first.logged, trainer.logged):
        assert a == b if exact else a == pytest.approx(b, abs = 2e-6)
    assert _largest_change(whole, resumed) <= (0.0 if exact else 1e-5)
    assert "ref" not in trainer.model.peft_config
    assert (Path(checkpoint) / MARKER).is_file()
    assert (tmp_path / "again" / "checkpoint-4" / MARKER).is_file()
    assert not (tmp_path / "run" / "final" / MARKER).exists()


def test_a_new_run_from_a_trained_adapter_still_gets_its_own_reference(tmp_path):
    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "run")
    checkpoint = str(tmp_path / "run" / "checkpoint-2")
    trainer, whole = _run("DPOTrainer", tmp_path / "second", adapter = checkpoint)
    assert "ref" in trainer.model.peft_config
    second = tmp_path / "second" / "checkpoint-2"
    assert (second / "ref").is_dir() and not (second / MARKER).exists()
    trainer, resumed = _run(
        "DPOTrainer", tmp_path / "third", adapter = str(second), resume = str(second)
    )
    assert "ref" in trainer.model.peft_config
    assert _largest_change(whole, resumed) == 0.0


@pytest.mark.parametrize("restart", ["new_lora", "loaded_checkpoint"])
@pytest.mark.parametrize("precompute", [False, True])
@pytest.mark.parametrize("trainer_name", ["DPOTrainer", "KTOTrainer"])
def test_resume_restores_the_saved_reference(trainer_name, precompute, restart, tmp_path):
    if not _uses_ref_copy(trainer_name):
        pytest.skip(f"this TRL's {trainer_name} never copies the adapter")
    _run(trainer_name, tmp_path / "start")
    trained = tmp_path / "start" / "checkpoint-2"
    first, whole = _run(
        trainer_name, tmp_path / "first", adapter = str(trained), precompute = precompute
    )
    checkpoint = tmp_path / "first" / "checkpoint-2"
    assert (checkpoint / "ref").is_dir()
    again, resumed = _run(
        trainer_name,
        tmp_path / "again",
        adapter = str(checkpoint) if restart == "loaded_checkpoint" else None,
        resume = str(checkpoint),
        precompute = precompute,
    )
    assert "ref" in again.model.peft_config
    assert len(first.logged) == len(again.logged) == 4
    # Pre-1.15 TRL: scores made again can differ by float32 rounding, which Adam amplifies after one update.
    rounded = precompute and not hasattr(first, "_precompute_model_hash")
    for step, (a, b) in enumerate(zip(first.logged, again.logged), 1):
        assert a == pytest.approx(b, abs = 1e-4 if rounded and step == 4 else 2e-6)
    assert _largest_change(whole, resumed) <= (1e-3 if rounded else 1e-5)
    assert not (tmp_path / "again" / "checkpoint-4" / MARKER).exists()


@pytest.mark.parametrize("restart", ["new_lora", "loaded_checkpoint"])
def test_the_ref_folder_of_an_older_run_is_not_the_reference(restart, tmp_path):
    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "start")
    _run("DPOTrainer", tmp_path / "run", adapter = str(tmp_path / "start" / "checkpoint-2"))
    first, whole = _run("DPOTrainer", tmp_path / "run")
    checkpoint = tmp_path / "run" / "checkpoint-2"
    assert (checkpoint / "ref").is_dir() and (checkpoint / MARKER).is_file()
    again, resumed = _run(
        "DPOTrainer",
        tmp_path / "again",
        adapter = str(checkpoint) if restart == "loaded_checkpoint" else None,
        resume = str(checkpoint),
    )
    assert "ref" not in again.model.peft_config
    assert first.logged == again.logged
    assert _largest_change(whole, resumed) == 0.0


@pytest.mark.parametrize("ref_config", [True, False])
@pytest.mark.parametrize("restart", ["new_lora", "loaded_checkpoint"])
@pytest.mark.parametrize("trainer_name", ["DPOTrainer", "KTOTrainer"])
def test_the_token_tables_of_an_older_run_stay_out_of_the_model(
    trainer_name, restart, ref_config, tmp_path
):
    import torch
    from safetensors.torch import load_file

    if not _uses_ref_copy(trainer_name):
        pytest.skip(f"this TRL's {trainer_name} never copies the adapter")
    _run(trainer_name, tmp_path / "start", load = _grown)
    _run(
        trainer_name,
        tmp_path / "run",
        adapter = str(tmp_path / "start" / "checkpoint-2"),
        load = _grown,
    )
    other, tok = _grown()
    with torch.no_grad():
        for table in (other.get_input_embeddings(), other.get_output_embeddings()):
            table.weight.mul_(1.25)
    other.save_pretrained(str(tmp_path / "other"))

    def load():
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(tmp_path / "other")).to(torch.float32)
        model.for_training = lambda *a, **k: model.train()
        model.for_inference = lambda *a, **k: model.eval()
        return model, tok

    first, whole = _run(trainer_name, tmp_path / "run", load = load)
    checkpoint = tmp_path / "run" / "checkpoint-2"
    old = load_file(str(checkpoint / "ref" / "adapter_model.safetensors"))
    assert any("embed_tokens" in k for k in old) and (checkpoint / MARKER).is_file()
    if not ref_config:  # PEFT writes the weights first, so a save that was stopped has no config
        (checkpoint / "ref" / "adapter_config.json").unlink()
    again, resumed = _run(
        trainer_name,
        tmp_path / "again",
        adapter = str(checkpoint) if restart == "loaded_checkpoint" else None,
        resume = str(checkpoint),
        load = load,
    )
    assert "ref" not in again.model.peft_config
    for before, after in zip(again.tables, _tables(again.model)):
        assert torch.equal(before, after)
    assert first.logged == again.logged
    assert _largest_change(whole, resumed) == 0.0


@pytest.mark.parametrize("restart", ["new_lora", "loaded_checkpoint"])
@pytest.mark.parametrize("trainer_name", ["DPOTrainer", "KTOTrainer"])
def test_a_real_reference_without_its_config_is_not_skipped(trainer_name, restart, tmp_path):
    if not _uses_ref_copy(trainer_name):
        pytest.skip(f"this TRL's {trainer_name} never copies the adapter")
    _run(trainer_name, tmp_path / "start")
    trained = str(tmp_path / "start" / "checkpoint-2")
    _, whole = _run(trainer_name, tmp_path / "first", adapter = trained)
    checkpoint = tmp_path / "first" / "checkpoint-2"
    assert not (checkpoint / MARKER).exists()
    (checkpoint / "ref" / "adapter_config.json").unlink()
    resume = dict(resume = str(checkpoint))
    if restart == "new_lora":  # the base model must not silently take the place of the reference
        with pytest.raises(ValueError, match = "adapter_config.json"):
            _run(trainer_name, tmp_path / "again", **resume)
        return
    again, resumed = _run(trainer_name, tmp_path / "again", adapter = str(checkpoint), **resume)
    assert "ref" in again.model.peft_config
    assert _largest_change(whole, resumed) <= 1e-5


@pytest.mark.parametrize("restart", ["new_lora", "loaded_checkpoint"])
def test_an_older_run_with_another_rank_does_not_stop_the_resume(restart, tmp_path):
    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "start")
    _run("DPOTrainer", tmp_path / "run", adapter = str(tmp_path / "start" / "checkpoint-2"))
    first, whole = _run("DPOTrainer", tmp_path / "run", rank = 4)
    checkpoint = tmp_path / "run" / "checkpoint-2"
    assert (checkpoint / "ref").is_dir() and (checkpoint / MARKER).is_file()
    again, resumed = _run(
        "DPOTrainer",
        tmp_path / "again",
        adapter = str(checkpoint) if restart == "loaded_checkpoint" else None,
        resume = str(checkpoint),
        rank = 4,
    )
    assert "ref" not in again.model.peft_config
    assert first.logged == again.logged
    assert _largest_change(whole, resumed) == 0.0


def test_a_saved_reference_with_its_own_tables_is_still_restored(tmp_path):
    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "start", load = _grown)
    trained = str(tmp_path / "start" / "checkpoint-2")
    first, whole = _run("DPOTrainer", tmp_path / "run", adapter = trained, load = _grown)
    checkpoint = tmp_path / "run" / "checkpoint-2"
    assert (checkpoint / "ref").is_dir() and not (checkpoint / MARKER).exists()
    again, resumed = _run(
        "DPOTrainer",
        tmp_path / "again",
        adapter = str(checkpoint),
        resume = str(checkpoint),
        load = _grown,
    )
    assert "ref" in again.model.peft_config
    assert _largest_change(whole, resumed) <= 1e-5


@pytest.mark.parametrize("marked", [True, False])
def test_the_native_fsdp2_reader_leaves_an_older_reference_alone(marked, tmp_path):
    import peft
    import torch
    from safetensors.torch import load_file, save_file
    from unsloth.models.fsdp2_native import checkpoint_state_by_name

    model, _ = _load_plain()
    lora = peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"])
    model = peft.get_peft_model(model, lora)
    model.add_adapter("ref", lora)
    model.save_pretrained(str(tmp_path))
    table = "base_model.model.model.embed_tokens.weight"
    ref = str(tmp_path / "ref" / "adapter_model.safetensors")
    save_file({**load_file(ref), table: torch.zeros_like(model.get_input_embeddings().weight)}, ref)
    if marked:
        (tmp_path / MARKER).write_text("1\n")
    found = checkpoint_state_by_name(model, str(tmp_path), collective = False)[0]
    assert any(".default." in name for name in found)
    assert (table in found) is not marked
    assert any(".ref." in name for name in found) is not marked


def _stand_in():
    from types import SimpleNamespace

    from unsloth.models import rl

    class Base:
        def _save(self, output_dir = None):
            self.calls.append("save")

        def _load_from_checkpoint(
            self,
            resume_from_checkpoint,
            model = None,
        ):
            self.calls.append("load")

    class Trainer(Base):
        def __init__(self):
            self.calls = []
            self._unsloth_base_reference = False
            self.args = SimpleNamespace(output_dir = "")
            self.model = SimpleNamespace(peft_config = {"default": 1, "ref": 1})
            self.model.delete_adapter = self.model.peft_config.pop

    rl._patch_base_reference_resume(Trainer)
    return Base, Trainer()


def test_trainer_hooks_installed_later_still_run(tmp_path, monkeypatch):
    base, trainer = _stand_in()
    monkeypatch.setattr(base, "_save", lambda self, output_dir = None: self.calls.append("late save"))
    monkeypatch.setattr(
        base,
        "_load_from_checkpoint",
        lambda self, resume_from_checkpoint, model = None: self.calls.append("late load"),
    )
    trainer._save(str(tmp_path))
    trainer._load_from_checkpoint(str(tmp_path))
    assert trainer.calls == ["late save", "late load"]


@pytest.mark.parametrize("sharded", [False, True])
def test_a_sharded_model_keeps_its_adapters(sharded, tmp_path):
    from unsloth.models.fsdp2_native import _NATIVE_FLAG

    _, trainer = _stand_in()
    (tmp_path / MARKER).write_text("1\n", encoding = "utf-8")
    setattr(trainer.model, _NATIVE_FLAG, sharded)
    trainer._load_from_checkpoint(str(tmp_path))
    assert ("ref" in trainer.model.peft_config) is sharded
    assert trainer._unsloth_base_reference is True


@pytest.mark.parametrize("case", ["own copy", "no copy", "another folder"])
def test_a_sharded_save_removes_only_the_copy_it_wrote(case, tmp_path):
    from unsloth.models.fsdp2_native import _NATIVE_FLAG

    _, trainer = _stand_in()
    setattr(trainer.model, _NATIVE_FLAG, True)
    trainer._unsloth_base_reference = True
    trainer.args.output_dir = str(tmp_path / "run")
    if case == "no copy":
        del trainer.model.peft_config["ref"]
    folder = tmp_path / ("elsewhere" if case == "another folder" else "run") / "checkpoint-2"
    (folder / "ref").mkdir(parents = True)
    trainer._save(str(folder))
    assert (folder / MARKER).is_file()
    assert (folder / "ref").is_dir() == (case != "own copy")


def test_only_the_saving_rank_writes_the_marker(tmp_path):
    _, trainer = _stand_in()
    trainer._unsloth_base_reference = True
    trainer.args.should_save = False
    trainer._save(str(tmp_path / "checkpoint-2"))
    trainer.args.should_save = True
    (tmp_path / "checkpoint-2").mkdir()
    trainer._save(str(tmp_path / "checkpoint-2"))
    assert (tmp_path / "checkpoint-2" / MARKER).is_file()


@pytest.mark.parametrize(
    "base, marked, saved, refused",
    [
        (True, True, False, False),
        (True, True, True, False),
        (True, False, False, False),
        (True, False, True, True),
        (False, False, True, False),
        (False, True, False, True),
        (None, True, True, False),
    ],
)
def test_a_wrapped_model_refuses_another_reference(base, marked, saved, refused, tmp_path):
    _, trainer = _stand_in()
    trainer._unsloth_base_reference = base
    if marked:
        (tmp_path / MARKER).write_text("1\n", encoding = "utf-8")
    if saved:
        (tmp_path / "ref").mkdir()
        (tmp_path / "ref" / "adapter_config.json").write_text("{}", encoding = "utf-8")
    if refused:
        with pytest.raises(ValueError, match = "was trained against"):
            trainer._load_from_checkpoint(str(tmp_path), model = trainer.model)
    else:
        trainer._load_from_checkpoint(str(tmp_path), model = trainer.model)
