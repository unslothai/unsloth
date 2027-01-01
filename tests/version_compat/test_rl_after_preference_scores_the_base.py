# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dpo_resume_keeps_base_reference import (  # noqa: E402, F401
    _cpu_only_torch,
    _default_reference,
    _largest_change,
    _require_stack,
    _run,
    _uses_ref_copy,
)
from test_trl_fake_train_cpu import _load_plain  # noqa: E402
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()


def _run_rl(algo, model, output_dir):
    import peft
    import torch
    import trl
    from datasets import Dataset

    _, tok = _load_plain()
    args = getattr(trl, algo + "Config")(
        output_dir = str(output_dir),
        per_device_train_batch_size = 2,
        num_generations = 2,
        max_completion_length = 8,
        max_steps = 2,
        learning_rate = 1e-2,
        beta = 0.1,
        report_to = "none",
        save_steps = 2,
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        gradient_checkpointing = False,
        seed = 3407,
    )
    torch.manual_seed(3407)
    trainer = getattr(trl, algo + "Trainer")(
        model = model,
        processing_class = tok,
        args = args,
        train_dataset = Dataset.from_list([{"prompt": f"Hi {w}"} for w in ("sun", "tree") * 4]),
        reward_funcs = [lambda completions, **kwargs: [float(len(c) % 7) / 7 for c in completions]],
    )
    trainer.train()
    state = peft.get_peft_model_state_dict(trainer.accelerator.unwrap_model(trainer.model))
    return {k: v.detach().clone() for k, v in state.items()}


@pytest.mark.parametrize("preference", ["DPOTrainer", "KTOTrainer"])
@pytest.mark.parametrize("algo", ["GRPO", "RLOO"])
def test_rl_after_preference_training_equals_a_reloaded_model(algo, preference, tmp_path):
    import peft
    import trl

    if not _uses_ref_copy(preference):
        pytest.skip(f"this TRL's {preference} never copies the adapter")
    if "num_generations" not in inspect.signature(getattr(trl, algo + "Config")).parameters:
        pytest.skip("the RLOOTrainer of this TRL has no groups of answers")
    _run(preference, tmp_path / "first")
    trained, before = _run(
        preference, tmp_path / "second", adapter = str(tmp_path / "first" / "checkpoint-4")
    )
    model = trained.accelerator.unwrap_model(trained.model)
    assert "ref" in model.peft_config
    model.save_pretrained(str(tmp_path / "saved"), selected_adapters = ["default"])
    reloaded = peft.PeftModel.from_pretrained(
        _load_plain()[0], str(tmp_path / "saved"), is_trainable = True, torch_device = "cpu"
    )
    same_session = _run_rl(algo, model, tmp_path / "a")
    assert not (tmp_path / "a" / "checkpoint-2" / "ref").exists()
    fresh_session = _run_rl(algo, reloaded, tmp_path / "b")
    assert _largest_change(before, fresh_session) > 0.0
    assert _largest_change(same_session, fresh_session) == 0.0


def _build(
    algo,
    model,
    tok,
    output_dir,
    refused = False,
):
    import trl
    from datasets import Dataset

    config = dict(output_dir = str(output_dir), report_to = "none", use_cpu = True)
    config.update(fp16 = False, bf16 = False, per_device_train_batch_size = 2)
    more = {}
    if algo in ("GRPO", "RLOO"):
        config.update(num_generations = 2, beta = 0.1)
        if refused:
            config["reward_weights"] = [1.0, 1.0]
        rows = [{"prompt": "Hi sun"}] * 4
        more["reward_funcs"] = [lambda completions, **kwargs: [0.0] * len(completions)]
    elif algo == "DPO":
        rows = [dict(prompt = "Hi sun", chosen = " hello", rejected = " go")] * 4
    else:
        rows = [dict(prompt = "Hi sun", completion = " hello", label = i % 2 == 0) for i in range(4)]
    rows = Dataset.from_list(rows)
    return getattr(trl, algo + "Trainer")(
        model = model,
        processing_class = tok,
        args = getattr(trl, algo + "Config")(**config),
        train_dataset = rows.select([]) if refused and not more else rows,
        **more,
    )


def _state(model):
    return dict(
        adapters = list(model.peft_config),
        active = model.active_adapter,
        weights = {n: p.detach().clone() for n, p in model.named_parameters()},
        trained = {n for n, p in model.named_parameters() if p.requires_grad},
        training = {n for n, m in model.named_modules() if m.training},
        flags = [getattr(model, k, False) for k in ("_unsloth_trainer_ref", "_unsloth_copied_ref")],
    )


def _assert_same(before, after):
    import torch

    old, new = before.pop("weights"), after.pop("weights")
    assert before == after
    assert old.keys() == new.keys() and all(torch.equal(old[n], new[n]) for n in old)


def _refusal(stage, monkeypatch):
    def fail(error):
        def raises(*args, **kwargs):
            raise error

        return raises

    if stage == "before TRL":
        import unsloth.models._rl_scoring_length as module
        monkeypatch.setattr(module, "allow_rows_rounded_up", fail(RuntimeError(stage)))
    elif stage == "after TRL":
        import unsloth.utils.nvtx_ranges as module
        monkeypatch.setattr(module, "maybe_install_nvtx_ranges", fail(RuntimeError(stage)))
    elif stage == "stopped in the copy":
        from peft.tuners.tuners_utils import BaseTuner
        monkeypatch.setattr(BaseTuner, "inject_adapter", fail(KeyboardInterrupt(stage)))


@pytest.fixture(scope = "module")
def _checkpoint(tmp_path_factory):
    made = {}

    def checkpoint(name):
        if name not in made:
            folder = tmp_path_factory.mktemp(name)
            _run(name + "Trainer", folder)
            made[name] = str(folder / "checkpoint-4")
        return made[name]

    return checkpoint


_ALGOS = ("GRPO", "RLOO", "DPO", "KTO")


@pytest.mark.parametrize(
    "opened, algo, stage",
    [("DPO", a, s) for a in _ALGOS for s in ("before TRL", "in TRL", "after TRL")]
    + [("KTO", a, "in TRL") for a in _ALGOS]
    + [(o, "DPO", s) for o in ("nothing", "a user's ref") for s in ("in TRL", "after TRL")]
    + [(o, "DPO", "stopped in the copy") for o in ("DPO", "nothing", "a user's ref")],
)
def test_a_refused_trainer_leaves_the_model_as_it_was(
    opened, algo, stage, _checkpoint, tmp_path, monkeypatch
):
    import peft
    import trl

    opener = opened if opened in ("DPO", "KTO") else "DPO"
    for name in {opener} | ({algo} & {"DPO", "KTO"}):
        if not _uses_ref_copy(name + "Trainer"):
            pytest.skip(f"this TRL's {name}Trainer never copies the adapter")
    if algo == "RLOO" and "reward_weights" not in inspect.signature(trl.RLOOConfig).parameters:
        pytest.skip("the RLOOTrainer of this TRL takes no reward weights")
    checkpoint, trainer = _checkpoint(opener), None
    if opened in ("DPO", "KTO"):
        trainer, _ = _run(opened + "Trainer", tmp_path / "second", adapter = checkpoint)
        model, tok = trainer.accelerator.unwrap_model(trainer.model), trainer.processing_class
    else:
        base, tok = _load_plain()
        model = peft.PeftModel.from_pretrained(
            base, checkpoint, is_trainable = True, torch_device = "cpu"
        )
        if opened == "a user's ref":
            # The config object of "default", as TRL itself does it.
            model.add_adapter("ref", model.peft_config["default"])
    model.eval()
    before = _state(model)
    with monkeypatch.context() as patch:
        _refusal(stage, patch)
        with pytest.raises(BaseException, match = f"reward|no rows|empty|{stage}"):
            _build(algo, model, tok, tmp_path / "refused", refused = stage == "in TRL")
    _assert_same(before, _state(model))
    if trainer is not None and stage == "in TRL":
        trainer.train()


@pytest.mark.parametrize("algo", ["GRPO", "RLOO"])
def test_an_rl_trainer_is_built_without_the_copy(algo, _checkpoint, tmp_path, monkeypatch):
    import transformers
    import trl

    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    if "num_generations" not in inspect.signature(getattr(trl, algo + "Config")).parameters:
        pytest.skip("the RLOOTrainer of this TRL has no groups of answers")
    trainer, _ = _run("DPOTrainer", tmp_path / "second", adapter = _checkpoint("DPO"))
    model = trainer.accelerator.unwrap_model(trainer.model)
    assert "ref" in model.peft_config
    seen, init = [], transformers.Trainer.__init__

    def spy(
        self,
        model = None,
        *args,
        **kwargs,
    ):
        names = [n for n, _ in model.named_parameters()]
        seen.append((list(model.peft_config), [n for n in names if ".ref." in n]))
        init(self, model, *args, **kwargs)

    monkeypatch.setattr(transformers.Trainer, "__init__", spy)
    _build(algo, model, trainer.processing_class, tmp_path / "rl")
    assert seen and all(entry == (["default"], []) for entry in seen)


@pytest.mark.parametrize("had_copy", [True, False])
@pytest.mark.parametrize("more", [{}, {"use_dora": True}, {"modules_to_save": ["head"]}])
def test_every_part_of_the_copy_comes_back_beside_a_layer_named_ref(more, had_copy):
    import peft
    import torch
    from unsloth.models.rl_replacements import refused_trainer_leaves_model

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ref, self.other, self.head = (torch.nn.Linear(4, 4) for _ in range(3))

        def forward(self, x):
            return self.head(self.other(self.ref(x)))

    def outputs():
        found = []
        for name in list(model.peft_config):
            model.set_adapter(name)
            found.append(model(torch.ones(1, 4)).detach())
        model.set_adapter("default")
        return found

    def copy():
        model.add_adapter("ref", model.peft_config["default"])
        for name, param in model.named_parameters():
            if ".default." in name:
                model.get_parameter(name.replace(".default.", ".ref.")).data.copy_(param.data)
        model._unsloth_trainer_ref = True

    class Trainer:
        @refused_trainer_leaves_model(drop = True)
        def __init__(
            self,
            args = None,
            model = None,
        ):
            assert "ref" not in model.peft_config
            copy()
            model.set_adapter("ref")
            raise ValueError("refused")

    torch.manual_seed(0)
    config = peft.LoraConfig(r = 2, target_modules = ["ref", "other"], **more)
    model = peft.get_peft_model(Net(), config)
    for _ in range(1 + had_copy):
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(torch.randn_like(param))
        if had_copy and "ref" not in model.peft_config:
            copy()
    expected = outputs()
    before = _state(model)
    with pytest.raises(ValueError, match = "refused"):
        Trainer(model = model)
    _assert_same(before, _state(model))
    assert all(torch.equal(a, b) for a, b in zip(expected, outputs(), strict = True))


def _kept(model):
    from unsloth.models.rl_replacements import _unsloth_drop_trainer_reference
    _unsloth_drop_trainer_reference(model)
    return "ref" in model.peft_config


def test_only_the_copy_of_a_trainer_is_passed_over(tmp_path):
    import peft

    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "first")
    checkpoint = str(tmp_path / "first" / "checkpoint-4")
    trainer, _ = _run("DPOTrainer", tmp_path / "second", adapter = checkpoint)
    model = trainer.accelerator.unwrap_model(trainer.model)
    model.load_adapter(checkpoint, "ref")
    assert _kept(model)
    model.delete_adapter("ref")
    assert not _kept(model)
    # The config object of "default", as TRL itself does it.
    model.add_adapter("ref", model.peft_config["default"])
    assert _kept(model)
    model.delete_adapter("ref")
    model.add_adapter("ref", peft.LoraConfig(r = 2, target_modules = ["q_proj"]))
    assert _kept(model)

    second = str(tmp_path / "second" / "checkpoint-2")
    resumed, _ = _run("DPOTrainer", tmp_path / "third", adapter = second, resume = second)
    model = resumed.accelerator.unwrap_model(resumed.model)
    assert "ref" in model.peft_config and not _kept(model)


def test_dpo_after_grpo_after_dpo_copies_the_adapter_again(tmp_path):
    import torch
    import trl

    if not _uses_ref_copy("DPOTrainer"):
        pytest.skip("this TRL's DPOTrainer never copies the adapter")
    _run("DPOTrainer", tmp_path / "first")
    trainer, _ = _run(
        "DPOTrainer", tmp_path / "second", adapter = str(tmp_path / "first" / "checkpoint-4")
    )
    model = trainer.accelerator.unwrap_model(trainer.model)
    _run_rl("GRPO", model, tmp_path / "grpo")
    again = trl.DPOTrainer(
        model = model,
        processing_class = trainer.processing_class,
        args = trainer.args,
        train_dataset = trainer.train_dataset,
    )
    model = again.accelerator.unwrap_model(again.model)
    params = dict(model.named_parameters())
    pairs = [
        (p, params[n.replace(".default.", ".ref.")]) for n, p in params.items() if ".default." in n
    ]
    assert pairs and all(torch.equal(a, b) for a, b in pairs)
    assert not _kept(model)
