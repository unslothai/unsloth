# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dpo_resume_keeps_base_reference import (  # noqa: E402, F401
    _cpu_only_torch,
    _default_reference,
    _load_plain,
    _require_stack,
)
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()

_PACKING_CHECKS = {"packing_reference_forward", "first_packed_batch_diff"}


def _classes(name):
    import trl
    from packaging.version import Version

    if name == "GRPO" and Version(trl.__version__) < Version("0.20.0"):
        pytest.skip(f"unsloth refuses GRPO on trl {trl.__version__} (< 0.20.0)")
    try:
        return getattr(trl, name + "Trainer"), getattr(trl, name + "Config")
    except AttributeError:
        folder = {"OnlineDPO": "online_dpo"}.get(name, name.lower())
        module = pytest.importorskip(f"trl.experimental.{folder}")
        return getattr(module, name + "Trainer"), getattr(module, name + "Config")


def _watch(model, seen):
    import torch
    from peft.tuners.tuners_utils import BaseTunerLayer

    core = model.get_base_model()
    embed, ids = core.get_input_embeddings(), []
    tuner = next(m for m in core.modules() if isinstance(m, BaseTunerLayer))
    embed.register_forward_pre_hook(lambda module, args: ids.append(args[0]))

    def first_layer(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        if not core.training or _PACKING_CHECKS & _callers():
            return  # GRPO's packing self-checks compare two trained forwards
        noisy = not torch.equal(hidden.detach(), embed.weight.detach()[ids[-1]])
        adapters = "off" if tuner.disable_adapters else tuner.active_adapters[0]
        seen.add((adapters, torch.is_grad_enabled(), noisy))

    core.model.layers[0].register_forward_pre_hook(first_layer, with_kwargs = True)


def _callers():
    frame, names = sys._getframe(1), set()
    while frame is not None:
        names.add(frame.f_code.co_name)
        frame = frame.f_back
    return names


def _train(
    name,
    output_dir,
    adapter = None,
    **options,
):
    import inspect

    import peft
    import torch
    from datasets import Dataset

    trainer_cls, config_cls = _classes(name)
    fields = inspect.signature(config_cls).parameters
    missing = [k for k in options if k not in fields]
    if missing:
        pytest.skip(f"this TRL's {name}Config has no {missing}")
    model, tok = _load_plain()
    if adapter is None:
        model = peft.get_peft_model(
            model, peft.LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
        )
    else:
        model = peft.PeftModel.from_pretrained(
            model, adapter, is_trainable = True, torch_device = "cpu"
        )
    rows = [dict(prompt = f"Hi {w}", chosen = " sun", rejected = " road") for w in ("a", "b") * 4]
    extra = {}
    if name == "KTO":
        rows = [
            dict(prompt = r["prompt"], completion = r[side], label = side == "chosen")
            for r in rows
            for side in ("chosen", "rejected")
        ]
    elif name == "SDFT":
        rows = [
            dict(prompt = [dict(role = "user", content = r["prompt"])], privileged_context = "sun")
            for r in rows
        ]
    elif name != "DPO":
        rows = [dict(prompt = r["prompt"]) for r in rows]
        extra["reward_funcs"] = [lambda completions, **_: [len(c) % 7 / 7 for c in completions]]
    config = config_cls(
        output_dir = str(output_dir),
        per_device_train_batch_size = 2,
        max_steps = 2,
        save_steps = 2,
        learning_rate = 1e-2,
        neftune_noise_alpha = 5.0,
        report_to = "none",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        gradient_checkpointing = False,
        **options,
    )
    torch.manual_seed(3407)
    trainer = trainer_cls(
        model = model,
        processing_class = tok,
        args = config,
        train_dataset = Dataset.from_list(rows),
        **extra,
    )
    seen = set()
    _watch(trainer.accelerator.unwrap_model(trainer.model), seen)
    trainer.train()
    return trainer, seen


_ROLLOUT = dict(num_generations = 2, max_completion_length = 4, beta = 0.1)


@pytest.mark.parametrize(
    "name, options, scored",
    [
        ("DPO", dict(beta = 0.1), {"off"}),
        ("GRPO", dict(_ROLLOUT, num_iterations = 2), {"off", "default"}),
        ("RLOO", _ROLLOUT, {"off", "default"}),
        ("OnlineDPO", dict(max_new_tokens = 4, reward_weights = None), {"off"}),
        ("SDFT", dict(max_completion_length = 4, teacher_model_kind = "ema"), {"teacher"}),
    ],
)
def test_only_the_trained_forward_reads_noise(name, options, scored, tmp_path, monkeypatch):
    import unsloth.models._block_compile  # noqa: F401
    import unsloth.models._load_env as load_env

    # With these two GRPO makes both packing checks, whatever the files before this one left behind.
    monkeypatch.setattr(load_env, "load_disables_compile", lambda model: False)
    trainer, seen = _train(name, tmp_path, **options)
    assert seen == {("default", True, True)} | {(adapters, False, False) for adapters in scored}
    if name == "RLOO":
        # Clean old scores and a noisy trained forward are not interchangeable.
        assert getattr(trainer.state, "_unsloth_rloo_scored_at", None) is None


def test_kto_reference_reads_no_noise(tmp_path):
    _, seen = _train("KTO", tmp_path, beta = 0.1)
    # The policy's side of the KL estimate keeps the noise its rewards have.
    assert seen == {("default", True, True), ("default", False, True), ("off", False, False)}


def test_dpo_copied_reference_reads_no_noise(tmp_path):
    first, _ = _train("DPO", tmp_path / "a", beta = 0.1)
    second, seen = _train("DPO", tmp_path / "b", str(tmp_path / "a" / "checkpoint-2"), beta = 0.1)
    reference = "ref" if "ref" in second.model.peft_config else "off"
    assert seen == {("default", True, True), (reference, False, False)}


@pytest.mark.parametrize("adapter", [None, "ref"])
def test_scoring_leaves_the_training_flags_alone(adapter):
    import peft
    import trl.trainer.utils as trl_utils

    lora = peft.LoraConfig(r = 4, target_modules = ["q_proj", "embed_tokens"], lora_dropout = 0.1)
    model = peft.get_peft_model(_load_plain()[0], lora)
    model.add_adapter("ref", lora)
    model.train()
    embed = model.get_input_embeddings()
    embed.neftune_noise_alpha = 5.0
    flags = [m.training for m in model.modules()]
    if adapter is None:
        scoring = model.disable_adapter()
    elif hasattr(trl_utils, "use_adapter"):
        scoring = trl_utils.use_adapter(model, adapter)
    else:
        pytest.skip("this TRL has no use_adapter()")
    with scoring:
        assert not embed.training
    assert all(flags) and [m.training for m in model.modules()] == flags
