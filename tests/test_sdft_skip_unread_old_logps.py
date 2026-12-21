# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""SDFT runs a no-grad student forward to score each reused rollout (old log-probs) that TRL reads only for the
importance-sampling clip. With distillation_is_clip=None the generated trainer skips it; loss and weights stay
identical to TRL's, and the clipped objective still gets its old log-probs."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import textwrap

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth.models.rl_replacements as rl  # noqa: E402

try:
    sdft_module = importlib.import_module("trl.experimental.sdft.sdft_trainer")
except Exception:
    pytest.skip("this TRL has no SDFTTrainer", allow_module_level = True)

MODEL_ID = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
METHODS = ("_compute_rollout_logps", "_build_buffered_batch")


# Unsloth's generated trainers set ACCELERATE_MIXED_PRECISION (fp16 on a device without bf16);
# restore it so later Trainers in the same xdist worker do not inherit fp16.
@pytest.fixture(autouse = True)
def _restore_accelerate_mixed_precision():
    saved = os.environ.get("ACCELERATE_MIXED_PRECISION")
    yield
    if saved is None:
        os.environ.pop("ACCELERATE_MIXED_PRECISION", None)
    else:
        os.environ["ACCELERATE_MIXED_PRECISION"] = saved


def _stock_trl_module():
    """TRL's own SDFT module, loaded afresh: Unsloth's patch rebinds SDFTTrainer in the imported one."""
    spec = importlib.util.spec_from_file_location(
        "trl.experimental.sdft._unsloth_test_stock_sdft_trainer", sdft_module.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STOCK = _stock_trl_module()


def _trl_method_source():
    """Read TRL's file, not the class, which an earlier patch may have rebound."""
    text = open(sdft_module.__file__, encoding = "utf-8").read()
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "SDFTTrainer"
    )
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in METHODS:
            source = "\n".join(text.split("\n")[fn.lineno - 1 : fn.end_lineno]) + "\n"
            if "gradient_accumulation_steps % generate_every" in source:
                return fn.name, source
    pytest.skip("this TRL scores old log-probs elsewhere")


def _patched_trainer_class():
    name, source = _trl_method_source()
    edited = rl.sdft_trainer_skip_unread_old_logps(name, textwrap.dedent(source))
    namespace = {}
    exec(compile(edited, f"<unsloth {name}>", "exec"), dict(vars(STOCK)), namespace)
    # Named like the generated trainer, whose methods the guard trusts.
    return type("_UnslothSDFTTrainer", (STOCK.SDFTTrainer,), {name: namespace[name]}), edited


def test_rewrite_applies_to_installed_trl():
    name, source = _trl_method_source()
    edited = rl.sdft_trainer_skip_unread_old_logps(name, textwrap.dedent(source))
    assert edited != textwrap.dedent(source)
    assert "_unsloth_sdft_needs_old_logps(self)" in edited
    assert rl.sdft_trainer_skip_unread_old_logps(name, edited) == edited
    assert rl.sdft_trainer_skip_unread_old_logps("compute_loss", source) == source
    assert any(f is rl.sdft_trainer_skip_unread_old_logps for f in rl.RL_FUNCTIONS["sdft_trainer"])


def _train(
    trainer_cls,
    tmp_path,
    clip,
    callbacks = None,
    steps = 4,
):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM

    SDFTConfig = STOCK.SDFTConfig

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype = torch.float64)
    dataset = Dataset.from_dict(
        {
            "prompt": ["Solve 2+2.", "Name the capital of France.", "Say hi.", "Count to 3."],
            "privileged_context": ["Answer: 4.", "Answer: Paris.", "Answer: hi.", "Answer: 1 2 3."],
        }
    )
    args = SDFTConfig(
        output_dir = str(tmp_path),
        learning_rate = 0.05,
        per_device_train_batch_size = 2,
        num_generations = 1,
        max_completion_length = 6,
        max_steps = steps,
        gradient_accumulation_steps = 1,
        num_iterations = 2,
        distillation_is_clip = clip,
        report_to = "none",
        logging_steps = 1,
        seed = 0,
        use_cpu = True,
        save_strategy = "no",
        optim = "adamw_torch",
    )
    trainer = trainer_cls(model = model, args = args, train_dataset = dataset, callbacks = callbacks)
    calls = []
    trainer.model.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(torch.is_grad_enabled()), with_kwargs = True
    )
    trainer.train()
    losses = [
        (h["loss"], h["grad_norm"], h.get("self_distillation/distillation_loss"))
        for h in trainer.state.log_history
        if "loss" in h
    ]
    params = {k: v.detach().clone() for k, v in trainer.model.named_parameters()}
    no_grad = sum(1 for grad in calls if not grad)
    return losses, params, no_grad


def _same(a, b):
    assert a[0] == b[0]
    assert a[1].keys() == b[1].keys()
    for k in a[1]:
        torch.testing.assert_close(a[1][k], b[1][k], rtol = 0, atol = 0)


def test_unclipped_sdft_skips_old_logp_forward_with_identical_training(tmp_path):
    patched, _ = _patched_trainer_class()
    stock = _train(STOCK.SDFTTrainer, tmp_path / "stock", None)
    head = _train(patched, tmp_path / "head", None)
    # 4 steps, num_iterations=2 -> 2 generation batches -> 2 old-logp forwards dropped.
    assert stock[2] - head[2] == 2, (stock[2], head[2])
    _same(stock, head)


def test_clipped_sdft_keeps_old_logp_forward(tmp_path):
    patched, _ = _patched_trainer_class()
    stock = _train(STOCK.SDFTTrainer, tmp_path / "stock", 2.0)
    head = _train(patched, tmp_path / "head", 2.0)
    assert stock[2] == head[2]
    _same(stock, head)


def test_callback_reading_old_logps_keeps_forward(tmp_path):
    from transformers import TrainerCallback

    class Capture(TrainerCallback):
        seen = []

        def on_self_distillation_batch_prepared(
            self,
            old_per_token_logps = None,
            **kwargs,
        ):
            self.seen.append(old_per_token_logps is not None)

    patched, _ = _patched_trainer_class()
    capture = Capture()
    _train(patched, tmp_path / "head", None, callbacks = [capture], steps = 2)
    assert capture.seen and all(capture.seen)


def test_guard_trusts_only_trl_and_generated_owners():
    from types import SimpleNamespace

    patched, _ = _patched_trainer_class()

    def make(
        cls,
        clip = None,
        callbacks = (),
    ):
        t = object.__new__(cls)
        t.args = SimpleNamespace(distillation_is_clip = clip)
        t.callback_handler = SimpleNamespace(callbacks = list(callbacks))
        return t

    assert not rl._unsloth_sdft_needs_old_logps(make(patched))
    assert rl._unsloth_sdft_needs_old_logps(make(patched, clip = 2.0))
    assert rl._unsloth_sdft_needs_old_logps(
        make(patched, callbacks = [SimpleNamespace(on_self_distillation_batch_prepared = print)])
    )

    class UserTrainer(patched):
        def compute_loss(self, *args, **kwargs):
            return super().compute_loss(*args, **kwargs)

    assert rl._unsloth_sdft_needs_old_logps(make(UserTrainer))


def test_generated_trainer_skips_old_logp_forward(tmp_path):
    """The trainer Unsloth generates from TRL's source: one no-grad student forward fewer per generation batch."""
    import unsloth.models.rl as rl_patch

    modules = rl_patch._import_trl_experimental_trainers()
    if "sdft" in modules:
        rl_patch._patch_trl_experimental_trainer("sdft", modules["sdft"])
    cls = importlib.import_module("trl.experimental.sdft.sdft_trainer").SDFTTrainer
    if not any("Unsloth" in k.__name__ for k in cls.__mro__):
        pytest.skip("Unsloth did not generate an SDFT trainer for this TRL")
    stock = _train(STOCK.SDFTTrainer, tmp_path / "stock", None)
    head = _train(cls, tmp_path / "head", None)
    assert stock[2] - head[2] == 2, (stock[2], head[2])
    _same(stock, head)
    name, _ = _trl_method_source()
    assert "_unsloth_sdft_needs_old_logps" in getattr(cls, name).__code__.co_names
