# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import functools
import types

import pytest
import torch

from unsloth.models import pp_env


class _Args:
    device = torch.device("cpu")
    gradient_accumulation_steps = 4
    loss_type = "nll"


class _Accelerator:
    scaler = None

    def unwrap_model(self, model):
        return model


def _trl_1_15_compute_loss(self, *a, **k):
    # TRL >= 1.15 reads these to add coef x aux / accumulation steps itself.
    raise AssertionError((self.router_aux_loss_coef, self.current_gradient_accumulation_steps))


def _trl_1_14_compute_loss(self, *a, **k):
    # TRL 1.14 sets router_aux_loss_coef but leaves the term to the model forward.
    raise AssertionError(self.aux_loss_enabled)


def _trainer(
    stage,
    zoo_wrapped = True,
    aux_loss_enabled = True,
    coef = 0.5,
    current_steps = 4,
    trl = _trl_1_15_compute_loss,
):
    @functools.wraps(trl)
    def compute_loss(self, *a, **k):
        raise AssertionError("the pipeline step never calls compute_loss")

    if zoo_wrapped:
        compute_loss._unsloth_cpu = True  # unsloth_zoo.cpu.trainer._patch_sft_compute_loss
    cls = type(
        "CpuSFTTrainer", (), {"compute_loss": compute_loss, "_prepare_inputs": lambda self, x: x}
    )
    trainer = cls()
    trainer.args = _Args()
    trainer.accelerator = _Accelerator()
    trainer.optimizer = None
    trainer.aux_loss_enabled = aux_loss_enabled
    trainer.router_aux_loss_coef = coef
    trainer.current_gradient_accumulation_steps = current_steps
    trainer.__dict__["_unsloth_pipeline_parallel"] = stage
    return trainer


class _Stage:
    def __init__(self, moe = True):
        self.ctx = types.SimpleNamespace(moe = object() if moe else None, trainer_aux = None)
        self.seen = []

    def step(self, input_ids, labels, **kwargs):
        self.seen.append(self.ctx.trainer_aux)
        return torch.tensor(1.0)

    def eval_loss(self, input_ids, labels, **kwargs):
        self.seen.append(self.ctx.trainer_aux)
        return torch.tensor(1.0)


@pytest.fixture
def plain_helpers(monkeypatch):
    monkeypatch.setattr(pp_env, "_note_trained", lambda stage: None)
    monkeypatch.setattr(
        pp_env, "_batch", lambda stage, inputs: (inputs["input_ids"], inputs["labels"], {})
    )
    monkeypatch.setattr(pp_env, "_global_items", lambda trainer, stage, n: n)
    monkeypatch.setattr(pp_env, "_first_stage_batch", lambda stage, i, l, e, n: (i, l, e, n))
    monkeypatch.setattr(pp_env, "resolve_microbatches", lambda stage, rows, train = True: (1, 0))
    monkeypatch.setattr(pp_env, "_refuse_split_router_aux", lambda stage, m: None)
    monkeypatch.setattr(pp_env, "_pad_rows", lambda i, l, e, pad: (i, l, e))
    monkeypatch.setattr(pp_env, "_eval_items", lambda trainer, inputs, labels: 6)


def _batch():
    return {
        "input_ids": torch.ones(2, 4, dtype = torch.long),
        "labels": torch.ones(2, 4, dtype = torch.long),
    }


def test_stage_takes_trl_coefficient_over_accumulation_steps(plain_helpers):
    stage = _Stage()
    model = torch.nn.Linear(2, 2)
    pp_env._pp_training_step(_trainer(stage), model, _batch(), num_items_in_batch = 6)
    assert stage.seen == [(0.5, 4.0)]
    assert stage.ctx.trainer_aux is None


def test_the_last_accumulation_window_divides_by_its_own_length(plain_helpers):
    stage = _Stage()
    trainer = _trainer(stage, current_steps = 3)
    pp_env._pp_training_step(trainer, torch.nn.Linear(2, 2), _batch(), num_items_in_batch = 6)
    assert stage.seen == [(0.5, 3.0)]


def test_without_a_window_token_count_the_term_is_added_once(plain_helpers):
    stage = _Stage()
    pp_env._pp_training_step(
        _trainer(stage), torch.nn.Linear(2, 2), _batch(), num_items_in_batch = None
    )
    assert stage.seen == [(0.5, 1.0)]


def test_cleared_when_the_stage_raises(plain_helpers):
    stage = _Stage()

    def boom(*a, **k):
        raise RuntimeError("stage failed")

    stage.step = boom
    with pytest.raises(RuntimeError, match = "stage failed"):
        pp_env._pp_training_step(
            _trainer(stage), torch.nn.Linear(2, 2), _batch(), num_items_in_batch = 6
        )
    assert stage.ctx.trainer_aux is None


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(zoo_wrapped = False),
        dict(aux_loss_enabled = False),
        dict(coef = None),
        dict(trl = _trl_1_14_compute_loss),
    ],
    ids = ["gpu_trainer", "aux_off", "no_coef", "trl_1_14"],
)
def test_the_model_forward_keeps_the_term_elsewhere(plain_helpers, kwargs):
    stage = _Stage()
    pp_env._pp_training_step(
        _trainer(stage, **kwargs), torch.nn.Linear(2, 2), _batch(), num_items_in_batch = 6
    )
    assert stage.seen == [None]


def test_dense_models_carry_nothing(plain_helpers):
    stage = _Stage(moe = False)
    pp_env._pp_training_step(_trainer(stage), torch.nn.Linear(2, 2), _batch(), num_items_in_batch = 6)
    assert stage.seen == [None]


def test_chunked_ce_step_leaves_the_term_to_the_forward(plain_helpers):
    stage = _Stage()
    inner = torch.nn.Linear(2, 2)
    inner._unsloth_cpu_chunked_ce = True
    pp_env._pp_training_step(_trainer(stage), inner, _batch(), num_items_in_batch = 6)
    assert stage.seen == [None]


def test_eval_adds_the_trl_term_once(plain_helpers):
    # TRL prediction passes no num_items_in_batch; zoo falls through to TRL under no_grad.
    stage = _Stage()
    inner = torch.nn.Linear(2, 2)
    inner._unsloth_cpu_chunked_ce = True
    pp_env._pp_prediction_step(_trainer(stage), inner, _batch(), prediction_loss_only = True)
    assert stage.seen == [(0.5, 1.0)]
    assert stage.ctx.trainer_aux is None


class _WrapperStage(_Stage):
    def __init__(self, coef):
        super().__init__()
        self.ctx.moe = types.SimpleNamespace(
            config = types.SimpleNamespace(router_aux_loss_coef = coef)
        )

    def _record(self):
        self.seen.append(self.ctx.moe.config.router_aux_loss_coef)
        return torch.tensor(1.0)

    def step(self, input_ids, labels, **kwargs):
        return self._record()

    def eval_loss(self, input_ids, labels, **kwargs):
        return self._record()


@pytest.mark.parametrize("zoo_wrapped", [False, True], ids = ["gpu_trainer", "cpu_trainer"])
def test_wrapper_stage_reads_the_trainer_coefficient_not_the_checkpoint_one(
    plain_helpers, zoo_wrapped
):
    # TRL >= 1.18 keeps the checkpoint's coefficient in config; the step must use the trainer's.
    stage = _WrapperStage(coef = 0.001)
    trainer = _trainer(stage, zoo_wrapped = zoo_wrapped, coef = 0.5)
    pp_env._pp_training_step(trainer, torch.nn.Linear(2, 2), _batch(), num_items_in_batch = 6)
    pp_env._pp_prediction_step(trainer, torch.nn.Linear(2, 2), _batch(), prediction_loss_only = True)
    assert stage.seen == [0.5, 0.5]
    assert stage.ctx.moe.config.router_aux_loss_coef == 0.001


def test_wrapper_coefficient_restored_when_the_stage_raises(plain_helpers):
    stage = _WrapperStage(coef = 0.001)

    def boom(*a, **k):
        raise RuntimeError("stage failed")

    stage.step = boom
    with pytest.raises(RuntimeError, match = "stage failed"):
        pp_env._pp_training_step(
            _trainer(stage, coef = 0.5), torch.nn.Linear(2, 2), _batch(), num_items_in_batch = 6
        )
    assert stage.ctx.moe.config.router_aux_loss_coef == 0.001


@pytest.mark.parametrize("fails", [False, True], ids = ["runs", "raises"])
@pytest.mark.parametrize("call", ["step", "eval_loss"])
def test_the_models_own_copy_of_the_coefficient_is_put_back(plain_helpers, call, fails):
    # Qwen3 MoE's CausalLM reads its own attribute, not the config.
    stage = _WrapperStage(coef = 0.001)
    owner = stage.ctx.moe.owner = types.SimpleNamespace(router_aux_loss_coef = 0.002)

    def run(*a, **k):
        stage.seen.append((owner.router_aux_loss_coef, stage.ctx.moe.config.router_aux_loss_coef))
        if fails:
            raise RuntimeError("stage failed")
        return torch.tensor(1.0)

    setattr(stage, call, run)
    trainer, model = _trainer(stage, zoo_wrapped = False), torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match = "stage failed") if fails else contextlib.nullcontext():
        if call == "step":
            pp_env._pp_training_step(trainer, model, _batch(), num_items_in_batch = 6)
        else:
            pp_env._pp_prediction_step(trainer, model, _batch(), prediction_loss_only = True)
    assert stage.seen == [(0.5, 0.5)]
    assert (owner.router_aux_loss_coef, stage.ctx.moe.config.router_aux_loss_coef) == (0.002, 0.001)


def test_trl_without_a_coefficient_leaves_the_config_alone(plain_helpers):
    stage = _WrapperStage(coef = 0.001)
    pp_env._pp_training_step(
        _trainer(stage, coef = None), torch.nn.Linear(2, 2), _batch(), num_items_in_batch = 6
    )
    assert stage.seen == [0.001]


def test_the_refusal_of_reentrant_checkpointing_names_the_setting_that_helps():
    from torch.utils.checkpoint import checkpoint

    from unsloth.models.pp_native import _refuse_aux_with_reentrant_checkpointing

    layer = torch.nn.Linear(2, 2)
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant = True)
    config = types.SimpleNamespace(output_router_logits = True)
    # TRL < 1 sets reentrant checkpointing itself, so use_reentrant = False in the trainer's config does not help.
    with pytest.raises(ValueError, match = "use_gradient_checkpointing = False"):
        _refuse_aux_with_reentrant_checkpointing(layer, config)
    layer.gradient_checkpointing = False
    _refuse_aux_with_reentrant_checkpointing(layer, config)


def test_reentrant_checkpointing_asked_for_is_refused_before_training():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3MoeConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 16,
        moe_intermediate_size = 8,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = 2,
        num_experts_per_tok = 1,
        output_router_logits = True,
        router_aux_loss_coef = 0.5,
    )
    model = transformers.Qwen3MoeForCausalLM(config)

    def check(**args):
        args = {
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": True},
            **args,
        }
        pp_env._refuse_reentrant_router_aux_at_init(
            transformers.Trainer, types.SimpleNamespace(**args), model
        )

    with pytest.raises(ValueError, match = "Leave use_reentrant = True out"):
        check()
    check(gradient_checkpointing = False)
    check(gradient_checkpointing_kwargs = None)
    check(gradient_checkpointing_kwargs = {"use_reentrant": False})
    check(_unsloth_pinned_reentrant = True)
    config.output_router_logits = False
    check()
