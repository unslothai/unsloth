# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import trl
import unsloth  # noqa: F401

from unsloth.models import llama as llama_module

MAX_SEQ_LENGTH = 4
ROW_LENGTH = MAX_SEQ_LENGTH + 2


class _Captured(Exception):
    pass


class _Scored(BaseException):
    """BaseException so a broad except in a scoring method cannot swallow it."""


class _CaptureHidden(torch.nn.Module):
    def __init__(self, store):
        super().__init__()
        self.store = store

    def extend_rope_embedding(self, hidden_states, *args, **kwargs):
        self.store["hidden"] = hidden_states
        raise _Captured


def _model():
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
    )
    model = LlamaModel(config).train()
    model.embed_tokens.weight.requires_grad_(False)
    model.max_seq_length = MAX_SEQ_LENGTH
    model._has_no_labels = True
    return model


def _scored_length(model):
    store = {}
    model.rotary_emb = _CaptureHidden(store)
    with pytest.raises(_Captured):
        llama_module.LlamaModel_fast_forward(
            model,
            input_ids = torch.randint(1, 64, (2, ROW_LENGTH)),
            attention_mask = torch.ones(2, ROW_LENGTH, dtype = torch.long),
            use_cache = False,
        )
    return store["hidden"].shape[1]


def _trainer_class(name, module):
    for path in ("trl", f"trl.experimental.{module}", f"trl.trainer.{module}_trainer"):
        try:
            found = getattr(importlib.import_module(path), name, None)
        except (ImportError, RuntimeError):
            continue
        if found is not None:
            return found
    pytest.skip(f"{name} is not in TRL {trl.__version__}")


@pytest.mark.parametrize(
    "trainer_name, module, method_name",
    [
        ("GRPOTrainer", "grpo", "compute_loss"),
        ("GRPOTrainer", "grpo", "_get_per_token_logps_and_entropies"),
        ("RLOOTrainer", "rloo", "_get_per_token_logps_and_entropies"),
        ("OnlineDPOTrainer", "online_dpo", "_forward"),
        ("XPOTrainer", "xpo", "_compute_logprobs"),
        ("NashMDTrainer", "nash_md", "_compute_logprobs"),
        ("XPOTrainer", "xpo", "_generate_completions"),
        ("NashMDTrainer", "nash_md", "_generate_completions"),
        ("KTOTrainer", "kto", "get_batch_loss_metrics"),
        ("KTOTrainer", "kto", "compute_reference_log_probs"),
        ("BCOTrainer", "bco", "get_batch_loss_metrics"),
        ("BCOTrainer", "bco", "compute_reference_log_probs"),
        ("RewardTrainer", "reward", "compute_loss"),
        ("PRMTrainer", "prm", "compute_loss"),
        ("PPOTrainer", "ppo", "train"),
        ("GKDTrainer", "gkd", "compute_loss"),
        ("GOLDTrainer", "gold", "compute_loss"),
        ("DistillationTrainer", "distillation", "compute_loss"),
        ("ServerDistillationTrainer", "server_distillation", "compute_loss"),
        ("SDFTTrainer", "sdft", "compute_loss"),
        ("SDPOTrainer", "sdpo", "compute_loss"),
        ("IWOPDTrainer", "iw_opd", "compute_loss"),
        ("AsyncGRPOTrainer", "async_grpo", "training_step"),
        ("AsyncDistillationTrainer", "async_distillation", "training_step"),
    ],
)
def test_scoring_forward_keeps_rows_longer_than_max_seq_length(trainer_name, module, method_name):
    from unsloth.models._rl_scoring_length import wrap_unpatched_trl_scoring

    model = _model()
    seen = []

    def score_and_stop(*args, **kwargs):
        seen.append(_scored_length(model))
        raise _Scored

    trainer_class = _trainer_class(trainer_name, module)
    if not hasattr(trainer_class, method_name):
        pytest.skip(f"{trainer_name}.{method_name} is not in TRL {trl.__version__}")
    wrap_unpatched_trl_scoring(trainer_class)

    class _Probe(trainer_class):
        __getattr__ = score_and_stop

    class _Inputs(dict):
        __getitem__ = items = score_and_stop

    model.forward = score_and_stop

    trainer = _Probe.__new__(_Probe)
    trainer.model = model
    trainer.ref_model = None
    ids = torch.ones(2, 1, dtype = torch.long)
    arguments = {
        "_forward": (model, ids, ids, ids, ids),
        "_get_per_token_logps_and_entropies": (model, None, None, 1),
        "_compute_logprobs": (model, _Inputs(), _Inputs(), 1)[: 4 if module == "xpo" else 3],
        "compute_reference_log_probs": (_Inputs(),),
        "train": (),
        "training_step": (model, _Inputs(), None),
    }.get(method_name, (model, _Inputs()))

    with pytest.raises(_Scored):
        getattr(trainer, method_name)(*arguments)

    assert seen == [ROW_LENGTH]
    assert _scored_length(model) == MAX_SEQ_LENGTH


@pytest.mark.parametrize(
    "trainer_name, module, method_name",
    [
        ("GRPOTrainer", "grpo", "_calculate_rewards"),
        ("RLOOTrainer", "rloo", "_calculate_rewards"),
        ("SDPOTrainer", "sdpo", "_calculate_rewards"),
        ("OnlineDPOTrainer", "online_dpo", "_calculate_rewards_from_functions"),
        ("OnlineDPOTrainer", "online_dpo", "training_step"),
        ("XPOTrainer", "xpo", "_compute_rewards"),
        ("NashMDTrainer", "nash_md", "_compute_rewards"),
    ],
)
def test_a_reward_model_reads_whole_rows(trainer_name, module, method_name):
    from unsloth.models._rl_scoring_length import wrap_unpatched_trl_scoring

    trainer_class = _trainer_class(trainer_name, module)
    if not hasattr(trainer_class, method_name):
        pytest.skip(f"{trainer_name}.{method_name} is not in TRL {trl.__version__}")
    wrap_unpatched_trl_scoring(trainer_class)
    reward_model, seen = _model(), []

    def score_and_stop(*args, **kwargs):
        seen.append(_scored_length(reward_model))
        raise _Scored

    class _Probe(trainer_class):
        __getattr__ = score_and_stop

    trainer = _Probe.__new__(_Probe)
    single = module in ("xpo", "nash_md")
    vars(trainer)["reward_funcs"] = reward_model if single else [len, reward_model]
    arguments = {
        "_calculate_rewards": ([{}], ["a"], ["b"], [[1]]),
        "_calculate_rewards_from_functions": (["a"], ["b"], [[1]]),
        "training_step": (torch.nn.Module(), {"prompt": ["a"]}),
        "_compute_rewards": ({"input_ids": None}, {"input_ids": None}, 1),
    }[method_name]
    with pytest.raises(_Scored):
        getattr(trainer, method_name)(*arguments)

    assert seen == [ROW_LENGTH]
    assert _scored_length(reward_model) == MAX_SEQ_LENGTH


def test_generate_reads_a_prompt_longer_than_max_seq_length_whole():
    from transformers import LlamaConfig, LlamaForCausalLM

    decoder = _model()
    model = LlamaForCausalLM(LlamaConfig(**decoder.config.to_dict()))
    model.model, model.max_seq_length = decoder, MAX_SEQ_LENGTH
    seen = []

    def generate(*args, **kwargs):
        seen.append(_scored_length(decoder))
        return torch.zeros(2, 1)

    model._old_generate = generate
    llama_module.unsloth_fast_generate(
        model, input_ids = torch.ones(2, ROW_LENGTH, dtype = torch.long), max_new_tokens = 1
    )
    assert seen == [ROW_LENGTH]
    assert _scored_length(decoder) == MAX_SEQ_LENGTH


def _pipeline_driver(monkeypatch, model, **methods):
    """A one-stage PipelineDriver from its own __init__, so that a field added there is here too."""
    from unsloth.models import pp_driver

    alone = SimpleNamespace(
        get_world_size = lambda: 1,
        get_rank = lambda *group: 0,
        all_gather_object = lambda box, mine: box.__setitem__(0, mine),
        new_group = lambda *ranks, **options: None,
    )
    monkeypatch.setattr(pp_driver, "_dist", lambda: alone)
    stage = MagicMock(shared_experts = False, cp = None, tp_mesh = None, _global_ranks = [0])
    stage.model, stage.device, stage.activation_dtype = model, torch.device("cpu"), torch.float32
    stage.ctx = SimpleNamespace(ple = None, moe = None, stage_forward = None)
    stage.parts = SimpleNamespace(decoder = model, inner = model)
    return type("_Driver", (pp_driver.PipelineDriver,), methods)(stage, MagicMock())


def test_generate_over_pipeline_stages_reads_the_whole_prompt(monkeypatch):
    from transformers import GenerationMixin

    model, seen = _model(), []
    driver = _pipeline_driver(
        monkeypatch, model, fast_decoder = False, _tell_generation = lambda self, *args: None
    )
    monkeypatch.setattr(
        GenerationMixin, "generate", lambda self, **kwargs: seen.append(_scored_length(self))
    )
    driver.generate(input_ids = torch.ones(2, ROW_LENGTH, dtype = torch.long))
    assert seen == [ROW_LENGTH]
    assert _scored_length(model) == MAX_SEQ_LENGTH


@pytest.mark.parametrize(
    "lengths, longest",
    [(None, 9), ((3, 4), 4), ((3, 6), 6)],
)
def test_notice_looks_at_rows_not_at_the_packed_batch(lengths, longest):
    from unsloth.utils.packing import longest_known_row
    kwargs = {} if lengths is None else {"packed_seq_lengths": torch.tensor(lengths)}
    assert longest_known_row(kwargs, 9) == longest


def test_on_policy_distillation_scores_whole_rows(monkeypatch):
    from unsloth.models import _on_policy_distillation as opd

    student, teacher = _model(), _model()
    seen = []

    def score(trainer, output):
        seen.extend((_scored_length(student), _scored_length(teacher)))
        return output

    monkeypatch.setattr(opd, "grpo_add_distillation_advantages", score)

    class _Trainer:
        def _generate_and_score_completions(self):
            return {}

    opd.wrap_grpo_on_policy_distillation(_Trainer)
    trainer = _Trainer()
    trainer.model, trainer._unsloth_distillation_teacher = student, teacher
    trainer._unsloth_distillation_coef = 1.0
    trainer._generate_and_score_completions()

    assert seen == [ROW_LENGTH, ROW_LENGTH]
    assert _scored_length(teacher) == MAX_SEQ_LENGTH


def test_overlapping_scopes_do_not_leave_the_flag_on_or_drop_it_early():
    from unsloth.utils.packing import allow_overlength

    model = _model()
    first_open, second_open = threading.Event(), threading.Event()

    def first():
        with allow_overlength(model):
            first_open.set()
            second_open.wait(30)

    thread = threading.Thread(target = first)
    thread.start()
    first_open.wait(30)
    with allow_overlength(model):
        second_open.set()
        thread.join()
        assert _scored_length(model) == ROW_LENGTH
    assert _scored_length(model) == MAX_SEQ_LENGTH

    with pytest.raises(ZeroDivisionError), allow_overlength(model):
        1 / 0
    assert _scored_length(model) == MAX_SEQ_LENGTH


def test_pipeline_stages_hear_that_the_scope_has_ended(monkeypatch):
    from unsloth.utils.packing import allow_overlength

    model, sent = _model(), []

    def tell(self, message):
        sent.append(message["attrs"]["_unsloth_allow_packed_overlength"])
        raise _Captured

    one = lambda self, *args: 1
    driver = _pipeline_driver(
        monkeypatch,
        model,
        _tell = tell,
        _taken = lambda self, records: [],
        _parts = one,
        _adapters = one,
        _autocast = one,
    )

    def forward():
        with pytest.raises(_Captured):
            driver.run_decoder(input_ids = torch.ones(2, 3, dtype = torch.long), use_cache = False)

    with allow_overlength(model):
        forward()
    forward()
    assert sent == [True, False]


class _CaptureLayer(torch.nn.Module):
    def __init__(self, seen, n_layers):
        super().__init__()
        self.seen = seen
        self.n_layers = n_layers
        self.self_attn = SimpleNamespace(rotary_emb = None)

    def forward(
        self,
        hidden_states,
        causal_mask = None,
        **kwargs,
    ):
        self.seen.append(causal_mask)
        if len(self.seen) == self.n_layers:
            raise _Captured
        return (hidden_states,)


def _applied_mask(mask, length):
    if mask.dim() == 2:
        return mask[:length, :length]
    return mask[..., :length, :length]


def test_gemma2_masks_cover_rows_longer_than_max_seq_length():
    from transformers import Gemma2Config, Gemma2Model
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter

    from unsloth.utils.packing import allow_overlength

    window = 3
    config = Gemma2Config(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
        sliding_window = window,
    )
    model = Gemma2Model(config).train()
    del model.rotary_emb
    seen = []
    model.layers = torch.nn.ModuleList([_CaptureLayer(seen, 2), _CaptureLayer(seen, 2)])
    model.max_seq_length = MAX_SEQ_LENGTH
    attention_mask = torch.ones(2, ROW_LENGTH, dtype = torch.long)
    with allow_overlength(model), pytest.raises(_Captured):
        llama_module.LlamaModel_fast_forward(
            model,
            input_ids = torch.randint(1, 64, (2, ROW_LENGTH)),
            attention_mask = attention_mask,
            use_cache = False,
        )

    references = [
        llama_module.Gemma2AttentionMaskConverter(is_causal = True, sliding_window = window),
        AttentionMaskConverter(is_causal = True),
    ]
    for mask, converter in zip(seen, references):
        expected = converter.to_4d(attention_mask, ROW_LENGTH, torch.float32, ROW_LENGTH)
        applied = _applied_mask(mask, ROW_LENGTH)
        assert applied.shape[-2:] == (ROW_LENGTH, ROW_LENGTH)
        assert torch.equal(applied.expand_as(expected), expected)
