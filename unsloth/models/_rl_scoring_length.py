# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
from numbers import Integral

from ._method_to_wrap import method_to_wrap

__all__ = [
    "allow_rows_rounded_up",
    "wrap_rl_scoring_overlength",
    "wrap_unpatched_trl_scoring",
]

_GRPO_SCORING_METHODS = (
    "compute_loss",
    "_get_per_token_logps",
    "_get_per_token_logps_and_entropies",
)
_REWARDS = ("_calculate_rewards",)
_RL_SCORING_METHODS = {
    "grpo_trainer": _GRPO_SCORING_METHODS + _REWARDS,
    "rloo_trainer": _GRPO_SCORING_METHODS + _REWARDS,
    # Not compute_loss: AsyncGRPO's loss options recompile its source with its globals.
    "async_grpo_trainer": ("training_step",),
    "online_dpo_trainer": ("_forward", "_calculate_rewards_from_functions", "training_step"),
    # The reference model may generate without a cache, so its rows grow past the limit too.
    "xpo_trainer": ("_generate_completions", "_compute_logprobs", "_compute_rewards"),
    "nash_md_trainer": ("_generate_completions", "_compute_logprobs", "_compute_rewards"),
    "kto_trainer": ("get_batch_loss_metrics", "compute_reference_log_probs"),
    "bco_trainer": ("get_batch_loss_metrics", "compute_reference_log_probs"),
    "reward_trainer": ("compute_loss",),
    "prm_trainer": ("compute_loss",),
    "ppo_trainer": ("train",),
    "gkd_trainer": ("compute_loss",),
    "gold_trainer": ("compute_loss",),
    "distillation_trainer": ("compute_loss",),
    "server_distillation_trainer": ("compute_loss",),
    "async_distillation_trainer": ("training_step",),
    "sdft_trainer": _GRPO_SCORING_METHODS,
    "sdpo_trainer": _GRPO_SCORING_METHODS + _REWARDS,
    "iw_opd_trainer": ("compute_loss",),
}


def allow_rows_rounded_up(args, data_collator, *models):
    """Collators round the width up after they truncate, so a limit of 1000 gets rows of 1024.

    TRL >= 1.20 does so by default on H100 / B200 cards ("auto": 128). Cut hidden states would not fit the labels.
    Longer rows are still cut, so nothing else changes for the model after this trainer.
    """
    from ..utils.packing import _fast_backbones

    multiples = [getattr(x, "pad_to_multiple_of", None) for x in (args, data_collator)]
    multiples = [128 if isinstance(x, str) and x == "auto" else x for x in multiples]
    multiples = [int(x) for x in multiples if isinstance(x, Integral) and x > 1]
    for model in _fast_backbones(models):
        limit = model.max_seq_length
        if limit and any(limit % x for x in multiples):
            widths = [-(-limit // x) * x for x in multiples]
            model._unsloth_rows_rounded_to = max(
                *widths, getattr(model, "_unsloth_rows_rounded_to", 0)
            )


def wrap_rl_scoring_overlength(trainer_cls, trainer_file):
    from ..utils.packing import allow_overlength
    for name in _RL_SCORING_METHODS.get(trainer_file, ()):
        original = method_to_wrap(trainer_cls, name)
        if original is None or getattr(original, "_unsloth_rl_scoring_overlength", False):
            continue

        def scoring(original):
            @functools.wraps(original)
            def wrapped(self, *args, **kwargs):
                own = vars(self)
                teachers = own.get("teacher_models")
                rewards = own.get("reward_funcs")
                models = (
                    kwargs.get("model", args[0] if args else None),
                    *(own.get(x) for x in ("model", "ref_model", "teacher_model", "reward_model")),
                    *(teachers.values() if isinstance(teachers, dict) else ()),
                    *(rewards if isinstance(rewards, (list, tuple)) else (rewards,)),
                )
                with allow_overlength(*models):
                    return original(self, *args, **kwargs)

            wrapped._unsloth_rl_scoring_overlength = True
            return wrapped

        setattr(trainer_cls, name, scoring(original))


def wrap_unpatched_trl_scoring(trainer_cls):
    for cls in trainer_cls.__mro__:
        file = cls.__module__.rpartition(".")[2]
        if file in ("sdpo_trainer", "iw_opd_trainer") and cls.__module__.startswith("trl."):
            wrap_rl_scoring_overlength(cls, file)
            return
