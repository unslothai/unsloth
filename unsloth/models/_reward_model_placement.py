# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Reward models given by name go only to the GPUs whose scores count, not to the other GPUs of the same rollout."""

import inspect
import weakref

__all__ = ["add_reward_model_placement", "drop_unused_reward_models"]

_LOAD = "        for i, reward_func in enumerate(reward_funcs):\n"
_PREPARE = "        for i, reward_func in enumerate(self.reward_funcs):\n"
_ANCHORS = (
    _LOAD + "            if isinstance(reward_func, str):\n",
    "reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(",
    "self.reward_funcs = reward_funcs\n",
    "super().__init__(",
    _PREPARE + "            if isinstance(reward_func, PreTrainedModel):\n",
    "self.reward_funcs[i] = self.accelerator.prepare_model(",
)


def add_reward_model_placement(init):
    """TRL loads the names before Trainer.__init__ and places the models after it: note the names, then drop."""
    if "_unsloth_reward_names" in init or any(init.count(a) != 1 for a in _ANCHORS):
        return init
    places = [init.index(a) for a in _ANCHORS]
    if places != sorted(places) or init.count(_LOAD) != 1 or init.count(_PREPARE) != 1:
        return init
    init = init.replace(
        _LOAD,
        "        _unsloth_reward_names = {i: r for i, r in enumerate(reward_funcs) if isinstance(r, str)}\n"
        + _LOAD,
    )
    return init.replace(
        _PREPARE,
        "        from unsloth.models._reward_model_placement import drop_unused_reward_models as _unsloth_drop\n"
        "        _unsloth_drop(self, _unsloth_reward_names)\n" + _PREPARE,
    )


class _ScoredOnAnotherGPU:
    """Stands in for a reward model on a process whose scores are not read."""

    def __init__(self, name, trainer):
        self.name, self.trainer = name, weakref.ref(trainer)
        self.__name__ = name.rstrip("/").split("/")[-1]

    def __repr__(self):
        return f"<{self.name}: scored on another GPU>"

    def __call__(
        self,
        completions = None,
        **kwargs,
    ):
        trainer = self.trainer()
        if (
            completions is None  # called like a model
            or trainer is None
            or _stage_never_scores(trainer)
            or not _peer_scores(trainer)
        ):
            raise RuntimeError(
                f"Unsloth: the reward model {self.name} is not loaded on this process, whose answers are scored by "
                "another one. Pass the loaded model instead of its name to keep it on every GPU."
            )
        return [0.0] * len(completions)  # replaced by the first peer's scores


def _peer_scores(trainer):
    """True on a tensor parallel peer: all peers hold the same answers and read the first one's rewards."""
    from .rl_replacements import _unsloth_pipeline_peers, _unsloth_rollout_copies

    peers = _unsloth_pipeline_peers(trainer)
    if peers is not None:
        import torch.distributed as dist
        return dist.get_rank(peers) != 0
    copies = _unsloth_rollout_copies(trainer)
    return copies > 1 and trainer.accelerator.process_index % copies != 0


def _takes_first_scores(trainer):
    """False for a subclass that scores on its own: each peer may use the scores it computes."""
    scorer = getattr(type(trainer), "_calculate_rewards", None)
    code = getattr(inspect.unwrap(scorer), "__code__", None)
    return "_unsloth_rollout_share" in getattr(code, "co_names", ())


def _stage_never_scores(trainer):
    """True on a pipeline stage that serves the last one: only the last stage runs the trainer's step."""
    stage = trainer.__dict__.get("_unsloth_pipeline_parallel")
    driver = getattr(stage, "_unsloth_pp_driver", None)
    return getattr(driver, "is_driver", True) is False


def drop_unused_reward_models(trainer, names):
    """`names`: {position: model name} of the rewards TRL loaded itself; models given as objects stay."""
    if not names or trainer.is_deepspeed_enabled or trainer.is_fsdp_enabled:
        return
    if _stage_never_scores(trainer) or (_peer_scores(trainer) and _takes_first_scores(trainer)):
        given, trainer.reward_funcs = trainer.reward_funcs, list(trainer.reward_funcs)
        for i, name in names.items():
            given[i] = name  # TRL wrote into the caller's list, which can build another trainer
            trainer.reward_funcs[i] = _ScoredOnAnotherGPU(name, trainer)
