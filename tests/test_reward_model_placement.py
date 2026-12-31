# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A reward model given by name is placed only on the processes whose scores are read."""

import gc
import re
import weakref
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace

import pytest

placement = pytest.importorskip("unsloth.models._reward_model_placement")

_SOURCE = """class Trainer(Base):
    def __init__(self, reward_funcs, **kind):
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(reward_func)
        self.reward_funcs = reward_funcs
        super().__init__(**kind)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func)

    def _calculate_rewards(self, rows):
        return _unsloth_rollout_share(self, rows)
"""


class Model:
    loaded = weakref.WeakSet()

    @classmethod
    def from_pretrained(cls, name):
        model = cls()
        cls.loaded.add(model)
        return model


def _trainer(
    rewards,
    driver = None,
    rank = 0,
    copies = 1,
    own_scorer = False,
    **flags,
):
    prepared = []

    class Base:
        def __init__(self):
            self.is_deepspeed_enabled = flags.get("deepspeed", False)
            self.is_fsdp_enabled = flags.get("fsdp", False)
            self.use_vllm = flags.get("own_vllm", False)
            if driver is not None:
                self._unsloth_pipeline_parallel = SimpleNamespace(
                    _unsloth_pp_driver = SimpleNamespace(is_driver = driver)
                )
            self.accelerator = SimpleNamespace(
                process_index = rank,
                _unsloth_tp_rollout_copies = copies,
                prepare_model = lambda model: prepared.append(model) or model,
            )

    scope = dict(Base = Base, PreTrainedModel = Model, AutoModelForSequenceClassification = Model)
    exec(placement.add_reward_model_placement(_SOURCE), scope)
    kind = scope["Trainer"]
    if own_scorer:
        kind = type("Own", (kind,), {"_calculate_rewards": lambda self, rows: rows})
    return kind(rewards), prepared


@pytest.mark.parametrize(
    "kind",
    [
        dict(driver = False),
        dict(rank = 1, copies = 2),
        dict(rank = 3, copies = 2),
    ],
    ids = ["pipeline_server", "second_tp_peer", "second_tp_peer_of_replica_2"],
)
def test_models_by_name_leave_the_processes_that_do_not_score(kind):
    owned = Model()
    trainer, prepared = _trainer(["org/a", owned, len, "org/b/"], **kind)
    first, given, function, last = trainer.reward_funcs
    assert given is owned and function is len and prepared == [owned]
    assert [first.__name__, last.__name__] == ["a", "b"]
    del first, last
    gc.collect()
    assert not Model.loaded  # nothing keeps the unused weights


@pytest.mark.parametrize(
    "kind",
    [
        {},
        dict(driver = True),
        dict(rank = 0, copies = 2),
        dict(rank = 2, copies = 2),
        dict(rank = 1, copies = 2, own_vllm = True),
        dict(driver = False, deepspeed = True),
        dict(driver = False, fsdp = True),
        dict(rank = 1, copies = 2, own_scorer = True),
    ],
    ids = [
        "one",
        "driver",
        "tp_first",
        "tp_first_of_2",
        "own_rollouts",
        "deepspeed",
        "fsdp",
        "own_scorer",
    ],
)
def test_the_scoring_processes_keep_their_models(kind):
    trainer, prepared = _trainer(["a", "b"], **kind)
    assert prepared == trainer.reward_funcs and all(type(m) is Model for m in prepared)


def test_the_stand_in_answers_only_while_the_first_peer_scores():
    peer, _ = _trainer(["a"], rank = 1, copies = 2)
    assert peer.reward_funcs[0](prompts = ["p", "p"], completions = ["x", "y"]) == [0.0, 0.0]
    with pytest.raises(RuntimeError, match = "not loaded on this process"):
        peer.reward_funcs[0](input_ids = [[1]])
    peer.accelerator._unsloth_tp_rollout_copies = 1  # its own answers now
    with pytest.raises(RuntimeError, match = "not loaded on this process"):
        peer.reward_funcs[0](prompts = ["p"], completions = ["x"])
    server, _ = _trainer(["a"], driver = False, rank = 1, copies = 2)
    with pytest.raises(RuntimeError, match = "Pass the loaded model"):
        server.reward_funcs[0](prompts = ["p"], completions = ["x"])


def test_the_callers_list_can_build_another_trainer():
    rewards = ["org/a", len]
    first, _ = _trainer(rewards, driver = False)
    assert rewards == ["org/a", len] and first.reward_funcs is not rewards
    second, prepared = _trainer(rewards)
    assert prepared == [second.reward_funcs[0]] and type(prepared[0]) is Model


def test_other_loops_and_a_second_pass_change_nothing():
    rewrite = placement.add_reward_model_placement
    for source in (_SOURCE.replace("PreTrainedModel", "Other"), _SOURCE * 2, rewrite(_SOURCE)):
        assert rewrite(source) == source


@pytest.mark.parametrize("name", ["grpo", "rloo"])
def test_the_installed_trl_has_both_loops(name):
    pytest.importorskip("trl")
    path = Path(distribution("trl").locate_file(f"trl/trainer/{name}_trainer.py"))
    init = re.search(
        r"    def __init__\(.*?(?=\n    (?:def|@))", path.read_text("utf-8"), re.DOTALL
    )
    changed = placement.add_reward_model_placement(init.group(0))
    assert changed.count("_unsloth_drop(self, _unsloth_reward_names)") == 1
    compile("class Trainer:\n" + changed, path.name, "exec")
