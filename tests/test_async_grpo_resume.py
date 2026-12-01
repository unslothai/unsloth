# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""CPU check: an AsyncGRPOTrainer resume after a consumption hole trains every group once.

TRL's real `_save_checkpoint`, `_inner_training_loop` and `RolloutQueueDataset` run here; only the Trainer base under
them and the rollout process are faked. Group 0 is still generating when groups 1-5 train and the run checkpoints.
"""

import importlib.util
import itertools
import os
import queue
import types

import numpy as np
import pytest

async_module = pytest.importorskip("trl.trainer.async_grpo_trainer")
datasets = pytest.importorskip("datasets")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
_spec = importlib.util.spec_from_file_location(
    "_async_grpo_resume", os.path.join(REPO_ROOT, "unsloth", "models", "_async_grpo_resume.py")
)
resume = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(resume)

NUM_GENERATIONS = 2
TOKENS = 5


class _Drained(Exception):
    pass


def _trl_method(name):
    # The conftest may import unsloth, which already wrapped TRL's class: test TRL's own method under ours.
    method = getattr(async_module.AsyncGRPOTrainer, name)
    while getattr(method, "_unsloth_resume", False):
        method = method.__wrapped__
    return method


def _trainer_class(patched):
    Base = async_module.AsyncGRPOTrainer

    class Trainer(Base):
        _save_checkpoint = _trl_method("_save_checkpoint")
        _inner_training_loop = _trl_method("_inner_training_loop")

        def get_train_dataloader(self):
            dataset = async_module.RolloutQueueDataset(
                rollout_queue = self._feed,
                model_version_fn = lambda: 0,
                check_health_fn = self._drained,
                stale_after_s = 1.0,
                metrics = __import__("collections").defaultdict(list),
                dropped_groups = self._dropped_groups,
                token_allowance = types.SimpleNamespace(value = 0),
                poll_interval_s = 0.001,
            )
            dataset.lookahead_tokens = 1000
            self._rollout_dataset = dataset
            return dataset

        @staticmethod
        def _drained(*_):
            raise _Drained

    if patched:
        assert resume.patch_async_grpo_resume(Trainer)
    return Trainer


def _sample(group_id):
    n = TOKENS
    return async_module.RolloutSample(
        prompt = [],
        completion = [],
        input_ids = np.zeros(n, np.int64),
        completion_mask = np.ones(n, np.int64),
        old_log_probs = np.zeros(n, np.float32),
        sampling_mask = [],
        sampler_ids = np.zeros((n, 1), np.int64),
        sampler_log_probs = np.zeros((n, 1), np.float32),
        advantage = 1.0,
        model_version = 0,
        group_id = group_id,
        metrics = {},
    )


def _run(
    Trainer,
    tmp_path,
    monkeypatch,
    arrivals,
    resume_from = None,
    step = 1,
):
    """One train() call: the worker delivers `arrivals` (absolute prompt indices), then the run checkpoints."""
    trainer = object.__new__(Trainer)
    trained_abs = []

    def base_inner_loop(self, *args, **kwargs):
        start = self.rollout_worker._loop_kwargs["dataset_start_index"]
        for a in arrivals:
            for _ in range(NUM_GENERATIONS):
                self._feed.put(_sample(a - start))
        try:
            for row in self.get_train_dataloader():
                if row["group_id"] not in self._trained_groups:
                    trained_abs.append(start + row["group_id"])
                self._trained_groups.add(row["group_id"])
        except _Drained:
            pass

    base = Trainer.__mro__[Trainer.__mro__.index(async_module.AsyncGRPOTrainer) + 1]
    monkeypatch.setattr(base, "_inner_training_loop", base_inner_loop, raising = False)
    monkeypatch.setattr(base, "_save_checkpoint", lambda self, model, trial: None, raising = False)
    trainer.__dict__.update(
        accelerator = types.SimpleNamespace(is_main_process = True),
        state = types.SimpleNamespace(global_step = step),
        rollout_worker = types.SimpleNamespace(
            _loop_kwargs = {"dataset_start_index": 0},
            update_model_version = lambda v: None,
            stop = lambda: None,
        ),
        train_dataset = datasets.Dataset.from_dict({"prompt": [str(i) for i in range(20)]}),
        weight_transfer = None,
        model_version = 0,
        _trained_groups = set(),
        _dropped_groups = set(),
        _groups_before_resume = 0,
        _feed = queue.Queue(),
    )
    trainer._get_output_dir = lambda trial = None: str(tmp_path)
    trainer._inner_training_loop(resume_from_checkpoint = resume_from)
    trainer._save_checkpoint(None, None)
    consumed = trainer._groups_before_resume + len(
        trainer._trained_groups | trainer._dropped_groups
    )
    return trainer, trained_abs, os.path.join(str(tmp_path), f"checkpoint-{step}"), consumed


@pytest.mark.parametrize("patched", [False, True], ids = ["trl", "unsloth"])
def test_resume_after_hole_trains_each_group_once(tmp_path, monkeypatch, patched):
    Trainer = _trainer_class(patched)
    # Run 1: group 0 is still generating; 1-5 train. TRL's cursor stays at prompt 0.
    _, first, ckpt1, _ = _run(Trainer, tmp_path, monkeypatch, [1, 2, 3, 4, 5], step = 1)
    # Run 2: resumed; the worker regenerates from prompt 0, the trainer reaches 0, 1 and 6 before checkpointing.
    t2, second, ckpt2, _ = _run(
        Trainer, tmp_path, monkeypatch, [0, 1, 6], resume_from = ckpt1, step = 2
    )
    # Run 3: resumed again from TRL's new cursor (prompt 2): 2-7 arrive.
    t3, third, _, consumed = _run(
        Trainer, tmp_path, monkeypatch, [2, 3, 4, 5, 6, 7], resume_from = ckpt2, step = 3
    )
    runs = first + second + third
    duplicates = sorted(g for g in set(runs) if runs.count(g) > 1)
    print(
        f"[{'unsloth' if patched else 'trl'}] trained per run: {first} {second} {third}; duplicates {duplicates}"
    )
    if not patched:
        # TRL alone retrains what was consumed after the hole.
        assert duplicates
        return
    assert duplicates == []
    assert sorted(runs) == list(range(8))
    # Skipped rows count as consumed groups, so the stop target sees 8 groups, and their tokens are credited.
    assert consumed == 8
    assert t3._rollout_dataset.queue.skipped_rows == 5 * NUM_GENERATIONS
    dataset = t3._rollout_dataset
    assert dataset.consumed_tokens == 6 * NUM_GENERATIONS * TOKENS
    assert dataset.token_allowance.value == dataset.consumed_tokens + dataset.lookahead_tokens


def test_recorded_groups_are_ignored_under_another_cursor(tmp_path, monkeypatch):
    # Our record must be for the cursor TRL restored; when TRL restarts elsewhere (no rollout_state.json, an
    # IterableDataset), the recorded indices name other groups, so nothing may be skipped.
    Trainer = _trainer_class(True)
    _, _, ckpt, _ = _run(Trainer, tmp_path, monkeypatch, [1, 2], step = 1)
    with open(os.path.join(ckpt, resume.STATE_FILE)) as f:
        assert f.read() == '{"prompt_index": 0, "consumed_ahead": [1, 2]}'
    with open(os.path.join(ckpt, resume.STATE_FILE), "w") as f:
        f.write('{"prompt_index": 3, "consumed_ahead": [1, 4]}')
    t, trained, _, _ = _run(Trainer, tmp_path, monkeypatch, [0, 1, 4], resume_from = ckpt, step = 2)
    assert trained == [0, 1, 4]
    assert t._unsloth_resume_skip == set()


def test_patch_is_idempotent_and_skips_trl_without_the_cursor():
    Trainer = _trainer_class(True)
    assert resume.patch_async_grpo_resume(Trainer) is False

    class Old:
        def _save_checkpoint(self, model, trial):
            pass

        def _inner_training_loop(self, *args, **kwargs):
            pass

        def get_train_dataloader(self):
            pass

    assert resume.patch_async_grpo_resume(Old) is False
    assert not hasattr(Old._save_checkpoint, "_unsloth_resume")


def test_patch_gates_on_trl_structure_not_source_text():
    # A reworded TRL (here: overrides whose text has none of the old markers) keeps the patch engaged; a class
    # outside TRL's async GRPO module does not get it.
    class Reworded(async_module.AsyncGRPOTrainer):
        def _save_checkpoint(self, model, trial):
            return super()._save_checkpoint(model, trial)

        def _inner_training_loop(self, *args, **kwargs):
            return super()._inner_training_loop(*args, **kwargs)

    assert resume.patch_async_grpo_resume(Reworded) is True
    assert getattr(Reworded._save_checkpoint, "_unsloth_resume", False)


def test_patch_trl_async_grpo_installs_the_resume_patch():
    import ast

    with open(os.path.join(REPO_ROOT, "unsloth", "models", "rl.py"), encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    patch = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "patch_trl_async_grpo"
    )
    calls = [
        n.func.id
        for n in ast.walk(patch)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "patch_async_grpo_resume" in calls
