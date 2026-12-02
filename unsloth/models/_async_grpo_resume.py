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

"""AsyncGRPOTrainer resume without retraining the groups consumed after a hole (TRL >= 1.19).

TRL checkpoints one cursor, the first group not yet trained or dropped, and a resume generates again from there. Groups
finish out of order, so every group consumed after that hole is generated and trained a second time after a resume.
This keeps TRL's cursor and records those groups beside it (``unsloth_rollout_state.json``); after the resume, their
regenerated rows are counted as dropped groups (their tokens still credited to the rollout worker's token allowance),
so each prompt is trained once and the trainer stops at the same group count.

Those groups are also never generated again: the rollout loop the worker spawns rejects them in ``filter_prompt``
(TRL's own skip, which reports each as a dropped group before any request reaches vLLM). The queue rewrite stays as
the fallback for a ``loop_cls`` that does not route prompts through ``filter_prompt``.
"""

import functools
import itertools
import json
import logging
import os

logger = logging.getLogger(__name__)

__all__ = ["patch_async_grpo_resume"]

STATE_FILE = "unsloth_rollout_state.json"


def _cursor(trainer):
    # TRL's own `_save_checkpoint` cursor, recomputed from the same state.
    start = int(trainer.rollout_worker._loop_kwargs["dataset_start_index"])
    consumed = trainer._trained_groups | trainer._dropped_groups
    first = next(g for g in itertools.count() if g not in consumed)
    return start, start + first, consumed


def _consumed_ahead(trainer):
    start, cursor, consumed = _cursor(trainer)
    ahead = {start + g for g in consumed if start + g > cursor}
    # Groups trained before an earlier resume whose regenerated rows have not reached the trainer yet.
    ahead.update(a for a in getattr(trainer, "_unsloth_resume_skip", ()) if a >= cursor)
    return cursor, sorted(ahead)


class _SkipConsumedQueue:
    """The rollout queue as the trainer reads it, with a resumed run's already-trained groups turned into drops."""

    def __init__(self, queue, trainer, dataset):
        self._queue = queue
        self._trainer = trainer
        self._dataset = dataset
        self.skipped_rows = 0

    def __getattr__(self, name):
        return getattr(self._queue, name)

    def get(self, *args, **kwargs):
        item = self._queue.get(*args, **kwargs)
        skip = getattr(self._trainer, "_unsloth_resume_skip", None)
        if not skip or isinstance(item, int) or not hasattr(item, "group_id"):
            return item
        start = self._trainer.rollout_worker._loop_kwargs["dataset_start_index"]
        if start + int(item.group_id) not in skip:
            return item
        # The worker counted these tokens as produced: credit them, or its allowance shrinks by every skipped row.
        dataset = self._dataset
        dataset.consumed_tokens += len(item.input_ids)
        dataset.token_allowance.value = dataset.consumed_tokens + dataset.lookahead_tokens
        self.skipped_rows += 1
        # An int is TRL's dropped-group marker: the group counts as consumed for the cursor and the stop target.
        return int(item.group_id)


def _skip_consumed_loop(loop_cls, skip, **kwargs):
    """Build ``loop_cls`` in the rollout child with the resumed run's already-trained prompts rejected before generation.
    Module level and called through ``functools.partial``, so the spawned child can unpickle it."""
    skip = frozenset(skip)

    class SkipConsumedLoop(loop_cls):
        def filter_prompt(self, row_index, row, epoch):
            # Absolute prompt index: the worker starts at divmod(dataset_start_index, len(dataset)) = (epoch, row).
            if epoch * len(self.dataset) + row_index in skip:
                self._unsloth_resume_skipped = getattr(self, "_unsloth_resume_skipped", 0) + 1
                return False
            return super().filter_prompt(row_index, row, epoch)

    SkipConsumedLoop.__name__ = SkipConsumedLoop.__qualname__ = loop_cls.__name__
    return SkipConsumedLoop(**kwargs)


def _routes_through_filter_prompt(loop_cls):
    import inspect
    try:
        return callable(
            getattr(loop_cls, "filter_prompt", None)
        ) and "filter_prompt" in inspect.getsource(loop_cls._repeat_iterator)
    except (AttributeError, OSError, TypeError):
        return False


def _skip_before_generation(trainer, skip):
    """Swap the worker's loop class for one that rejects ``skip`` (absolute prompt indices) before generating them."""
    worker = getattr(trainer, "rollout_worker", None)
    loop_cls = getattr(worker, "_loop_cls", None)
    if loop_cls is None or getattr(worker, "_process", None) is not None:
        return False  # no loop class to wrap, or the child already runs
    if isinstance(loop_cls, functools.partial) and loop_cls.func is _skip_consumed_loop:
        loop_cls = loop_cls.args[0]
    if not isinstance(loop_cls, type) or not _routes_through_filter_prompt(loop_cls):
        return False
    worker._loop_cls = functools.partial(_skip_consumed_loop, loop_cls, sorted(skip))
    return True


def _wrap_save_checkpoint(original):
    @functools.wraps(original)
    def _save_checkpoint(self, model, trial):
        if self.accelerator.is_main_process and getattr(self, "rollout_worker", None) is not None:
            try:
                from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

                cursor, ahead = _consumed_ahead(self)
                folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
                checkpoint_dir = os.path.join(self._get_output_dir(trial = trial), folder)
                os.makedirs(checkpoint_dir, exist_ok = True)
                with open(os.path.join(checkpoint_dir, STATE_FILE), "w", encoding = "utf-8") as f:
                    json.dump({"prompt_index": cursor, "consumed_ahead": ahead}, f)
            except Exception as error:
                logger.info(
                    f"Unsloth: AsyncGRPO resume will retrain groups consumed out of order: {error}"
                )
        return original(self, model, trial)

    _save_checkpoint._unsloth_resume = True
    return _save_checkpoint


def _wrap_inner_training_loop(original):
    @functools.wraps(original)
    def _inner_training_loop(self, *args, **kwargs):
        # Reset first, so a later train() call never carries a previous resume's groups.
        self._unsloth_resume_skip = set()
        self._unsloth_resume_cursor = None
        worker = getattr(self, "rollout_worker", None)
        loop_cls = getattr(worker, "_loop_cls", None)
        if isinstance(loop_cls, functools.partial) and loop_cls.func is _skip_consumed_loop:
            worker._loop_cls = loop_cls.args[0]
        checkpoint = kwargs.get("resume_from_checkpoint")
        if checkpoint is not None and self.accelerator.is_main_process:
            path = os.path.join(checkpoint, STATE_FILE)
            try:
                if os.path.isfile(path):
                    with open(path, encoding = "utf-8") as f:
                        state = json.load(f)
                    self._unsloth_resume_cursor = int(state["prompt_index"])
                    self._unsloth_resume_skip = {int(a) for a in state.get("consumed_ahead", ())}
            except Exception as error:
                logger.info(f"Unsloth: could not read {path}: {error}")
                self._unsloth_resume_skip = set()
        return original(self, *args, **kwargs)

    _inner_training_loop._unsloth_resume = True
    return _inner_training_loop


def _wrap_get_train_dataloader(original):
    @functools.wraps(original)
    def get_train_dataloader(self, *args, **kwargs):
        loader = original(self, *args, **kwargs)
        skip = getattr(self, "_unsloth_resume_skip", None)
        dataset = getattr(self, "_rollout_dataset", None)
        if skip and dataset is not None and getattr(dataset, "queue", None) is not None:
            # Only for the cursor these groups were recorded against: TRL restarts at prompt 0 when it could not
            # reposition the worker (no rollout_state.json, an IterableDataset).
            start = self.rollout_worker._loop_kwargs.get("dataset_start_index")
            if start == self._unsloth_resume_cursor:
                _skip_before_generation(self, skip)
                if not isinstance(dataset.queue, _SkipConsumedQueue):
                    dataset.queue = _SkipConsumedQueue(dataset.queue, self, dataset)
            else:
                self._unsloth_resume_skip = set()
        return loader

    get_train_dataloader._unsloth_resume = True
    return get_train_dataloader


def _trl_has_resume_cursor(trainer_class):
    import inspect
    import sys

    for klass in trainer_class.__mro__:
        module = sys.modules.get(klass.__module__)
        loop = getattr(module, "AsyncRolloutLoop", None)
        if loop is None or getattr(module, "RolloutQueueDataset", None) is None:
            continue
        try:
            return "dataset_start_index" in inspect.signature(loop.__init__).parameters
        except (TypeError, ValueError):
            return False
    return False


def patch_async_grpo_resume(trainer_class):
    """Wrap TRL's AsyncGRPOTrainer checkpoint / resume; a no-op on TRL without the resume cursor (< 1.19)."""
    names = ("_save_checkpoint", "_inner_training_loop", "get_train_dataloader")
    methods = [getattr(trainer_class, name, None) for name in names]
    if not all(callable(m) for m in methods) or getattr(methods[0], "_unsloth_resume", False):
        return False
    if not _trl_has_resume_cursor(trainer_class):
        return False
    trainer_class._save_checkpoint = _wrap_save_checkpoint(methods[0])
    trainer_class._inner_training_loop = _wrap_inner_training_loop(methods[1])
    trainer_class.get_train_dataloader = _wrap_get_train_dataloader(methods[2])
    return True
