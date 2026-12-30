# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import heapq
import importlib.util
import itertools
import os
import queue
import types

import numpy as np
import pytest

import method_to_wrap_by_path  # noqa: F401

async_module = pytest.importorskip("trl.trainer.async_grpo_trainer")
datasets = pytest.importorskip("datasets")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
_spec = importlib.util.spec_from_file_location(
    "unsloth.models._async_grpo_resume",
    os.path.join(REPO_ROOT, "unsloth", "models", "_async_grpo_resume.py"),
)
resume = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(resume)

NUM_GENERATIONS = 2
TOKENS = 5


class _Drained(Exception):
    pass


def _trl_method(name):
    # Conftest may import unsloth, which wraps TRL's class: unwrap to TRL's method.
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


def _empty_sampling_mask(n):
    if "sampling_mask_counts" in getattr(async_module.RolloutSample, "__dataclass_fields__", {}):
        return {
            "sampling_mask": np.zeros(0, np.int64),
            "sampling_mask_counts": np.zeros(n, np.int64),
        }
    return {"sampling_mask": []}


def _sample(group_id):
    n = TOKENS
    return async_module.RolloutSample(
        prompt = [],
        completion = [],
        input_ids = np.zeros(n, np.int64),
        completion_mask = np.ones(n, np.int64),
        old_log_probs = np.zeros(n, np.float32),
        **_empty_sampling_mask(n),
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
    trainer = object.__new__(Trainer)
    trained_abs = []

    def base_inner_loop(self, *args, **kwargs):
        start = self.rollout_worker._loop_kwargs["dataset_start_index"]
        # A worker never generates a prompt before its cursor, which TRL >= 1.21 moves past dropped groups.
        for a in (a for a in arrivals if a >= start):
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
        # TRL >= 1.20's _save_checkpoint writes a model card first.
        args = types.SimpleNamespace(hub_model_id = None, output_dir = str(tmp_path)),
        create_model_card = lambda **kwargs: None,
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
    # Group 0 is still generating, so TRL's cursor stays at prompt 0.
    _, first, ckpt1, _ = _run(Trainer, tmp_path, monkeypatch, [1, 2, 3, 4, 5], step = 1)
    t2, second, ckpt2, _ = _run(
        Trainer, tmp_path, monkeypatch, [0, 1, 6], resume_from = ckpt1, step = 2
    )
    t3, third, _, consumed = _run(
        Trainer, tmp_path, monkeypatch, [2, 3, 4, 5, 6, 7], resume_from = ckpt2, step = 3
    )
    runs = first + second + third
    duplicates = sorted(g for g in set(runs) if runs.count(g) > 1)
    print(
        f"[{'unsloth' if patched else 'trl'}] trained per run: {first} {second} {third}; duplicates {duplicates}"
    )
    if not patched:
        assert duplicates
        return
    assert duplicates == []
    assert sorted(runs) == list(range(8))
    assert consumed == 8
    skipped = 0 if _trl_records_consumed_groups() else 5
    dataset = t3._rollout_dataset
    assert getattr(dataset.queue, "skipped_rows", 0) == skipped * NUM_GENERATIONS
    assert dataset.consumed_tokens == (skipped + 1) * NUM_GENERATIONS * TOKENS
    assert dataset.token_allowance.value == dataset.consumed_tokens + dataset.lookahead_tokens


def test_recorded_groups_are_ignored_under_another_cursor(tmp_path, monkeypatch):
    # When TRL restarts at another cursor, recorded indices name other groups: skip none.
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


class _CountingLoop(async_module.AsyncRolloutLoop):
    generated = None

    def __init__(
        self,
        dataset,
        dataset_start_index = 0,
        consumed_groups = None,
        **_,
    ):
        self.config = types.SimpleNamespace(num_generations = NUM_GENERATIONS)
        self.dataset = dataset
        # The cursor lines of AsyncRolloutLoop.__init__.
        self._epoch, self._row_index = 0, 0
        self._dataset_iter = iter(dataset)
        if dataset_start_index > 0:
            self._epoch, self._row_index = divmod(dataset_start_index, len(dataset))
            self._dataset_iter = iter(dataset.select(range(self._row_index, len(dataset))))
        self.start = dataset_start_index
        # TRL > 1.20 rejects its own recorded consumed groups in `_repeat_iterator`.
        self._consumed_groups = set(consumed_groups or [])

    def run_groups(self, feed, n_groups):
        # Mirrors `_generate_loop`: a rejected prompt is put as its group id.
        _CountingLoop.generated = generated = []
        work = self._repeat_iterator()
        while True:
            group_id, _, row = next(work)
            if group_id >= n_groups:
                return
            if row is None:
                feed.put(group_id)
                continue
            generated.append(self.start + group_id)
            feed.put(_sample(group_id))


def _run_with_worker(
    Trainer,
    tmp_path,
    monkeypatch,
    resume_from,
    n_groups,
    step,
    dataset = None,
    loop_cls = None,
):
    trainer = object.__new__(Trainer)
    trained_abs = []
    if dataset is None:
        dataset = datasets.Dataset.from_dict({"prompt": [str(i) for i in range(20)]})

    def base_inner_loop(self, *args, **kwargs):
        start = self.rollout_worker._loop_kwargs["dataset_start_index"]
        loader = (
            self.get_train_dataloader()
        )  # TRL builds the loader before the worker starts (train begin)
        loop = self.rollout_worker._loop_cls(**self.rollout_worker._loop_kwargs)
        assert isinstance(loop, _CountingLoop)
        loop.run_groups(self._feed, n_groups)
        try:
            for row in loader:
                if row["group_id"] not in self._trained_groups:
                    trained_abs.append(start + row["group_id"])
                self._trained_groups.add(row["group_id"])
        except _Drained:
            pass

    base = Trainer.__mro__[Trainer.__mro__.index(async_module.AsyncGRPOTrainer) + 1]
    monkeypatch.setattr(base, "_inner_training_loop", base_inner_loop, raising = False)
    monkeypatch.setattr(base, "_save_checkpoint", lambda self, model, trial: None, raising = False)
    trainer.__dict__.update(
        args = types.SimpleNamespace(hub_model_id = None, output_dir = str(tmp_path)),
        create_model_card = lambda **kwargs: None,
        accelerator = types.SimpleNamespace(is_main_process = True),
        state = types.SimpleNamespace(global_step = step),
        rollout_worker = types.SimpleNamespace(
            _loop_kwargs = {"dataset_start_index": 0, "dataset": dataset},
            _loop_cls = loop_cls or _CountingLoop,
            _process = None,
            update_model_version = lambda v: None,
            stop = lambda: None,
        ),
        train_dataset = dataset,
        weight_transfer = None,
        model_version = 0,
        _trained_groups = set(),
        _dropped_groups = set(),
        _groups_before_resume = 0,
        _feed = queue.Queue(),
    )
    trainer._get_output_dir = lambda trial = None: str(tmp_path)
    trainer._inner_training_loop(resume_from_checkpoint = resume_from)
    consumed = trainer._groups_before_resume + len(
        trainer._trained_groups | trainer._dropped_groups
    )
    return trainer, trained_abs, consumed


def test_resume_does_not_generate_consumed_groups_again(tmp_path, monkeypatch):
    Trainer = _trainer_class(True)
    _, _, ckpt, _ = _run(Trainer, tmp_path, monkeypatch, [1, 2, 3, 4, 5], step = 1)
    trainer, trained, consumed = _run_with_worker(
        Trainer, tmp_path, monkeypatch, ckpt, n_groups = 8, step = 2
    )
    regenerated = sorted({a for a in _CountingLoop.generated if a in range(1, 6)})
    print(f"generate calls {_CountingLoop.generated}; regenerated consumed groups {regenerated}")
    assert regenerated == [], regenerated
    assert _CountingLoop.generated == [g for g in (0, 6, 7) for _ in range(NUM_GENERATIONS)]
    assert trained == [0, 6, 7]
    assert consumed == 8
    trainer._inner_training_loop()
    assert trainer.rollout_worker._loop_cls is _CountingLoop


@pytest.mark.parametrize("case", ["iterable_dataset", "no_trl_rollout_state"])
def test_saved_cursor_zero_is_ignored_when_trl_does_not_resume(tmp_path, monkeypatch, case):
    # TRL warns through accelerate's logger, which this test never sets up.
    monkeypatch.setattr(async_module, "logger", __import__("logging").getLogger(__name__))
    Trainer = _trainer_class(True)
    _, _, ckpt, _ = _run(Trainer, tmp_path, monkeypatch, [1, 2, 3, 4, 5], step = 1)
    with open(os.path.join(ckpt, resume.STATE_FILE)) as f:
        assert f.read() == '{"prompt_index": 0, "consumed_ahead": [1, 2, 3, 4, 5]}'
    dataset = None
    if case == "iterable_dataset":
        dataset = datasets.Dataset.from_dict(
            {"prompt": [str(i) for i in range(20)]}
        ).to_iterable_dataset()
    else:
        os.remove(os.path.join(ckpt, "rollout_state.json"))
    trainer, trained, _ = _run_with_worker(
        Trainer, tmp_path, monkeypatch, ckpt, n_groups = 8, step = 2, dataset = dataset
    )
    assert trainer._unsloth_resume_skip == set()
    assert _CountingLoop.generated == [g for g in range(8) for _ in range(NUM_GENERATIONS)]
    assert trained == list(range(8))


def test_skip_loop_survives_the_spawn_pickle():
    import functools
    import pickle
    import subprocess
    import sys

    wrapped = functools.partial(resume._skip_consumed_loop(), _CountingLoop, [1, 2])
    loop = pickle.loads(pickle.dumps(wrapped))(
        dataset = datasets.Dataset.from_dict({"prompt": ["a", "b", "c"]})
    )
    assert isinstance(loop, _CountingLoop)
    assert [loop.filter_prompt(i, None, 0) for i in range(3)] == [True, False, False]
    assert [loop.filter_prompt(i, None, 1) for i in range(3)] == [True, True, True]

    # The spawned rollout child must unpickle the loop factory without Unsloth.
    payload = pickle.dumps(
        functools.partial(resume._skip_consumed_loop(), async_module.AsyncRolloutLoop, [1, 2])
    )
    child = (
        "import pickle, sys\n"
        "path, payload = pickle.load(sys.stdin.buffer)\n"
        "sys.path[:] = path\n"
        "f = pickle.loads(payload)\n"
        "print(f.func.__module__, 'unsloth' in sys.modules)\n"
    )
    out = (
        subprocess.run(
            [sys.executable, "-c", child],
            input = pickle.dumps((list(sys.path), payload)),
            capture_output = True,
            check = True,
        )
        .stdout.decode()
        .split()
    )
    assert out == ["_unsloth_async_grpo_rollout", "False"], out


def test_skip_loop_keeps_one_prompt_of_a_fully_consumed_epoch():
    # TRL raises if filter_prompt rejects a whole epoch.
    dataset = datasets.Dataset.from_dict({"prompt": ["a", "b", "c"]})
    loop = resume._skip_consumed_loop()(_CountingLoop, [1, 2, 3, 4, 5], dataset = dataset)
    feed = queue.Queue()
    loop.run_groups(feed, 8)
    assert _CountingLoop.generated == [g for g in (0, 5, 6, 7) for _ in range(NUM_GENERATIONS)]
    items = []
    while not feed.empty():
        items.append(feed.get_nowait())
    assert [x for x in items if isinstance(x, int)] == [1, 2, 3, 4]


class _UserFilterLoop(_CountingLoop):
    def filter_prompt(self, row_index, row, epoch):
        return row_index == 0


def test_custom_filter_prompt_keeps_the_queue_only_skip():
    # A user filter may reject the remaining rows, so TRL would raise on an empty epoch.
    worker = types.SimpleNamespace(_loop_cls = _UserFilterLoop, _process = None)
    assert not resume._skip_before_generation(
        types.SimpleNamespace(rollout_worker = worker), {1, 2, 3, 4, 5}
    )
    assert worker._loop_cls is _UserFilterLoop
    worker._loop_cls = _CountingLoop
    assert resume._skip_before_generation(types.SimpleNamespace(rollout_worker = worker), {1})


def test_skipped_groups_never_leave_a_queue_that_is_drained_without_waiting():
    trainer = types.SimpleNamespace(
        _unsloth_resume_skip = {1, 2},
        rollout_worker = types.SimpleNamespace(_loop_kwargs = {"dataset_start_index": 0}),
    )
    dataset = types.SimpleNamespace(
        consumed_tokens = 0,
        lookahead_tokens = 10,
        token_allowance = types.SimpleNamespace(value = 0),
    )
    feed = queue.Queue()
    for group in (0, 1, 2, 3):
        feed.put(types.SimpleNamespace(group_id = group, model_version = 0, input_ids = [0] * TOKENS))
    rollouts = resume._SkipConsumedQueue(feed, trainer, dataset)
    # The read of TRL 1.21's RolloutQueueDataset.__iter__.
    pending, dropped, seq = [], set(), itertools.count()
    while True:
        try:
            item = rollouts.get_nowait() if pending else rollouts.get(timeout = 0.01)
        except queue.Empty:
            break
        if isinstance(item, int):
            dropped.add(item)
        else:
            heapq.heappush(pending, (item.model_version, next(seq), item))
    assert [item.group_id for _, _, item in pending] == [0, 3]
    assert dropped == {1, 2}
    assert dataset.consumed_tokens == 2 * TOKENS


def _trl_records_consumed_groups():
    import inspect
    return "consumed_groups" in inspect.signature(async_module.AsyncRolloutLoop.__init__).parameters


@pytest.mark.parametrize("patched", [False, True], ids = ["trl", "unsloth"])
def test_which_side_repeats_groups_after_a_resume(tmp_path, monkeypatch, patched):
    # The rollout worker's own loop decides what is generated again: TRL <= 1.20 repeats, TRL 1.21 does not.
    Trainer = _trainer_class(patched)
    _, first, ckpt, _ = _run(Trainer, tmp_path, monkeypatch, [1, 2, 3, 4, 5], step = 1)
    _, second, consumed = _run_with_worker(Trainer, tmp_path, monkeypatch, ckpt, n_groups = 8, step = 2)
    repeated = sorted(set(first) & set(second))
    print(f"TRL {__import__('trl').__version__} patched={patched} repeated {repeated}")
    assert repeated == ([] if patched or _trl_records_consumed_groups() else [1, 2, 3, 4, 5])
    assert consumed == 8


class _KeepAllLoop(_CountingLoop):
    def filter_prompt(self, row_index, row, epoch):
        return True


@pytest.mark.parametrize("loop_cls", [_CountingLoop, _KeepAllLoop])
def test_a_checkpoint_from_trl_1_20_trains_each_group_once(tmp_path, monkeypatch, loop_cls):
    import json

    Trainer = _trainer_class(True)
    _, first, ckpt, _ = _run(Trainer, tmp_path, monkeypatch, [1, 2, 3, 4, 5], step = 1)
    path = os.path.join(ckpt, "rollout_state.json")
    with open(path) as f:
        state = json.load(f)
    state.pop("consumed_groups", None)  # TRL 1.20 writes none
    with open(path, "w") as f:
        json.dump(state, f)
    _, second, consumed = _run_with_worker(
        Trainer, tmp_path, monkeypatch, ckpt, n_groups = 8, step = 2, loop_cls = loop_cls
    )
    assert sorted(first + second) == list(range(8))
    assert consumed == 8
