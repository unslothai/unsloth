# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import inspect
import os
import pathlib
import random
import subprocess
import sys
import threading
import time

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")
from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402

_PATH = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_batch_prefetch.py"
_spec = importlib.util.spec_from_file_location("_batch_prefetch_under_test", _PATH)
prefetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prefetch)


class Rows(torch.utils.data.Dataset):
    def __init__(
        self,
        n = 22,
        fail_at = None,
    ):
        self.x = torch.randn(n, 4, generator = torch.Generator().manual_seed(0))
        self.fail_at = fail_at

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        if i == self.fail_at:
            raise ValueError(f"row {i} is broken")
        return {"x": self.x[i], "labels": self.x[i].sum()[None]}


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, n = 22):
        self.rows = Rows(n)

    def __iter__(self):
        for i in range(len(self.rows)):
            yield self.rows[i]


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)
        self.drop = torch.nn.Dropout(0.3)

    def forward(
        self,
        x,
        labels = None,
        **kwargs,
    ):
        out = self.layer(self.drop(x))
        return {"loss": ((out - labels) ** 2).mean(), "logits": out}


class Collator:
    def __init__(
        self,
        seconds = 0.0,
        draw = False,
    ):
        self.seconds, self.draw = seconds, draw
        self.seen, self.threads, self.inside, self.overlaps = [], set(), 0, 0

    def __call__(self, rows):
        self.overlaps += self.inside
        self.inside += 1
        time.sleep(self.seconds)
        batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        if self.draw:
            batch["x"] = batch["x"] + torch.rand(()) + random.random()
        self.seen.append(batch["x"].clone())
        self.threads.add(threading.current_thread() is threading.main_thread())
        self.inside -= 1
        return batch


class Log(TrainerCallback):
    def __init__(self):
        self.steps, self.after = 0, None

    def on_step_end(self, args, state, control, **kwargs):
        self.steps = state.global_step
        if self.after is not None:
            self.after(state)


@pytest.fixture
def make(tmp_path, monkeypatch):
    import transformers.trainer as module

    monkeypatch.setattr(module, "skip_first_batches", module.skip_first_batches)

    class Prefetching(Trainer):
        evaluation_loop = inspect.unwrap(Trainer.evaluation_loop)

    # unsloth may have wrapped Trainer already: switch that wrapper off.
    installed_by_unsloth = sys.modules.get("unsloth.models._batch_prefetch")
    if installed_by_unsloth is not None:
        monkeypatch.setattr(installed_by_unsloth, "_mode", lambda: "off")
    Prefetching._unsloth_batch_prefetch = False
    prefetch.install(Prefetching)
    installed = Prefetching.train

    def train_in_mode(self, *args, **kwargs):
        monkeypatch.setenv("UNSLOTH_BATCH_PREFETCH", self.mode)
        return installed(self, *args, **kwargs)

    Prefetching.train = train_in_mode
    looped = Prefetching.evaluation_loop

    def evaluate_in_mode(self, *args, **kwargs):
        monkeypatch.setenv("UNSLOTH_BATCH_PREFETCH", self.mode)
        return looped(self, *args, **kwargs)

    Prefetching.evaluation_loop = evaluate_in_mode

    def build(
        mode,
        data = None,
        collator = None,
        callback = None,
        evaluate = None,
        **args,
    ):
        torch.manual_seed(0)
        args = {
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 3,
            "num_train_epochs": 2,
            "logging_steps": 1,
            "save_strategy": "no",
            "learning_rate": 0.05,
            **args,
        }
        trainer = Prefetching(
            model = Net(),
            args = TrainingArguments(
                output_dir = str(tmp_path / mode),
                use_cpu = True,
                report_to = "none",
                remove_unused_columns = False,
                disable_tqdm = True,
                **args,
            ),
            train_dataset = Rows() if data is None else data,
            eval_dataset = evaluate,
            data_collator = Collator() if collator is None else collator,
            callbacks = [callback] if callback else None,
        )
        trainer.mode = mode
        return trainer

    yield build
    assert not alive()


def alive():
    return [t for t in threading.enumerate() if t.name == "unsloth-batch-prefetch"]


def train(trainer, **kwargs):
    torch.manual_seed(1)
    random.seed(1)
    trainer.train(**kwargs)


def losses(trainer):
    return [row["loss"] for row in trainer.state.log_history if "loss" in row]


def same(a, b):
    assert len(a.data_collator.seen) == len(b.data_collator.seen)
    assert all(torch.equal(x, y) for x, y in zip(a.data_collator.seen, b.data_collator.seen))
    assert losses(a) == losses(b) and losses(a)
    for x, y in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(x, y)


@pytest.mark.parametrize("accumulation", [1, 3, 4])
@pytest.mark.parametrize("data", [Rows, Stream])
@pytest.mark.parametrize("limit", [{}, {"max_steps": 5}])
def test_same_batches_losses_and_weights(make, accumulation, data, limit):
    if data is Stream:
        limit = {"max_steps": 5}
    base, head = (
        make(mode, data(), gradient_accumulation_steps = accumulation, **limit) for mode in ("0", "1")
    )
    train(base)
    train(head)
    same(base, head)
    assert base.data_collator.threads == {True}
    assert head.data_collator.threads == {True, False}
    assert not alive()


def test_items_in_batch_are_counted_the_same(make):
    counts = {}
    for mode in ("0", "1"):
        trainer = make(mode)
        inner = trainer.get_batch_samples

        def spy(
            *args,
            _inner = inner,
            _mode = mode,
            **kwargs,
        ):
            batches, count = _inner(*args, **kwargs)
            counts.setdefault(_mode, []).append(
                (len(batches), None if count is None else int(count))
            )
            return batches, count

        trainer.get_batch_samples = spy
        trainer.train()
    assert counts["0"] == counts["1"] and len(counts["0"]) > 4


def test_an_error_comes_at_the_same_step_with_the_same_message(make):
    steps = []
    for mode in ("0", "1"):
        log = Log()
        trainer = make(mode, Rows(40, fail_at = 23), Collator(0.002), log, num_train_epochs = 1)
        with pytest.raises(ValueError, match = "row 23 is broken"):
            trainer.train()
        steps.append(log.steps)
        assert not alive()
    assert steps[0] == steps[1] > 0


def test_an_interrupt_leaves_no_thread(make):
    log = Log()

    def stop(state):
        if state.global_step == 3:
            raise KeyboardInterrupt

    log.after = stop
    trainer = make("1", Rows(60), Collator(0.002), log)
    with pytest.raises(KeyboardInterrupt):
        trainer.train()
    assert not alive()


def test_resume_inside_an_epoch(make, tmp_path):
    options = {"save_strategy": "steps", "save_steps": 2}
    whole = make("0", Rows(40), **options)
    train(whole)
    first = make("1", Rows(40), **options)
    train(first)
    same(whole, first)
    resumed = make("1", Rows(40), **options)
    train(resumed, resume_from_checkpoint = str(tmp_path / "1" / "checkpoint-4"))
    assert losses(resumed) == losses(whole)
    assert False in resumed.data_collator.threads
    assert all(
        torch.equal(x, y) for x, y in zip(whole.model.parameters(), resumed.model.parameters())
    )


def test_callbacks_and_evaluation_find_the_collator_idle(make):
    collator, log = Collator(0.005), Log()
    busy = []
    log.after = lambda state: busy.append(collator.inside)
    trainer = make(
        "1",
        Rows(40),
        collator,
        log,
        Rows(8),
        eval_strategy = "steps",
        eval_steps = 1,
        per_device_eval_batch_size = 4,
    )
    trainer.train()
    assert busy and not any(busy)
    assert collator.overlaps == 0 and False in collator.threads


def test_random_augmentation_stays_on_the_main_thread(make):
    base, head = (make(mode, None, Collator(draw = True)) for mode in ("0", "1"))
    train(base)
    train(head)
    same(base, head)
    assert head.data_collator.threads == {True}


def test_a_first_random_draw_on_the_thread_ends_the_prefetch(make):
    class DrawsLate(Collator):
        def __call__(self, rows):
            batch = super().__call__(rows)
            if len(self.seen) > 9:
                batch["x"] = batch["x"] + random.random()
            return batch

    base, head = (make(mode, Rows(80), DrawsLate(), num_train_epochs = 1) for mode in ("0", "1"))
    calls = []
    collate = head.data_collator

    def record(rows):
        calls.append(threading.current_thread() is threading.main_thread())
        return collate(rows)

    head.data_collator = record
    train(base)
    train(head)
    assert losses(base) == losses(head)
    assert calls[2:10] == [False] * 8 and all(calls[13:]) and len(calls) == 40


@pytest.mark.parametrize("data", [Rows, Stream])
@pytest.mark.parametrize("batch", [1, 4])
def test_evaluate_and_predict_give_the_same_result(make, data, batch):
    results = {}
    for mode in ("0", "1"):
        trainer = make(mode, evaluate = data(), per_device_eval_batch_size = batch)
        metrics = trainer.evaluate()
        out = trainer.predict(data(15))
        results[mode] = (
            metrics["eval_loss"],
            out.metrics["test_loss"],
            out.predictions,
            out.label_ids,
        )
        seen = trainer.data_collator.seen
        results[mode] += (torch.cat(seen).numpy(),)
        assert trainer.data_collator.threads == ({True} if mode == "0" else {True, False})
        assert not trainer.data_collator.overlaps
        assert not alive()
        names = [type(c).__name__ for c in trainer.callback_handler.callbacks]
        assert not [n for n in names if "Prefetch" in n]
    for before, after in zip(*results.values()):
        assert (before == after).all() if hasattr(before, "shape") else before == after


def test_the_trainers_of_unsloth_evaluate_with_it():
    """On a GPU each generated trainer keeps the loop it found while Unsloth was imported."""
    pytest.importorskip("trl")
    code = """
import _zoo_aggressive_cuda_spoof as spoof
spoof.apply()
import inspect
import unsloth, trl
for name in ("SFTTrainer", "DPOTrainer", "GRPOTrainer"):
    trainer = getattr(trl, name)
    assert trainer.__name__ == "Unsloth" + name, trainer
    files, loop = [], trainer.evaluation_loop
    while loop is not None:
        files.append(loop.__code__.co_filename.replace(chr(92), "/").split("/")[-1])
        loop = getattr(loop, "__wrapped__", None)
    # Older TRL gives DPO a loop of its own, which calls the one of Trainer.
    own = files[-1] == trainer.__name__ + ".py" and "super().evaluation_loop(" in inspect.getsource(
        inspect.unwrap(trainer.evaluation_loop)
    )
    assert own or files.count("_batch_prefetch.py") == 1, (name, files)
print("ALL REACHED")
"""
    tests = pathlib.Path(__file__).resolve().parent
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_ALLOW_CPU"}
    env["PYTHONPATH"] = os.pathsep.join([str(tests.parent), str(tests), env.get("PYTHONPATH", "")])
    run = subprocess.run(
        [sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 600
    )
    assert "ALL REACHED" in run.stdout, run.stderr[-3000:]


def test_evaluation_during_training_changes_nothing(make):
    options = {"eval_strategy": "steps", "eval_steps": 2, "per_device_eval_batch_size": 3}
    base, head = (make(mode, evaluate = Rows(13), **options) for mode in ("0", "1"))
    train(base)
    train(head)
    # Training batches wait while an evaluation runs, so only the order of building differs.
    assert losses(base) == losses(head) and losses(base)
    for x, y in zip(base.model.parameters(), head.model.parameters()):
        assert torch.equal(x, y)
    scores = [
        [r["eval_loss"] for r in t.state.log_history if "eval_loss" in r] for t in (base, head)
    ]
    assert scores[0] == scores[1] and scores[0]
    assert head.data_collator.threads == {True, False}


def test_an_evaluation_error_comes_with_its_message_and_leaves_nothing(make):
    trainer = make("1", evaluate = Rows(20, fail_at = 17), per_device_eval_batch_size = 2)
    with pytest.raises(ValueError, match = "row 17 is broken"):
        trainer.evaluate()
    assert len(trainer.data_collator.seen) == 8 and not alive()
    assert not [c for c in trainer.callback_handler.callbacks if "Prefetch" in type(c).__name__]
    trainer.eval_dataset = Rows(20)
    assert trainer.evaluate()["eval_loss"] > 0


def test_metrics_of_each_batch_find_the_collator_idle(make):
    collator, busy = Collator(0.01), []
    trainer = make(
        "1",
        evaluate = Rows(20),
        collator = collator,
        per_device_eval_batch_size = 2,
        batch_eval_metrics = True,
    )

    def compute_metrics(prediction, compute_result):
        busy.append(collator.inside)
        return {"rows": len(prediction.predictions)}

    trainer.compute_metrics = compute_metrics
    trainer.evaluate()
    assert len(busy) == 10 and not any(busy)
    assert collator.threads == {True, False}


def test_random_numbers_in_evaluation_stay_on_the_main_thread(make):
    torch.manual_seed(5)
    trainer = make("1", evaluate = Rows(20), collator = Collator(draw = True))
    trainer.args.per_device_eval_batch_size = 2
    prefetch.STATS["ahead"] = 0
    trainer.evaluate()
    assert trainer.data_collator.threads == {True} and prefetch.STATS["ahead"] == 0


def test_auto_evaluation_starts_only_when_batches_wait(make, monkeypatch):
    monkeypatch.setattr(prefetch, "_wanted", lambda trainer: "auto")
    for seconds, threads in ((0.0, {True}), (0.02, {True, False})):
        trainer = make("auto", evaluate = Rows(20), collator = Collator(seconds))
        trainer.args.per_device_eval_batch_size = 2
        trainer.evaluate()
        assert trainer.data_collator.threads == threads


def _timed_run(
    monkeypatch,
    without,
    ahead,
    steps = 40,
):
    """An evaluation whose steps take `without` seconds, or `ahead` once the thread prepares the batches."""
    now = [0.0]
    monkeypatch.setattr(prefetch.time, "perf_counter", lambda: now[0])
    run = prefetch._Run("auto", 1, compare = True)
    ran_ahead = 0
    for k in range(steps):
        with_thread = run.engaged and run.refused is None
        ran_ahead += with_thread
        run.waited = 0.001 if with_thread else 0.02
        now[0] += (ahead if with_thread else without) + (5.0 if k == 0 else 0.001 * (k % 3))
        run.step_end()
    return run, ran_ahead


def test_evaluation_keeps_the_thread_only_when_steps_get_shorter(monkeypatch):
    run, ran_ahead = _timed_run(monkeypatch, 0.20, 0.18)
    assert run.refused is None and ran_ahead == 36
    run, ran_ahead = _timed_run(monkeypatch, 0.20, 0.21)
    assert run.refused == "steps do not get shorter" and ran_ahead == 5


def test_batches_stay_in_order_when_evaluation_drops_the_thread():
    run = prefetch._Run("auto", 1, compare = True)
    ahead = prefetch.BatchesAhead(iter(range(12)), run)
    out = [next(ahead), next(ahead)]
    run.engage()
    out += [next(ahead), next(ahead)]
    ahead.wait_idle()
    assert len(ahead._ready) == 1
    run.refused = "steps do not get shorter"
    out += list(ahead)
    ahead.close()
    assert out == list(range(12))


def test_arrays_and_images_count_towards_the_ram_limit():
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image").new("RGB", (20, 10))
    rows = [{"image": image, "audio": np.zeros(50, np.float32), "raw": b"12345", "text": "ab"}]
    assert prefetch._host_bytes(rows) == 20 * 10 * 3 + 200 + 5 + 2
    assert prefetch._host_bytes({"x": torch.zeros(3, 4), "n": 1, "none": None}) == 48


def test_batches_that_grow_shorten_the_queue(monkeypatch):
    psutil = pytest.importorskip("psutil")
    memory = type("M", (), {"available": 16000 * 10})
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)
    sizes = [1000] * 8 + [2000] * 6 + [8000] * 6
    run = prefetch._Run("on", 4)
    ahead = prefetch.BatchesAhead(iter([{"x": torch.zeros(n)} for n in sizes]), run)
    taken, queued = [], []
    for batch in ahead:
        taken.append(len(batch["x"]))
        ahead.wait_idle()
        queued.append(sum(4 * len(b["x"]) for b in ahead._ready if isinstance(b, dict)))
    ahead.close()
    assert taken == sizes and queued[2] == 16000
    assert max(queued) <= 16000 + 32000  # the batch that shows the growth is already built
    assert queued[-6:] == [0] * 6


def test_only_one_step_ahead_and_nothing_for_a_step_that_never_comes(make):
    collator, log, taken = Collator(), Log(), []
    log.after = lambda state: taken.append((state.global_step, len(collator.seen)))
    trainer = make("1", Rows(200), collator, log, max_steps = 6)
    trainer.train()
    assert all(built <= 3 * step + 1 + 3 for step, built in taken)
    assert max(built - 3 * step for step, built in taken) == 4
    assert len(collator.seen) == 3 * 6 + 1


def test_auto_starts_only_when_steps_wait(make, monkeypatch):
    monkeypatch.setattr(prefetch, "_wanted", lambda trainer: "auto")
    fast, slow = Collator(), Collator(0.02)
    for collator in (fast, slow):
        make("auto", Rows(60), collator, num_train_epochs = 1).train()
    assert fast.threads == {True}
    assert slow.threads == {True, False}


def test_auto_leaves_cpu_training_and_worker_processes_alone(make, monkeypatch):
    monkeypatch.setenv("UNSLOTH_BATCH_PREFETCH", "auto")
    trainer = make("auto")
    assert prefetch._wanted(trainer) is None
    monkeypatch.setenv("UNSLOTH_BATCH_PREFETCH", "1")
    assert prefetch._wanted(trainer) == "on"
    trainer.args.dataloader_num_workers = 2
    assert prefetch._wanted(trainer) is None


def test_little_free_ram_means_fewer_batches(monkeypatch):
    psutil = pytest.importorskip("psutil")
    batch = {"x": torch.zeros(1000)}
    for free, depth, engaged in ((10**9, 4, True), (2 * 4000 * 10, 2, True), (4000, 0, False)):
        monkeypatch.setattr(
            psutil, "virtual_memory", lambda free = free: type("M", (), {"available": free})
        )
        run = prefetch._Run("on", 4)
        run.note_inline(0.1, batch, False)
        run.note_inline(0.1, batch, False)
        assert (run.depth, run.engaged) == (depth, engaged)


def test_an_idle_thread_ends_and_starts_again(monkeypatch):
    monkeypatch.setattr(prefetch, "IDLE_SECONDS", 0.05)
    run = prefetch._Run("on", 2)
    ahead = prefetch.BatchesAhead(iter(range(9)), run)
    out = [next(ahead) for _ in range(4)]
    ahead.wait_idle()
    time.sleep(0.5)
    assert not alive()
    out += list(ahead)
    assert out == list(range(9))
    with pytest.raises(StopIteration):
        next(ahead)
    run.close()


def test_the_last_part_of_a_collator_runs_when_the_batch_is_taken():
    class Finishing(Collator):
        finished = set()

        def __call__(self, rows):
            batch = super().__call__(rows)
            return (
                batch if prefetch.finished_by_trainer(self) else self._unsloth_finish_batch(batch)
            )

        def _unsloth_finish_batch(self, batch):
            self.finished.add(threading.current_thread() is threading.main_thread())
            return {**batch, "done": True}

    collator = Finishing()

    class Outer:
        data_collator = collator

        def __call__(self, rows):
            return self.data_collator(rows)

    loader = torch.utils.data.DataLoader(Rows(), batch_size = 2, collate_fn = Outer())
    run = prefetch._Run("on", 3)
    assert prefetch.attach(loader, run)
    assert all(batch["done"] for batch in loader)
    run.close()
    prefetch.detach(loader)
    assert collator.finished == {True} and collator.threads == {True, False}
    assert "_get_iterator" not in vars(loader)


def _mixed_up_rows(tokenizer):
    texts, wrong, stop = ["a b c", "a"], [], threading.Event()

    def call(lengths, **options):
        try:
            rows = tokenizer(texts, **options)["input_ids"]
            tokenizer.decode(rows[0])
            if tuple(map(len, rows)) != lengths:
                wrong.append(rows)
        except RuntimeError as error:
            wrong.append(error)

    def other():
        while not stop.is_set():
            call((8, 8), padding = "max_length", max_length = 8)

    thread = threading.Thread(target = other)
    thread.start()
    for _ in range(60):
        call((3, 1))
    stop.set()
    thread.join()
    return len(wrong)


def test_a_tokenizer_shared_with_the_thread_keeps_each_calls_settings(monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    cls = transformers.PreTrainedTokenizerFast
    for name in ("_batch_encode_plus", "_encode_plus", "_decode"):
        if hasattr(cls, name):
            method = getattr(cls, name)  # an earlier test may have guarded it already
            monkeypatch.setattr(
                cls,
                name,
                getattr(method, "__wrapped__", method)
                if getattr(method, "_unsloth_one_at_a_time", False)
                else method,
            )
    original = cls.set_truncation_and_padding

    def slow(self, *args, **kwargs):
        original(self, *args, **kwargs)
        time.sleep(0.001)

    monkeypatch.setattr(cls, "set_truncation_and_padding", slow)
    model = tokenizers.models.WordLevel({"[PAD]": 0, "a": 1, "b": 2, "c": 3}, unk_token = "[PAD]")
    inner = tokenizers.Tokenizer(model)
    inner.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = cls(tokenizer_object = inner, pad_token = "[PAD]")
    assert _mixed_up_rows(tokenizer) > 0
    prefetch.guard_tokenizers()
    prefetch.guard_tokenizers()
    assert _mixed_up_rows(tokenizer) == 0
