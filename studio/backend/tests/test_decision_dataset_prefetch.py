# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import subprocess
import sys
import textwrap
import time
from contextvars import ContextVar
from pathlib import Path
from queue import Queue
from threading import Event, current_thread
from types import ModuleType, SimpleNamespace

import pytest
from own_thread_clock import patch_own_clock

try:
    from ._muon_stand_in import use_muon_stand_in
except ImportError:
    from _muon_stand_in import use_muon_stand_in

from core.training import decision_trainer as decision
from utils.account_context import (
    OWNER,
    AccountContext,
    bind_account,
    current_account_id,
    reset_account,
    run_as,
)


def _no_stop():
    return None


def test_prefetch_keeps_account_and_scoped_resource_context(monkeypatch):
    resource_scope = ContextVar("decision_test_resources", default = None)
    expected = ([{"state": "example"}], None)
    calls = []

    def load(config, should_stop, status, warn):
        calls.append((current_account_id(), resource_scope.get(), current_thread()))
        assert config is configuration
        return expected

    monkeypatch.setattr(decision, "_load_rows", load)
    configuration = {"dataset_revision": "pinned-sha", "require_exact_resume_resources": True}
    account = bind_account(AccountContext("alice", "Alice"))
    scope = resource_scope.set("private-snapshot")
    try:
        with decision._DecisionRows(
            configuration, lambda: False, lambda _m: None, lambda _m: None
        ) as rows:
            assert rows.result(_no_stop) is expected
            assert rows.result(_no_stop) is expected
    finally:
        reset_account(account)
        resource_scope.reset(scope)
    assert len(calls) == 1
    assert calls[0][:2] == ("alice", "private-snapshot")
    assert calls[0][2] is not current_thread()
    assert not calls[0][2].is_alive()


def test_prefetch_delivers_dataset_error_in_foreground(monkeypatch):
    failure = PermissionError("private dataset access refused")

    def load(*_a):
        raise failure

    monkeypatch.setattr(decision, "_load_rows", load)
    with decision._DecisionRows({}, lambda: False, lambda _m: None, lambda _m: None) as rows:
        with pytest.raises(PermissionError) as caught:
            rows.result(_no_stop)
    assert caught.value is failure


def test_stop_cancels_acquisition_and_mutes_late_notifications(monkeypatch):
    started, stop, closed = Event(), Event(), Event()
    events, callback, threads = [], {}, []

    def load(config, should_stop, status, warn):
        threads.append(current_thread())
        callback.update(status = status, warn = warn)
        started.set()
        while not should_stop():
            stop.wait(0.01)
        try:
            status("late dataset update")
            warn("late dataset warning")
            raise decision._Stopped("Training cancelled")
        finally:
            closed.set()

    def check_stop():
        if stop.is_set():
            raise decision._Stopped("Training cancelled")

    monkeypatch.setattr(decision, "_load_rows", load)
    with pytest.raises(decision._Stopped, match = "Training cancelled"):
        with decision._DecisionRows({}, stop.is_set, events.append, events.append) as rows:
            assert started.wait(3)
            stop.set()
            rows.result(check_stop)
    assert closed.wait(3)
    assert not threads[0].is_alive()
    events.clear()
    callback["status"]("after close")
    callback["warn"]("after close")
    assert events == []


def test_model_error_cooperatively_closes_dataset_task(monkeypatch):
    started, cleaned = Event(), Event()

    def load(config, should_stop, status, warn):
        started.set()
        while not should_stop():
            cleaned.wait(0.01)
        cleaned.set()
        return [], None

    monkeypatch.setattr(decision, "_load_rows", load)
    with pytest.raises(RuntimeError, match = "model failed"):
        with decision._DecisionRows({}, lambda: False, lambda _m: None, lambda _m: None):
            assert started.wait(3)
            raise RuntimeError("model failed")
    assert cleaned.is_set()


@pytest.fixture
def fake_decision_runtime(monkeypatch):
    from core import import_guards
    from core.systemone import laya_runtime

    monkeypatch.setenv("HF_TOKEN", "fixture-token")
    monkeypatch.setattr(import_guards, "ensure_real_packages", lambda *_a: None)
    monkeypatch.setattr(laya_runtime, "_checkpoint_dir", lambda *_a: "local-checkpoint")
    model = SimpleNamespace(rows_problem = lambda *_a: None)
    unsloth = ModuleType("unsloth")
    unsloth.DecisionTrainer = object
    unsloth.FastDecisionModel = model
    unsloth.is_bfloat16_supported = lambda: False
    monkeypatch.setitem(sys.modules, "unsloth", unsloth)
    use_muon_stand_in(monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    transformers = ModuleType("transformers")
    transformers.TrainingArguments = object
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    trainer = ModuleType("core.training.trainer")
    trainer._drop_hf_stdout_callbacks = lambda *_a: None
    trainer._hf_stdout_progress_disabled = lambda: True
    trainer._set_wandb_env = lambda *_a: None
    trainer.normalize_gradient_checkpointing = lambda value: value
    monkeypatch.setitem(sys.modules, "core.training.trainer", trainer)
    worker = ModuleType("core.training.worker")
    worker._create_embedding_progress_callback = lambda *_a, **_kw: None
    worker._download_decision_checkpoint = lambda *_a: None
    worker._emit_output_dir = lambda *_a: None
    worker._emit_resource_provenance = lambda *_a, **_kw: True
    worker._send_status = lambda events, message: events.put({"type": "status", "message": message})
    worker._start_worker_stop_poller = lambda *_a: None
    worker._worker_hf_token = lambda config: config.get("hf_token")
    monkeypatch.setitem(sys.modules, "core.training.worker", worker)
    return model, worker


@pytest.mark.parametrize("layout", ["llm", "clef", "laya"])
def test_raw_rows_overlap_checkpoint_and_model_load_but_preparation_waits(
    fake_decision_runtime, monkeypatch, layout
):
    model_api, worker = fake_decision_runtime
    raw_started, model_started, model_ready = Event(), Event(), Event()
    train_rows, eval_rows = [{"state": "train"}], [{"state": "eval"}]
    seen = []
    model, tokenizer = object(), object()
    events = Queue()
    config = {
        "model_name": "example/decision",
        "decision_layout": layout,
        "training_type": "Full Finetuning",
        "random_seed": 7,
        "gradient_checkpointing": "none",
        "hf_token": "job-token",
    }

    def load_rows(cfg, should_stop, status, warn):
        assert cfg is config
        assert not should_stop()
        seen.append("rows")
        status("dataset download must not replace model status")
        raw_started.set()
        assert model_started.wait(3), "row acquisition must overlap the model load"
        return train_rows, eval_rows

    def download(queue, cfg):
        assert raw_started.wait(3), "dataset IO must begin before checkpoint download finishes"
        seen.append("checkpoint")

    def load_model(*_a, **_kw):
        assert raw_started.wait(3)
        assert all(
            event.get("message") != "dataset download must not replace model status"
            for event in events.queue
        )
        model_started.set()
        model_ready.set()
        seen.append("model")
        return model, tokenizer

    class ReachedBuild(Exception):
        pass

    def build(rows, tok, loaded_model, validate):
        assert model_ready.is_set()
        assert rows == train_rows and tok is tokenizer and loaded_model is model
        assert seen.count("rows") == 1
        raise ReachedBuild

    monkeypatch.setattr(decision, "_load_rows", load_rows)
    worker._download_decision_checkpoint = download
    model_api.from_pretrained = load_model
    model_api.build_dataset = build
    with pytest.raises(ReachedBuild):
        decision._run(events, Queue(), config, "unused-output")
    messages = [event.get("message") for event in events.queue]
    if "dataset download must not replace model status" in messages:
        assert messages.index("dataset download must not replace model status") > messages.index(
            "Loading dataset..."
        )
    assert messages[-1] == "Preparing decision rows..."


def _decision_config(**overrides):
    return {
        "model_name": "example/decision",
        "decision_layout": "clef",
        "training_type": "Full Finetuning",
        "random_seed": 7,
        "gradient_checkpointing": "none",
        **overrides,
    }


def _checkpoint_training_config(base, **overrides):
    return _decision_config(
        model_name = str(base),
        batch_size = 1,
        gradient_accumulation_steps = 1,
        num_epochs = 1,
        max_steps = 8,
        learning_rate = 0.01,
        weight_decay = 0.0,
        lr_scheduler_type = "cosine",
        optim = "adamw_torch",
        warmup_steps = 0,
        warmup_ratio = 0.0,
        max_grad_norm = None,
        eval_steps = 0,
        enable_wandb = False,
        **overrides,
    )


@pytest.mark.parametrize(
    ("layout", "mlx", "interval", "expected_strategy", "repo"),
    [
        ("clef", False, 4, "steps", None),
        ("clef", False, 4, "steps", "example/clef"),
        ("clef", False, 0, "no", None),
        ("clef", True, 4, "no", None),
        ("laya", False, 4, "no", None),
    ],
)
def test_worker_uses_clef_checkpoint_settings(
    fake_decision_runtime, monkeypatch, tmp_path, layout, mlx, interval, expected_strategy, repo
):
    from core.training import provenance, resume

    model_api, worker = fake_decision_runtime
    captured = {}

    class ReachedTrain(Exception):
        pass

    class Trainer:
        def __init__(self, *, args, **_kwargs):
            captured.update(vars(args))

        def train(self, **kwargs):
            captured["train_kwargs"] = kwargs
            raise ReachedTrain

    def load_model(path, **_kwargs):
        captured["load_path"] = path
        return object(), object()

    monkeypatch.setattr(decision, "_is_mlx", lambda: mlx)
    monkeypatch.setattr(decision, "_load_rows", lambda *_args: ([{"state": "fixture"}], None))
    monkeypatch.setattr(resume, "checked_resume_checkpoint", lambda path: path)
    sys.modules["torch"].cuda = SimpleNamespace(is_available = lambda: False)
    sys.modules["transformers"].TrainingArguments = SimpleNamespace
    sys.modules["unsloth"].DecisionTrainer = Trainer
    model_api.from_pretrained = load_model
    model_api.build_dataset = lambda *_a: (
        [{"state": "fixture"}],
        {"json_text_states": 0, "skipped": 0},
    )
    model_api.split_holdout = lambda items, _seed: (items, [])
    checkpoint = str(tmp_path / "checkpoint-4") if expected_strategy == "steps" else None
    config = _checkpoint_training_config(
        tmp_path,
        decision_layout = layout,
        save_steps = interval,
        save_total_limit = 3,
        resume_from_checkpoint = checkpoint,
    )
    if repo:
        snapshot = str(tmp_path / "pinned-snapshot")
        config.update(model_name = repo, model_snapshot_path = snapshot)
        monkeypatch.setattr(
            provenance,
            "exact_model_snapshot_path",
            lambda path, name: path if name == repo else None,
        )
        worker._download_decision_checkpoint = lambda *_args: pytest.fail(
            "resume must use the pinned snapshot"
        )

    with pytest.raises(ReachedTrain):
        decision._run(Queue(), Queue(), config, str(tmp_path))

    assert captured["save_strategy"] == expected_strategy
    assert captured["train_kwargs"].get("resume_from_checkpoint") == checkpoint
    if expected_strategy == "steps":
        assert (captured["save_steps"], captured["save_total_limit"]) == (interval, 3)
    if repo:
        assert captured["load_path"] == snapshot


def test_decision_worker_restores_optimizer_schedule_and_rng(request, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    model_api, worker = request.getfixturevalue("fake_decision_runtime")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    class TinyTrainer(transformers.Trainer):
        def __init__(self, *, head_learning_rate, **kwargs):
            assert head_learning_rate is None
            super().__init__(**kwargs)

    sys.modules["unsloth"].DecisionTrainer = TinyTrainer
    sys.modules["unsloth.optimizers.muon"].build_training_args = (
        lambda args_cls, **options: args_cls(use_cpu = True, **options)
    )

    class ToyDecisionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decision_config = {}
            self.head = torch.nn.Sequential(torch.nn.Dropout(0.25), torch.nn.Linear(2, 1))

        def forward(self, features, labels):
            logits = self.head(features).squeeze(-1)
            return {"loss": (logits - labels).square().mean()}

        def save_pretrained_merged(self, *_args):
            pass

    class Interrupted(Exception):
        pass

    rows = [{"features": [i / 10, 1.0], "labels": i / 10} for i in range(16)]
    monkeypatch.setattr(decision, "_is_mlx", lambda: False)
    monkeypatch.setattr(decision, "_load_rows", lambda *_args: (rows, None))
    model_api.build_dataset = lambda data, *_args: (
        list(data),
        {"json_text_states": 0, "skipped": 0},
    )
    model_api.split_holdout = lambda items, _seed: (items, [])

    def run(
        output,
        *,
        interrupt = False,
        resume = None,
    ):
        torch.manual_seed(19)
        model = ToyDecisionModel()
        trace = []

        class RecordTraining(transformers.TrainerCallback):
            def on_log(
                self,
                args,
                state,
                control,
                logs = None,
                **kwargs,
            ):
                if logs and "learning_rate" in logs:
                    trace.append((state.global_step, logs["learning_rate"]))

            def on_save(self, args, state, control, **kwargs):
                if interrupt and state.global_step == 4:
                    raise Interrupted

        model_api.from_pretrained = lambda *_a, **_kw: (model, None)
        worker._create_embedding_progress_callback = lambda *_a, **_kw: RecordTraining()
        config = _checkpoint_training_config(
            tmp_path, save_steps = 4, save_total_limit = 2, resume_from_checkpoint = resume
        )
        if interrupt:
            with pytest.raises(Interrupted):
                decision._run(Queue(), Queue(), config, str(output))
        else:
            decision._run(Queue(), Queue(), config, str(output))
        return trace, model.state_dict()

    uninterrupted, reference = run(tmp_path / "reference")
    output = tmp_path / "resumed"
    before, _ = run(output, interrupt = True)
    checkpoint = output / "checkpoint-4"
    assert all(
        (checkpoint / name).is_file() for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth")
    )
    after, resumed = run(output, resume = str(checkpoint))

    assert [step for step, _ in after] == [5, 6, 7, 8]
    assert before + after == uninterrupted
    for name in reference:
        torch.testing.assert_close(resumed[name], reference[name], atol = 0, rtol = 0)


@pytest.mark.parametrize("managed", [True, False])
def test_decision_rows_see_the_managed_decoder_guard(request, monkeypatch, managed):
    from utils.security import dataset_media

    audio = pytest.importorskip("datasets.features.audio").Audio
    request.getfixturevalue("fake_decision_runtime")
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())

    def fallback(*args, **kwargs):
        raise AssertionError("unexpected decode")

    monkeypatch.setattr(audio, "decode_example", fallback)

    def inspect_decoder(*args):
        decoder = audio.decode_example
        assert bool(getattr(decoder, dataset_media._MARK, False)) == managed
        assert getattr(decoder, "__wrapped__", decoder) is fallback
        raise RuntimeError("row acquisition reached")

    monkeypatch.setattr(decision, "_load_rows", inspect_decoder)
    account = AccountContext("a" * 32, "alice") if managed else OWNER
    with pytest.raises(RuntimeError, match = "row acquisition reached"):
        run_as(
            account,
            decision._run,
            Queue(),
            Queue(),
            _decision_config(local_datasets = ["fixture"]),
            "unused-output",
        )


def test_unusable_local_rows_fail_before_the_model_is_touched(fake_decision_runtime, tmp_path):
    model_api, worker = fake_decision_runtime
    touched = []
    dataset = tmp_path / "decisions.jsonl"
    dataset.write_text('{"state": "only a state"}\n', encoding = "utf-8")
    model_api.rows_problem = lambda rows, clef, validate: "row 1 needs state, questions and gold"
    worker._load_embedding_hf_dataset = None
    worker._download_decision_checkpoint = lambda *_a: touched.append("download")
    model_api.from_pretrained = lambda *_a, **_kw: touched.append("load")

    config = _decision_config(local_datasets = [str(dataset)], eval_steps = 0)
    with pytest.raises(ValueError, match = "No usable decisions in the dataset .row 1 needs state"):
        decision._run(Queue(), Queue(), config, "unused-output")
    assert touched == []


def test_unusable_hub_rows_end_a_model_download_in_progress(fake_decision_runtime, monkeypatch):
    model_api, worker = fake_decision_runtime
    downloading, release = Event(), Event()
    loaded = []

    def load_rows(*_a):
        assert downloading.wait(3)
        return [{"state": "only a state"}], None

    def download(*_a):
        downloading.set()
        release.wait(3)

    monkeypatch.setattr(decision, "_load_rows", load_rows)
    model_api.rows_problem = lambda rows, clef, validate: "row 1 has no gold"
    worker._download_decision_checkpoint = download
    model_api.from_pretrained = lambda *_a, **_kw: loaded.append(release.is_set())
    try:
        with pytest.raises(ValueError, match = "row 1 has no gold"):
            decision._run(Queue(), Queue(), _decision_config(), "unused-output")
        assert not release.is_set() and loaded == []
        assert decision._abandoned_downloads[-1].is_alive()
    finally:
        release.set()
        while decision._abandoned_downloads:
            decision._abandoned_downloads.pop().join(3)


# Expected = transformers 5.22.1 TrainingArguments.get_warmup_steps.
@pytest.mark.parametrize(
    "ratio, max_steps, expected",
    [(0.05, 10, 1), (0.03, 15, 1), (0.1, 25, 3), (0.1, 45, 5), (0.15, 30, 5)],
)
def test_warmup_ratio_rounds_up_like_transformers(
    fake_decision_runtime, monkeypatch, ratio, max_steps, expected
):
    model_api, _ = fake_decision_runtime
    seen = {}

    class ReachedArguments(Exception):
        pass

    def training_arguments(**arguments):
        seen.update(arguments)
        raise ReachedArguments

    monkeypatch.setattr(sys.modules["transformers"], "TrainingArguments", training_arguments)
    torch_cuda = SimpleNamespace(is_available = lambda: False)
    monkeypatch.setattr(sys.modules["torch"], "cuda", torch_cuda, raising = False)
    monkeypatch.setattr(decision, "_load_rows", lambda *_a: ([{"state": "row"}], None))
    monkeypatch.setattr(decision, "_is_mlx", lambda: False)
    model_api.from_pretrained = lambda *_a, **_kw: (object(), object())
    model_api.build_dataset = lambda *_a: (
        [{"state": "row"}],
        {"total": 1, "skipped": 0, "reason": None, "json_text_states": 0},
    )
    model_api.split_holdout = lambda items, seed: (items, [])
    config = _decision_config(
        batch_size = 1,
        gradient_accumulation_steps = 1,
        max_steps = max_steps,
        num_epochs = 1,
        learning_rate = 1e-4,
        weight_decay = 0.0,
        lr_scheduler_type = "linear",
        optim = "adamw_torch",
        warmup_steps = None,
        warmup_ratio = ratio,
        max_grad_norm = None,
        eval_steps = None,
        enable_wandb = False,
    )
    with pytest.raises(ReachedArguments):
        decision._run(Queue(), Queue(), config, "unused-output")
    assert seen["warmup_steps"] == expected


def test_json_text_states_warn_before_no_decisions(fake_decision_runtime, monkeypatch):
    model_api, _ = fake_decision_runtime
    train, held_out = [{"state": "[1, 2]"}], [{"state": '{"b": 1, "a": 2}'}] * 2
    monkeypatch.setattr(decision, "_load_rows", lambda *_a: (train, held_out))
    model_api.from_pretrained = lambda *_a, **_kw: (object(), object())

    def build(rows, *_a):
        # Both splits hold JSON text, so the warning counts each.
        counted = len(rows)
        return [], {"total": 1, "skipped": 1, "reason": "does not fit", "json_text_states": counted}

    model_api.build_dataset = build
    events = Queue()
    decision._run(events, Queue(), _decision_config(), "unused-output")
    sent = [event for event in events.queue if event["type"] in ("warning", "error")]
    # Every row stopped fitting, yet the warning that explains why reaches the UI.
    assert [event["type"] for event in sent] == ["warning", "error"]
    assert "states that read differently from the object they hold: 3." in sent[0]["message"]


def test_an_abandoned_download_does_not_hold_the_worker_open(tmp_path):
    script = textwrap.dedent(
        """
        import multiprocessing, threading, time
        from concurrent.futures import ThreadPoolExecutor
        from core.training import decision_trainer, worker

        def download():
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(time.sleep, [30] * 4))

        thread = threading.Thread(target = download, daemon = True)
        thread.start()
        decision_trainer._abandoned_downloads.append(thread)
        events = multiprocessing.get_context("spawn").Queue()
        events.put({"type": "error", "error": "bad rows"})
        # The in-process MLX adapter: a plain queue, or any call off the main thread, must return.
        import queue
        worker._end_abandoned_decision_download(queue.Queue())
        caller = threading.Thread(target = worker._end_abandoned_decision_download, args = (events,))
        caller.start()
        caller.join()
        print("host survived", flush = True)
        worker._end_abandoned_decision_download(events)
        """
    )
    backend = Path(__file__).resolve().parents[1]
    started = time.monotonic()
    # A file, not a pipe: the queue's resource tracker would hold a pipe open past the child.
    log = tmp_path / "child.log"
    with log.open("w") as out:
        proc = subprocess.Popen(
            [sys.executable, "-c", script], cwd = backend, stdout = out, stderr = subprocess.STDOUT
        )
        try:
            returncode = proc.wait(timeout = 25)
        finally:
            proc.kill()
    assert returncode == 0, log.read_text()[-2000:]
    assert "host survived" in log.read_text()
    assert time.monotonic() - started < 25


def test_a_bad_jsonl_line_names_its_file_and_line(tmp_path):
    good = json.dumps({"state": "fine"})
    dataset = tmp_path / "decisions.jsonl"
    dataset.write_text(f"{good}\n\n{good}\n{{broken\n", encoding = "utf-8")
    with pytest.raises(ValueError, match = r"Invalid JSON at decisions\.jsonl:4: "):
        decision._read_local_rows([str(dataset)], None, _no_stop)


def test_an_empty_jsonl_shard_beside_real_rows_is_skipped(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps({"state": "fine"}) + "\n", encoding = "utf-8")
    (tmp_path / "b.jsonl").write_text("", encoding = "utf-8")
    (tmp_path / "c.jsonl").write_text("\n", encoding = "utf-8")
    rows = decision._read_local_rows([str(tmp_path)], None, _no_stop)
    assert rows == [{"state": "fine"}]


def test_a_bad_line_in_an_upload_names_the_file_as_it_was_uploaded(tmp_path):
    dataset = tmp_path / f"{'a1' * 16}_decisions.jsonl"
    dataset.write_text('{"state": "fine"}\n{broken\n', encoding = "utf-8")
    with pytest.raises(ValueError, match = r"Invalid JSON at decisions\.jsonl:2: "):
        decision._read_local_rows([str(dataset)], None, _no_stop)


def test_a_bad_first_line_and_a_pretty_printed_file_report_the_real_line(tmp_path):
    first = tmp_path / "first.jsonl"
    first.write_text('{broken\n{"state": "fine"}\n', encoding = "utf-8")
    pretty = tmp_path / "pretty.json"
    pretty.write_text('[\n  {"state": "fine"},\n  {"state": }\n]\n', encoding = "utf-8")
    with pytest.raises(ValueError, match = r"first\.jsonl:1: "):
        decision._read_local_rows([str(first)], None, _no_stop)
    with pytest.raises(ValueError, match = r"pretty\.json:3: "):
        decision._read_local_rows([str(pretty)], None, _no_stop)


def test_prefetch_keeps_strict_cached_splits_bounds_revision_and_token(monkeypatch):
    import importlib
    from utils.datasets import cache_safe

    worker = importlib.import_module("core.training.worker")
    reads = []
    config = {
        "hf_dataset": "org/decisions",
        "dataset_snapshot_path": "/verified/cache",
        "dataset_revision": "pinned-commit",
        "require_exact_resume_resources": True,
        "train_split": "train",
        "eval_split": "validation",
        "eval_steps": 0.1,
        "dataset_slice_start": 8,
        "dataset_slice_end": 32,
        "random_seed": 7,
        "hf_token": "test-job-token",
    }

    def cached(
        cfg,
        split,
        token,
        *,
        row_limit = None,
    ):
        reads.append(
            (
                split,
                row_limit,
                cfg["dataset_revision"],
                token,
                cfg["require_exact_resume_resources"],
            )
        )
        return [{"state": str(i)} for i in range(33 if split == "train" else 10)]

    monkeypatch.setattr(worker, "_load_cached_dataset_for_config", cached)
    monkeypatch.setattr(
        cache_safe,
        "load_dataset_cache_safe",
        lambda *_a, **_kw: pytest.fail("strict cache must not read the network"),
    )
    with decision._DecisionRows(config, lambda: False, lambda _m: None, lambda _m: None) as pending:
        rows, held = pending.result(_no_stop)
    assert [row["state"] for row in rows] == [str(i) for i in range(8, 33)]
    assert len(held) == 10
    assert reads == [
        ("train", 33, "pinned-commit", "test-job-token", True),
        ("validation", None, "pinned-commit", "test-job-token", True),
    ]


def test_prefetch_strict_missing_snapshot_never_falls_back_to_hub(monkeypatch):
    import importlib
    from utils.datasets import cache_safe

    worker = importlib.import_module("core.training.worker")
    monkeypatch.setattr(worker, "_load_cached_dataset_for_config", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        cache_safe,
        "load_dataset_cache_safe",
        lambda *_a, **_kw: pytest.fail("strict cache must not read the network"),
    )
    config = {
        "hf_dataset": "org/decisions",
        "dataset_snapshot_path": "/missing/cache",
        "dataset_revision": "pinned-commit",
        "require_exact_resume_resources": True,
        "train_split": "train",
        "eval_steps": 0,
        "random_seed": 7,
    }
    with decision._DecisionRows(config, lambda: False, lambda _m: None, lambda _m: None) as pending:
        with pytest.raises(FileNotFoundError, match = "exact cached dataset split 'train'"):
            pending.result(_no_stop)


def _frontend_regex(name):
    import re
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "frontend/src/features/studio/preparation-progress.ts"
    ).read_text(encoding = "utf-8")
    pattern, flags = re.search(rf"const {name} =\s*/(.+)/(\w*);", source).groups()
    return re.compile(pattern.replace("(?<", "(?P<"), re.I if "i" in flags else 0)


def test_preparing_rows_reports_counted_dataset_progress(monkeypatch):
    clock = iter(range(0, 10_000, 2))
    patch_own_clock(monkeypatch, decision.time, "monotonic", lambda: next(clock))
    messages, stops = [], []
    rows = decision._ProgressRows(
        [{"state": i} for i in range(5)],
        "Preparing decision rows",
        messages.append,
        lambda: stops.append(1),
    )

    assert (
        list(rows) == [{"state": i} for i in range(5)]
        and len(rows) == 5
        and rows[2] == {"state": 2}
    )
    assert len(stops) == 5
    assert messages[0] == "Preparing decision rows 0% (0/5)"
    assert messages[-1] == "Preparing decision rows 100% (5/5)"
    counted, dataset = (
        _frontend_regex("COUNTED_PREPARATION_RE"),
        _frontend_regex("DATASET_PREPARATION_RE"),
    )
    for message in messages + ["Preparing evaluation rows 50% (1,000/2,000)"]:
        groups = counted.match(message).groupdict()
        assert dataset.search(groups["label"])
        assert int(groups["current"].replace(",", "")) <= int(groups["total"].replace(",", ""))
    assert dataset.search("Preparing decision rows...")
    assert (
        list(decision._ProgressRows([], "Preparing decision rows", messages.append, _no_stop)) == []
    )


def test_stop_while_preparing_rows_ends_the_read():
    def stop():
        raise decision._Stopped("Training cancelled")

    with pytest.raises(decision._Stopped):
        list(
            decision._ProgressRows([{"state": 1}], "Preparing decision rows", lambda _m: None, stop)
        )
