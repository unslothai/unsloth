# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Trainer, TrainingArguments

from core.training import early_stopping as es
from core.training.early_stopping import attach_early_stopping, early_stopping_patience

# These need unsloth_zoo, which CI installs only for a later step that reruns this file.
needs_unsloth = pytest.mark.skipif(
    importlib.util.find_spec("unsloth_zoo") is None,
    reason = "imports unsloth, which needs unsloth_zoo",
)


class _Line(nn.Module):
    """y = w, so loss is (w - target)^2 and the data fully determines the step direction."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x,
        labels = None,
    ):
        pred = self.w.expand_as(x)
        return {"loss": ((pred - labels) ** 2).mean(), "logits": pred}


class _Rows(torch.utils.data.Dataset):
    def __init__(
        self,
        target,
        n = 8,
    ):
        self.target, self.n = target, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"x": torch.ones(1), "labels": torch.full((1,), float(self.target))}


def _trainer(
    tmp_path,
    *,
    eval_target = -1.0,
    max_steps = 20,
    eval_dataset = True,
    **args,
):
    # Training pulls w to +1; eval_target -1 worsens eval loss each step, +1 improves it.
    config = dict(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 2,
        learning_rate = 0.05,
        max_steps = max_steps,
        eval_strategy = "steps",
        eval_steps = 1,
        save_strategy = "no",
        logging_steps = 1,
        report_to = "none",
        use_cpu = True,
        lr_scheduler_type = "constant",
        optim = "sgd",
        disable_tqdm = True,
    )
    config.update(args)
    return Trainer(
        model = _Line(),
        args = TrainingArguments(**config),
        train_dataset = _Rows(1.0),
        eval_dataset = _Rows(eval_target) if eval_dataset else None,
    )


def _w_after_steps(tmp_path, steps):
    trainer = _trainer(tmp_path / f"ref{steps}", max_steps = steps, eval_strategy = "no")
    trainer.train()
    return trainer.model.w.item()


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, 0),
        (0, 0),
        (3, 3),
        ("4", 4),
        (2.9, 2),
        (True, 0),
        (-1, 0),
        (float("nan"), 0),
        (float("inf"), 0),
        ("abc", 0),
        (10**9, es.MAX_EARLY_STOPPING_PATIENCE),
    ],
)
def test_patience_coercion(value, expected):
    assert early_stopping_patience(value) == expected


def test_stops_after_patience_and_keeps_the_best_weights(tmp_path):
    trainer = _trainer(tmp_path)
    callback = attach_early_stopping(trainer, 2)
    trainer.train()

    # Step 1 is the best and steps 2 and 3 are worse, which is patience 2.
    assert trainer.state.global_step == 3
    assert callback.stopped_at == 3 and callback.best_step == 1 and callback.restored
    assert trainer.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 1))
    assert trainer.model.w.item() != pytest.approx(_w_after_steps(tmp_path, 3))


def test_improving_run_is_untouched(tmp_path):
    trainer = _trainer(tmp_path, eval_target = 1.0, max_steps = 6)
    callback = attach_early_stopping(trainer, 2)
    trainer.train()

    assert trainer.state.global_step == 6
    assert callback.stopped_at is None and not callback.restored and callback.best_step == 6
    assert trainer.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 6))


def test_run_ending_on_worse_evals_still_saves_the_best(tmp_path):
    trainer = _trainer(tmp_path, max_steps = 3)
    callback = attach_early_stopping(trainer, 5)
    trainer.train()

    assert trainer.state.global_step == 3 and callback.stopped_at is None
    assert callback.restored and callback.best_step == 1
    assert trainer.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 1))


def test_off_or_without_evaluation_adds_nothing(tmp_path):
    for trainer, value in [
        (_trainer(tmp_path / "a"), 0),
        (_trainer(tmp_path / "b"), None),
        (_trainer(tmp_path / "c", eval_dataset = False, eval_strategy = "no"), 3),
        (_trainer(tmp_path / "d", eval_strategy = "no"), 3),
    ]:
        before = list(trainer.callback_handler.callbacks)
        assert attach_early_stopping(trainer, value) is None
        assert trainer.callback_handler.callbacks == before


def _feed(callback, losses):
    class _State:
        global_step = 0

    class _Control:
        should_training_stop = False

    state, control = _State(), _Control()
    for step, loss in enumerate(losses, start = 1):
        state.global_step = step
        callback.on_evaluate(None, state, control, metrics = {"eval_loss": loss})
    return control


def test_nan_eval_loss_counts_against_patience():
    callback = es.create_early_stopping_callback(2)
    control = _feed(callback, [1.0, float("nan"), float("nan")])
    assert control.should_training_stop and callback.best_loss == 1.0 and callback.stopped_at == 3


def test_a_nan_first_eval_never_becomes_the_best():
    callback = es.create_early_stopping_callback(2)
    control = _feed(callback, [float("nan"), 0.9, 0.8])
    assert not control.should_training_stop
    assert callback.best_loss == 0.8 and callback.best_step == 3 and callback.bad_evals == 0
    assert not math.isnan(callback.best_loss)


def test_a_user_stop_keeps_the_current_weights(tmp_path):
    # Stop-and-save writes this step's optimizer state, so the weights must match it.
    from transformers import TrainerCallback

    class _UserStop(TrainerCallback):
        def on_evaluate(self, args, state, control, **kwargs):
            if state.global_step == 2:
                control.should_training_stop = True

    trainer = _trainer(tmp_path)
    callback = attach_early_stopping(trainer, 5)
    trainer.add_callback(_UserStop())
    trainer.train()

    assert (
        trainer.state.global_step == 2 and callback.bad_evals == 1 and callback.stopped_at is None
    )
    assert not callback.restored
    assert trainer.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 2))


def test_large_best_weights_are_saved_to_disk_and_restored(tmp_path, monkeypatch):
    from transformers import TrainerCallback

    monkeypatch.setattr(es, "MAX_BEST_WEIGHTS_BYTES", 0)
    seen = {}

    class ObserveSnapshots(TrainerCallback):
        def on_evaluate(self, args, state, control, **kwargs):
            seen[state.global_step] = list(tmp_path.glob(".studio-early-stopping-*"))

    # eval_target 0.1: eval loss improves over steps 1-2, then worsens at 3 and 4.
    trainer = _trainer(tmp_path, eval_target = 0.1)
    callback = attach_early_stopping(trainer, 2)
    trainer.add_callback(ObserveSnapshots())
    trainer.train()

    assert trainer.state.global_step == 4 and callback.stopped_at == 4 and callback.best_step == 2
    assert callback.restored
    assert len(seen[1]) == 1 and len(seen[2]) == 1 and seen[2][0] != seen[1][0]
    assert trainer.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 2))
    assert trainer.model.w.item() != pytest.approx(_w_after_steps(tmp_path, 1))
    assert not list(tmp_path.glob(".studio-early-stopping-*"))


def test_non_zero_ddp_rank_skips_disk_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(es, "MAX_BEST_WEIGHTS_BYTES", 0)
    args = SimpleNamespace(output_dir = str(tmp_path), process_index = 1, world_size = 2)
    state = SimpleNamespace(global_step = 1, max_steps = 3, is_world_process_zero = False)
    model = _Line()
    callback = es.create_early_stopping_callback(2)
    callback.on_evaluate(args, state, None, metrics = {"eval_loss": 1.0}, model = model)
    assert callback._best_weights is None
    assert not list(tmp_path.glob(".studio-early-stopping-*"))

    with torch.no_grad():
        model.w.fill_(5.0)
    state.global_step = 3
    callback.on_train_end(args, state, None, model = model)
    assert not callback.restored and not callback.restore_failed and model.w.item() == 5.0


def test_mapped_best_weights_are_released_before_the_snapshot_is_deleted(tmp_path, monkeypatch):
    # Windows cannot delete a file while a tensor still maps it.
    import weakref

    monkeypatch.setattr(es, "MAX_BEST_WEIGHTS_BYTES", 0)
    mapped = []
    load, close = es._DiskBestWeights.load, es._DiskBestWeights.close

    def tracked_load(self):
        weights = load(self)
        mapped.extend(weakref.ref(value) for value in weights.values())
        return weights

    def checked_close(self):
        assert all(ref() is None for ref in mapped)
        close(self)

    monkeypatch.setattr(es._DiskBestWeights, "load", tracked_load)
    monkeypatch.setattr(es._DiskBestWeights, "close", checked_close)
    trainer = _trainer(tmp_path)
    callback = attach_early_stopping(trainer, 2)
    trainer.train()

    assert mapped and callback.restored and not callback.restore_failed
    assert not list(tmp_path.glob(".studio-early-stopping-*"))


def test_request_model_accepts_and_validates_patience():
    from pydantic import ValidationError

    from models.training import TrainingStartRequest

    base = dict(model_name = "x", format_type = "auto", hf_dataset = "a/b", training_type = "LoRA/QLoRA")
    assert TrainingStartRequest(**base).early_stopping_patience == 0
    assert TrainingStartRequest(**base, early_stopping_patience = 3).early_stopping_patience == 3
    for bad in (True, -1, 2.5, 1001):
        with pytest.raises(ValidationError):
            TrainingStartRequest(**base, early_stopping_patience = bad)


def test_worker_config_carries_patience():
    from core.training.training import _build_training_worker_config

    assert _build_training_worker_config({"model_name": "m"})["early_stopping_patience"] == 0
    config = _build_training_worker_config({"model_name": "m", "early_stopping_patience": 4})
    assert config["early_stopping_patience"] == 4


def test_mlx_worker_hands_patience_to_zoo_only_when_it_can_take_it():
    # Forwarding is gated on the fields so an older unsloth-zoo still constructs its config.
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "core" / "training" / "worker.py").read_text(
        encoding = "utf-8"
    )
    gate = source.index('"early_stopping_patience" in _supported_fields')
    block = source[gate : source.index('if "append_eos" in _supported_fields:', gate)]
    assert '"load_best_model_at_end" in _supported_fields' in block
    assert "if patience and eval_dataset is not None and eval_steps_value > 0:" in block
    assert 'mlx_config_kwargs["early_stopping_patience"] = patience' in block
    assert 'mlx_config_kwargs["load_best_model_at_end"] = True' in block
    assert source.index("mlx_config_kwargs = dict(") < gate < source.index("trainer = MLXTrainer(")


def test_mlx_manual_stop_turns_off_the_best_adapter_restore():
    # Zoo restores best adapters before the stop checkpoint; a manual stop must keep current ones.
    import queue
    import time
    import types

    from core.training import worker

    stop_queue = queue.Queue()
    _, _, trainer_ref, _, stop_thread = worker._start_mlx_stop_poller(stop_queue)
    trainer = types.SimpleNamespace(
        stop_requested = False, args = types.SimpleNamespace(load_best_model_at_end = True)
    )
    trainer_ref[0] = trainer
    stop_queue.put({"type": "stop", "save": True})
    deadline = time.time() + 5
    while not trainer.stop_requested and time.time() < deadline:
        time.sleep(0.05)
    assert trainer.stop_requested and trainer.args.load_best_model_at_end is False
    stop_queue.put({"type": "stop", "save": False})
    stop_thread.join(timeout = 5)


@needs_unsloth
def test_status_reports_an_early_stop_even_without_a_restore(tmp_path, monkeypatch):
    import types

    from core.training.trainer import UnslothTrainer

    monkeypatch.setattr(es, "MAX_BEST_WEIGHTS_BYTES", 0)

    def disk_full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", disk_full)
    trainer = _trainer(tmp_path)
    callback = attach_early_stopping(trainer, 2)
    trainer.train()
    summary = UnslothTrainer._early_stopping_summary(
        types.SimpleNamespace(_early_stopping = callback)
    )
    assert summary == "Stopped early at step 3. Could not restore the best weights from step 1. "
    assert not list(tmp_path.glob(".studio-early-stopping-*"))
    assert callback._best_weights is None


def test_the_best_weight_copy_is_released_when_not_needed(tmp_path):
    trainer = _trainer(tmp_path, eval_target = 1.0, max_steps = 4)
    callback = attach_early_stopping(trainer, 2)
    trainer.train()
    assert not callback.restored and callback._best_weights is None


def test_a_new_best_refills_the_copy_in_place():
    # A fresh dict per improvement would hold two full copies of the trainable weights.
    callback = es.create_early_stopping_callback(3)
    model = _Line()

    class _State:
        global_step = 1

    callback.on_evaluate(None, _State(), None, metrics = {"eval_loss": 2.0}, model = model)
    first = callback._best_weights["w"]
    with torch.no_grad():
        model.w.fill_(5.0)
    _State.global_step = 2
    callback.on_evaluate(None, _State(), None, metrics = {"eval_loss": 1.0}, model = model)
    assert callback._best_weights["w"] is first and first.item() == 5.0


def test_mlx_early_stop_is_named_in_the_final_status():
    import types

    from core.training import worker

    def finish(early_stopped):
        events = []
        trainer = types.SimpleNamespace(
            distributed_world_size = 1,
            is_main_process = True,
            stop_requested = False,
            _early_stopped = early_stopped,
            save_model = lambda path: None,
        )
        worker._finalize_mlx_training(
            trainer,
            lambda: (False, True),
            "/out",
            lambda: None,
            lambda kind, **payload: events.append((kind, payload)),
            lambda: True,
        )
        return events[-1]

    assert finish(False) == (
        "complete",
        {"output_dir": "/out", "status_message": "Training completed"},
    )
    assert finish(True)[1]["status_message"] == (
        "Training completed (stopped early: eval loss stopped improving)"
    )


@pytest.mark.parametrize(("legacy_sidecar", "disk"), [(False, False), (True, False), (False, True)])
def test_manual_checkpoint_resume_keeps_patience_and_restores_best_weights(
    tmp_path, monkeypatch, legacy_sidecar, disk
):
    from transformers import TrainerCallback

    if disk:
        monkeypatch.setattr(es, "MAX_BEST_WEIGHTS_BYTES", 0)
    stopped = False

    class StopAfterSecondSave(TrainerCallback):
        def on_evaluate(self, args, state, control, **kwargs):
            nonlocal stopped
            if state.global_step == 2:
                stopped = True
                control.should_training_stop = True

    original = _trainer(tmp_path, save_steps = 1)
    callback = attach_early_stopping(original, 2, user_stopped = lambda: stopped)
    original.add_callback(StopAfterSecondSave())
    original.train()
    assert original.state.global_step == 2
    original._save_checkpoint(original.model, trial = None)
    callback.save_checkpoint(original.args, original.state)
    callback.release_best_weights()
    assert not list(tmp_path.glob(".studio-early-stopping-*"))
    checkpoint = tmp_path / "checkpoint-2"
    assert [path.name for path in checkpoint.glob("*.safetensors")] == ["model.safetensors"]
    if legacy_sidecar:
        filename = es._EARLY_STOPPING_STATE
        (checkpoint / es._EARLY_STOPPING_DIR / filename).rename(checkpoint / filename)
    assert original.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 2))

    # Trainer rotates checkpoint-2 before on_save. The best weights from step 1 must survive.
    resumed = _trainer(tmp_path, save_strategy = "steps", save_steps = 1, save_total_limit = 1)
    restored = attach_early_stopping(resumed, 2, resume_from_checkpoint = checkpoint)
    resumed.train(resume_from_checkpoint = str(checkpoint))
    assert resumed.state.global_step == 3
    assert not checkpoint.exists()
    assert not list(tmp_path.glob(".studio-early-stopping-*"))
    assert restored.best_step == 1
    assert resumed.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 1))


@pytest.mark.parametrize("disk_full", [False, True])
def test_resume_works_on_a_drive_without_hard_links(tmp_path, monkeypatch, disk_full):
    monkeypatch.setattr(es, "MAX_BEST_WEIGHTS_BYTES", 0)
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    args = SimpleNamespace(output_dir = str(tmp_path), save_total_limit = 1)
    state = SimpleNamespace(global_step = 1, max_steps = 3, is_world_process_zero = True)
    model = _Line()
    callback = es.create_early_stopping_callback(2)
    callback.on_evaluate(args, state, None, metrics = {"eval_loss": 1.0}, model = model)
    state.global_step = 2
    callback.on_save(args, state, None)
    callback.release_best_weights()
    with torch.no_grad():
        model.w.fill_(5.0)

    def refuse(*args):
        raise OSError("refused")

    monkeypatch.setattr(es.os, "link", refuse)
    if disk_full:
        monkeypatch.setattr(es.shutil, "copyfile", refuse)
    resumed = es.create_early_stopping_callback(2, resume_from_checkpoint = checkpoint)
    resumed.on_train_begin(args, state, None, model = model)
    assert len(list(tmp_path.glob(".studio-early-stopping-*"))) == (0 if disk_full else 1)
    if not disk_full:
        shutil.rmtree(checkpoint)
    state.global_step = 3
    resumed.on_train_end(args, state, None, model = model)
    assert resumed.restored and model.w.item() == 0.0
    assert not list(tmp_path.glob(".studio-early-stopping-*"))


@needs_unsloth
def test_pipeline_checkpoint_restores_each_stages_own_weights(tmp_path):
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    for rank in range(2):
        args = SimpleNamespace(
            output_dir = str(tmp_path), process_index = rank, world_size = 2, eval_strategy = "steps"
        )
        state = SimpleNamespace(global_step = 1, max_steps = 3, is_world_process_zero = rank == 0)
        model = nn.ParameterDict({f"stage{rank}": nn.Parameter(torch.tensor([rank + 1.0]))})

        trainer = SimpleNamespace(
            args = args,
            eval_dataset = [0],
            add_callback = lambda _: None,
            _unsloth_pipeline_parallel = object(),
        )
        callback = attach_early_stopping(trainer, 2)
        callback.on_evaluate(args, state, None, metrics = {"eval_loss": 1.0}, model = model)

        state.global_step = 2
        callback.on_save(args, state, None)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()

        resumed = attach_early_stopping(trainer, 2, resume_from_checkpoint = checkpoint)
        resumed.on_train_begin(args, state, None, model = model)
        state.global_step = 3
        resumed.on_train_end(args, state, None, model = model)
        assert resumed.restored
        assert model[f"stage{rank}"].item() == rank + 1.0


def test_checkpoint_keeps_patience_when_weights_cannot_be_serialized(tmp_path):
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    args = SimpleNamespace(output_dir = str(tmp_path))
    state = SimpleNamespace(global_step = 1, max_steps = 3, is_world_process_zero = True)
    weights = torch.sparse_coo_tensor([[0]], [1.0], (2,))
    model = nn.ParameterDict({"weight": nn.Parameter(weights)})
    callback = es.create_early_stopping_callback(2)
    callback.on_evaluate(args, state, None, metrics = {"eval_loss": 1.0}, model = model)
    state.global_step = 2
    callback.on_evaluate(args, state, None, metrics = {"eval_loss": 2.0}, model = model)
    callback.on_save(args, state, None)

    resumed = es.create_early_stopping_callback(2, resume_from_checkpoint = checkpoint)
    resumed.on_train_begin(args, state, None, model = model)
    assert resumed.best_step == 1
    assert resumed.bad_evals == 1
    assert resumed._best_weights is None


@needs_unsloth
def test_fsdp2_resume_restores_shards_after_evaluation(tmp_path):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(reason = "needs a gloo-enabled PyTorch build")
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from unsloth.models.fsdp2_native import _fsdp_api

    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    args = SimpleNamespace(output_dir = str(tmp_path), process_index = 0, world_size = 1)
    state = SimpleNamespace(global_step = 1, max_steps = 3, is_world_process_zero = True)
    dist.init_process_group("gloo", init_method = (tmp_path / "store").as_uri(), rank = 0, world_size = 1)
    try:
        model = nn.Linear(2, 2, bias = False).eval()
        with torch.no_grad():
            model.weight.fill_(2.0)
        _, _, fully_shard = _fsdp_api()
        fully_shard(model, mesh = init_device_mesh("cpu", (1,)), reshard_after_forward = False)

        callback = es.create_early_stopping_callback(2, sharded = True)
        with torch.no_grad():
            model(torch.ones(1, 2))
        assert not isinstance(model.weight, DTensor)
        callback.on_evaluate(args, state, None, metrics = {"eval_loss": 1.0}, model = model)
        state.global_step = 2
        callback.on_save(args, state, None)

        model.reshard()
        with torch.no_grad():
            model.weight.to_local().fill_(7.0)
        resumed = es.create_early_stopping_callback(
            2, resume_from_checkpoint = checkpoint, sharded = True
        )
        resumed.on_train_begin(args, state, None, model = model)
        with torch.no_grad():
            model(torch.ones(1, 2))
        assert not isinstance(model.weight, DTensor)
        state.global_step = 3
        resumed.on_train_end(args, state, None, model = model)
        assert resumed.restored
        assert torch.all(model.weight.to_local() == 2.0)
    finally:
        dist.destroy_process_group()


def test_steps_after_the_best_evaluation_roll_back_like_load_best_model_at_end(tmp_path):
    trainer = _trainer(tmp_path, eval_target = 1.0, max_steps = 5, eval_steps = 2)
    callback = attach_early_stopping(trainer, 3)
    trainer.train()

    # transformers 5 also evaluates the final step; older releases stop evaluating at step 4.
    assert trainer.state.global_step == 5 and callback.best_step in (4, 5)
    assert callback.restored == (callback.best_step == 4)
    assert trainer.model.w.item() == pytest.approx(_w_after_steps(tmp_path, callback.best_step))


def test_a_user_stop_on_the_step_patience_runs_out_still_keeps_the_current_weights(tmp_path):
    trainer = _trainer(tmp_path)
    callback = attach_early_stopping(trainer, 2, user_stopped = lambda: True)
    trainer.train()

    assert trainer.state.global_step == 3 and callback.stopped_at == 3 and not callback.restored
    assert trainer.model.w.item() == pytest.approx(_w_after_steps(tmp_path, 3))


def test_a_finished_run_rolls_back_unevaluated_steps():
    callback = es.create_early_stopping_callback(3)
    model = _Line()

    class _State:
        global_step = 4
        max_steps = 5

    callback.on_evaluate(None, _State(), None, metrics = {"eval_loss": 1.0}, model = model)
    with torch.no_grad():
        model.w.fill_(7.0)
    _State.global_step = 5
    callback.on_train_end(None, _State(), None, model = model)
    assert callback.restored and model.w.item() == 0.0 and callback._best_weights is None


def test_running_out_of_patience_on_the_last_step_is_not_an_early_stop(tmp_path):
    trainer = _trainer(tmp_path, max_steps = 3)
    callback = attach_early_stopping(trainer, 2)
    trainer.train()

    assert (
        trainer.state.global_step == 3 and callback.bad_evals == 2 and callback.stopped_at is None
    )
    assert callback.restored and trainer.model.w.item() == pytest.approx(
        _w_after_steps(tmp_path, 1)
    )


def test_the_unsloth_cases_run_in_the_ci_step_that_installs_unsloth_zoo():
    workflow = (
        Path(__file__).resolve().parents[3] / ".github" / "workflows" / "studio-cross-tests-ci.yml"
    )
    if not workflow.is_file():
        pytest.skip(reason = "needs the repository checkout")
    text = workflow.read_text(encoding = "utf-8")
    install = text.index("pip install unsloth_zoo")
    run = text.index("tests/test_early_stopping.py", install)
    assert (
        "- name:" not in text[install:run]
    ), "test_early_stopping.py must run in the step that installs unsloth_zoo"
