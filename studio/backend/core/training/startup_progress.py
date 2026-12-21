# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Truthful first-step milestones shared by SFT, vision, audio, decision and embedding callbacks."""

STARTING = "Starting training loop..."
ACTIVE = "Training in progress..."
WAITING_FOR_LOSS = "First training step finished. Waiting for the first loss measurement..."


def retire_substep_hook(callback) -> None:
    """After the first optimizer step a callback's substep_end milestones are done. Core's layer-major gradient
    accumulation (offload_layers) runs no window while any callback defines on_substep_end, so the instance gets
    TrainerCallback's no-op in its place; on_train_begin puts the class method back with restore_substep_hook."""
    import types

    from transformers import TrainerCallback

    callback.on_substep_end = types.MethodType(TrainerCallback.on_substep_end, callback)


def restore_substep_hook(callback) -> None:
    callback.__dict__.pop("on_substep_end", None)


class TrainingStartupProgress:
    def __init__(self):
        self.started = False
        self.start_step = 0
        self.accumulation = 1
        self.batches = 0
        self.step_finished = False
        self.loss_reported = False

    def begin(self, args, state):
        self.started = True
        self.start_step = state.global_step
        self.accumulation = max(1, int(getattr(args, "gradient_accumulation_steps", 1) or 1))
        self.batches = 0
        self.step_finished = False
        self.loss_reported = False
        return STARTING

    def step_begin(self):
        if not self.started or self.step_finished or self.loss_reported:
            return None
        return self._batch_status()

    def substep_end(self):
        if not self.started or self.step_finished or self.loss_reported:
            return None
        self.batches += 1
        return self._batch_status()

    def _batch_status(self):
        batch = min(self.batches + 1, self.accumulation)
        return (
            f"Running first training step (batch {batch} of up to {self.accumulation})... "
            "Loss appears after the optimizer step."
        )

    def step_end(self, state):
        if not self.started or self.step_finished or state.global_step <= self.start_step:
            return None
        self.step_finished = True
        return None if self.loss_reported else WAITING_FOR_LOSS

    def log(self, logs):
        if not self.started or self.loss_reported or logs.get("loss") is None:
            return None
        self.loss_reported = True
        return ACTIVE


def _decoder_layer_count(model):
    config = getattr(model, "config", None)
    get_text = getattr(config, "get_text_config", None)
    try:
        config = get_text() if callable(get_text) else config
    except Exception:
        pass
    count = getattr(config, "num_hidden_layers", None)
    return count if isinstance(count, int) and count > 0 else None


def checkpoint_keep_note(model, modules = None):
    if model is None or not callable(getattr(model, "modules", None)):
        return None
    try:
        modules = model.modules() if modules is None else modules
        # Other stages' pipeline stand-ins carry the marker but keep nothing.
        kept = sum(
            1
            for m in modules
            if m.__dict__.get("_unsloth_skip_checkpoint")
            and not getattr(m, "_unsloth_pipeline_stand_in", False)
        )
    except Exception:
        return None
    if not kept:
        return None
    total = _decoder_layer_count(model)
    of_total = f" of {total}" if total and total >= kept else ""
    return (
        f"Gradient checkpointing keeps {kept}{of_total} decoder layers' activations in spare VRAM "
        "instead of recomputing them (faster steps)."
    )


def active_status(model):
    note = checkpoint_keep_note(model)
    return f"{ACTIVE} {note}" if note else ACTIVE


class CheckpointKeepStatus:
    """Core plans after the first steps, so the markers are re-read on every later log."""

    def __init__(self):
        self.note = None
        self._model = None
        self._modules = ()

    def status(self):
        return f"{ACTIVE} {self.note}" if self.note else ACTIVE

    def update(self, status, model, training_active):
        if status != ACTIVE and not training_active:
            return status
        if model is not self._model:
            self._model = model
            try:
                self._modules = tuple(model.modules()) if model is not None else ()
            except Exception:
                self._modules = ()
        note = checkpoint_keep_note(model, self._modules)
        if status != ACTIVE and note == self.note:
            return status
        self.note = note
        return self.status()
