# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stop a run once eval loss stops improving, and keep the weights from the best evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

MAX_EARLY_STOPPING_PATIENCE = 1000
_EARLY_STOPPING_DIR = "studio_early_stopping"
_EARLY_STOPPING_STATE = "studio_early_stopping.safetensors"
EARLY_STOPPING_SNAPSHOT_PREFIX = ".studio-early-stopping-"
MAX_BEST_WEIGHTS_BYTES = 2 << 30


class _DiskBestWeights:
    def __init__(
        self,
        path,
        token,
        directory = None,
    ):
        self.path = path
        self.token = token
        self.directory = directory

    @staticmethod
    def _staging(output_dir):
        if output_dir:
            Path(output_dir).mkdir(parents = True, exist_ok = True)
        directory = tempfile.TemporaryDirectory(
            prefix = EARLY_STOPPING_SNAPSHOT_PREFIX, dir = output_dir
        )
        from core.export.reap import _register_staging

        _register_staging(directory.name)
        return directory

    @classmethod
    def capture(cls, trainable, output_dir):
        import torch

        directory = cls._staging(output_dir)
        snapshot = cls(Path(directory.name) / "weights.pt", uuid.uuid4().hex, directory)
        try:
            # torch.save copies one storage at a time to the host, so no full host copy is built.
            torch.save({name: param.detach() for name, param in trainable.items()}, snapshot.path)
        except Exception:
            snapshot.close()
            raise
        return snapshot

    @staticmethod
    def checkpoint_path(state_file, token):
        return state_file.with_name(f"{state_file.stem}-weights-{token}.pt")

    @classmethod
    def from_checkpoint(cls, state_file, token):
        if not re.fullmatch(r"[a-f0-9]{32}", token):
            raise ValueError("invalid early-stopping weights reference")
        path = cls.checkpoint_path(state_file, token)
        return cls(path, token) if path.is_file() and not path.is_symlink() else None

    def persist(self, state_file):
        target = self.checkpoint_path(state_file, self.token)
        if target.is_file():
            return
        self._link_or_copy(target)

    def _link_or_copy(self, target):
        try:
            os.link(self.path, target)
        except OSError:
            with tempfile.NamedTemporaryFile(dir = target.parent, delete = False) as handle:
                pending = Path(handle.name)
            try:
                shutil.copyfile(self.path, pending)
                os.replace(pending, target)
            finally:
                pending.unlink(missing_ok = True)

    def pin(self, output_dir):
        # Trainer can rotate the resume checkpoint before our next on_save.
        directory = self._staging(output_dir)
        path = Path(directory.name) / "weights.pt"
        try:
            self._link_or_copy(path)
        except Exception:
            directory.cleanup()
            raise
        self.path, self.directory = path, directory

    def load(self):
        import torch
        return torch.load(self.path, map_location = "cpu", mmap = True, weights_only = True)

    def close(self):
        if self.directory is not None:
            self.directory.cleanup()


def early_stopping_patience(value: Any) -> int:
    """Patience in evaluations; anything unusable is 0, meaning off."""
    if isinstance(value, bool) or value is None:
        return 0
    try:
        patience = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(patience) or patience < 1:
        return 0
    return min(int(patience), MAX_EARLY_STOPPING_PATIENCE)


def _shard_signature(model, trainable):
    from unsloth.models.ep_native import _layout, is_expert_parallel
    from unsloth.models.portable_resume import _ep_layout, _is_dtensor
    from unsloth.models.tp_native import _param_layouts

    tensor_layouts = _param_layouts(model)
    shards = {}
    for name, param in trainable.items():
        if _is_dtensor(param):
            shards[name] = (
                tuple(param.shape),
                param.device_mesh.mesh.tolist(),
                tuple(repr(placement) for placement in param.placements),
                tensor_layouts.get(id(param)),
            )
        elif (layout := _ep_layout(param)) is not None:
            shards[name] = layout
    expert = _layout(model) if is_expert_parallel(model) else None
    if not shards and expert is None:
        return None
    encoded = json.dumps((expert, shards), sort_keys = True, separators = (",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _replicated_world() -> bool:
    """More than one rank, each holding every trainable parameter whole (DDP)."""
    try:
        import torch.distributed as dist
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    except Exception:  # noqa: BLE001
        return False


def _collective_device():
    import torch
    import torch.distributed as dist

    if dist.get_backend() == "nccl" and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _from_rank0(flag: bool) -> bool:
    """Rank 0's flag on every rank (a collective)."""
    import torch
    import torch.distributed as dist

    value = torch.tensor([int(bool(flag))], dtype = torch.int32, device = _collective_device())
    dist.broadcast(value, src = 0)
    return bool(value.item())


def _broadcast_from_rank0(tensors) -> None:
    import torch
    import torch.distributed as dist

    device = _collective_device()
    with torch.no_grad():
        for tensor in tensors:
            if tensor.device == device:
                dist.broadcast(tensor.data, src = 0)
            else:
                buffer = tensor.detach().to(device)
                dist.broadcast(buffer, src = 0)
                tensor.data.copy_(buffer)


def create_early_stopping_callback(
    patience: int,
    user_stopped = None,
    resume_from_checkpoint = None,
    *,
    pipeline_parallel: bool = False,
    sharded: bool = False,
):
    """Own early stopping that restores the best weights; HF's needs load_best_model_at_end and checkpoints for that."""
    from transformers import TrainerCallback

    if pipeline_parallel or sharded:
        from unsloth.models.fsdp2_save import _local_tensor, _reshard_units, fsdp2_units
        from unsloth.models.portable_resume import _agree
    sharded = sharded or pipeline_parallel

    class EvalLossEarlyStopping(TrainerCallback):
        def __init__(self):
            self.patience = patience
            self.best_loss: Optional[float] = None
            self.best_step: Optional[int] = None
            self.bad_evals = 0
            self.stopped_at: Optional[int] = None
            self.restored = False
            self.restore_failed = False
            self._best_weights: dict | _DiskBestWeights | None = None
            self._best_layout: Optional[str] = None
            self._too_large = False

        def _rank_path(self, args):
            return f"rank-{args.process_index}-of-{args.world_size}.safetensors"

        def on_train_begin(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            if not resume_from_checkpoint:
                return
            folder = Path(resume_from_checkpoint)
            source = folder / _EARLY_STOPPING_DIR / _EARLY_STOPPING_STATE
            if not source.exists():
                source = folder / _EARLY_STOPPING_STATE
            snapshot = self._read_checkpoint(source, state.global_step, read_weights = not sharded)
            if sharded:
                rank_snapshot = self._read_checkpoint(
                    folder / _EARLY_STOPPING_DIR / self._rank_path(args), state.global_step
                )
                # Old pipeline checkpoints placed patience in the rank file only.
                if not _agree(snapshot is not None):
                    if not _agree(rank_snapshot is not None):
                        return
                    snapshot = rank_snapshot
            if snapshot is None:
                return

            progress, weights, _ = snapshot
            self.best_step, self.best_loss, self.bad_evals, self._too_large = progress
            if sharded:
                self._restore_rank_weights(model, rank_snapshot, progress)
            else:
                self._best_weights = weights
            try:
                if (
                    isinstance(self._best_weights, _DiskBestWeights)
                    and getattr(args, "save_total_limit", None)
                    and folder.resolve().parent == Path(args.output_dir).resolve()
                    and (sharded or state.is_world_process_zero)
                ):
                    self._best_weights.pin(args.output_dir)
            except OSError as exc:
                logger.warning(
                    f"Could not protect the best weights from checkpoint rotation: {exc}"
                )

        def _restore_rank_weights(self, model, snapshot, progress):
            trainable = self._trainable_parameters(model)
            layout = _shard_signature(model, trainable)
            weights = None
            self._too_large = False
            if snapshot is not None:
                local_progress, local_weights, saved_layout = snapshot
                # Before layouts were recorded, only plain pipeline stages wrote ranked snapshots.
                same_layout = saved_layout == (layout or "whole-parameters") or (
                    saved_layout is None and layout is None and pipeline_parallel
                )
                if same_layout and local_progress[:3] == progress[:3]:
                    weights = local_weights if trainable else {}
                    self._too_large = local_progress[3]
            try:
                contents = weights.load() if isinstance(weights, _DiskBestWeights) else weights
                fits = contents is not None and {
                    name: _local_tensor(param).shape for name, param in trainable.items()
                } == {name: value.shape for name, value in contents.items()}
            except Exception as exc:
                logger.warning(f"Could not read the rank's best weights: {exc}")
                fits = False
            if _agree(fits):
                self._best_weights = weights
                self._best_layout = layout

        def _read_checkpoint(
            self,
            source,
            step,
            *,
            read_weights = True,
        ):
            if not source.is_file() or source.is_symlink():
                return None
            try:
                from safetensors import safe_open
                with safe_open(source, framework = "pt", device = "cpu") as saved:
                    meta = saved.metadata() or {}
                    if int(meta["checkpoint_step"]) != step:
                        return None
                    best_step = int(meta["best_step"]) if meta["best_step"] else None
                    best_loss = float(meta["best_loss"]) if meta["best_loss"] else None
                    bad_evals = int(meta["bad_evals"])
                    too_large = meta["too_large"] == "1"
                    if not 0 <= bad_evals or (best_step is not None and not 0 <= best_step <= step):
                        raise ValueError("invalid early-stopping progress")
                    if best_loss is not None and not math.isfinite(best_loss):
                        raise ValueError("invalid early-stopping loss")
                    # Bound restored tensors before allocating them.
                    weights = None
                    if read_weights:
                        if disk_token := meta.get("disk_weights"):
                            weights = _DiskBestWeights.from_checkpoint(source, disk_token)
                        elif source.stat().st_size <= MAX_BEST_WEIGHTS_BYTES + 16 * 1024 * 1024:
                            weights = {
                                name: saved.get_tensor(name) for name in saved.keys()
                            } or None
                return (best_step, best_loss, bad_evals, too_large), weights, meta.get("layout")
            except Exception as exc:
                logger.warning(f"Could not restore early-stopping progress: {exc}")
                return None

        def save_checkpoint(self, args, state):
            if not sharded and not state.is_world_process_zero:
                return
            step = state.global_step
            folder = Path(args.output_dir) / f"checkpoint-{step}"
            if not folder.is_dir():
                return
            directory = folder / _EARLY_STOPPING_DIR
            metadata = {
                "checkpoint_step": str(step),
                "best_step": "" if self.best_step is None else str(self.best_step),
                "best_loss": "" if self.best_loss is None else str(self.best_loss),
                "bad_evals": str(self.bad_evals),
                "too_large": "1" if self._too_large else "0",
            }
            if state.is_world_process_zero:
                self._write_checkpoint(
                    directory / _EARLY_STOPPING_STATE,
                    metadata,
                    None if sharded else self._best_weights,
                )
            if sharded:
                metadata["layout"] = self._best_layout or "whole-parameters"
                self._write_checkpoint(
                    directory / self._rank_path(args), metadata, self._best_weights
                )

        def _write_checkpoint(self, destination, metadata, weights):
            pending = None
            try:
                from safetensors.torch import save_file

                destination.parent.mkdir(exist_ok = True)
                with tempfile.NamedTemporaryFile(
                    dir = destination.parent, suffix = ".tmp", delete = False
                ) as file:
                    pending = Path(file.name)
                if weights:
                    try:
                        if isinstance(weights, _DiskBestWeights):
                            weights.persist(destination)
                            save_file(
                                {}, pending, metadata = {**metadata, "disk_weights": weights.token}
                            )
                        else:
                            save_file(
                                {name: value.contiguous() for name, value in weights.items()},
                                pending,
                                metadata = metadata,
                            )
                    except Exception as exc:
                        logger.warning(
                            f"Could not save the best weights, saving progress only: {exc}"
                        )
                        save_file({}, pending, metadata = metadata)
                else:
                    save_file({}, pending, metadata = metadata)
                os.replace(pending, destination)
            except Exception as exc:
                logger.warning(f"Could not save early-stopping progress: {exc}")
                if pending is not None:
                    try:
                        pending.unlink(missing_ok = True)
                    except OSError:
                        pass

        def on_save(self, args, state, control, **kwargs):
            self.save_checkpoint(args, state)

        def on_evaluate(
            self,
            args,
            state,
            control,
            metrics = None,
            model = None,
            **kwargs,
        ):
            loss = (metrics or {}).get("eval_loss")
            if loss is None:
                return
            loss = float(loss)
            # A diverged (NaN / inf) eval counts against patience and never becomes the best.
            if math.isfinite(loss) and (self.best_loss is None or loss < self.best_loss):
                self.best_loss = loss
                self.best_step = state.global_step
                self.bad_evals = 0
                self._keep_best_weights(
                    model,
                    output_dir = getattr(args, "output_dir", None),
                    write_disk = sharded or getattr(state, "is_world_process_zero", True),
                )
                return
            self.bad_evals += 1
            # At the last step the run ends anyway; calling that an early stop would misreport it.
            max_steps = getattr(state, "max_steps", 0)
            steps_left = not max_steps or state.global_step < max_steps
            if self.bad_evals >= self.patience and self.stopped_at is None and steps_left:
                self.stopped_at = state.global_step
                control.should_training_stop = True
                logger.info(
                    f"Early stopping at step {state.global_step}: eval loss has not improved for "
                    f"{self.bad_evals} evaluations (best {self.best_loss} at step {self.best_step})\n"
                )

        def on_train_end(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            # User stops never restore, even at patience's limit; optimizer state is current.
            user_stop = user_stopped is not None and user_stopped()
            # DDP: above MAX_BEST_WEIGHTS_BYTES only rank 0 keeps the best weights, so rank 0 decides and sends them.
            replicated = not sharded and _replicated_world()
            if sharded:
                user_stop = not _agree(not user_stop)
            elif replicated:
                user_stop = _from_rank0(user_stop)
            if user_stop:
                # Studio's manual stop writes its resume checkpoint after on_train_end.
                return
            best = self._best_weights
            try:
                finished = self.stopped_at is not None or state.global_step >= state.max_steps
                needs_restore = (
                    finished and self.best_step is not None and self.best_step != state.global_step
                )
                can_restore = needs_restore and best is not None and model is not None
                if replicated:
                    can_restore = _from_rank0(can_restore)
                if not (_agree(can_restore) if sharded else can_restore):
                    self.restore_failed = needs_restore and (
                        sharded or getattr(state, "is_world_process_zero", True)
                    )
                    return

                # A helper, so mapped tensors are freed before cleanup: Windows cannot delete a mapped file.
                if replicated:
                    self._restore_from_rank0(model, best)
                else:
                    self._copy_best_weights(model, best)
                self.restored = True
                logger.info(
                    f"Restored the weights from step {self.best_step} (eval loss {self.best_loss:.4f})\n"
                )
            except Exception as exc:
                self.restore_failed = True
                logger.warning(f"Could not restore the best weights: {exc}")
            finally:
                self.release_best_weights()

        def _copy_best_weights(self, model, best):
            import torch

            parameters = self._trainable_parameters(model)
            try:
                saved = best.load() if isinstance(best, _DiskBestWeights) else best
                pairs = [
                    (_local_tensor(param) if sharded else param, saved[name])
                    for name, param in parameters.items()
                    if name in saved
                ]
                fits = len(pairs) == len(saved) and all(
                    param.shape == weight.shape for param, weight in pairs
                )
            except Exception as exc:
                logger.warning(f"Could not read the best weights: {exc}")
                fits = False
            if not (_agree(fits) if sharded else fits):
                raise ValueError("saved weights are unavailable or do not match the model")
            with torch.no_grad():
                for param, weight in pairs:
                    param.copy_(weight)

        def _restore_from_rank0(self, model, best):
            import torch.distributed as dist

            error = None
            if dist.get_rank() == 0:
                try:
                    self._copy_best_weights(model, best)
                except Exception as exc:  # noqa: BLE001 -- every rank must reach the flag broadcast
                    error = exc
            if not _from_rank0(error is None):
                raise error or ValueError("rank 0 could not restore the best weights")
            _broadcast_from_rank0(list(self._trainable_parameters(model).values()))

        def release_best_weights(self):
            best, self._best_weights = self._best_weights, None
            if isinstance(best, _DiskBestWeights):
                try:
                    best.close()
                except OSError as exc:
                    logger.warning(f"Could not clean up the best weights: {exc}")

        def _trainable_parameters(self, model):
            if sharded:
                # FSDP2 can leave full parameters registered after evaluation.
                _reshard_units(fsdp2_units(model))
            return {name: param for name, param in model.named_parameters() if param.requires_grad}

        def _keep_best_weights(
            self,
            model,
            *,
            output_dir,
            write_disk = True,
        ):
            if model is None:
                return
            self._too_large = False
            try:
                trainable = self._trainable_parameters(model)
                self._best_layout = _shard_signature(model, trainable) if sharded else None
                if sharded:
                    trainable = {name: _local_tensor(param) for name, param in trainable.items()}
                size = sum(param.numel() * param.element_size() for param in trainable.values())
                if size > MAX_BEST_WEIGHTS_BYTES:
                    self.release_best_weights()
                    if write_disk:
                        self._best_weights = _DiskBestWeights.capture(trainable, output_dir)
                    return
                # Refill the previous copy in place: building a new dict first would hold two copies at once.
                if (
                    isinstance(self._best_weights, dict)
                    and self._best_weights.keys() == trainable.keys()
                ):
                    for n, p in trainable.items():
                        self._best_weights[n].copy_(p.detach())
                else:
                    self.release_best_weights()
                    self._best_weights = {
                        n: p.detach().to("cpu", copy = True) for n, p in trainable.items()
                    }
            except Exception as exc:
                self._too_large = True
                self.release_best_weights()
                logger.warning(f"Could not keep a copy of the best weights: {exc}")

    return EvalLossEarlyStopping()


def early_stopping_summary(callback) -> str:
    if callback is None:
        return ""
    summary = (
        f"Stopped early at step {callback.stopped_at}. " if callback.stopped_at is not None else ""
    )
    if callback.restored:
        summary += f"Kept the weights from step {callback.best_step} (eval loss {callback.best_loss:.4f}). "
    elif callback.restore_failed:
        summary += f"Could not restore the best weights from step {callback.best_step}. "
    return summary


def attach_early_stopping(
    trainer,
    value: Any,
    user_stopped = None,
    resume_from_checkpoint = None,
):
    patience = early_stopping_patience(value)
    if patience == 0:
        return None
    strategy = getattr(getattr(trainer, "args", None), "eval_strategy", "no")
    if (
        getattr(trainer, "eval_dataset", None) is None
        or str(getattr(strategy, "value", strategy)) == "no"
    ):
        logger.info("Early stopping is off: this run has no evaluation to watch\n")
        return None
    pipeline_parallel = getattr(trainer, "_unsloth_pipeline_parallel", None) is not None
    sharded = pipeline_parallel
    if not sharded and getattr(trainer.args, "world_size", 1) > 1:
        from unsloth.models.portable_resume import _sharded_trainer
        sharded = _sharded_trainer(trainer)
    callback = create_early_stopping_callback(
        patience,
        user_stopped = user_stopped,
        resume_from_checkpoint = resume_from_checkpoint,
        pipeline_parallel = pipeline_parallel,
        sharded = sharded,
    )
    trainer.add_callback(callback)
    logger.info(f"Early stopping on: patience of {patience} evaluations\n")
    return callback
