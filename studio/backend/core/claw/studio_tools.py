# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's `studio` tool: what the rest of Unsloth Studio is doing, read in process (training, models, hardware, Library), and stopping a training run."""

from __future__ import annotations

from datetime import datetime
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

if TYPE_CHECKING:
    from core.claw.tools import ClawContext

logger = get_logger(__name__)

RUNS = 5
MODELS = 30
LIBRARY_ITEMS = 15
LOSS_POINTS = 8
CALL_TIMEOUT_S = 60
STOP_TRAINING = "stop_training"
NO_TRAINING = "Nothing is training now."


def run(context: "ClawContext", args: dict) -> str:
    action = str(args.get("action") or "training").strip().lower()
    if action in ("training", "status", "runs"):
        return training_text(context.timezone)
    if action == STOP_TRAINING:
        return stop_training()
    if action == "models":
        return _models(context)
    if action in ("system", "hardware"):
        return _system()
    if action == "library":
        return _library(str(args.get("query") or ""), context.timezone)
    if action == "get_file":
        return _get_file(str(args.get("id") or args.get("query") or "").strip())
    return (
        f"Error: unknown action {action}. Use training, stop_training, models, system, library "
        "or get_file."
    )


def duration(seconds: Any) -> str:
    try:
        seconds = int(float(seconds))
    except (TypeError, ValueError):
        return ""
    if seconds < 60:
        return f"{max(0, seconds)} s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _number(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, (int, float)) else ""


def _size(size: Any) -> str:
    if not isinstance(size, (int, float)) or size <= 0:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return ""


def _when(ms: Any, tz: str) -> str:
    from core.claw.store import local_time
    return local_time(int(ms), tz).strftime("%Y-%m-%d %H:%M")


def epoch_ms(iso: Any) -> Optional[int]:
    """A run's ISO time (UTC when it names no zone) as epoch milliseconds."""
    from datetime import timezone

    try:
        moment = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo = timezone.utc)
    return int(moment.timestamp() * 1000)


def _base_name(name: Any) -> str:
    """A model or dataset as people say it: a repo id stays whole, a local path keeps its last part."""
    text = str(name or "").replace("\\", "/").rstrip("/")
    is_path = text.startswith(("/", "~", ".")) or text[1:3] == ":/" or text.count("/") > 1
    return PurePosixPath(text).name if is_path else text


def run_name(row: dict) -> str:
    return str(row.get("display_name") or row.get("project_name") or _base_name(row["model_name"]))


def _spread(steps: list, values: list) -> str:
    """The loss curve in a few points, first and last included."""
    pairs = [(s, v) for s, v in zip(steps, values) if isinstance(v, (int, float))]
    if len(pairs) < 2:
        return ""
    count = min(LOSS_POINTS, len(pairs))
    picked = [pairs[round(i * (len(pairs) - 1) / (count - 1))] for i in range(count)]
    return ", ".join(f"{step}: {_number(value)}" for step, value in picked)


def _live_training() -> Optional[str]:
    from core.training.training import get_training_backend
    from routes.training import _build_training_status, _run_active, _training_status_identity

    backend = get_training_backend()
    active = _run_active(backend)
    status = _build_training_status(backend, _training_status_identity(backend), active)
    if not status.is_training_running and status.phase not in ("configuring", "loading_model"):
        return None
    details = status.details or {}
    lines = [f"Training now ({status.phase.replace('_', ' ')}): {status.message}"]
    total = details.get("total_steps") or 0
    if total:
        step = details.get("step") or 0
        facts = [f"step {step} of {total} ({step * 100 // total}%)"]
        for label, value in (
            ("loss", _number(details.get("loss"))),
            ("learning rate", _number(details.get("learning_rate"))),
            ("running for", duration(details.get("elapsed_seconds"))),
            ("about", duration(details.get("eta_seconds"))),
        ):
            if value:
                facts.append(f"{label} {value}" + (" left" if label == "about" else ""))
        lines.append(", ".join(facts))
    history = status.metric_history or {}
    curve = _spread(history.get("steps") or [], history.get("loss") or [])
    if curve:
        lines.append(f"Loss by step: {curve}")
    lines += [f"Warning: {warning}" for warning in (status.warnings or [])[:3]]
    return "\n".join(lines)


def _live_image_training() -> Optional[str]:
    from core.training.account_jobs import job_is_foreign
    from core.training.diffusion_training_service import get_diffusion_training_service

    service = get_diffusion_training_service()
    status = service.status()
    if not status.get("active") or job_is_foreign(service):
        return None
    step, total = status.get("step") or 0, status.get("total_steps") or 0
    facts = [f"step {step} of {total} ({step * 100 // total}%)"] if total else []
    if _number(status.get("loss")):
        facts.append(f"loss {_number(status['loss'])}")
    message = str(status.get("message") or status.get("status") or "running")
    return f"Training an image or video model now: {message}" + (
        "\n" + ", ".join(facts) if facts else ""
    )


def past_runs(limit: int) -> list[dict]:
    """Finished training runs of text and image or video models, newest first, as training_runs rows."""
    from core.training.diffusion_training_service import list_diffusion_runs
    from storage import studio_db

    rows = [
        {**row, "endedMs": epoch_ms(row.get("ended_at"))}
        for row in studio_db.list_runs(limit = limit + 1)["runs"]
        if row["status"] != "running"
    ]
    for record in list_diffusion_runs(limit = limit):
        started, ended = record.get("started_at"), record.get("ended_at")
        rows.append(
            {
                "id": record["job_id"],
                "status": record["status"],
                "display_name": record.get("adapter"),
                "model_name": record.get("base_model") or "an image model",
                "dataset_name": None,
                "final_step": record.get("step"),
                "total_steps": record.get("total_steps"),
                "final_loss": record.get("avg_loss"),
                "duration_seconds": ended - started if started and ended else None,
                "output_dir": record.get("output_dir") if record.get("saved") else None,
                "error_message": record.get("message") if record["status"] == "error" else None,
                "endedMs": int(ended * 1000) if ended else None,
            }
        )
    rows.sort(key = lambda row: row["endedMs"] or 0, reverse = True)
    return rows[:limit]


def run_facts(row: dict) -> str:
    what = _base_name(row["model_name"])
    if row.get("dataset_name"):
        what += f" on {_base_name(row['dataset_name'])}"
    facts = [what]
    step, total = row.get("final_step"), row.get("total_steps")
    if step:
        facts.append(f"{step} of {total} steps" if total and total != step else f"{step} steps")
    if _number(row.get("final_loss")):
        facts.append(f"final loss {_number(row['final_loss'])}")
    if row.get("duration_seconds"):
        facts.append(duration(row["duration_seconds"]))
    if row.get("output_dir"):
        facts.append(f"saved in {_base_name(row['output_dir'])}")
    if row.get("error_message"):
        facts.append(f"error: {' '.join(str(row['error_message']).split())[:300]}")
    return ", ".join(facts)


def training_text(tz: str) -> str:
    live = []
    for read in (_live_training, _live_image_training):
        try:
            text = read()
        except Exception:
            logger.exception("claw: could not read the training status")
            continue
        if text:
            live.append(text)
    parts = live or [NO_TRAINING]
    rows = past_runs(RUNS)
    if rows:
        lines = [
            f"- {_when(row['endedMs'], tz) + ' ' if row['endedMs'] else ''}{row['status']}: "
            f"{run_name(row)} ({run_facts(row)})"
            for row in rows
        ]
        parts.append("Earlier runs:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def stop_training() -> str:
    """Stop whatever trains now, saving what it has, as Stop on the Train page does."""
    from core.training.account_jobs import job_is_foreign
    from core.training.diffusion_training_service import get_diffusion_training_service
    from core.training.training import get_training_backend
    from routes.training import _stop_training_if_active

    backend = get_training_backend()
    if not job_is_foreign(backend):
        job_id = str(getattr(backend, "current_job_id", None) or "")
        outcome = _stop_training_if_active(backend, save = True, expected_job_id = job_id)
        if outcome == "stopped":
            return "Stop requested. The run finishes its current step, saves and ends."
    service = get_diffusion_training_service()
    status = service.status()
    if status.get("active") and not job_is_foreign(service):
        if service.stop(save = True, job_id = status.get("job_id")):
            return "Stop requested. The run finishes its current step, saves and ends."
    return NO_TRAINING


def _models(context: "ClawContext") -> str:
    from hub.services.models import cache_inventory

    if context.run_async is None:
        return "Error: the model list is not available here."
    rows = []
    for read in (
        cache_inventory.list_cached_gguf_response,
        cache_inventory.list_cached_models_response,
    ):
        answer = context.run_async(read(None), CALL_TIMEOUT_S)
        rows += (answer.model_dump() if hasattr(answer, "model_dump") else answer)["cached"]
    rows.sort(key = lambda row: row.get("last_modified") or 0, reverse = True)
    lines = []
    for row in rows[:MODELS]:
        can = row.get("capabilities") or {}
        facts = [
            fact
            for fact in (
                str(row.get("model_format") or ""),
                _size(row.get("size_bytes")),
                "vision" if can.get("supports_vision") else "",
                str(row.get("task") or "") if not can.get("can_chat") else "",
                "download not finished" if row.get("partial") else "",
            )
            if fact
        ]
        lines.append(f"- {row['repo_id']} ({', '.join(facts)})")
    more = f"\nand {len(rows) - MODELS} more" if len(rows) > MODELS else ""
    loaded = context.loaded_model() if context.loaded_model else None
    return f"Loaded for chat now: {loaded or 'none'}\n" + (
        "Models downloaded on this computer:\n" + "\n".join(lines) + more
        if lines
        else "No models are downloaded yet."
    )


def _system() -> str:
    import shutil

    import psutil

    from utils.hardware import get_gpu_utilization, gpu_query
    from utils.paths.storage_roots import studio_root

    lines = []
    try:
        with gpu_query.display_reads():
            devices = get_gpu_utilization().get("devices") or []
    except Exception:
        logger.exception("claw: could not read the GPU")
        devices = []
    for device in devices:
        facts = []
        if device.get("vram_total_gb"):
            facts.append(
                f"{device.get('vram_used_gb') or 0:.1f} of {device['vram_total_gb']:.1f} GB memory used"
            )
        if device.get("gpu_utilization_pct") is not None:
            facts.append(f"{device['gpu_utilization_pct']}% busy")
        if device.get("temperature_c") is not None:
            facts.append(f"{device['temperature_c']:.0f} °C")
        label = f"GPU {device.get('index', 0)} ({device.get('name') or device.get('backend')})"
        lines.append(f"{label}: {', '.join(facts) or 'no readings'}")
    if not lines:
        lines.append("GPU: none found")
    memory = psutil.virtual_memory()
    lines.append(
        f"RAM: {(memory.total - memory.available) / 1024**3:.1f} of {memory.total / 1024**3:.1f} GB used"
    )
    disk = shutil.disk_usage(studio_root())
    lines.append(f"Disk: {disk.free / 1024**3:.0f} of {disk.total / 1024**3:.0f} GB free")
    return "\n".join(lines)


def _creations() -> list[dict]:
    """The Library's pictures, videos, audio and fine-tuned models; not chat files, which hold other conversations."""
    from core import library
    return [
        item
        for item in library.list_items()
        if item["id"].partition(":")[0] in ("image", "video", "audio", "model")
        and not item.get("archived")
    ]


def _library(query: str, tz: str) -> str:
    items = _creations()
    words = query.lower().split()
    if words:
        items = [
            item
            for item in items
            if all(word in f"{item['name']} {item['contentType']}".lower() for word in words)
        ]
    if not items:
        return "Nothing in the Library matches." if words else "The Library has no creations yet."
    lines = []
    for item in items[:LIBRARY_ITEMS]:
        kind, _, _ = item["id"].partition(":")
        model = item.get("model") or {}
        facts = [_when(item["createdAt"], tz), _size(item.get("sizeBytes"))]
        if model:
            facts.append(str(model.get("exportType") or ""))
            facts.append(f"from {_base_name(model['baseModel'])}" if model.get("baseModel") else "")
        # A model's id names a folder and get_file cannot fetch one, so its id is not offered.
        where = f" id={item['id']}" if kind != "model" else ""
        name = " ".join(str(item["name"]).split())[:120]
        lines.append(f"- {kind}: {name} ({', '.join(f for f in facts if f)}){where}")
    more = f"\nand {len(items) - LIBRARY_ITEMS} more" if len(items) > LIBRARY_ITEMS else ""
    return "\n".join(lines) + more


def _get_file(item_id: str) -> str:
    from core import library
    from core.claw import workspace
    from core.claw.tools import MAX_SEND_BYTES

    if item_id.partition(":")[0] not in ("image", "video", "audio"):
        return "Error: id must be a picture, video or audio id from action library."
    try:
        item = library.open_item(item_id)
    except (LookupError, ValueError):
        return f"Error: {item_id} is not in the Library."
    with item.handle as handle:
        data = handle.read(MAX_SEND_BYTES + 1)
    if len(data) > MAX_SEND_BYTES:
        return f"Error: that file is over {MAX_SEND_BYTES // 1024**2} MB."
    saved = workspace.write_new_file(f"inbox/{item.name}", data)
    return f"Saved as {saved}. Call send_file with that path to send it to the owner."
