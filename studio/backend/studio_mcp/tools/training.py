# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import difflib
import re
import secrets
from typing import Any, Literal, Optional
from urllib.parse import quote

from fastmcp.exceptions import ToolError

from studio_mcp import profile
from studio_mcp import checkpoints as named
from studio_mcp.caller import Caller, current_caller
from studio_mcp.errors import raise_for_status_field
from studio_mcp.forward import forward
from studio_mcp.outputs import (
    CheckpointName,
    TrainingRun,
    TrainingRunDetail,
    TrainingRuns,
    TrainingStarted,
)
from studio_mcp.tools.data import STALE_REF
from studio_mcp.tools import READ_ONLY, WRITES, as_dict, integer, leaf_name, opt_text, route_json


TRAINING_ROUTES = {"llm": "/api/train/start", "diffusion": "/api/train/diffusion/start"}
FORMAT_TYPES = ("auto", "alpaca", "chatml", "sharegpt", "conversational", "raw")


OTHER_NAMES = {
    "llm": {
        "model": "model_name",
        "base_model": "model_name",
        "dataset": "hf_dataset",
        "dataset_name": "hf_dataset",
        "dataset_id": "hf_dataset",
        "dataset_path": "local_datasets",
        "dataset_ref": "local_datasets",
        "epochs": "num_epochs",
        "num_train_epochs": "num_epochs",
        "steps": "max_steps",
        "train_steps": "max_steps",
        "lr": "learning_rate",
        "per_device_train_batch_size": "batch_size",
        "train_batch_size": "batch_size",
        "max_length": "max_seq_length",
        "context_length": "max_seq_length",
        "rank": "lora_r",
        "lora_rank": "lora_r",
        "r": "lora_r",
        "seed": "random_seed",
        "output_dir": "project_name",
    },
    "diffusion": {
        "model": "base_model",
        "model_name": "base_model",
        "dataset": "data_dir",
        "steps": "train_steps",
        "max_steps": "train_steps",
        "epochs": "num_epochs",
        "lr": "learning_rate",
        "batch_size": "train_batch_size",
        "rank": "lora_rank",
        "lora_r": "lora_rank",
        "random_seed": "seed",
    },
}


def _unknown_settings(config: dict[str, Any], kind: str, model: Any) -> None:
    known = set(model.model_fields) | {"split"}
    problems = []
    for key in config:
        if key in known:
            continue
        meant = OTHER_NAMES[kind].get(key) or next(
            iter(difflib.get_close_matches(key, known, n = 1, cutoff = 0.75)), None
        )
        problems.append(f"{key!r}" + (f" (did you mean {meant!r}?)" if meant else ""))
    if problems:
        raise ToolError(
            f"Unknown training setting{'s' if len(problems) > 1 else ''}: {', '.join(problems[:10])}. "
            "Unsloth Studio would ignore it, so nothing was started."
        )


def _checked_dataset(validated: Any) -> None:
    local = validated.local_datasets
    for value in local:
        if value.startswith("ref:"):
            raise ToolError(STALE_REF.format(ref = value))
    if local or validated.hf_dataset or validated.s3_config or validated.resume_from_checkpoint:
        return
    raise ToolError(
        "The config names no dataset. Set hf_dataset to a Hugging Face dataset id, or local_datasets "
        'to a list of refs from datasets(action="list") or datasets(action="upload").'
    )


def _checked_config(config: dict[str, Any], kind: str) -> Any:
    from pydantic import ValidationError

    from models.training import DiffusionTrainingStartRequest, TrainingStartRequest

    if kind == "llm" and "format_type" in config and config["format_type"] not in FORMAT_TYPES:
        raise ToolError(f"format_type must be one of {', '.join(FORMAT_TYPES)}.")
    model = TrainingStartRequest if kind == "llm" else DiffusionTrainingStartRequest
    _unknown_settings(config, kind, model)
    try:
        validated = model.model_validate(config)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()[:10]
        )
        raise ToolError(f"Invalid training config: {problems}") from None
    if kind == "llm":
        _checked_dataset(validated)
    return validated


TRAINABLE_TTS = (
    "Trainable text-to-speech models: unsloth/orpheus-3b-0.1-ft, sesame/csm-1b, "
    "unsloth/Spark-TTS-0.5B, unsloth/Llama-OuteTTS-1.0-1B."
)
HIDDEN_CONFIG_KEYS = {
    "llm": frozenset(
        {
            "hf_token",
            "wandb_token",
            "s3_config",
            "approved_remote_code_fingerprint",
            "model_local_path",
            "model_snapshot_path",
            "dataset_local_path",
            "dataset_snapshot_path",
            "local_datasets",
            "local_eval_datasets",
            "tensorboard_dir",
            "resume_from_checkpoint",
            "model_subfolder",
        }
    ),
    "diffusion": frozenset(
        {"hf_token", "data_dir", "output_dir", "cond_cache_dir", "resume_from_checkpoint"}
    ),
}


def _hidden_key(key: str, kind: str) -> bool:
    return (
        key in HIDDEN_CONFIG_KEYS[kind]
        or key.endswith(("_path", "_dir", "_token"))
        or "secret" in key
    )


def _shown_scalar(value: Any) -> bool:
    if not isinstance(value, str):
        return isinstance(value, (bool, int, float))
    text = value.strip()
    return not (
        text.startswith(("/", "\\", "~", "ref:", "file:"))
        or (len(text) > 2 and text[1] == ":" and text[2] in "\\/")
    )


def _shown_config(validated: Any, kind: str) -> dict[str, Any]:
    shown: dict[str, Any] = {}
    for key, value in validated.model_dump(mode = "json", exclude_none = True).items():
        if _hidden_key(key, kind):
            continue
        if isinstance(value, list) and all(_shown_scalar(v) for v in value):
            shown[key] = value
        elif isinstance(value, dict) and all(
            _shown_scalar(v) and not _hidden_key(str(k), kind) for k, v in value.items()
        ):
            shown[key] = value
        elif _shown_scalar(value):
            shown[key] = value
    return shown


def _asked_name(asked: Any, name: str) -> str:
    """The name the caller gave: the validator turns a ref: handle into a host path."""
    asked = str(asked or "").strip()
    if asked and not asked.startswith(("/", "\\", "~")) and ":" not in asked[1:3]:
        return asked
    return leaf_name(name.rstrip("/\\")) or "This model"


async def _checked_trainable(
    validated: Any,
    caller: Caller,
    asked: Any = None,
) -> tuple[Any, Optional[str]]:
    from core.inference.audio_cpp_models import AUDIO_CPP_AUDIO_TYPES, looks_like_audio_cpp
    from core.inference.native_audio import NATIVE_AUDIO_MODEL_IDS
    from utils.audio_tokens import NATIVE_OUTPUT_AUDIO_TYPES, TTS_AUDIO_TYPES

    name = str(validated.model_name or "").strip()
    from utils.datasets.remote_images import is_network_share

    if is_network_share(name):
        return validated, None
    shown = _asked_name(asked, name)
    leaf = re.split(r"[\\/]", name.rstrip("/\\"))[-1].lower()
    if looks_like_audio_cpp(name):
        raise ToolError(
            f"{shown} runs on audio.cpp, which Unsloth Studio can run but not train. {TRAINABLE_TTS}"
        )
    if validated.model_format == "gguf" or leaf.endswith(("-gguf", ".gguf")):
        source = re.sub(r"(?i)-gguf$", "", shown.split(":", 1)[0])
        named = (
            f" Try {source}, the model it was made from."
            if source != shown and "/" in source
            else ""
        )
        raise ToolError(
            f"GGUF models are inference-only and cannot be trained.{named} For text to speech: {TRAINABLE_TTS}"
        )
    audio_type = NATIVE_AUDIO_MODEL_IDS.get(name.lower())
    if audio_type is None:
        from utils.models import model_config
        try:
            audio_type, _known = await asyncio.to_thread(
                model_config.detect_audio_type_checked,
                name,
                hf_token = validated.hf_token or caller.hf_token,
            )
        except Exception:
            audio_type = None
    if audio_type in AUDIO_CPP_AUDIO_TYPES:
        raise ToolError(
            f"{shown} runs on audio.cpp, which Unsloth Studio can run but not train. {TRAINABLE_TTS}"
        )
    if audio_type in NATIVE_OUTPUT_AUDIO_TYPES:
        raise ToolError(
            f"{shown} is a text-to-speech model Unsloth Studio can run but not train. {TRAINABLE_TTS}"
        )
    if audio_type in TTS_AUDIO_TYPES and not validated.is_dataset_audio:
        return validated.model_copy(update = {"is_dataset_audio": True}), (
            f"{shown} is a text-to-speech model, so is_dataset_audio is set to true in the returned "
            "config; start training with that config."
        )
    return validated, None


async def start_training(
    config: dict[str, Any],
    kind: Literal["llm", "diffusion"] = "llm",
    validate_only: bool = False,
) -> TrainingStarted:
    """Start a training job; it unloads image and video models. ``validate_only`` true only checks the config: do that first. Follow it with get_job(kind="training" or "diffusion_training", wait_s=50).
    kind "llm", ``config``: "model_name" (Hugging Face id, not a GGUF), "training_type": exactly "LoRA/QLoRA" (load_in_4bit picks which) | "Full Finetuning" | "Continued Pretraining", "format_type": "auto" (images, audio) | "alpaca" | "chatml" | "sharegpt" | "conversational" | "raw", and "hf_dataset" or "local_datasets" (refs from datasets). Options: max_steps or num_epochs, learning_rate ("2e-4"), batch_size, gradient_accumulation_steps, max_seq_length, load_in_4bit, lora_r, lora_alpha, train_split, hf_token.
    Text-to-speech (CUDA): orpheus-3b-0.1-ft, csm-1b, Spark-TTS-0.5B or Llama-OuteTTS-1.0-1B, no other. is_dataset_audio true, format_type "auto", hf_dataset (no uploads) and custom_format_mapping {"<column>": "audio" | "text" | "speaker_id"}.
    kind "diffusion", a LoRA for an image generator: ``config`` has "data_dir", the name of an image dataset.
    Load the result with load_model(checkpoint=…). Withdraw a start with cancel(kind="training_start", id=start_request_id)."""
    config = dict(config)
    if kind == "llm" and not validate_only and not config.get("start_request_id"):
        config["start_request_id"] = f"mcp-{secrets.token_hex(8)}"
    validated = _checked_config(config, kind)
    note = None
    if kind == "llm":
        validated, note = await _checked_trainable(
            validated, current_caller(), config.get("model_name")
        )
        if validated.is_dataset_audio:
            config["is_dataset_audio"] = True
    header_token = current_caller().hf_token
    if header_token and not config.get("hf_token"):
        config["hf_token"] = header_token
    if validate_only:
        shown = _shown_config(validated, kind)
        refs = [ref for ref in config.get("local_datasets") or () if str(ref).startswith("ref:")]
        if refs:
            shown["local_datasets"] = refs
        return TrainingStarted(
            status = "valid",
            message = " ".join(filter(None, ("The config is valid; nothing was started.", note))),
            config = shown,
        )
    start_request_id = opt_text(config.get("start_request_id"))
    try:
        payload = await route_json("POST", TRAINING_ROUTES[kind], json_body = config)
        raise_for_status_field(payload)
    except ToolError:
        if start_request_id:
            await _acknowledge_start(start_request_id)
        raise
    if not isinstance(payload, dict) or not opt_text(payload.get("job_id")):
        raise ToolError("Unsloth Studio did not start the training job")
    return TrainingStarted(
        job_id = payload["job_id"],
        status = opt_text(payload.get("status")) or "queued",
        message = opt_text(payload.get("message")),
        start_request_id = start_request_id,
    )


async def _acknowledge_start(start_request_id: str) -> None:
    try:
        await forward(
            current_caller(),
            "POST",
            f"/api/train/start-requests/{quote(start_request_id, safe = '')}/acknowledge",
        )
    except Exception:
        pass


RUN_CONFIG_KEYS = (
    "model_name",
    "dataset",
    "training_type",
    "max_seq_length",
    "num_epochs",
    "max_steps",
    "learning_rate",
    "batch_size",
    "gradient_accumulation_steps",
    "warmup_steps",
    "warmup_ratio",
    "weight_decay",
    "random_seed",
    "load_in_4bit",
    "packing",
    "train_on_completions",
    "optim",
    "lr_scheduler_type",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "use_rslora",
)


def _run_fields(row: dict, folders_by_ref: dict[str, str]) -> dict[str, Any]:
    output_ref = opt_text(row.get("output_dir"))
    return {
        "id": row["id"],
        "status": opt_text(row.get("status")) or "unknown",
        "run_folder": folders_by_ref.get(output_ref) if output_ref else None,
    }


async def _folders_by_ref(caller: Caller) -> tuple[list[named.Checkpoint], dict[str, str]]:
    from hub.utils.host_paths import cache_reference
    checkpoints, folders = await named.list_checkpoints(caller)
    return checkpoints, {cache_reference(path): folder for folder, path in folders.items()}


def _numbers(values: Any, kind: type) -> Optional[list]:
    if not isinstance(values, list):
        return None
    return [kind(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]


async def list_training_runs(
    run_id: Optional[str] = None,
    include_checkpoints: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> TrainingRuns:
    """Training runs, newest first; ``run_id`` adds that run's settings and loss curve. ``include_checkpoints`` adds the checkpoint names: "<run folder>" (final) or "<run folder>/checkpoint-N"."""
    caller = current_caller()
    checkpoints, folders_by_ref = await _folders_by_ref(caller)
    limit, offset = max(1, min(limit, 200)), max(0, offset)
    listing = await route_json(
        "GET", "/api/train/runs", caller = caller, params = {"limit": limit, "offset": offset}
    )
    listing = as_dict(listing)
    runs = [
        TrainingRun.from_route(row, **_run_fields(row, folders_by_ref))
        for row in listing.get("runs") or []
        if isinstance(row, dict) and opt_text(row.get("id"))
    ]
    detail = None
    if run_id:
        found = as_dict(
            await route_json("GET", f"/api/train/runs/{quote(run_id, safe = '')}", caller = caller)
        )
        row = {"id": run_id, **as_dict(found.get("run"))}
        config, metrics = as_dict(found.get("config")), as_dict(found.get("metrics"))
        detail = TrainingRunDetail.from_route(
            row,
            **_run_fields(row, folders_by_ref),
            config = {
                k: config[k]
                for k in RUN_CONFIG_KEYS
                if isinstance(config.get(k), (bool, int, float, str))
            },
            step_history = _numbers(metrics.get("step_history"), int),
            loss_history = _numbers(metrics.get("loss_history"), float),
        )
    return TrainingRuns(
        runs = runs,
        total = integer(listing.get("total")),
        run = detail,
        checkpoints = [CheckpointName.model_validate(c, from_attributes = True) for c in checkpoints]
        if include_checkpoints
        else None,
    )


FACTS = {"start_training": {profile.OUTLIVES_CALL}}

TOOLS = ((start_training, WRITES), (list_training_runs, READ_ONLY))
