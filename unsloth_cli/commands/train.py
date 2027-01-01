# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import time
from pathlib import Path
from typing import Optional

import typer

from unsloth_cli._inference import ensure_studio_backend_path, mlx_distributed_info
from unsloth_cli._studio_deps import studio_backend_imports
from unsloth_cli.config import Config, ConfigError, load_config
from unsloth_cli.options import add_options_from_config


def _should_use_mlx_backend_for_cli() -> bool:
    ensure_studio_backend_path()
    with studio_backend_imports("unsloth train"):
        from studio.backend.core.training.training import should_use_mlx_training_backend
    return should_use_mlx_training_backend()


def _activate_mlx_transformers(model_name: str, hf_token: Optional[str]) -> None:
    # Activate before any transformers import: adapter model-type detection imports utils.models.
    ensure_studio_backend_path()
    from filelock import FileLock
    from utils.paths.storage_roots import studio_root
    from utils.transformers_version import activate_transformers_for_subprocess

    try:
        root = studio_root()
        root.mkdir(parents = True, exist_ok = True)
        with FileLock(str(root / ".transformers-sidecar.lock")):
            activate_transformers_for_subprocess(model_name, hf_token)
    except Exception as exc:
        if mlx_distributed_info()[0]:
            raise
        typer.echo(f"Warning: failed to activate Transformers sidecar: {exc}", err = True)


def _create_cli_trainer(model_name: str, hf_token: Optional[str]):
    if _should_use_mlx_backend_for_cli():
        _activate_mlx_transformers(model_name, hf_token)
        # MLX is torch-free: use the lightweight adapter, not trainer.py (imports torch/unsloth/trl at load).
        ensure_studio_backend_path()
        with studio_backend_imports("unsloth train"):
            from studio.backend.core.training.training import create_mlx_trainer_adapter

        return create_mlx_trainer_adapter()

    ensure_studio_backend_path()
    with studio_backend_imports("unsloth train"):
        from utils.subprocess_compat import run_without_science_packages
        run_without_science_packages()
        from studio.backend.core.training.trainer import UnslothTrainer

    return UnslothTrainer()


def _optimizer_for_host(requested: Optional[str] = None) -> str:
    """trainer.py's adamw_8bit default cannot finish a step on Intel XPU."""
    ensure_studio_backend_path()
    with studio_backend_imports("unsloth train"):
        from studio.backend.core.training.training import (
            DEFAULT_TRAINING_OPTIMIZER,
            normalize_training_optimizer_for_device,
        )
        from studio.backend.utils.hardware import get_device

    optimizer = requested or DEFAULT_TRAINING_OPTIMIZER
    try:
        device_backend = get_device().value
    except Exception:  # noqa: BLE001 -- an undetectable host keeps the historical default
        return optimizer
    return normalize_training_optimizer_for_device(optimizer, device_backend = device_backend)


_MEDIA_SNIFF_ROWS = 16
# Containers the PyAV audio decoder reads beyond the detector's extension list.
_MORE_AUDIO_EXTENSIONS = (".amr", ".aif", ".aiff", ".aifc", ".caf")


def _dataset_modalities(
    cfg: Config, hf_token: Optional[str], load_in_4bit: bool
) -> tuple[bool, bool]:
    ensure_studio_backend_path()
    with studio_backend_imports("unsloth train"):
        from hub.services.datasets.local import _load_local_preview_slice
        from utils.datasets.format_detection import detect_multimodal_dataset
        from utils.datasets.audio_decode import ensure_audio_decoding
        from utils.datasets.cache_safe import load_dataset_cache_safe
        from utils.datasets.saved import load_saved_dataset
        from utils.models import detect_audio_type_checked, is_vision_model_checked
        from utils.models.unsloth_mirror import unsloth_public_mirror
        from utils.paths import resolve_dataset_path
        from utils.security.fsspec_reference import install as guard_fsspec_references

    guard_fsspec_references()
    model_name = unsloth_public_mirror(cfg.model, load_in_4bit) or cfg.model
    audio_type, audio_type_known = detect_audio_type_checked(model_name, hf_token)
    if audio_type is None and audio_type_known:
        vision, vision_known = is_vision_model_checked(model_name, hf_token = hf_token)
        if not vision and vision_known:
            return False, False

    def preview(path):
        path = os.path.expanduser(path)
        if not os.path.isabs(path) and not os.path.exists(path):
            path = resolve_dataset_path(path)
        saved = load_saved_dataset(path)
        if saved is not None:
            return saved
        dataset, _ = _load_local_preview_slice(
            dataset_path = Path(path), train_split = "train", preview_size = _MEDIA_SNIFF_ROWS
        )
        return dataset

    image = audio = False
    try:
        ensure_audio_decoding()
        if cfg.data.local_dataset:
            previews = [preview(path) for path in cfg.data.local_dataset]
        else:
            previews = [load_dataset_cache_safe(cfg.data.dataset, split = "train", token = hf_token)]
        for dataset in previews:
            detected = detect_multimodal_dataset(dataset)
            has_image, has_audio = _media_columns_hold_media(dataset, detected)
            image = image or (detected["is_image"] and has_image)
            audio = audio or (detected["is_audio"] and has_audio)
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Warning: could not check the dataset for images or audio: {exc}", err = True)
        return False, False
    return image, audio


def _media_columns_hold_media(dataset, detected) -> tuple[bool, bool]:
    # The detector also flags columns by name alone, so a text column called `filename` or `speech` must hold media.
    from itertools import islice

    from datasets import Audio, Image
    from utils.datasets.remote_images import is_network_share
    from utils.datasets.format_detection import (
        _AUDIO_EXTENSIONS,
        _has_image_header,
        _holds_images,
        _is_audio_value,
        _is_image_value,
        only_empty_image_lists,
        rows_with_images,
    )

    features = getattr(dataset, "features", None) or {}
    rows = []

    def values(column):
        if not rows:
            rows.extend(row or {} for row in islice(iter(dataset), _MEDIA_SNIFF_ROWS))
        return [row.get(column) for row in rows]

    def bare(value):
        return value.strip().split("?")[0] if isinstance(value, str) else ""

    def sniff(head, kind):
        if kind == "image":
            return _has_image_header(head) or head[:4] in (b"II*\x00", b"MM\x00*")
        return (
            head[:4] in (b"fLaC", b"OggS", b"\x1aE\xdf\xa3", b"0&\xb2u", b"caff")
            or head[:3] == b"ID3"
            or head[:5] == b"#!AMR"
            or (head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"))
            or head[4:8] == b"ftyp"
            or (head[:4] == b"RIFF" and head[8:12] == b"WAVE")
            or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0)
        )

    def reference(value, kind):
        if isinstance(value, dict):
            value = value.get("bytes") or value.get("path")
        if isinstance(value, (bytes, bytearray)):
            return sniff(bytes(value[:12]), kind)
        path = bare(value)
        if not path:
            return False
        if path.lower().startswith(("http://", "https://")):
            from urllib.request import Request, urlopen
            try:
                request = Request(value.strip(), headers = {"Range": "bytes=0-11"})
                with urlopen(request, timeout = 5) as response:
                    if response.headers.get_content_type().startswith(f"{kind}/"):
                        return True
                    return sniff(response.read(12), kind)
            except Exception:  # noqa: BLE001
                return False
        # A dataset row picked this path; probing a share signs Windows in to its host (NTLM).
        if is_network_share(path) or not os.path.isfile(path):
            return False
        with open(path, "rb") as file:
            return sniff(file.read(12), kind)

    def image(column):
        return isinstance(features.get(column), Image) or any(
            _is_image_value(value) or _holds_images(value) or reference(value, "image")
            for value in values(column)
        )

    def image_after_text_chats():
        values("images")
        if not only_empty_image_lists(rows):
            return False
        # A local preview holds only the first rows; training looks into the later ones.
        return len(dataset) == _MEDIA_SNIFF_ROWS or any(
            True for _ in rows_with_images(dataset, len(rows))
        )

    def audio(column):
        return isinstance(features.get(column), Audio) or any(
            _is_audio_value(value)
            or bare(value).lower().endswith(_AUDIO_EXTENSIONS + _MORE_AUDIO_EXTENSIONS)
            or reference(value, "audio")
            for value in values(column)
        )

    return (
        bool(detected.get("is_video"))
        or any(image(column) for column in detected.get("multimodal_columns", []))
        or ("images" in detected.get("multimodal_columns", []) and image_after_text_chats()),
        any(audio(column) for column in detected.get("audio_columns", [])),
    )


def _launch_rank() -> Optional[int]:
    # A size alone is not a launch: a stale PMI_SIZE or WORLD_SIZE in a shell would pin every run to one folder.
    rank = os.environ.get("RANK")
    size = os.environ.get("WORLD_SIZE")
    if rank is not None and size is not None:
        try:
            rank, size = int(rank), int(size)
        except ValueError:
            return None
        return rank if 0 <= rank < size and size > 1 else None
    is_launch, rank, _size = mlx_distributed_info()
    return rank if is_launch and (_size or 0) > 1 else None


_RUN_DIR_STORE = None


def _torch_launch_store(rank: int):
    # multi_tenant lets init_process_group reuse this store.
    global _RUN_DIR_STORE
    if (
        "RANK" not in os.environ
        or "MASTER_ADDR" not in os.environ
        or "MASTER_PORT" not in os.environ
    ):
        return None
    try:
        from datetime import timedelta

        from torch.distributed import TCPStore

        host = rank == 0 and os.environ.get("TORCHELASTIC_USE_AGENT_STORE") != "True"
        store = TCPStore(
            os.environ["MASTER_ADDR"],
            int(os.environ["MASTER_PORT"]),
            is_master = host,
            timeout = timedelta(minutes = 30),
            multi_tenant = True,
        )
    except Exception:  # noqa: BLE001 -- no store reachable: fall back to the launcher's start time
        return None
    if host:
        # Keep the server alive for the other ranks until init_process_group takes it over.
        _RUN_DIR_STORE = store
    return store


def _launcher_start_time() -> int:
    # Ranks reach this seconds apart after their own model load; their shared launcher started once.
    try:
        import psutil
        return int(psutil.Process(os.getppid()).create_time())
    except Exception:  # noqa: BLE001 -- no launcher to ask: fall back to this rank's clock
        return int(time.time())


def _reserve_run_dir(name: str) -> str:
    from utils.paths import ensure_dir, resolve_output_dir
    stamp = int(time.time())
    while True:
        path = resolve_output_dir(f"{name}_{stamp}")
        ensure_dir(path.parent)
        try:
            path.mkdir()
            return str(path)
        except FileExistsError:
            stamp += 1


def _default_output_dir(model_name: str) -> str:
    ensure_studio_backend_path()
    from utils.paths import default_run_dir_name, resolve_output_dir

    name = default_run_dir_name(model_name)
    rank = _launch_rank()
    if rank is None:
        return _reserve_run_dir(name)
    store = _torch_launch_store(rank)
    if store is None:
        # mlx.launch / mpirun ranks never write the folder, so rank 0 reserves one alone.
        if rank == 0 and "RANK" not in os.environ:
            return _reserve_run_dir(name)
        return str(resolve_output_dir(f"{name}_{_launcher_start_time()}"))
    key = "unsloth_cli/output_dir"
    if rank == 0 and not store.check([key]):
        store.set(key, _reserve_run_dir(name))
    return store.get(key).decode()


def _check_output_dir(output_dir) -> None:
    """Refuse an --output-dir the trainer would reject, before the model load: the trainer checks it only once training starts."""
    ensure_studio_backend_path()
    from utils.paths import resolve_output_dir

    try:
        resolve_output_dir(str(output_dir))
    except ValueError as e:
        # The MLX trainer writes an external --output-dir where it points.
        if _should_use_mlx_backend_for_cli():
            return
        typer.echo(
            f"Error: --output-dir: {e}. Use a path inside Unsloth's outputs folder "
            "(a relative path is resolved there), or set UNSLOTH_STUDIO_HOME.",
            err = True,
        )
        raise typer.Exit(code = 2)


@add_options_from_config(Config)
def train(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help = "Path to YAML/JSON config file. CLI flags override config values.",
    ),
    hf_token: Optional[str] = typer.Option(
        None, "--hf-token", envvar = "HF_TOKEN", help = "Hugging Face token if needed."
    ),
    wandb_token: Optional[str] = typer.Option(
        None, "--wandb-token", envvar = "WANDB_API_KEY", help = "Weights & Biases API key."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help = "Show resolved config and exit without training.",
    ),
    config_overrides: dict = None,
):
    """Launch training using the existing Unsloth training backend."""
    config_overrides = config_overrides or {}
    try:
        cfg = load_config(config)
        cfg.apply_overrides(**config_overrides)
    except (FileNotFoundError, ConfigError) as e:
        typer.echo(f"Error: {e}", err = True)
        raise typer.Exit(code = 2)

    # Otherwise it trains 0 steps, saves an untrained adapter and exits 0 (Studio refuses this too).
    if cfg.training.num_epochs <= 0 and cfg.training.max_steps <= 0:
        typer.echo(
            "Error: num_epochs (--num-epochs) or max_steps (--max-steps) must be > 0; "
            f"got num_epochs={cfg.training.num_epochs}, max_steps={cfg.training.max_steps}.",
            err = True,
        )
        raise typer.Exit(code = 2)

    # CLI/env tokens take precedence; guard against unresolved typer.Option.
    from typer.models import OptionInfo

    if isinstance(hf_token, OptionInfo):
        hf_token = None
    if isinstance(wandb_token, OptionInfo):
        wandb_token = None
    hf_token = hf_token or cfg.logging.hf_token
    wandb_token = wandb_token or cfg.logging.wandb_token

    if dry_run:
        import yaml

        data = cfg.model_dump()
        # Unset = a per-run folder picked at launch; printing ./outputs would pin it if saved as a config.
        if "output_dir" in cfg.training.model_fields_set:
            data["training"]["output_dir"] = str(data["training"]["output_dir"])
        else:
            del data["training"]["output_dir"]
        # This goes to stdout (CI logs, notebooks): mask set tokens, keep unset ones null.
        for name in ("hf_token", "wandb_token"):
            if data["logging"].get(name) is not None:
                data["logging"][name] = "[redacted]"
        typer.echo(yaml.dump(data, default_flow_style = False, sort_keys = False))
        raise typer.Exit(code = 0)

    if not cfg.model:
        typer.echo("Error: provide --model or set model in --config", err = True)
        raise typer.Exit(code = 2)

    if not cfg.data.dataset and not cfg.data.local_dataset:
        typer.echo("Error: provide --dataset or --local-dataset (or via --config)", err = True)
        raise typer.Exit(code = 2)

    model_path = Path(cfg.model) if cfg.model else None
    model_is_lora = (
        model_path and model_path.is_dir() and (model_path / "adapter_config.json").exists()
    )
    use_lora = cfg.training.training_type.lower() == "lora"

    if model_is_lora and not use_lora:
        typer.echo(
            "Error: Cannot do full finetuning on a LoRA adapter. "
            "Use --training-type lora or provide a base model.",
            err = True,
        )
        raise typer.Exit(code = 2)

    if "output_dir" in cfg.training.model_fields_set:
        _check_output_dir(cfg.training.output_dir)

    trainer = _create_cli_trainer(cfg.model, hf_token)
    is_dataset_image, is_dataset_audio = _dataset_modalities(
        cfg, hf_token, use_lora and cfg.training.load_in_4bit
    )

    if not trainer.load_model(
        model_name = cfg.model,
        max_seq_length = cfg.training.max_seq_length,
        load_in_4bit = cfg.training.load_in_4bit if use_lora else False,
        full_finetuning = not use_lora,
        hf_token = hf_token,
        is_dataset_image = is_dataset_image,
        is_dataset_audio = is_dataset_audio,
        trust_remote_code = cfg.training.trust_remote_code,
        use_gradient_checkpointing = cfg.training.gradient_checkpointing,
    ):
        typer.echo("Model load failed", err = True)
        raise typer.Exit(code = 1)

    is_vision = trainer.is_vlm
    ignored = cfg.ignored_target_modules(use_lora, is_vision)
    if ignored:
        typer.echo(
            f"Warning: vision_all_linear is on, so target_modules "
            f"({', '.join(ignored)}) is ignored; set vision_all_linear: false or pass "
            f"--no-vision-all-linear to train only those modules.",
            err = True,
        )

    if not trainer.prepare_model_for_training(**cfg.model_kwargs(use_lora, is_vision)):
        typer.echo("Model preparation failed", err = True)
        raise typer.Exit(code = 1)

    result = trainer.load_and_format_dataset(
        dataset_source = cfg.data.dataset or "",
        format_type = cfg.data.format_type,
        local_datasets = cfg.data.local_dataset,
        hf_token = hf_token,
    )
    if result is None:
        typer.echo("Dataset load failed", err = True)
        raise typer.Exit(code = 1)

    ds, eval_ds = result

    training_kwargs = cfg.training_kwargs()
    if "output_dir" not in cfg.training.model_fields_set:
        training_kwargs["output_dir"] = _default_output_dir(cfg.model)
    training_kwargs["wandb_token"] = wandb_token
    training_kwargs["optim"] = _optimizer_for_host(training_kwargs.get("optim"))
    started = trainer.start_training(dataset = ds, eval_dataset = eval_ds, **training_kwargs)

    if not started:
        typer.echo("Training failed to start", err = True)
        raise typer.Exit(code = 1)

    interrupted = False
    try:
        while trainer.training_thread and trainer.training_thread.is_alive():
            progress = trainer.get_training_progress()
            if getattr(progress, "error", None):
                break
            time.sleep(1)
    except KeyboardInterrupt:
        interrupted = True
        typer.echo("Stopping training (Ctrl+C detected)...")
        trainer.stop_training()
    finally:
        if trainer.training_thread:
            progress = trainer.get_training_progress()
            if getattr(progress, "error", None):
                trainer.training_thread.join(timeout = 5)
            else:
                trainer.training_thread.join()

    final = trainer.get_training_progress()
    if getattr(final, "error", None):
        typer.echo(f"Training error: {final.error}", err = True)
        raise typer.Exit(code = 1)
    if interrupted and not getattr(final, "is_completed", False):
        raise typer.Exit(code = 130)
