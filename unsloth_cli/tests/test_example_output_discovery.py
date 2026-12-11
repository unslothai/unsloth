# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

import unsloth_cli.commands.train as train_module
from unsloth_cli import app

_EXAMPLES = Path(__file__).resolve().parents[2] / "studio" / "backend" / "assets" / "configs"


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("name", ["lora_text.yaml", "vision_lora.yaml", "full_finetune.yaml"])
def test_shipped_cli_example_saves_where_checkpoints_are_discoverable(
    backend, name, tmp_path, monkeypatch
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    trainer = Mock(is_vlm = name == "vision_lora.yaml", training_thread = None)
    trainer.load_and_format_dataset.return_value = ([], None)
    trainer.get_training_progress.return_value = SimpleNamespace(error = None)
    monkeypatch.setattr(train_module, "_create_cli_trainer", lambda *args: trainer)
    monkeypatch.setattr(train_module, "_dataset_modalities", lambda *args: (trainer.is_vlm, False))
    monkeypatch.setattr(train_module, "_optimizer_for_host", lambda requested: "adamw_8bit")

    runner = CliRunner()
    result = runner.invoke(app, ["train", "--config", str(_EXAMPLES / name)])
    assert result.exit_code == 0, result.output
    model_name = trainer.load_model.call_args.kwargs["model_name"]
    model_args = trainer.prepare_model_for_training.call_args.kwargs
    training_args = trainer.start_training.call_args.kwargs

    train_module.ensure_studio_backend_path(seed_cache_env = False)
    from utils.paths import outputs_root, resolve_output_dir

    if backend == "mlx":
        from core.training.training import _MLXTrainerAdapter
        from core.training.worker import _resolve_mlx_output_dir

        adapter = _MLXTrainerAdapter()
        adapter._model_config = {"model_name": model_name}
        adapter.prepare_model_for_training(**model_args)
        saved = Path(
            _resolve_mlx_output_dir(adapter._build_worker_config(training_args), model_name)
        )
    else:
        saved = resolve_output_dir(training_args["output_dir"])

    saved.mkdir(parents = True, exist_ok = True)
    weights = {"weight": np.zeros((1, 1), dtype = np.float32)}
    if model_args["use_lora"]:
        config = {
            "base_model_name_or_path": model_name,
            "peft_type": "LORA",
            "r": model_args["lora_r"],
        }
        (saved / "adapter_config.json").write_text(json.dumps(config), encoding = "utf-8")
        save_file(
            weights,
            saved / ("adapters.safetensors" if backend == "mlx" else "adapter_model.safetensors"),
        )
    else:
        (saved / "config.json").write_text(
            json.dumps({"_name_or_path": model_name}), encoding = "utf-8"
        )
        save_file(weights, saved / "model.safetensors")

    result = runner.invoke(app, ["list-checkpoints"])
    assert result.exit_code == 0, result.output
    assert (
        f"  {saved.name}: {saved}" in result.output
    ), f"Saved to {saved}. list-checkpoints searched {outputs_root()} and printed {result.output!r}"


@pytest.mark.parametrize("name", ["lora_text.yaml", "vision_lora.yaml", "full_finetune.yaml"])
def test_dry_run_prints_output_dir_only_when_set(name):
    import yaml

    runner = CliRunner()
    args = ["train", "--config", str(_EXAMPLES / name), "--dry-run"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "output_dir" not in yaml.safe_load(result.output)["training"]

    result = runner.invoke(app, [*args, "--output-dir", "my_run"])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.output)["training"]["output_dir"] == "my_run"
