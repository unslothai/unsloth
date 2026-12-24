# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth train` flags must be validated like the same keys in a config file."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from unsloth_cli.config import Config, ConfigError  # noqa: E402


def _train_app():
    from unsloth_cli.commands.train import train

    app = typer.Typer()
    app.command()(train)
    return app


def _dry_run(*args: str):
    return CliRunner().invoke(_train_app(), ["--model", "m", "--dataset", "d", "--dry-run", *args])


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--training-type", "lroa"),
        ("--format-type", "chatlm"),
        ("--gradient-checkpointing", "maybe"),
    ],
)
def test_an_invalid_flag_value_exits_2_like_the_same_value_in_a_config(flag, value):
    result = _dry_run(flag, value)

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert result.output.startswith("Error: ")
    assert flag in result.output


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--learning-rate", "-1"),
        ("--learning-rate", "0"),
        ("--learning-rate", "1"),
        ("--weight-decay", "-0.1"),
        ("--batch-size", "0"),
        ("--gradient-accumulation-steps", "0"),
        ("--max-seq-length", "0"),
        ("--max-steps", "-2"),
        ("--warmup-steps", "-1"),
        ("--random-seed", "-1"),
        ("--lora-r", "0"),
        ("--lora-alpha", "0"),
        ("--lora-dropout", "1.5"),
        ("--max-seq-length", "2000001"),
        ("--num-epochs", "1001"),
        ("--batch-size", "4097"),
        ("--gradient-accumulation-steps", "4097"),
        ("--warmup-steps", "1000001"),
        ("--max-steps", "1000001"),
        ("--save-steps", "1000001"),
        ("--weight-decay", "11"),
        ("--weight-decay", "inf"),
        ("--random-seed", "4294967296"),
        ("--lora-r", "16385"),
        ("--lora-alpha", "32769"),
    ],
)
def test_an_out_of_range_number_exits_2_like_the_studio_api(flag, value):
    result = _dry_run(flag, value)

    assert result.exit_code == 2
    assert result.output.startswith("Error: ")
    assert flag in result.output


def test_an_out_of_range_number_in_a_config_exits_2(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  learning_rate: -1\nlora:\n  lora_r: 0\n", encoding = "utf-8")

    result = _dry_run("--config", str(path))

    assert result.exit_code == 2
    assert "learning_rate" in result.output
    assert "lora_r" in result.output


def test_max_steps_minus_one_still_trains_by_epochs():
    result = _dry_run("--max-steps", "-1")

    assert result.exit_code == 0, result.output


def test_zero_is_still_accepted_where_it_means_off():
    result = _dry_run(
        "--warmup-steps", "0", "--max-steps", "0", "--weight-decay", "0", "--lora-dropout", "0"
    )

    assert result.exit_code == 0, result.output


def test_every_invalid_flag_is_reported_at_once():
    result = _dry_run(
        "--training-type", "lroa", "--format-type", "chatlm", "--gradient-checkpointing", "maybe"
    )

    assert result.exit_code == 2
    for flag in ("--training-type", "--format-type", "--gradient-checkpointing"):
        assert flag in result.output


def test_an_invalid_flag_is_rejected_over_a_valid_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  training_type: lora\n", encoding = "utf-8")

    result = _dry_run("--config", str(path), "--training-type", "lroa")

    assert result.exit_code == 2
    assert "--training-type" in result.output


def test_valid_flags_still_override_the_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  training_type: lora\n  num_epochs: 1\n", encoding = "utf-8")

    result = _dry_run(
        "--config",
        str(path),
        "--training-type",
        "full",
        "--format-type",
        "chatml",
        "--gradient-checkpointing",
        "none",
        "--num-epochs",
        "5",
    )

    assert result.exit_code == 0, result.output
    assert "training_type: full" in result.output
    assert "format_type: chatml" in result.output
    assert "gradient_checkpointing: none" in result.output
    assert "num_epochs: 5" in result.output


def _dry_run_data(path, *args):
    result = CliRunner().invoke(_train_app(), ["--config", str(path), "--dry-run", *args])
    assert result.exit_code == 0, result.output
    return yaml.safe_load(result.output)["data"]


def test_local_dataset_flag_replaces_the_example_hub_dataset():
    path = _REPO_ROOT / "studio/backend/assets/configs/lora_text.yaml"

    data = _dry_run_data(path, "--local-dataset", "my.jsonl")

    assert data["local_dataset"] == ["my.jsonl"]
    assert data["dataset"] is None


def test_dataset_flag_replaces_configured_local_files(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  local_dataset: [my.jsonl]\n", encoding = "utf-8")

    data = _dry_run_data(path, "--dataset", "yahma/alpaca-cleaned")

    assert data["dataset"] == "yahma/alpaca-cleaned"
    assert data["local_dataset"] is None


@pytest.mark.parametrize(
    ("args", "dataset", "local"),
    [
        ([], "original", "old.jsonl"),
        (["--dataset", "new", "--local-dataset", "new.jsonl"], "new", "new.jsonl"),
    ],
)
def test_both_dataset_sources_survive_when_supplied_together(tmp_path, args, dataset, local):
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  dataset: original\n  local_dataset: [old.jsonl]\n", encoding = "utf-8")

    data = _dry_run_data(path, *args)

    assert data["dataset"] == dataset
    assert data["local_dataset"] == [local]


@pytest.mark.parametrize(
    "args",
    [("--num-epochs", "0"), ("--num-epochs", "-2", "--max-steps", "-5")],
)
def test_no_epochs_and_no_max_steps_exits_2(args):
    result = _dry_run(*args)

    assert result.exit_code == 2
    assert result.output.startswith("Error: ")
    assert "--num-epochs" in result.output
    assert "--max-steps" in result.output


def test_a_config_with_zero_epochs_and_no_max_steps_exits_2(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  num_epochs: 0\n", encoding = "utf-8")

    result = _dry_run("--config", str(path))

    assert result.exit_code == 2
    assert "num_epochs" in result.output


def test_zero_epochs_with_max_steps_is_accepted():
    result = _dry_run("--num-epochs", "0", "--max-steps", "50")

    assert result.exit_code == 0, result.output
    assert "num_epochs: 0" in result.output
    assert "max_steps: 50" in result.output


def test_apply_overrides_raises_config_error_and_names_the_flag():
    with pytest.raises(ConfigError) as excinfo:
        Config().apply_overrides(training_type = "lroa")

    message = str(excinfo.value)
    assert "--training-type" in message
    assert "'lora' or 'full'" in message


@pytest.mark.parametrize(
    ("flag", "value", "resolved"),
    [
        ("--training-type", "LoRA", "training_type: lora"),
        ("--format-type", "ChatML", "format_type: chatml"),
        ("--format-type", "raw", "format_type: raw"),
        ("--gradient-checkpointing", "yes", "gradient_checkpointing: 'true'"),
        ("--gradient-checkpointing", "false", "gradient_checkpointing: none"),
        ("--gradient-checkpointing", "off", "gradient_checkpointing: none"),
        ("--gradient-checkpointing", "", "gradient_checkpointing: unsloth"),
    ],
)
def test_spellings_the_trainer_already_accepted_still_work(flag, value, resolved):
    result = _dry_run(flag, value)

    assert result.exit_code == 0, result.output
    assert resolved in result.output


def test_a_yaml_boolean_gradient_checkpointing_is_accepted(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  gradient_checkpointing: false\n", encoding = "utf-8")

    result = _dry_run("--config", str(path))

    assert result.exit_code == 0, result.output
    assert "gradient_checkpointing: none" in result.output
